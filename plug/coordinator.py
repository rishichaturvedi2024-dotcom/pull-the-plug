"""Run the conversation: send every token through all stages, and pick the next one.

The coordinator holds no layers. It turns words into numbers, passes them from
worker to worker, and turns what comes out into the next word. It also writes
the log. When a worker dies, it is the only one who can rebuild the lost
memory. That job is in recover.py.
"""

import threading
import time
import traceback

from transformers import AutoTokenizer

from plug.heartbeat import Link
from plug.loader import load_config, load_ends, load_stop_tokens
from plug.log import Log
from plug.recover import CannotRecover, Recovery
from plug.wire import Closed

METHODS = ("restart", "replay", "spare")


class Coordinator:
    def __init__(self, model_path, workers, spares=(), method="replay", protect=1,
                 every=0.2, patience=1.0, on_event=None, start_local=None):
        if method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}")
        if method == "spare" and not 0 <= protect < len(workers):
            raise ValueError(f"there is no stage {protect} to protect")
        self.model_path = model_path
        self.every, self.patience = every, patience
        self.on_event = on_event
        self.spares = [tuple(address) for address in spares]
        self.pauses = []
        self.last_scores = None
        self.tokenizer = None
        self.lock = threading.RLock()  # heartbeats send events and count runs from their own threads
        self.ends = load_ends(model_path)
        self.stop_tokens = load_stop_tokens(model_path)
        self.log = Log(len(workers))
        self.links = []
        try:
            for address in workers:
                self.links.append(Link(address, every, patience))
            check_layers(self.links, load_config(model_path).num_hidden_layers)
        except Exception:
            self._close_links()
            raise
        self.layers = [link.layers for link in self.links]
        # Start higher than any number the workers have seen from an earlier coordinator.
        self.run_number = max(link.run_number for link in self.links) + 1
        self.recovery = Recovery(self, method, protect, start_local)
        self.emit("ready", stages=[
            {"stage": stage, "layers": link.layers, "address": link.address}
            for stage, link in enumerate(self.links)
        ], spares=list(self.spares), method=method, protect=protect)
        for stage, link in enumerate(self.links):
            self.put_to_work(stage, link)

    def generate(self, ids, max_new=64, stop=True):
        """Yield the tokens that follow `ids`. Like the library, this includes the final stop token."""
        for token, _ in self._answer(ids, max_new, stop):
            yield token

    def ask(self, question, max_new=128):
        """Yield the answer to a question, in pieces of text."""
        if self.tokenizer is None:
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
        ids = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": question}], add_generation_prompt=True, return_dict=False,
        )
        for _, text in self._answer(ids, max_new, True, question, Speller(self.tokenizer)):
            if text:
                yield text

    def close(self):
        self.recovery.close()
        self._close_links()

    def _answer(self, ids, max_new, stop, question=None, speller=None):
        """The main loop. Yields (token, text). Without a speller the text is None."""
        ids = list(ids)
        if not ids:
            raise ValueError("the question is empty")
        began = time.perf_counter()
        count = 0
        self.emit("question", text=question, tokens=len(ids))
        try:
            self._begin(ids)
            unread = ids
            while count < max_new:
                token_began = time.perf_counter()
                output = self._read(self.ends.embed(unread))
                self.last_scores = self.ends.scores(output)
                token = int(self.last_scores.argmax())
                self.log.tokens.append(token)
                count += 1
                finished = count == max_new or (stop and token in self.stop_tokens)
                text = speller.add(token, finished) if speller else None
                ms = 1000 * (time.perf_counter() - token_began)
                self.emit("token", n=count, id=token, text=text, ms=ms)
                yield token, text
                if finished:
                    break
                unread = [token]  # everything before it is already in the workers' memory
        except GeneratorExit:
            pass  # the reader has heard enough. No request is open now, so nothing to clean up.
        except CannotRecover as problem:
            self.emit("error", text=str(problem))
            raise
        self.emit("done", tokens=count, seconds=time.perf_counter() - began)

    def _begin(self, ids):
        """Empty the log and every worker's memory."""
        self.log.clear()
        self.log.tokens = list(ids)
        self.last_progress = time.perf_counter()
        self.recovery.new_question()
        for stage in range(len(self.links)):
            try:
                self.links[stage].start(self.run_number)
            except Closed:
                self.recovery.recover(stage, new=0)

    def _read(self, grid):
        """Send new tokens through all stages, first to last, and return what comes out."""
        new = grid.shape[1]
        stage = 0
        while stage < len(self.links):
            position = self.log.length(stage)
            # First the log, then the network. If the worker dies while
            # reading this, the log already holds what its replacement needs.
            self.log.add(stage, grid)
            try:
                grid = self._ask_stage(stage, position, grid)
            except Closed:
                # After a restart we continue at the end: all stages have read again.
                stage, grid = self.recovery.recover(stage, new)
            self.last_progress = time.perf_counter()
            stage += 1
        return grid

    def _ask_stage(self, stage, position, grid):
        want_memory = self.recovery.wants_memory(stage)
        output, memory = self.links[stage].read(self.run_number, position, grid, want_memory)
        if memory is not None:
            self.recovery.warm.give(position, memory)
        return output

    # The rest is also used by recover.py.

    def put_to_work(self, stage, link):
        """From now on this worker runs the stage, and we tell the world how it is doing."""
        def on_beat(ms):
            self.emit("beat", stage=stage, ms=ms)

        def on_dead(reason):
            self.emit("dead", stage=stage, address=link.address, reason=reason)

        self.links[stage] = link
        link.heartbeat.report_to(on_beat, on_dead)

    def next_run(self, at_least=0):
        """Everything sent before this moment is now out of date."""
        with self.lock:
            self.run_number = max(self.run_number, at_least) + 1

    def emit(self, kind, **details):
        event = {"type": kind, "time": time.time(), **details}
        if self.on_event:
            with self.lock:  # one at a time, so the receiver doesn't have to think about threads
                try:
                    self.on_event(event)
                except Exception:
                    traceback.print_exc()  # a bug in a dashboard must not stop the answer
        return event

    def _close_links(self):
        for link in self.links:
            link.close()


class Speller:
    """Turns tokens into text. One character can take several tokens, so sometimes we have to wait."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.tokens = []
        self.shown = ""

    def add(self, token, finished):
        """Return the text that is new since the last call, or "" while a character is incomplete."""
        self.tokens.append(token)
        text = self.tokenizer.decode(self.tokens, skip_special_tokens=True)
        # Half a character is decoded as this replacement sign.
        if text.endswith("\ufffd") and not finished:
            return ""
        new = text[len(self.shown):]
        self.shown = text
        return new


def check_layers(links, count):
    """Together the workers must hold all layers of the model, in order and without a gap."""
    expected = 0
    for link in links:
        if link.layers is None or link.layers[0] != expected:
            raise ValueError(f"worker {link.address} holds layers {link.layers}, but layer {expected} comes next")
        expected = link.layers[1] + 1
    if expected != count:
        raise ValueError(f"the workers stop before layer {expected}, but the model has {count} layers")
