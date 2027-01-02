"""Run the conversation: send every token through all stages, and pick the next one.

The coordinator holds no layers. It turns words into numbers, passes them from
worker to worker, and turns what comes out into the next word. It also writes
the log. When a worker dies, it is the only one who can rebuild the lost
memory. That job is in recover.py.

What it knows about its workers, such as `links` and `spares`, is in team.py.
"""

import time

from plug.log import Log
from plug.recover import CannotRecover
from plug.team import Team
from plug.wire import Closed


class Coordinator(Team):
    """One conversation at a time."""

    def __init__(self, model_path, workers, spares=(), method="replay", protect=1,
                 every=0.2, patience=1.0, on_event=None, start_local=None,
                 batch=16, longest_pause=0.5, diary=None):
        super().__init__(model_path, workers, spares, method, protect, every, patience,
                         on_event, start_local, batch, longest_pause, diary)
        self.log = Log(len(workers))
        self.logs = [self.log]
        self.last_scores = None

    def generate(self, ids, max_new=64, stop=True):
        """Yield the tokens that follow `ids`. Like the library, this includes the final stop token."""
        for token, _ in self._answer(self.new_entry(None, ids, max_new, stop)):
            yield token

    def ask(self, question, max_new=128):
        """Yield the answer to a question, in pieces of text."""
        for _, text in self._answer(self.new_entry(question, self.token_ids(question), max_new, True)):
            if text:
                yield text

    def resume(self, entry):
        """Go on with a conversation from diary.unfinished(), after a crash of the coordinator.

        Yields only what is new: text if it began with `ask`, tokens if it began with `generate`.
        """
        for token, text in self._answer(entry):
            if entry["question"] is None:
                yield token
            elif text:
                yield text

    def again(self, turn):
        """Write a finished answer once more, without saving it, so that the words can be compared."""
        return self.resume({"number": None, "question": turn["question"], "ids": turn["ids"],
                            "tokens": [], "max_new": len(turn["tokens"]), "stop": False})

    def _answer(self, entry):
        """The main loop. Yields (token, text)."""
        began = time.perf_counter()
        tokens = list(entry["tokens"])  # empty, unless we resume
        speller = self.speller(entry)
        wanted = entry["ids"] + tokens
        known = self._already_read(wanted)
        self.emit("question", text=entry["question"], tokens=len(entry["ids"]), known=known)
        try:
            self._begin(entry, known)
            self.log.take_hops()  # if the last answer broke off, some are left
            unread = wanted[known:]
            while not self.is_complete(entry, tokens):
                token_began = time.perf_counter()
                output = self._read(self.ends.embed(unread))
                self.last_scores = self.ends.scores(output)
                token = int(self.last_scores.argmax())
                tokens.append(token)
                self.log.tokens.append(token)
                text = speller.add(token, self.is_complete(entry, tokens)) if speller else None
                self.save(entry, token, text)
                ms = 1000 * (time.perf_counter() - token_began)
                self.emit("token", n=len(tokens), id=token, text=text, ms=ms, hops=self.log.take_hops())
                yield token, text
                unread = [token]  # everything before it is already in the workers' memory
        except GeneratorExit:
            pass  # the reader has heard enough. No request is open now, so nothing to clean up.
        except CannotRecover as problem:
            self.emit("error", text=str(problem))
            raise  # in the diary it stays unfinished, so it can be resumed
        if entry["number"] is not None:
            self.diary.finish(entry["number"], stopped=not self.is_complete(entry, tokens))
        self.emit("done", tokens=len(tokens), seconds=time.perf_counter() - began)

    def _already_read(self, wanted):
        """How many of these tokens do all workers remember from the last answer?

        In a chat, the next question comes after everything that was said before. Then the
        workers only have to read what is new. Returns 0 if this is another conversation.
        """
        read = self.log.length(0)
        same_everywhere = all(self.log.length(stage) == read for stage in range(len(self.links)))
        if same_everywhere and read < len(wanted) and self.log.tokens[:read] == wanted[:read]:
            return read
        return 0

    def _begin(self, entry, known):
        """Get ready. Empty the log and every worker's memory, unless this chat just goes on."""
        self.log.diary_number = entry["number"]
        if known:
            self.log.tokens = entry["ids"] + entry["tokens"]
            self.recovery.arm()  # a dead worker may have come back in the meantime
            return
        self.log.clear()
        self.log.tokens = entry["ids"] + entry["tokens"]
        self.recovery.forget(self.log.talk)
        for stage in range(len(self.links)):
            began = time.perf_counter()
            try:
                self.links[stage].start(self.run_number)
            except Closed:
                self.recovery.recover(stage, self.log, 0, began)

    def _read(self, grid):
        """Send new tokens through all stages, first to last, and return what comes out."""
        new = grid.shape[1]
        stage = 0
        while stage < len(self.links):
            clock, began = time.time(), time.perf_counter()
            position = self.log.length(stage)
            # First the log, then the network. If the worker dies while
            # reading this, the log already holds what its replacement needs.
            self.log.add(stage, grid)
            try:
                want_memory = self.recovery.wants_memory(stage)
                link = self.links[stage]
                grid, memory = link.read(self.run_number, position, grid, want_memory=want_memory)
                seconds = time.perf_counter() - began
                self.log.hop(stage, clock, seconds, link.worked)
                self.recovery.feed_spare(stage, self.log, new, seconds, memory)
            except Closed:
                # After a restart we continue at the end: all stages have read again.
                died = stage
                stage, grid = self.recovery.recover(stage, self.log, new, began)
                self.log.hop(died, clock, time.perf_counter() - began)
            stage += 1
        return grid
