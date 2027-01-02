"""The workers of one model: who runs which stage, who is spare, and what happened to them.

Coordinator (one conversation) and Line (several at once) are both a Team.
They only differ in how they send the tokens around.
"""

import secrets
import threading
import time
import traceback
from contextlib import nullcontext

from transformers import AutoTokenizer

from plug.heartbeat import Link, WrongModel
from plug.loader import fingerprint, load_config, load_ends, load_stop_tokens
from plug.recover import WITH_A_WARM_SPARE, Recovery
from plug.wire import Closed


class Team:
    METHODS = ("restart", "replay", "spare", "follow", "auto")

    def __init__(self, model_path, workers, spares, method, protect,
                 every, patience, on_event, start_local, batch, longest_pause, diary):
        if method not in self.METHODS:
            raise ValueError(f"method must be one of {self.METHODS}")
        protect = [protect] if isinstance(protect, int) else list(protect)
        for stage in protect if method in WITH_A_WARM_SPARE else ():
            if not 0 <= stage < len(workers):
                raise ValueError(f"there is no stage {stage} to protect")
        self.model_path = model_path
        self.every, self.patience = every, patience
        self.on_event = on_event
        self.diary = diary
        self.spares = [tuple(address) for address in spares]  # everybody who has no stage
        self.reserved = set()                                 # spares that a thread is talking to
        self.doubtful = set()                                 # addresses that failed the last time
        self.pauses = []
        self.logs = []          # one for each conversation that is going on
        self.links = []         # one for each stage
        self.links_so_far = []  # these and all earlier ones, to count the traffic
        self.tokenizer = None
        self.lock = threading.RLock()        # several threads use the lists and numbers in here
        self.event_lock = threading.RLock()  # its own lock, because a listener can be slow
        self.owner = secrets.token_hex(8)    # a random name, so that no other team has the same
        self.model = fingerprint(model_path)
        self.ends = load_ends(model_path)
        self.stop_tokens = load_stop_tokens(model_path)
        for address in workers:
            try:
                self.links.append(self.open_link(address))
            except WrongModel:
                self._close_links()
                raise
            except Closed:
                self.links.append(None)  # we find somebody else below
                self.spares.append(tuple(address))
        for stage in in_a_wrong_place(self.links):
            self.links[stage].close()
            self.spares.append(self.links[stage].address)
            self.links[stage] = None
        try:
            self.layers = share_of_each(self.links, load_config(model_path).num_hidden_layers)
            # Start higher than any number the workers have seen from an earlier coordinator.
            self.run_number = 1 + max((link.run_number for link in self.links if link), default=0)
            self.recovery = Recovery(self, method, protect, start_local, batch, longest_pause)
            for stage, link in enumerate(self.links):
                if link is None:
                    self.recovery.fill(stage)
        except Exception:
            self._close_links()
            raise
        self.emit("ready", stages=[
            {"stage": stage, "layers": link.layers, "address": link.address}
            for stage, link in enumerate(self.links)
        ], spares=list(self.spares), method=method, protect=protect)
        for stage, link in enumerate(self.links):
            self.put_to_work(stage, link)
        self.recovery.arm()

    def open_link(self, address, purpose="stages", timeout=3.0):
        link = Link(address, self.every, self.patience, purpose, timeout, self.model, self.owner)
        self.links_so_far.append(link)
        return link

    def traffic(self):
        """Bytes sent and received so far: for the ordinary work, and for keeping a spare warm."""
        return {purpose: sum(link.traffic[purpose] for link in list(self.links_so_far))
                for purpose in ("stages", "spare")}

    def spare_behind(self):
        """How many logged tokens the slowest warm spare still has to read. None if one is missing."""
        recovery = self.recovery
        if recovery.method not in WITH_A_WARM_SPARE or not all(map(recovery.is_warm, recovery.protect)):
            return None
        return max(sum(log.length(stage) - recovery.warm[stage].seen.get(log.talk, 0) for log in list(self.logs))
                   for stage in recovery.protect)

    def close(self):
        self.recovery.close()
        self._close_links()

    def _close_links(self):
        for link in filter(None, self.links):
            link.close()

    # A conversation is described by an entry: a dictionary that looks the same
    # whether it is new or comes back from the diary after a crash.

    def new_entry(self, question, ids, max_new, stop):
        ids = list(ids)
        if not ids or max_new < 1:
            raise ValueError("a question needs at least one token, and so does an answer")
        number = self.diary.begin(question, ids, max_new, stop, model=self.model) if self.diary else None
        return {"number": number, "question": question, "ids": ids, "tokens": [],
                "max_new": max_new, "stop": stop}

    def new_turn(self, question, max_new, turns=(), longest=3000, **details):
        """The next question of a chat. `turns` are the ones before it, from diary.chat().

        `longest` is how many tokens we are willing to read. What doesn't fit is left out,
        oldest first, and the entry says how many turns were `dropped`.
        `details` go to diary.begin(): the chat's number, and a title.
        """
        ids, dropped = self.chat_ids(question, turns, longest)
        number = self.diary.begin(question, ids, max_new, True, **details) if self.diary else None
        return {"number": number, "question": question, "ids": ids, "tokens": [],
                "max_new": max_new, "stop": True, "dropped": dropped}

    def chat_ids(self, question, turns, longest):
        """Turn a chat into token IDs. Returns them, and how many old turns did not fit."""
        if turns:
            ids = self._go_on_after(turns[-1], question)
            if len(ids) <= longest:
                return ids, 0
        for dropped in range(len(turns) + 1):
            messages = [message for turn in turns[dropped:] for message in (
                {"role": "user", "content": turn["question"]},
                {"role": "assistant", "content": turn["words"]})]
            ids = self._write_out([*messages, {"role": "user", "content": question}])
            if len(ids) <= longest:
                break
        return ids, dropped     # a question always goes through, however long it is

    def _go_on_after(self, turn, question):
        """The tokens of the last turn, its answer, and then the new question.

        Why not write out the whole chat again? One text can be cut into tokens in several
        ways, and the model's own way is not always the tokenizer's. Like this, a chat begins
        with exactly the tokens that the workers have in their memory, see Coordinator._begin.
        """
        tokenizer = self._load_tokenizer()
        before = [{"role": "user", "content": "?"}, {"role": "assistant", "content": "!"}]
        chat = tokenizer.apply_chat_template([*before, {"role": "user", "content": question}],
                                             add_generation_prompt=True, tokenize=False)
        opening = tokenizer.apply_chat_template(before[:1], add_generation_prompt=True, tokenize=False) + "!"
        if not chat.startswith(opening):
            raise ValueError("this model writes its chats in a form that we don't know")
        between = tokenizer.encode(chat[len(opening):], add_special_tokens=False)
        answer = turn["tokens"]
        if answer and answer[-1] in self.stop_tokens and between[0] in self.stop_tokens:
            answer = answer[:-1]  # the answer ended by itself, so its end is there already
        return turn["ids"] + answer + between

    def _write_out(self, messages):
        return list(self._load_tokenizer().apply_chat_template(
            messages, add_generation_prompt=True, return_dict=False))

    def is_complete(self, entry, tokens):
        """Is this the end of the answer?"""
        return len(tokens) == entry["max_new"] or bool(
            entry["stop"] and tokens and tokens[-1] in self.stop_tokens)

    def save(self, entry, token, text):
        """Write a token in the diary. Do this before anybody sees it."""
        if entry["number"] is not None:
            self.diary.write(entry["number"], token, text)

    def token_ids(self, question):
        """Turn a question into token IDs, in the form of a chat that this model knows."""
        return self._write_out([{"role": "user", "content": question}])

    def speller(self, entry):
        """What turns this conversation's tokens into text. None if the question had no text either."""
        if entry["question"] is None:
            return None
        speller = Speller(self._load_tokenizer())
        for token in entry["tokens"]:
            speller.add(token, finished=False)  # said before the crash
        return speller

    def _load_tokenizer(self):
        if self.tokenizer is None:
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
        return self.tokenizer

    def emit(self, kind, **details):
        """Tell the listener that something happened.

        One event at a time, so the listener doesn't have to think about
        threads. Only a `beat` doesn't wait for its turn: if it did, a slow
        listener would stop the heartbeat, and we would notice deaths too late.
        """
        event = {"type": kind, "time": time.time(), **details}
        if self.on_event:
            with nullcontext() if kind == "beat" else self.event_lock:
                try:
                    self.on_event(event)
                except Exception:
                    traceback.print_exc()  # a bug in a dashboard must not stop the answer
        return event

    def next_run(self, at_least=0):
        """Everything sent before this moment is now out of date."""
        with self.lock:
            self.run_number = max(self.run_number, at_least) + 1

    # An address is in `spares` as long as it has no stage. Whoever wants to
    # talk to a spare reserves it first, so two threads never use the same one.
    #
    # An address does not belong to one program for ever. When a worker dies,
    # the system may give its port to the next program that starts. So a "dead"
    # address in our list can suddenly work again, or be added a second time.

    def reserve(self, address):
        """Returns False if somebody else is using this spare."""
        with self.lock:
            free = address in self.spares and address not in self.reserved
            if free:
                self.reserved.add(address)
            return free

    def release(self, address, failed=False):
        """We don't talk to this spare any more. If it failed, it may still come back one day."""
        with self.lock:
            self._remove_spare(address)
            self.spares.append(address)
            (self.doubtful.add if failed else self.doubtful.discard)(address)

    def put_to_work(self, stage, link):
        """From now on this worker runs the stage, and we tell the world how it is doing."""
        def on_beat(ms):
            self.emit("beat", stage=stage, ms=ms)

        def on_dead(reason):
            self.emit("dead", stage=stage, address=link.address, reason=reason)

        with self.lock:
            self.links[stage] = link
            self._remove_spare(link.address)
            self.doubtful.discard(link.address)
        link.heartbeat.report_to(on_beat, on_dead)

    def retire(self, link):
        """Hang up on a stage's dead worker. It becomes the last of the spares."""
        if link.closed:
            return
        link.close()
        with self.lock:
            reborn = any(other.address == link.address and not other.closed for other in self.links)
            if not reborn and link.address not in self.spares:
                self.spares.append(link.address)
                self.doubtful.add(link.address)

    def _remove_spare(self, address):
        self.reserved.discard(address)
        while address in self.spares:
            self.spares.remove(address)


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


def in_a_wrong_place(links):
    """Stages whose worker holds the layers of another stage.

    This happens after a crash of the coordinator. If a worker lost its connection for a moment,
    somebody else got its stage, and it became the warm spare of another one. A new coordinator
    is started with the old list of addresses, and finds it there.
    """
    wrong, first = [], 0  # `first` is the layer that comes next, or None if we can't know
    for stage, link in enumerate(links):
        others = [other.layers for other in links if other and other is not link]
        if link and link.layers and link.layers in others and first not in (None, link.layers[0]):
            wrong.append(stage)
            first = None
        else:
            first = link.layers[1] + 1 if link and link.layers else None
    return wrong


def share_of_each(links, count):
    """Which layers each stage has. Together they must be all layers of the model, in order.

    Where a worker does not answer, the link is None. That stage gets the
    layers that its neighbours leave over.
    """
    shares, first = [], 0
    for stage, link in enumerate(links):
        if link:
            share = link.layers
        elif stage + 1 == len(links):
            share = [first, count - 1]
        elif links[stage + 1] and links[stage + 1].layers:
            share = [first, links[stage + 1].layers[0] - 1]
        else:
            raise ValueError(f"stages {stage} and {stage + 1} don't answer, so their layers are unknown")
        if share is None or share[0] != first or share[1] < first:
            raise ValueError(f"stage {stage} has layers {share}, but layer {first} comes next")
        shares.append(share)
        first = share[1] + 1
    if first != count:
        raise ValueError(f"the workers cover {first} layers, but the model has {count}")
    return shares
