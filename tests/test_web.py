"""Tests for the live page, with pretend workers, so they need no model and take seconds.

    python -m pytest tests/test_web.py

The same pretend workers can also be watched in a browser, which is handy while
changing how the page looks:

    python -m tests.test_web            # then open http://127.0.0.1:8001
    python -m tests.test_web try.db     # saves the answers, so you can kill it and start again
"""
import logging
import socket
import sys
import threading
import time
from contextlib import suppress
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from web.demo import GONE, Demo
from web.server import find_port, make_app, port_is_taken, read_options, worth_printing
from web.tasks import best_passages, cut

ANSWER = ("A ceiling fan does not make the air colder. It moves the air over your skin, and "
          "moving air carries away the warm, damp layer that sits around your body. Sweat then "
          "dries faster, and drying takes heat with it, so you feel cooler. In an empty room a "
          "fan changes nothing, which is why it makes sense to switch it off when you leave.")
# The examples on the page, with answers like the ones the real model gives.
OTHER_ANSWERS = {
    "In a few sentences, why do we need sleep?":
        "Sleep is essential for our physical and mental health. It helps us recover from the day's "
        "activities, repair damaged cells, and maintain our immune system. Sleep also plays a crucial "
        "role in memory, learning, and solving problems. Without enough sleep, we may feel tired and "
        "think more slowly.",
    "In a few sentences, how do plants make food?":
        "Plants make food through a process called photosynthesis. During this process, plants absorb "
        "sunlight, water, and carbon dioxide from the air and convert them into glucose, a simple sugar "
        "that serves as the plant's energy source. The plant uses it to grow, and it also produces "
        "oxygen as a byproduct.",
    "In a few sentences, what is a language model?":
        "A language model is a type of artificial intelligence that can generate language like a human, "
        "based on a given input. It is designed to respond to questions, and can produce correct and "
        "coherent sentences. Language models are used in chatbots, virtual assistants, and translation "
        "systems.",
}
OURS, LIVE = "http://127.0.0.1:8000", "ws://127.0.0.1:8000/live"


# ------------------------------------------------------------ pretend workers

class FakeCluster:
    """Looks like plug.local.LocalCluster, but there are no programs behind it."""

    def __init__(self, stages=3, spares=1):
        self.last_port = 9100
        self.workers = [self.new_address() for _ in range(stages)]
        self.spares = [self.new_address() for _ in range(spares)]
        self.alive = set(self.workers + self.spares)
        self.killed = []
        self.reuse_ports = False    # True: a new program gets the port of a dead one
        self.closed = False
        self.on_kill = None         # the pretend coordinator listens here

    def new_address(self):
        self.last_port += 1
        return ("127.0.0.1", self.last_port)

    def start_worker(self, first, last):
        free = [address for address in self.killed if address not in self.alive]
        address = free[-1] if self.reuse_ports and free else self.new_address()
        self.alive.add(address)
        return address

    def start_spare(self):
        return self.start_worker(0, 0)

    def kill(self, address):
        self.alive.discard(address)
        self.killed.append(address)
        self.on_kill(address)

    def close(self):
        self.closed = True


class FakeCoordinator:
    """Looks like plug.coordinator.Coordinator and sends the same events.

    It writes one word each time `may_write` is released, so a test decides exactly how
    far the answer has got.
    """

    def __init__(self, demo, workers, spares, method):
        self.on_event, self.may_write, self.slowness = demo.happened, demo.may_write, demo.slowness
        self.start_local, self.alive = demo.cluster.start_worker, demo.cluster.alive
        self.diary, self.lock = demo.diary, threading.Lock()
        self.workers, self.spares, self.method = list(workers), list(spares), method
        self.lost = []
        self.closed = False
        self.other_words = None     # a test can let again() write something else
        demo.cluster.on_kill = self.notice
        stages = [{"stage": i, "layers": [i * 8, i * 8 + 7], "address": address}
                  for i, address in enumerate(self.workers)]
        self.tell("ready", stages=stages, spares=list(self.spares), method=method, protect=[1, 0, 2])
        for stage, address in zip([1, 0, 2], self.spares):
            self.tell("warm", stage=stage, address=address)
        self.hops = []      # the visits of this word to the workers

    def tell(self, kind, **rest):
        self.on_event({"type": kind, "time": time.time(), **rest})

    def notice(self, address):
        if address in self.workers:
            stage = self.workers.index(address)
            self.lost.append(stage)
            self.tell("dead", stage=stage, address=address, reason="closed")

    def recover(self, entry):
        stage = self.lost[0]
        self.hops.append({"stage": stage, "began": time.time() - 1.42, "ms": 1420, "work": None})
        time.sleep(self.slowness * 8)
        self.spares.append(self.workers[stage])     # it may come back one day
        fresh = [address for address in self.spares if address in self.alive]
        new = fresh[0] if fresh else self.start_local(0, 7)
        if new in self.spares:
            self.spares.remove(new)
        self.workers[stage] = new
        self.lost.pop(0)
        if entry["number"]:
            self.diary.pause(entry["number"], {"stage": stage, "seconds": {"total": 1.42}})
        self.tell("recovered", stage=stage, address=new, method=self.method, run=2, replayed=41, seconds={"notice": 0.21, "find": 0.03, "replay": 1.18, "total": 1.42})

    def new_turn(self, question, max_new, turns=(), longest=3000, **details):
        ids = [*(turns[-1]["ids"] if turns else []), *map(ord, question)]
        dropped = 0 if len(ids) < longest else len(turns)
        number = self.diary.begin(question, ids, max_new, True, **details)
        return {"number": number, "question": question, "ids": ids, "tokens": [], "dropped": dropped}

    def again(self, turn):
        words = self.other_words or pieces(turn["question"])
        for n in range(1, len(turn["tokens"]) + 1):
            self.may_write.acquire()
            while self.lost:
                self.recover({"number": None})
            self.tell("token", n=n, id=n if not self.other_words else -n, text=words[n - 1], ms=1)
            yield words[n - 1]

    def resume(self, entry):
        if entry["question"] == "Break":
            raise RuntimeError("no replacement was found")
        self.tell("question", text=entry["question"], tokens=30)
        words = pieces(entry["question"])
        n = len(entry["tokens"])
        with suppress(GeneratorExit):       # the real one ends quietly as well if it is stopped
            for n in range(n + 1, len(words) + 1):
                self.one_word(entry, n, words[n - 1])
                yield words[n - 1]
        self.finish(entry, n, stopped=n < len(words))

    def one_word(self, entry, n, text, **talk):
        self.may_write.acquire()
        time.sleep(self.slowness)
        while self.lost:
            self.recover(entry)
        self.diary.write(entry["number"], n, text)
        self.hops += [{"stage": stage, "began": time.time() + 0.012 * stage, "ms": 11, "work": 9} for stage in range(3)]
        self.tell("token", n=n, id=n, text=text, ms=40, hops=self.hops, **talk)
        self.hops = []
        if n % 4 == 0 and self.spares:
            self.tell("followed", stage=1, talk=talk.get("talk", 0), tokens=4, until=29 + n, began=time.time(), ms=20)

    def finish(self, entry, tokens, stopped=False, **talk):
        self.diary.finish(entry["number"], stopped)
        self.tell("done", tokens=tokens, seconds=1.0, **talk)

    def close(self):
        self.closed = True


class FakeLine(FakeCoordinator):
    """Looks like plug.line.Line: the answers take turns, one word each."""

    def resume_many(self, entries):
        for talk, entry in enumerate(entries):
            self.tell("question", text=entry["question"], tokens=30, talk=talk)
        answers = [pieces(entry["question"]) for entry in entries]
        unfinished = dict(enumerate(entries))
        try:
            for n in range(1, max(len(answer) for answer in answers) + 1):
                for talk, (entry, answer) in enumerate(zip(entries, answers)):
                    if len(entry["tokens"]) < n <= len(answer):
                        self.one_word(entry, n, answer[n - 1], talk=talk)
                        yield talk, answer[n - 1]
                    if n == len(answer):
                        self.finish(unfinished.pop(talk), n, talk=talk)
        except GeneratorExit:               # the real one finishes the others as well if it is stopped
            for talk, entry in unfinished.items():
                self.finish(entry, n, stopped=True, talk=talk)


def pieces(question):
    """The words of the answer, each with the space in front of it."""
    first, *rest = OTHER_ANSWERS.get(question, ANSWER).split(" ")
    return [first] + [" " + word for word in rest]


class PretendDemo(Demo):
    """The real Demo, with pretend workers inside."""

    def __init__(self, *arguments, slowness=0.0, may_write=None):
        # ":memory:" is a database that is never saved to a file.
        super().__init__(read_options(["--diary", ":memory:", *arguments]))
        self.slowness = slowness
        self.may_write = may_write or threading.Semaphore(0)

    def fingerprint(self):
        return f"pretend {self.options.model}"      # there may be no folder with a model here

    def start_cluster(self):
        self.cluster = FakeCluster(self.options.stages, self.options.spares)

    def connect(self, workers, spares):
        time.sleep(self.slowness * 8)
        writer = FakeLine if self.several else FakeCoordinator
        self.writer = writer(self, workers, spares, self.method)


# ------------------------------------------------------------------ the tests

@pytest.fixture
def demo():
    demo = PretendDemo()
    demo.start()
    wait_until(lambda: demo.doing is None)
    return demo


@pytest.fixture
def browser(demo):
    return TestClient(make_app(demo), base_url=OURS)


def wait_until(true, seconds=30.0):
    """Other threads do the work, so give them a moment.

    That is usually a few milliseconds. But every word is saved to the disk, and the disk of a
    busy computer can stand still for 5 seconds. A real hang still fails, only later."""
    until = time.monotonic() + seconds
    while not true():
        assert time.monotonic() < until, "waited too long"
        time.sleep(0.005)


def write(demo, words):
    """Let the pretend coordinator write some words, and wait until they are out."""
    before = len(tokens(demo.log))
    demo.may_write.release(words)
    wait_until(lambda: len(tokens(demo.log)) == before + words)


def finish(demo):
    demo.may_write.release(10_000)
    wait_until(lambda: demo.doing is None)
    while demo.may_write.acquire(blocking=False):
        pass                            # take back what was not used


def ask(browser, demo, question="Why?"):
    assert browser.post("/ask", json={"question": question}).status_code == 200
    wait_until(lambda: any(each["type"] == "question" and each["text"] == question
                           for each in demo.log))


BY_THE_WAY = ("warm", "followed")       # a spare reads along in the background, at any moment


def read(line, count):
    """Read exactly this many events, without what the spares do. One message may hold several."""
    events = []
    while len(events) < count:
        events += [each for each in line.receive_json()["events"] if each["type"] not in BY_THE_WAY]
    assert len(events) == count
    return events


def types(events):
    return [each["type"] for each in events if each["type"] not in BY_THE_WAY]


def tokens(events):
    return [each["text"] for each in events if each["type"] == "token"]


def test_the_page_and_its_font_load(browser):
    page = browser.get("/")
    assert page.status_code == 200 and "Pull the Plug" in page.text
    assert browser.get("/fonts/anek-latin.woff2").status_code == 200


def test_the_page_opens_while_the_model_is_still_loading():
    slow = PretendDemo()
    slow.start_cluster = lambda: time.sleep(60)
    slow.start()
    browser = TestClient(make_app(slow), base_url=OURS)
    assert browser.get("/").status_code == 200
    with browser.websocket_connect(LIVE) as line:
        assert types(read(line, 1)) == ["loading"]
    assert browser.post("/ask", json={"question": "Why?"}).status_code == 409


def test_workers_that_do_not_start_are_reported():
    unlucky = PretendDemo()
    unlucky.start_cluster = lambda: 1 / 0
    unlucky.start()
    wait_until(lambda: unlucky.never_started)
    assert types(unlucky.log) == ["loading", "error"]
    browser = TestClient(make_app(unlucky), base_url=OURS)
    reply = browser.post("/ask", json={"question": "Why?"})
    assert reply.status_code == 409
    assert "did not start" in reply.json()["problem"]       # and not "try again in a moment"


def test_an_answer_reaches_the_page_word_by_word(browser, demo):
    with browser.websocket_connect(LIVE) as line:
        assert types(read(line, 3)) == ["loading", "ready", "free"]
        ask(browser, demo)
        write(demo, 2)
        news = read(line, 4)
        assert types(news) == ["asked", "question", "token", "token"]
        assert tokens(news) == ["A", " ceiling"]


def test_a_late_page_gets_everything_so_far(browser, demo):
    ask(browser, demo)
    write(demo, 5)
    with browser.websocket_connect(LIVE) as line:
        assert "".join(tokens(read(line, 10))) == "A ceiling fan does not"
        write(demo, 1)
        assert tokens(read(line, 1)) == [" make"]


def test_pulling_a_plug(browser, demo):
    ask(browser, demo)
    write(demo, 5)
    victim = demo.where[1]
    assert browser.post("/kill/1").status_code == 200
    assert demo.cluster.killed == [victim]
    finish(demo)
    assert demo.where[1] != victim
    # The mark must come first: it shows where the answer was at that moment.
    after = types(demo.log)[types(demo.log).index("pulled"):]
    assert after.index("spare") > after.index("recovered"), "first the old spare has to take over"
    after.remove("spare")       # this one comes from another thread, in the middle of the words
    assert after[:4] == ["pulled", "dead", "recovered", "token"]
    assert "".join(tokens(demo.log)) == ANSWER


def test_there_is_a_new_spare_for_the_next_demo(browser, demo):
    for _ in range(3):
        ask(browser, demo)
        write(demo, 5)
        browser.post("/kill/1")
        finish(demo)
        # One spare again, and no dead worker in the list to waste time on.
        assert len(demo.writer.spares) == 1
        assert demo.writer.spares[0] in demo.cluster.alive


def test_a_new_program_may_get_the_port_of_a_dead_one(browser, demo):
    demo.cluster.reuse_ports = True
    for _ in range(3):
        ask(browser, demo)
        for stage in (1, 2):                        # two deaths, but there is only one spare
            write(demo, 5)
            browser.post(f"/kill/{stage}")
        finish(demo)
        spare, = demo.writer.spares
        assert spare in demo.cluster.alive and spare not in demo.where.values()
        ask(browser, demo)                          # nobody pulls a plug this time,
        finish(demo)
        assert demo.writer.spares == [spare]        # so the living spare has to stay


def test_the_same_question_is_compared_with_last_time(browser, demo):
    ask(browser, demo)
    finish(demo)
    ask(browser, demo)
    write(demo, 5)
    browser.post("/kill/2")
    finish(demo)
    compared = [each for each in demo.log if each["type"] == "compared"]
    assert len(compared) == 1
    assert compared[0]["same"] is True and compared[0]["earlier_recoveries"] == 0


def test_one_question_at_a_time(browser, demo):
    ask(browser, demo)
    second = browser.post("/ask", json={"question": "And why is that?"})
    assert second.status_code == 409 and "answering" in second.json()["problem"]
    assert browser.post("/method", json={"method": "spare"}).status_code == 409
    finish(demo)
    ask(browser, demo, "And why is that?")
    finish(demo)


def test_an_answer_that_fails_does_not_block_the_next_one(browser, demo):
    assert browser.post("/ask", json={"question": "Break"}).status_code == 200
    wait_until(lambda: "error" in types(demo.log) and demo.doing is None)
    ask(browser, demo)
    finish(demo)


def test_the_new_spare_is_ready_before_the_answer_ends(demo, browser):
    """Starting a program takes many seconds. The next pulled plug should not have to wait for that."""
    ask(browser, demo)
    write(demo, 2)
    for stage in (1, 2):
        browser.post(f"/kill/{stage}")
        write(demo, 1)
        wait_until(lambda: [address for address in demo.writer.spares if address in demo.cluster.alive])
        assert demo.doing == "answering"
    new = [event["address"] for event in demo.log if event["type"] == "spare"]
    assert len(new) == 2 and demo.where[2] == new[0], "the first new spare takes the second place"
    finish(demo)
    assert len([event for event in demo.log if event["type"] == "spare"]) == 2, "one for each death, and no more"


def test_a_spare_that_does_not_start_disturbs_nobody(demo, browser):
    """Perhaps the memory is full. At the end of the answer, we try once more."""
    start, tries = demo.cluster.start_spare, []

    def fail_once():
        tries.append(len(tokens(demo.log)))
        if len(tries) == 1:
            raise RuntimeError("no room")
        return start()

    demo.cluster.start_spare = fail_once
    ask(browser, demo)
    browser.post("/kill/1")
    write(demo, 2)
    wait_until(lambda: tries)
    finish(demo)
    assert len(tries) == 2 and not [event for event in demo.log if event["type"] == "failed"]
    assert len(demo.writer.spares) == 1


def test_a_failed_answer_does_not_lose_the_new_spare(demo, browser, monkeypatch):
    """The disk is full while a new spare is still starting. The next writer must get that spare,
    or its program would sit in the memory and nobody would ever use it."""
    gate, start = threading.Event(), demo.cluster.start_spare
    monkeypatch.setattr(demo.cluster, "start_spare", lambda: (gate.wait(20), start())[1])
    ask(browser, demo)
    browser.post("/kill/1")
    write(demo, 1)

    def full(*anything):
        raise OSError("the disk is full")

    with monkeypatch.context() as broken:
        broken.setattr(demo.diary, "write", full)
        demo.may_write.release()
        wait_until(lambda: "error" in types(demo.log))
    threading.Timer(0.3, gate.set).start()      # the program needs a moment longer
    wait_until(lambda: demo.doing is None)
    assert browser.post("/method", json={"method": "auto"}).status_code == 200
    wait_until(lambda: demo.doing is None)
    wait_until(lambda: len(demo.cluster.alive) == 4)
    assert set(demo.writer.workers + demo.writer.spares) >= demo.cluster.alive, "a program that nobody knows"


def test_things_that_are_refused(browser, demo):
    assert browser.post("/ask", json={"question": "   "}).status_code == 409
    assert browser.post("/kill/1").status_code == 409       # nobody is writing
    ask(browser, demo)
    assert browser.post("/kill/7").status_code == 409       # there is no such worker
    assert demo.cluster.killed == []
    finish(demo)


def test_changing_the_method(browser, demo):
    assert demo.writer.method == "follow"
    first = demo.writer
    assert browser.post("/method", json={"method": "spare"}).status_code == 200
    wait_until(lambda: demo.doing is None)
    assert first.closed                             # two may not use the same workers
    assert demo.writer.method == "spare"
    assert types(demo.log)[-3:] == ["switching", "ready", "free"]
    assert browser.post("/method", json={"method": "auto"}).status_code == 200
    wait_until(lambda: demo.doing is None)
    assert browser.post("/method", json={"method": "magic"}).status_code == 422
    assert demo.doing is None


THREE = list(OTHER_ANSWERS)


def ask_three(browser, demo):
    assert browser.post("/ask-many", json={"questions": THREE}).status_code == 200
    wait_until(lambda: demo.doing == "answering")


def last_answers(demo):
    """The words of the three answers, put together from the events like the page does."""
    asked = max(i for i, each in enumerate(demo.log) if each["type"] == "asked")
    answers = ["", "", ""]
    for each in demo.log[asked:]:
        if each["type"] == "token":
            answers[each["talk"]] += each["text"]
    return answers


def test_three_answers_at_once_and_one_plug(browser, demo):
    ask_three(browser, demo)
    write(demo, 12)
    browser.post("/kill/1")
    finish(demo)
    assert last_answers(demo) == ["".join(pieces(question)) for question in THREE]
    assert types(demo.log).count("recovered") == 1  # one recovery is enough for all three
    assert types(demo.log).count("done") == 3


def crash_and_restart(path, model="model"):
    """Start another program with the same diary, as if the first one had been killed.

    The first one still waits for permission to write, and it will never get that.
    """
    after = PretendDemo("--diary", path, "--model", model)
    after.start()
    wait_until(lambda: after.doing in ("answering", None))
    return after, TestClient(make_app(after), base_url=OURS)


@pytest.fixture
def path(tmp_path):
    return str(tmp_path / "diary.db")


def test_an_answer_is_finished_after_a_crash(path):
    demo, browser = crash_and_restart(path)
    ask(browser, demo, THREE[0])
    write(demo, 12)
    after, browser = crash_and_restart(path)
    # The old words are on the page before the workers are even connected.
    assert types(after.log)[:3] == ["loading", "asked", "ready"]
    words = pieces(THREE[0])
    assert after.log[1]["questions"] == [THREE[0]]
    assert after.log[1]["saved"] == ["".join(words[:12])]
    write(after, 3)
    browser.post("/kill/1")                         # and a worker may die as well
    finish(after)
    assert tokens(after.log) == words[12:]          # only the rest was written
    turn, = browser.get("/chats/1").json()
    assert turn["words"] == "".join(words) and turn["finished"]
    # The page can show both places: where the whole program was stopped, and where a plug was pulled.
    assert [pause["at"] for pause in turn["pauses"]] == [12, 15]
    assert [pause["letters"] for pause in turn["pauses"]] == [len("".join(words[:n])) for n in (12, 15)]
    # Everything is finished now, so the next start is an ordinary one.
    assert types(crash_and_restart(path)[0].log) == ["loading", "ready", "free"]


def test_three_answers_are_finished_after_a_crash(path):
    demo, browser = crash_and_restart(path)
    ask_three(browser, demo)
    write(demo, 20)
    after, browser = crash_and_restart(path)
    assert isinstance(after.writer, FakeLine)
    assert after.log[1]["questions"] == THREE
    finish(after)
    assert [each["words"] for each in reversed(after.diary.history())] == [
        "".join(pieces(question)) for question in THREE]


def test_an_older_answer_stays_cut_off_until_somebody_wants_it(path):
    """It must never look finished. Two questions within one second are still two questions."""
    demo, browser = crash_and_restart(path)
    old = demo.diary.begin("An old question", [1], 96, True, model=demo.model)
    demo.diary.write(old, 1, "A")
    ask(browser, demo)
    write(demo, 5)
    after, browser = crash_and_restart(path)
    assert after.log[1]["questions"] == ["Why?"]
    finish(after)
    turn, = browser.get(f"/chats/{old}").json()
    assert turn["words"] == "A" and turn["finished"] is None
    assert browser.post(f"/check/{old}").status_code == 409         # half an answer proves nothing
    assert browser.post(f"/finish/{old}").status_code == 200
    finish(after)
    turn, = browser.get(f"/chats/{old}").json()
    assert turn["words"] == ANSWER and turn["finished"] and not turn["stopped"]
    assert browser.post(f"/finish/{old}").status_code == 409


def test_a_failed_answer_is_finished_although_a_later_one_was(path):
    demo, browser = crash_and_restart(path)
    failed = demo.diary.begin("Why?", [1], 96, True, model=demo.model)
    for _ in range(60):                             # the history only shows the newest 50
        demo.diary.finish(demo.diary.begin("Later", [1], 96, True, model=demo.model))
    after, browser = crash_and_restart(path)
    assert after.log[1]["turns"] == [failed]
    finish(after)
    turn, = browser.get(f"/chats/{failed}").json()
    assert turn["words"] == ANSWER and turn["finished"]


def test_three_answers_belong_together_however_slow_the_disk_was(path):
    demo, browser = crash_and_restart(path)
    ask_three(browser, demo)
    write(demo, 20)
    with demo.diary.database:
        demo.diary.database.execute("UPDATE conversations SET started = started + 5 * number")
    after, _ = crash_and_restart(path)
    assert after.log[1]["questions"] == THREE
    finish(after)


def test_another_model_does_not_finish_the_answer(path):
    demo, browser = crash_and_restart(path)
    ask(browser, demo)
    write(demo, 5)
    after, browser = crash_and_restart(path, model="other")
    assert types(after.log) == ["loading", "ready", "free"]
    turn, = browser.get("/chats/1").json()
    assert turn["words"] == "A ceiling fan does not" and turn["finished"] is None
    refused = browser.post("/finish/1")
    assert refused.status_code == 409 and "Another model" in refused.json()["problem"]
    again, _ = crash_and_restart(path)              # the right model goes on with it
    assert again.log[1]["questions"] == ["Why?"]


def test_a_folder_without_weights_is_no_model(tmp_path):
    """Perhaps the download stopped half way. Cut-off answers must wait then, too."""
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    assert Demo(read_options(["--diary", ":memory:", "--model", str(tmp_path)])).model is None
    (tmp_path / "model.safetensors").write_bytes(b"some weights")
    assert Demo(read_options(["--diary", ":memory:", "--model", str(tmp_path)])).model


def test_without_a_model_the_answer_waits_for_the_next_start(path):
    demo, browser = crash_and_restart(path)
    ask(browser, demo)
    write(demo, 5)
    lost = PretendDemo("--diary", path)
    lost.model, lost.start_cluster = None, lambda: 1 / 0
    lost.start()
    wait_until(lambda: lost.never_started)
    after, _ = crash_and_restart(path)
    assert after.log[1]["questions"] == ["Why?"]


def test_only_one_writer_uses_the_workers(browser, demo):
    alone = demo.writer
    ask_three(browser, demo)
    together = demo.writer
    assert isinstance(together, FakeLine) and alone.closed and not together.closed
    finish(demo)
    ask(browser, demo)
    assert not isinstance(demo.writer, FakeLine) and together.closed
    finish(demo)


def test_three_answers_are_compared_with_the_same_questions_alone(browser, demo):
    for question in THREE[:2]:
        ask(browser, demo, question)
        finish(demo)
    ask_three(browser, demo)
    finish(demo)
    ask_three(browser, demo)
    finish(demo)
    compared = [(each["talk"], each["same"], each["earlier_alone"])
                for each in demo.log if each["type"] == "compared"]
    # The first time there was nothing to compare the third answer with, so nothing is said.
    assert compared == [(0, True, True), (1, True, True),
                        (0, True, True), (1, True, True), (2, True, False)]


def test_several_answers_need_another_method(browser, demo):
    browser.post("/method", json={"method": "restart"})
    wait_until(lambda: demo.doing is None)
    ask_three(browser, demo)
    assert demo.writer.method == "follow"
    finish(demo)
    assert browser.post("/method", json={"method": "spare"}).status_code == 409
    assert browser.post("/method", json={"method": "replay"}).status_code == 200
    wait_until(lambda: demo.doing is None)
    assert isinstance(demo.writer, FakeLine) and demo.writer.method == "replay"


@pytest.mark.parametrize("questions", [["Only one?"], ["A?"] * 5, ["A?", " "]])
def test_two_to_four_questions(browser, demo, questions):
    assert browser.post("/ask-many", json={"questions": questions}).status_code in (409, 422)
    assert demo.doing is None


# ------------------------------------------------------------ chats

def events_of(demo, kind):
    return [each for each in demo.log if each["type"] == kind]


def say(browser, demo, question, chat=None):
    """One finished turn. Returns the number of the chat."""
    assert browser.post("/ask", json={"question": question, "chat": chat}).status_code == 200
    finish(demo)
    return chat or events_of(demo, "asked")[-1]["turns"][0]


def test_a_chat_of_three_turns(browser, demo):
    chat = say(browser, demo, "Why?")
    say(browser, demo, "And then?", chat)
    say(browser, demo, "Something else")
    say(browser, demo, "Really?", chat)
    assert [turn["question"] for turn in browser.get(f"/chats/{chat}").json()] == ["Why?", "And then?", "Really?"]
    listed = [(each["title"], each["turns"]) for each in browser.get("/chats").json()]
    assert listed == [("Why?", 3), ("Something else", 1)]
    # The model gets everything that was said before.
    assert demo.diary.chat(chat)[2]["ids"] == [ord(letter) for letter in "Why?And then?Really?"]


def test_every_event_names_its_turn(browser, demo):
    chat = say(browser, demo, "Why?")
    say(browser, demo, "And then?", chat)
    turns = [turn["number"] for turn in browser.get(f"/chats/{chat}").json()]
    for kind in ("question", "done"):
        assert [each["turn"] for each in events_of(demo, kind)] == turns
    assert {each["turn"] for each in events_of(demo, "token")} == set(turns)


def test_a_late_page_does_not_get_the_words_of_older_answers(browser, demo):
    say(browser, demo, "Why?")
    ask(browser, demo, "And now?")
    write(demo, 2)
    with browser.websocket_connect(LIVE) as line:
        news = line.receive_json()["events"]
        assert tokens(news) == ["A", " ceiling"]
        write(demo, 1)
        assert tokens(read(line, 1)) == [" fan"]


def test_a_deleted_chat_cannot_go_on(browser, demo):
    chat = say(browser, demo, "Why?")
    assert browser.delete(f"/chats/{chat}").status_code == 200
    assert browser.get("/chats").json() == [] and browser.get(f"/chats/{chat}").json() == []
    refused = browser.post("/ask", json={"question": "And then?", "chat": chat})
    assert refused.status_code == 409 and "deleted" in refused.json()["problem"]


def test_a_chat_cannot_be_deleted_while_it_is_written(browser, demo):
    other = say(browser, demo, "Something else")
    ask(browser, demo)
    write(demo, 2)
    chat = demo.turns[0]
    assert browser.delete(f"/chats/{chat}").status_code == 409
    assert browser.delete(f"/chats/{other}").status_code == 200
    finish(demo)
    assert browser.delete(f"/chats/{chat}").status_code == 200


def test_a_chat_cannot_be_deleted_before_its_next_answer_begins(browser, demo):
    chat = say(browser, demo, "Why?")
    gate, connect_for = threading.Event(), demo.connect_for
    demo.connect_for = lambda several: (gate.wait(5), connect_for(several))
    browser.post("/ask", json={"question": "And then?", "chat": chat})
    assert demo.doing == "connecting" and browser.delete(f"/chats/{chat}").status_code == 409
    gate.set()
    finish(demo)
    assert len(browser.get(f"/chats/{chat}").json()) == 2


def test_a_cut_off_chat_cannot_be_deleted_while_the_model_loads(path):
    demo, browser = crash_and_restart(path)
    ask(browser, demo)
    write(demo, 3)
    after, gate = PretendDemo("--diary", path), threading.Event()
    start_cluster = after.start_cluster
    after.start_cluster = lambda: (gate.wait(5), start_cluster())
    after.start()
    browser = TestClient(make_app(after), base_url=OURS)
    assert browser.delete("/chats/1").status_code == 409
    gate.set()
    finish(after)
    assert browser.delete("/chats/1").status_code == 200


def test_stop_works_before_the_first_word(browser, demo):
    chat = say(browser, demo, "Why?")
    for address in ("/ask", f"/check/{chat}"):
        gate, connect_for = threading.Event(), demo.connect_for
        demo.connect_for = lambda several: (gate.wait(5), connect_for(several))
        browser.post(address, json={"question": "And then?"} if address == "/ask" else None)
        assert browser.post("/stop").status_code == 200
        demo.connect_for = connect_for
        gate.set()
        demo.may_write.release()
        wait_until(lambda: demo.doing is None)
        assert events_of(demo, "stopped")
        demo.log.clear()


@pytest.mark.parametrize("ours", [True, False])
def test_the_workers_are_gone_when_we_connect_again(browser, demo, ours):
    """Ours are started again. Those on other laptops may come back, so the next question tries again."""
    connect, tries = demo.connect, []

    def unlucky(workers, spares):
        tries.append(workers)
        if len(tries) == 1:
            raise ConnectionError("nobody answers")
        connect(workers, spares)
    demo.connect = unlucky
    if not ours:
        cluster, demo.cluster = demo.cluster, None
    browser.post("/method", json={"method": "replay"})
    wait_until(lambda: demo.doing is None)
    assert ("error" in types(demo.log)) == (not ours)
    if not ours:
        demo.cluster = cluster
    say(browser, demo, "Why?")
    assert demo.writer.method == "replay" and len(tries) == 2


def test_the_page_hears_when_old_turns_no_longer_fit(browser, demo):
    chat = say(browser, demo, "Why?")
    say(browser, demo, "x" * 3000, chat)
    assert [each["dropped"] for each in events_of(demo, "asked")] == [0, 1]


def test_stop_keeps_what_was_written(browser, demo):
    assert browser.post("/stop").status_code == 409
    ask(browser, demo)
    write(demo, 4)
    assert browser.post("/stop").status_code == 200
    demo.may_write.release()                        # it notices at the next word
    wait_until(lambda: demo.doing is None)
    turn, = browser.get(f"/chats/{demo.turns[0]}").json()
    assert turn["words"] == "A ceiling fan does not" and turn["finished"] and turn["stopped"]
    assert "stopped" in types(demo.log) and "error" not in types(demo.log)
    say(browser, demo, "And then?", turn["number"])
    assert len(browser.get(f"/chats/{turn['number']}").json()) == 2


@pytest.mark.parametrize("first", ["delete", "ask"])
def test_deleting_and_asking_at_the_same_moment(browser, demo, monkeypatch, first):
    """Two tabs. One of them has to lose, and the words of the other one must be safe."""
    chat = say(browser, demo, "Why?")
    forget, connect_for, replies = demo.diary.forget, demo.connect_for, []
    other = threading.Thread(target=lambda: replies.append(
        browser.post("/ask", json={"question": "And then?", "chat": chat}) if first == "delete"
        else browser.delete(f"/chats/{chat}")))

    def let_the_other_one_in(result):
        other.start()
        other.join(0.5)
        return result()
    if first == "delete":
        demo.may_write.release(3)
        monkeypatch.setattr(demo.diary, "forget", lambda number: let_the_other_one_in(lambda: forget(number)))
        mine = browser.delete(f"/chats/{chat}")
    else:
        monkeypatch.setattr(demo, "connect_for", lambda several: let_the_other_one_in(lambda: connect_for(several)))
        mine = browser.post("/ask", json={"question": "And then?", "chat": chat})
        wait_until(lambda: replies)
    other.join()
    finish(demo)
    assert (mine.status_code, replies[0].status_code) == (200, 409)
    [(rows,)] = demo.diary._look_up("SELECT COUNT(*) FROM conversations")
    [(words,)] = demo.diary._look_up("SELECT COUNT(*) FROM tokens")
    length = len(pieces("Why?"))
    assert (rows, words) == ((1, 0) if first == "delete" else (2, 2 * length))


def test_a_refused_question_does_not_protect_its_chat(browser, demo):
    kept, unwanted = say(browser, demo, "Why?"), say(browser, demo, "How?")
    browser.post("/ask", json={"question": "More", "chat": kept})
    assert browser.post("/ask", json={"question": "More", "chat": unwanted}).status_code == 409
    assert browser.delete(f"/chats/{unwanted}").status_code == 200
    assert browser.delete(f"/chats/{kept}").status_code == 409
    finish(demo)


@pytest.mark.parametrize("which", ["the last", "an older one", "one of three"])
def test_a_deleted_chat_is_never_sent_again(browser, demo, which):
    if which == "one of three":
        ask_three(browser, demo)
        finish(demo)
        gone, secret = demo.turns[1], THREE[1]
    else:
        secret = "My secret question"
        gone = say(browser, demo, secret)
        if which == "an older one":
            say(browser, demo, "Why?")
    kept = [number for number in demo.turns if number != gone]
    with browser.websocket_connect(LIVE) as connected:
        read(connected, sum(each["type"] != "token" or each["turn"] in demo.turns for each in demo.log
                            if each is not GONE and each["type"] not in BY_THE_WAY))
        assert browser.delete(f"/chats/{gone}").status_code == 200
        news, = read(connected, 1)                  # once, and nothing before it is sent again
        assert (news["type"], news["turns"]) == ("deleted", [gone])
    with browser.websocket_connect(LIVE) as new:
        events = new.receive_json()["events"]
    assert secret not in str(events) and GONE not in events
    assert {each["turn"] for each in events if each["type"] == "token"} == set(kept)
    assert gone not in [each["turn"] for each in demo.answers.values()]


def test_the_log_does_not_keep_old_words(browser, demo):
    for question in ("One", "Two", "Three"):
        say(browser, demo, question)
    assert {each["turn"] for each in events_of(demo, "token")} == {2, 3}
    for number in range(60):
        demo.turns = [number]
        demo.compare(0, (number,), "words", alone=True)
    assert len(demo.answers) == 50


def test_a_stopped_answer_is_not_compared(browser, demo):
    say(browser, demo, "Why?")
    ask(browser, demo)
    write(demo, 4)
    browser.post("/stop")
    demo.may_write.release()
    wait_until(lambda: demo.doing is None)
    assert events_of(demo, "compared") == []


@pytest.mark.parametrize("honest", [True, False])
def test_checking_the_words(browser, demo, honest):
    chat = say(browser, demo, "Why?")
    before = browser.get(f"/chats/{chat}").json()
    demo.writer.other_words = None if honest else ["x"] * 99
    written = len(events_of(demo, "token"))
    assert browser.post(f"/check/{chat}").status_code == 200
    finish(demo)
    compared, = events_of(demo, "compared")
    assert (compared["turn"], compared["same"], compared["checked"]) == (chat, honest, True)
    # The words are on the page already, so they are not sent again, and nothing is saved twice.
    assert len(events_of(demo, "token")) == written
    assert browser.get(f"/chats/{chat}").json() == before
    assert events_of(demo, "checking")[-1]["tokens"] == before[0]["tokens"]


def test_only_the_same_model_can_check_an_answer(path):
    demo, browser = crash_and_restart(path)
    chat = say(browser, demo, "Why?")
    other, browser = crash_and_restart(path, model="other")
    other.writer.other_words = ["x"] * 99
    refused = browser.post(f"/check/{chat}")
    finish(other)
    assert events_of(other, "compared") == []       # it would say "the words differ", a false alarm
    assert refused.status_code == 409 and "Another model" in refused.json()["problem"]
    same, browser = crash_and_restart(path)
    assert browser.post(f"/check/{chat}").status_code == 200
    finish(same)
    assert events_of(same, "compared")[0]["same"]


def test_a_plug_can_be_pulled_during_a_check(browser, demo):
    chat = say(browser, demo, "Why?")
    browser.post(f"/check/{chat}")
    wait_until(lambda: demo.again == [])
    demo.may_write.release(3)
    wait_until(lambda: len(demo.again or []) == 3)
    assert browser.post("/kill/1").status_code == 200
    finish(demo)
    assert events_of(demo, "compared")[-1]["same"] and "recovered" in types(demo.log)
    assert browser.get(f"/chats/{chat}").json()[0]["pauses"] == []


@pytest.mark.parametrize("pulled_before", [False, True])
@pytest.mark.parametrize("pulled_now", [False, True])
def test_what_a_check_proves(browser, demo, pulled_before, pulled_now):
    """Only an answer that nobody interrupted shows what comes without a pulled plug."""
    ask(browser, demo)
    write(demo, 3)
    if pulled_before:
        browser.post("/kill/1")
    finish(demo)
    browser.post(f"/check/{demo.turns[0]}")
    wait_until(lambda: demo.again == [])
    demo.may_write.release(3)
    wait_until(lambda: len(demo.again or []) == 3)
    if pulled_now:
        browser.post("/kill/2")
    finish(demo)
    compared = events_of(demo, "compared")[-1]
    assert (compared["same"], compared["pulls"], compared["clean"]) == (True, pulled_before, not pulled_now)


def test_only_finished_answers_can_be_checked(browser, demo):
    assert browser.post("/check/1").status_code == 409
    ask(browser, demo)
    assert browser.post(f"/check/{demo.turns[0]}").status_code == 409
    finish(demo)


# ------------------------------------------------------------ use cases and results

@pytest.mark.parametrize("name, details, title", [
    ("summarise", {"text": "A long story.", "style": "sentence"}, "Summarise: A long story."),
    ("translate", {"text": "Good morning", "language": "German"}, "Into German: Good morning"),
    ("rewrite", {"text": "i has a dog", "style": "formal"}, "Make formal: i has a dog"),
    ("notes", {"notes": "The exam is on Monday.", "question": "When is the exam?"}, "When is the exam?"),
])
def test_a_use_case_starts_a_chat(browser, demo, name, details, title):
    assert browser.post(f"/task/{name}", json=details).status_code == 200
    finish(demo)
    chat, = browser.get("/chats").json()
    assert chat["title"] == title
    turn, = browser.get(f"/chats/{chat['number']}").json()
    assert all(text in turn["question"] for key, text in details.items() if key != "style")
    say(browser, demo, "Shorter, please", chat["number"])


@pytest.mark.parametrize("name, details, problem", [
    ("summarise", {"text": "  "}, "Add a text first"),
    ("summarise", {"text": "x" * 6001}, "6,001 letters"),
    ("translate", {"text": "x", "tongue": "French"}, "out of date"),
    ("translate", {"text": "x", "language": "Klingon"}, "out of date"),
    ("rewrite", {"text": "x", "style": "pirate"}, "out of date"),
    ("notes", {"notes": "😀" * 3000, "question": "What is here?"}, "no words in them"),
    ("notes", {"notes": "?! " * 1500, "question": "What is here?"}, "no words in them"),
    ("notes", {"notes": "x", "question": ""}, "Add a question first"),
])
def test_use_cases_say_what_is_wrong(browser, demo, name, details, problem):
    reply = browser.post(f"/task/{name}", json=details)
    assert reply.status_code == 409 and problem in reply.json()["problem"]
    assert demo.doing is None


def test_the_right_passages_are_found_in_long_notes():
    filler = "\n\n".join(f"Lecture {n}. Nothing of interest was said about topic {n} on that day." * 6
                         for n in range(300))
    notes = filler.replace("topic 150", "mitochondria, which make ATP,", 1)
    passages = best_passages(notes, "What do mitochondria make?")
    assert any("mitochondria, which make ATP" in passage for passage in passages)
    assert sum(map(len, passages)) <= 2600
    assert [notes.index(passage[:40]) for passage in passages] == sorted(
        notes.index(passage[:40]) for passage in passages)


def test_cutting_notes_loses_nothing():
    text = "One. Two! Three?\n\n" + "word " * 500 + "\n" + "x" * 2000
    assert "".join("".join(cut(text)).split()) == "".join(text.split())
    assert max(map(len, cut(text))) <= 600


def test_the_results_come_from_the_files(browser):
    shown = browser.get("/results").json()
    assert (shown["wrong"], shown["runs"]) == (0, 531)     # the same as in the README
    follow = next(each for each in shown["small"]["pauses"] if each["method"] == "follow")
    assert shown["small"]["lengths"][-1] == 300 and 0 < follow["seconds"][-1] < 1
    assert shown["small"]["memory"]["split"]["largest"] < shown["small"]["memory"]["whole"]["largest"]
    network = shown["small"]["network"]
    assert network["delays"] == [0, 5, 20, 50]
    assert all(len(each["seconds"]) == 4 and min(each["seconds"]) > 0 for each in network["pauses"])


def test_the_graphs_get_every_pulled_plug(browser, demo):
    """Two answers in one chat, with a plug pulled in each. A crash of the whole program is not a pulled plug."""
    assert browser.get("/pulls").json() == []
    diary = demo.diary
    first = diary.begin("One", [1], 9, True)
    second = diary.begin("Two", [1], 9, True, chat=first)
    for number, length, at, seconds in ((first, 5, 2, 0.1), (second, 4, 3, 4.0)):
        for n in range(1, length + 1):
            diary.write(number, n, "a")
            if n == at:
                diary.pause(number, {"type": "recovered", "stage": 1, "method": "follow", "replayed": 7, "seconds": {"total": seconds}})
    diary.pause(second, {"type": "crash"})
    pulls = browser.get("/pulls").json()
    assert [pull["seconds"] for pull in pulls] == [0.1, 4.0]
    assert pulls[0] == {"stage": 1, "method": "follow", "replayed": 7, "seconds": 0.1}
    chat, = browser.get("/chats").json()
    assert (chat["tokens"], chat["marks"]) == (9, [2, 5 + 3, 5 + 4])


def test_a_port_that_is_in_use_is_noticed():
    with socket.create_server(("127.0.0.1", 0)) as somebody:
        port = somebody.getsockname()[1]
        assert port_is_taken(port)
    assert not port_is_taken(port)


@pytest.mark.parametrize("title, ours", [("Pull the Plug", True), ("Another app", False)])
def test_start_bat_never_opens_another_app(title, ours):
    """Another program may use our port. Then we take the next one. If it is our own app, we only show it."""
    class Page(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(f"<title>{title}</title>".encode())

    with HTTPServer(("127.0.0.1", 0), Page) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        port = server.server_address[1]
        found, running = find_port(port)
        server.shutdown()
    assert running == ours
    assert found == port if ours else found > port


def test_workers_on_other_laptops_cannot_be_pulled_from_here():
    far = PretendDemo("--workers", "192.168.1.7:9102,192.168.1.8:9102")
    assert far.options.workers == [("192.168.1.7", 9102), ("192.168.1.8", 9102)]
    far.where, far.doing = {0: "x", 1: "y"}, "answering"
    reply = TestClient(make_app(far), base_url=OURS).post("/kill/1")
    assert reply.status_code == 409 and "other computers" in reply.json()["problem"]


@pytest.mark.parametrize("headers", [
    {"origin": "https://example.com"},              # another website sends a request
    {"origin": "null"},                             # a page that hides where it is from
    {"origin": "http://127.0.0.1:9999"},            # another program on this computer
    {"host": "example.com", "origin": "http://example.com"},    # DNS rebinding
])
def test_other_websites_are_refused(browser, demo, headers):
    assert browser.post("/ask", json={"question": "Why?"}, headers=headers).status_code == 403
    with pytest.raises(WebSocketDisconnect):
        with browser.websocket_connect(LIVE, headers=headers):
            pass
    assert demo.doing is None                                # nothing was started


@pytest.mark.parametrize("address", ["127.0.0.1:8000", "localhost:8000", "192.168.1.5:8000"])
def test_our_own_page_is_allowed(browser, demo, address):
    ours = {"host": address, "origin": "http://" + address}
    with browser.websocket_connect(LIVE, headers=ours) as line:
        assert types(read(line, 3))[0] == "loading"


# ----------------------------------------------------- watching it in a browser

def watch():
    """Serve the page with pretend workers that write a word every 0.12 seconds."""
    import uvicorn

    demo = PretendDemo("--diary", *(sys.argv[1:2] or [":memory:"]),
                       slowness=0.12, may_write=threading.Semaphore(10**9))
    demo.start()
    print("Open http://127.0.0.1:8001   (pretend workers, Ctrl+C to stop)")
    uvicorn.run(make_app(demo), port=8001, log_level="warning", timeout_graceful_shutdown=2)


if __name__ == "__main__":
    watch()


def test_a_closed_tab_prints_no_error_but_real_problems_do(caplog):
    log = logging.getLogger("asyncio")
    log.addFilter(worth_printing)
    try:
        log.error("closed tab", exc_info=ConnectionResetError())
        log.error("real problem", exc_info=ValueError())
    finally:
        log.removeFilter(worth_printing)
    assert [record.message for record in caplog.records] == ["real problem"]
