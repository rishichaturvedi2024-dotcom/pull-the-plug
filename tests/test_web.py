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

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from web.server import Demo, make_app, port_is_taken, read_options, worth_printing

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
        demo.cluster.on_kill = self.notice
        stages = [{"stage": i, "layers": [i * 8, i * 8 + 7], "address": address}
                  for i, address in enumerate(self.workers)]
        self.tell("ready", stages=stages, spares=self.spares, method=method, protect=1)

    def tell(self, kind, **rest):
        self.on_event({"type": kind, "time": time.time(), **rest})

    def notice(self, address):
        if address in self.workers:
            stage = self.workers.index(address)
            self.lost.append(stage)
            self.tell("dead", stage=stage, address=address, reason="closed")

    def recover(self, entry):
        stage = self.lost[0]
        time.sleep(self.slowness * 8)
        self.spares.append(self.workers[stage])     # it may come back one day
        fresh = [address for address in self.spares if address in self.alive]
        new = fresh[0] if fresh else self.start_local(0, 7)
        if new in self.spares:
            self.spares.remove(new)
        self.workers[stage] = new
        self.lost.pop(0)
        self.diary.pause(entry["number"], {"stage": stage, "seconds": {"total": 1.42}})
        self.tell("recovered", stage=stage, address=new, method=self.method, run=2, replayed=41, seconds={"notice": 0.21, "find": 0.03, "replay": 1.18, "total": 1.42})

    def ask(self, question, max_new):
        if question == "Break":
            raise RuntimeError("no replacement was found")
        number = self.diary.begin(question, [1, 2, 3], max_new, True)
        yield from self.resume({"number": number, "question": question, "tokens": []})

    def resume(self, entry):
        self.tell("question", text=entry["question"], tokens=30)
        words = pieces(entry["question"])
        for n in range(len(entry["tokens"]) + 1, len(words) + 1):
            self.one_word(entry, n, words[n - 1])
            yield words[n - 1]
        self.finish(entry, len(words))

    def one_word(self, entry, n, text, **talk):
        self.may_write.acquire()
        time.sleep(self.slowness)
        while self.lost:
            self.recover(entry)
        self.diary.write(entry["number"], n, text)
        self.tell("token", n=n, id=n, text=text, ms=self.slowness * 1000, **talk)

    def finish(self, entry, tokens, **talk):
        self.diary.finish(entry["number"])
        self.tell("done", tokens=tokens, seconds=1.0, **talk)

    def close(self):
        self.closed = True


class FakeLine(FakeCoordinator):
    """Looks like plug.line.Line: the answers take turns, one word each."""

    def ask_many(self, questions, max_new):
        yield from self.resume_many([
            {"number": self.diary.begin(question, [1, 2, 3], max_new, True), "question": question, "tokens": []}
            for question in questions])

    def resume_many(self, entries):
        for talk, entry in enumerate(entries):
            self.tell("question", text=entry["question"], tokens=30, talk=talk)
        answers = [pieces(entry["question"]) for entry in entries]
        for n in range(1, max(len(answer) for answer in answers) + 1):
            for talk, (entry, answer) in enumerate(zip(entries, answers)):
                if len(entry["tokens"]) < n <= len(answer):
                    self.one_word(entry, n, answer[n - 1], talk=talk)
                    yield talk, answer[n - 1]
                if n == len(answer):
                    self.finish(entry, n, talk=talk)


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


def wait_until(true, seconds=3.0):
    """Other threads do the work, so give them a moment."""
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


def read(line, count):
    """Read exactly this many events. One message may hold several."""
    events = []
    while len(events) < count:
        events += line.receive_json()["events"]
    assert len(events) == count
    return events


def types(events):
    return [each["type"] for each in events]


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
    wait_until(lambda: types(unlucky.log) == ["loading", "error"])
    browser = TestClient(make_app(unlucky), base_url=OURS)
    assert browser.post("/ask", json={"question": "Why?"}).status_code == 409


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


def crash_and_restart(path):
    """Start another program with the same diary, as if the first one had been killed.

    The first one still waits for permission to write, and it will never get that.
    """
    after = PretendDemo("--diary", path)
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
    entry, = browser.get("/history").json()
    assert entry["words"] == "".join(words) and entry["finished"] and len(entry["pauses"]) == 1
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


def test_only_the_newest_answer_is_finished_after_a_crash(path):
    demo, browser = crash_and_restart(path)
    demo.diary.begin("An old question", [1], 96, True)
    with demo.diary.database:
        demo.diary.database.execute("UPDATE conversations SET started = started - 60")
    ask(browser, demo)
    write(demo, 5)
    after, _ = crash_and_restart(path)
    assert after.log[1]["questions"] == ["Why?"]
    assert [each["question"] for each in after.diary.unfinished()] == ["Why?"]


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


def test_a_port_that_is_in_use_is_noticed():
    with socket.create_server(("127.0.0.1", 0)) as somebody:
        port = somebody.getsockname()[1]
        assert port_is_taken(port)
    assert not port_is_taken(port)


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
