"""Tests for the live page, with pretend workers, so they need no model and take seconds.

    python -m pytest tests/test_web.py

The same pretend workers can also be watched in a browser, which is handy while
changing how the page looks:

    python -m tests.test_web            # then open http://127.0.0.1:8001
"""
import threading
import time

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from web.server import Demo, make_app, read_options

ANSWER = ("A ceiling fan does not make the air colder. It moves the air over your skin, and "
          "moving air carries away the warm, damp layer that sits around your body. Sweat then "
          "dries faster, and drying takes heat with it, so you feel cooler. In an empty room a "
          "fan changes nothing, which is why it makes sense to switch it off when you leave.")
OURS, LIVE = "http://127.0.0.1:8000", "ws://127.0.0.1:8000/live"


# ------------------------------------------------------------ pretend workers

class FakeCluster:
    """Looks like plug.local.LocalCluster, but there are no programs behind it."""

    def __init__(self, stages=3, spares=1):
        self.last_port = 9100
        self.workers = [self.new_address() for _ in range(stages)]
        self.spares = [self.new_address() for _ in range(spares)]
        self.killed = []
        self.closed = False
        self.on_kill = None         # the pretend coordinator listens here

    def new_address(self):
        self.last_port += 1
        return ("127.0.0.1", self.last_port)

    def start_worker(self, first, last):
        return self.new_address()

    def start_spare(self):
        return self.new_address()

    def kill(self, address):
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
        self.start_local, self.killed = demo.cluster.start_worker, demo.cluster.killed
        self.workers, self.spares, self.method = list(workers), list(spares), method
        self.lost = []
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

    def recover(self):
        stage = self.lost[0]
        time.sleep(self.slowness * 8)
        self.spares.append(self.workers[stage])     # it may come back one day
        fresh = [address for address in self.spares if address not in self.killed]
        new = fresh[0] if fresh else self.start_local(0, 7)
        if new in self.spares:
            self.spares.remove(new)
        self.workers[stage] = new
        self.lost.pop(0)
        self.tell("recovered", stage=stage, address=new, method=self.method, run=2, replayed=41, seconds={"notice": 0.21, "find": 0.03, "replay": 1.18, "total": 1.42})

    def ask(self, question, max_new=128):
        if question == "Break":
            raise RuntimeError("no replacement was found")
        self.tell("question", text=question, tokens=30)
        words = ANSWER.split(" ")
        for n, word in enumerate(words, 1):
            self.may_write.acquire()
            time.sleep(self.slowness)
            while self.lost:
                self.recover()
            text = word if n == 1 else " " + word
            self.tell("token", n=n, id=n, text=text, ms=self.slowness * 1000)
            yield text
        self.tell("done", tokens=len(words), seconds=len(words) * self.slowness)

    def close(self):
        pass


class PretendDemo(Demo):
    """The real Demo, with pretend workers inside."""

    def __init__(self, *arguments, slowness=0.0, may_write=None):
        super().__init__(read_options(arguments))
        self.slowness = slowness
        self.may_write = may_write or threading.Semaphore(0)

    def start_cluster(self):
        self.cluster = FakeCluster(self.options.stages, self.options.spares)

    def connect(self, workers, spares, method):
        self.coordinator = FakeCoordinator(self, workers, spares, method)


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
        news = read(line, 3)
        assert types(news) == ["question", "token", "token"]
        assert tokens(news) == ["A", " ceiling"]


def test_a_late_page_gets_everything_so_far(browser, demo):
    ask(browser, demo)
    write(demo, 5)
    with browser.websocket_connect(LIVE) as line:
        assert "".join(tokens(read(line, 9))) == "A ceiling fan does not"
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
        assert len(demo.coordinator.spares) == 1
        assert demo.coordinator.spares[0] not in demo.cluster.killed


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
    assert browser.post("/method", json={"method": "spare"}).status_code == 200
    wait_until(lambda: demo.doing is None)
    assert demo.coordinator.method == "spare"
    assert types(demo.log)[-3:] == ["switching", "ready", "free"]
    assert browser.post("/method", json={"method": "magic"}).status_code == 422
    assert demo.doing is None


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

    demo = PretendDemo(slowness=0.12, may_write=threading.Semaphore(10**9))
    demo.start()
    print("Open http://127.0.0.1:8001   (pretend workers, Ctrl+C to stop)")
    uvicorn.run(make_app(demo), port=8001, log_level="warning", timeout_graceful_shutdown=2)


if __name__ == "__main__":
    watch()
