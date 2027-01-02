"""Uses the app like a person: a real browser, with pretend workers behind the page.

    pip install playwright
    playwright install chromium
    python -m pytest tests/test_browser.py

Without playwright these tests are skipped.
"""
import re
import socket
import threading
import time

import pytest

pytest.importorskip("playwright.sync_api", reason="playwright is not installed")
import uvicorn  # noqa: E402
from playwright.sync_api import expect, sync_playwright  # noqa: E402

from tests.test_web import ANSWER, OTHER_ANSWERS, PretendDemo, wait_until  # noqa: E402
from web.server import make_app  # noqa: E402

PATIENCE = 20_000       # milliseconds. The disk of a busy computer can stand still for 5 seconds
expect.set_options(timeout=PATIENCE)
SLEEP = "In a few sentences, why do we need sleep?"
PAGES = ("chat", "use", "use/summarise", "use/translate", "use/notes", "use/rewrite", "use/three", "recorder", "pulls",
         "how", "results", "history")


class App:
    """The whole program on a free port. It writes one word for each release of `may_write`."""

    def __init__(self, diary, port=None):
        self.demo = PretendDemo("--diary", diary)
        self.port = port or free_port()
        self.home = f"http://127.0.0.1:{self.port}/"

    def start(self):
        self.demo.start()
        self.server = uvicorn.Server(uvicorn.Config(make_app(self.demo), port=self.port, log_level="error",
                                                    timeout_graceful_shutdown=1))
        self.thread = threading.Thread(target=self.server.run, daemon=True)
        self.thread.start()
        wait_until(lambda: self.server.started, 10)
        return self

    def write(self, words):
        self.demo.may_write.release(words)

    def finish(self):
        wait_until(lambda: self.demo.doing in ("answering", "checking the words"))
        self.write(10_000)
        wait_until(lambda: self.demo.doing is None)
        while self.demo.may_write.acquire(blocking=False):
            pass

    def stop(self):
        self.server.should_exit = True
        self.thread.join(5)


def free_port():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


@pytest.fixture(scope="module")
def chrome():
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        yield browser
        browser.close()


@pytest.fixture
def app(tmp_path):
    app = App(str(tmp_path / "diary.db")).start()
    yield app
    app.stop()


@pytest.fixture
def open_page(chrome):
    """Open a page, and fail the test if its script reports any error."""
    pages, problems = [], []

    def open_it(app, address="", width=1440, height=900):
        page = chrome.new_page(viewport={"width": width, "height": height})
        page.set_default_timeout(PATIENCE)
        page.on("pageerror", lambda error: problems.append(str(error)))
        page.goto(app.home + (f"#/{address}" if address else ""))
        expect(page.locator(".socket")).to_have_count(4)
        pages.append(page)
        return page
    yield open_it
    for page in pages:
        page.close()
    assert problems == []


@pytest.fixture
def page(app, open_page):
    return open_page(app)


def ask(page, question=SLEEP):
    page.get_by_label("Your question").fill(question)
    page.get_by_role("button", name="Send").click()


def pull(page, worker=2):
    return page.get_by_role("button", name=f"Pull the plug on worker {worker}")


def unplug(page, worker=2):
    """Pull the plug and wait until the server knows. A click comes back at once, and on a
    busy computer the answer could be complete before the plug is out."""
    with page.expect_response("**/kill/*"):
        pull(page, worker).click()


def last_answer(page):
    return page.locator(".answer").last


# ------------------------------------------------------------ the chat

def test_a_question_and_its_answer(app, page):
    ask(page)
    expect(page.locator(".asked-text")).to_have_text(SLEEP)
    app.write(3)
    expect(last_answer(page)).to_have_text("Sleep is essential")
    expect(page.get_by_role("button", name="Stop")).to_be_visible()
    app.finish()
    expect(last_answer(page)).to_have_text(OTHER_ANSWERS[SLEEP])
    expect(page.get_by_role("button", name="Send")).to_be_visible()
    expect(page).to_have_url(re.compile(r"#/chat/1$"))
    expect(page.locator("#recent a")).to_have_text([SLEEP])


def test_a_chat_goes_on(app, page):
    for question in ("First", "Second", "Third"):
        ask(page, question)
        app.finish()
        expect(page.locator(".asked-text").last).to_have_text(question)
    expect(page.locator(".turn")).to_have_count(3)
    expect(page.locator("#recent a")).to_have_count(1)
    page.get_by_role("link", name="New chat").click()
    expect(page.locator(".welcome")).to_be_visible()
    ask(page, "Another")
    app.finish()
    expect(page.locator("#recent a")).to_have_text(["Another", "First"])
    page.locator("#recent a", has_text="First").click()
    expect(page.locator(".turn")).to_have_count(3)


def test_the_keyboard(app, page):
    box = page.get_by_label("Your question")
    box.press_sequentially("One")
    box.press("Shift+Enter")
    box.press_sequentially("Two")
    expect(box).to_have_value("One\nTwo")
    box.press("Enter")
    expect(page.locator(".asked-text")).to_have_text("One\nTwo")
    app.write(4)
    expect(last_answer(page)).to_contain_text("ceiling fan does")
    pull(page).focus()
    page.keyboard.press("Enter")
    app.write(4)
    expect(page.locator(".pull")).to_have_count(1)
    app.finish()


def test_an_empty_question(page):
    page.get_by_role("button", name="Send").click()
    expect(page.get_by_text("Type a question first.")).to_be_visible()


def test_a_starter(app, page):
    page.get_by_role("button", name=SLEEP).click()
    app.finish()
    expect(last_answer(page)).to_have_text(OTHER_ANSWERS[SLEEP])


def test_words_are_never_read_as_html(app, page):
    nasty = '<img src=x onerror="document.title=1"><b>bold</b>'
    ask(page, nasty)
    app.finish()
    expect(page.locator(".asked-text")).to_have_text(nasty)
    expect(page.locator(".asked-text img, #recent img")).to_have_count(0)


def test_stop(app, page):
    ask(page)
    app.write(5)
    expect(last_answer(page)).to_contain_text("for our")
    page.get_by_role("button", name="Stop").click()
    wait_until(lambda: app.demo.stopping)
    app.write(1)
    expect(page.get_by_text("You stopped it here")).to_be_visible()
    expect(page.locator("#status")).to_contain_text("The answer was stopped")
    expect(page.get_by_role("button", name="Send")).to_be_visible()
    ask(page, "Go on")
    app.finish()
    expect(page.locator(".turn")).to_have_count(2)
    page.reload()
    expect(page.get_by_text("You stopped it here")).to_be_visible()


def test_a_suggested_question_leaves_your_own_words_alone(app, page):
    box = page.get_by_label("Your question")
    box.fill("My own long question")
    page.get_by_role("button", name=SLEEP).click()
    app.finish()
    expect(page.locator(".asked-text")).to_have_text(SLEEP)
    expect(box).to_have_value("My own long question")


def test_words_typed_while_the_question_is_on_its_way_stay(app, page):
    waiting = []
    page.route("**/ask", waiting.append)
    ask(page)
    expect(page.get_by_label("Your question")).to_have_value(SLEEP)
    page.get_by_label("Your question").fill("The next one")
    waiting[0].continue_()
    app.finish()
    expect(page.locator(".asked-text")).to_have_text(SLEEP)
    expect(page.get_by_label("Your question")).to_have_value("The next one")


def test_an_answer_that_broke_off_can_be_finished(app, page):
    ask(page, "Break")
    expect(page.locator(".verdict")).to_contain_text("Broken off")
    app.demo.diary._change("UPDATE conversations SET question = ?", (SLEEP,))     # the next try goes well
    page.get_by_role("button", name="Finish this answer").click()
    app.finish()
    expect(last_answer(page)).to_have_text(OTHER_ANSWERS[SLEEP])
    expect(page.locator(".pull")).to_contain_text("The answer was cut off here")


# ------------------------------------------------------------ the plugs


def test_a_new_spare_never_takes_the_place_of_a_worker(app, page):
    """After "ready" no socket is empty."""
    sockets = [{"stage": n, "layers": [n, n], "address": ["x", n]} for n in range(3)]
    app.demo.happened({"type": "ready", "stages": sockets, "spares": [], "method": "follow", "protect": [1]})
    expect(page.locator(".socket")).to_have_count(3)
    app.demo.happened({"type": "spare", "address": ["x", 9]})
    expect(page.locator(".socket")).to_have_count(4)
    for worker in (1, 2, 3):
        expect(pull(page, worker)).to_have_count(1)

def test_pulling_a_plug(app, page):
    expect(pull(page)).to_have_attribute("aria-disabled", "true")
    ask(page)
    app.write(6)
    expect(last_answer(page)).to_contain_text("physical")
    unplug(page)
    expect(page.locator("#status")).to_contain_text("Worker 2 is unplugged")
    app.write(3)
    expect(page.locator(".pull")).to_contain_text("The spare took over from worker 2")
    expect(page.locator(".mark")).to_have_count(1)
    expect(page.locator(".socket").last).to_contain_text("took over")
    app.finish()
    # The mark has no text of its own, so the sentence reads on as if nothing had happened.
    expect(last_answer(page)).to_have_text(OTHER_ANSWERS[SLEEP])
    expect(page.locator("#clock")).to_have_text("1.42 s")
    page.reload()
    expect(page.locator(".mark")).to_have_count(1)
    expect(page.locator(".pull")).to_contain_text("1.42 s")


def test_the_plug_itself_can_be_clicked(app, page):
    ask(page)
    app.write(2)
    expect(last_answer(page)).to_contain_text("is")
    page.locator(".socket svg").first.click()
    app.write(2)
    expect(page.locator(".pull")).to_contain_text("worker 1")
    app.finish()


def test_two_plugs_in_one_answer(app, page):
    ask(page)
    for worker, words in ((1, "is"), (3, "our")):
        app.write(3)
        expect(last_answer(page)).to_contain_text(words)
        unplug(page, worker)
        app.write(1)
        expect(page.locator(".pull").last).to_contain_text(f"worker {worker}")
    app.finish()
    expect(page.locator(".mark")).to_have_count(2)
    expect(last_answer(page)).to_have_text(OTHER_ANSWERS[SLEEP])


@pytest.mark.parametrize("honest", [True, False])
def test_checking_the_words(app, page, honest):
    ask(page)
    app.finish()
    app.demo.writer.other_words = None if honest else ["x"] * 99
    page.get_by_role("button", name="Check the words").click()
    app.write(4)
    expect(page.locator(".verdict")).to_contain_text("Writing it again, 4 of")
    app.finish()
    expect(page.locator(".verdict")).to_contain_text("Word for word the same" if honest else "that is a bug")


def test_the_proof_is_still_there_after_a_reload(app, page):
    """The words of an older answer come from the diary then, but the result of its check does not."""
    ask(page)
    app.finish()
    page.get_by_role("button", name="Check the words").click()
    app.finish()
    expect(page.locator(".verdict")).to_contain_text("Word for word the same")
    ask(page, "Why?")
    app.finish()
    expect(page.locator(".turn")).to_have_count(2)
    page.reload()
    expect(page.locator(".turn")).to_have_count(2)
    expect(page.locator(".turn").first.locator(".verdict")).to_contain_text("Word for word the same")
    expect(page.locator(".turn").first.locator(".answer")).to_have_text(OTHER_ANSWERS[SLEEP])


def test_a_check_with_a_pulled_plug_says_so(app, page):
    ask(page)
    app.write(3)
    unplug(page)
    app.finish()
    page.get_by_role("button", name="Check the words").click()
    app.write(4)
    expect(page.locator(".verdict")).to_contain_text("4 of")
    unplug(page, 3)
    app.finish()
    expect(page.locator(".verdict")).to_contain_text("both answers were interrupted")


# ------------------------------------------------------------ coming and going

def test_a_page_that_opens_in_the_middle_of_an_answer(app, page, open_page):
    ask(page)
    app.write(5)
    expect(last_answer(page)).to_contain_text("for our")
    phone = open_page(app, width=390, height=844)
    expect(phone).to_have_url(re.compile(r"#/chat/1$"))
    expect(last_answer(phone)).to_have_text("Sleep is essential for our")
    app.write(1)
    expect(last_answer(phone)).to_have_text("Sleep is essential for our physical")
    page.reload()
    expect(last_answer(page)).to_have_text("Sleep is essential for our physical")
    app.finish()
    for each in (page, phone):
        expect(last_answer(each)).to_have_text(OTHER_ANSWERS[SLEEP])


def test_looking_at_another_page_during_an_answer(app, page):
    ask(page)
    app.write(3)
    expect(last_answer(page)).to_contain_text("essential")
    page.get_by_role("link", name="Graphs").click()
    expect(page.get_by_role("heading", level=1)).to_contain_text("seconds instead of")
    app.write(3)
    page.locator("#recent a").click()
    expect(last_answer(page)).to_have_text("Sleep is essential for our physical")
    app.finish()


def test_the_program_is_killed_in_the_middle(app, page):
    ask(page)
    app.write(6)
    expect(last_answer(page)).to_contain_text("physical")
    app.stop()
    expect(page.locator("#lost")).to_contain_text("lost the program")
    again = App(app.demo.options.diary, app.port).start()
    try:
        expect(page.locator("#lost")).to_be_hidden()
        again.finish()
        expect(last_answer(page)).to_have_text(OTHER_ANSWERS[SLEEP])
        expect(page.locator(".pull")).to_contain_text("The answer was cut off here")
        page.reload()
        expect(page.locator(".pull")).to_contain_text("The answer was cut off here")
    finally:
        again.stop()


def test_an_old_chat_after_a_reload(app, page):
    for question in (SLEEP, "Another"):
        page.goto(app.home + "#/chat")
        expect(page.locator(".welcome")).to_be_visible()
        ask(page, question)
        app.finish()
        expect(page.locator(".asked-text")).to_have_text(question)
    page.reload()
    page.locator("#recent a", has_text="sleep").click()
    expect(last_answer(page)).to_have_text(OTHER_ANSWERS[SLEEP])


def test_somebody_asks_on_another_device(app, page, open_page):
    page.get_by_label("Your question").fill("My draft")
    phone = open_page(app, "use/summarise", width=390, height=844)
    other = open_page(app)
    ask(other)
    app.write(2)
    expect(last_answer(other)).to_contain_text("is")
    expect(page.locator("#recent a")).to_have_text([SLEEP])
    expect(page.locator(".welcome")).to_be_visible()
    expect(page.get_by_label("Your question")).to_have_value("My draft")
    expect(phone.get_by_role("heading", name="Summarise a text")).to_be_visible()
    app.finish()


def test_an_answer_is_finished_while_the_page_is_away(app, page):
    ask(page)
    app.write(3)
    expect(last_answer(page)).to_contain_text("essential")
    app.server.should_exit = True
    app.thread.join(5)
    app.finish()
    app.demo.ask(["Two"], chat=1)
    app.finish()
    app.server = uvicorn.Server(uvicorn.Config(make_app(app.demo), port=app.port, log_level="error"))
    app.thread = threading.Thread(target=app.server.run, daemon=True)
    app.thread.start()
    expect(page.locator(".asked-text")).to_have_text([SLEEP, "Two"])
    expect(page.locator(".answer").first).to_have_text(OTHER_ANSWERS[SLEEP])


def test_a_use_case_keeps_its_title_and_marks_after_a_crash(app, open_page):
    page = open_page(app, "use/translate")
    page.get_by_role("button", name="Fill in an example").click()
    page.get_by_role("button", name="Translate", exact=True).click()
    app.write(4)
    expect(last_answer(page)).to_contain_text("does")
    unplug(page)
    app.write(2)
    expect(page.locator(".pull")).to_have_count(1)
    app.stop()
    again = App(app.demo.options.diary, app.port).start()
    try:
        expect(page.locator("#lost")).to_be_hidden()
        again.write(2)
        expect(page.locator(".asked-text")).to_contain_text("Into French")
        expect(page.locator(".mark")).to_have_count(2)
        again.finish()
        expect(last_answer(page)).to_have_text(ANSWER)
    finally:
        again.stop()


def test_while_the_model_loads(tmp_path, open_page):
    app, gate = App(str(tmp_path / "slow.db")), threading.Event()
    start = app.demo.start_cluster
    app.demo.start_cluster = lambda: (gate.wait(20), start())
    page = open_page(app.start())
    expect(page.locator("#status")).to_contain_text("Loading the model")
    page.get_by_label("Your question").fill(SLEEP)
    page.keyboard.press("Enter")
    expect(page.locator("#composer-place .notice")).to_contain_text("Still loading the model")
    expect(page.get_by_label("Your question")).to_have_value(SLEEP)     # nothing typed is lost
    gate.set()
    expect(page.locator("#status")).to_contain_text("Ask something")
    ask(page)
    app.finish()
    app.stop()


# ------------------------------------------------------------ use cases

@pytest.mark.parametrize("name, button, title", [
    ("summarise", "Summarise", "Summarise: On the night"), ("translate", "Translate", "Into French: The train"),
    ("notes", "Ask my notes", "When is the exam"), ("rewrite", "Fix it", "Correct: hi sir")])
def test_a_use_case(app, open_page, name, button, title):
    page = open_page(app, f"use/{name}")
    page.get_by_role("button", name=button, exact=True).click()
    expect(page.get_by_role("alert").filter(has_text="Add ")).to_be_visible()
    page.get_by_role("button", name="Fill in an example").click()
    page.get_by_role("button", name=button, exact=True).click()
    expect(page).to_have_url(re.compile(r"#/chat/1$"))
    expect(page.locator(".asked-text")).to_contain_text(title)
    app.finish()
    page.get_by_text("What the model got to read").click()
    expect(page.locator(".asked-text details p")).to_be_visible()
    ask(page, "And now?")
    app.finish()
    expect(page.locator(".turn")).to_have_count(2)


def test_notes_from_a_file(app, open_page, tmp_path):
    page = open_page(app, "use/notes")
    (tmp_path / "notes.md").write_text("The exam is on Monday.", encoding="utf-8")
    (tmp_path / "notes.pdf").write_bytes(b"%PDF-1.7 ...")
    page.locator("input[type=file]").set_input_files(tmp_path / "notes.md")
    expect(page.get_by_label("Your notes")).to_have_value("The exam is on Monday.")
    page.locator("input[type=file]").set_input_files(tmp_path / "notes.pdf")
    expect(page.get_by_text("notes.pdf is not a text file")).to_be_visible()
    expect(page.get_by_label("Your notes")).to_have_value("The exam is on Monday.")


def test_three_at_once(app, open_page):
    page = open_page(app, "use/three")
    page.get_by_role("button", name="Ask all three").click()
    expect(page.locator(".three article")).to_have_count(3)
    app.write(12)
    expect(page.locator(".three .answer").last).to_contain_text("A language model is")
    unplug(page)
    app.finish()
    answers = [re.sub(r"\s+", " ", OTHER_ANSWERS[question]) for question in OTHER_ANSWERS]
    expect(page.locator(".three .answer")).to_have_text(answers)
    expect(page.locator(".three .pulls", has_text="1.42 s")).to_have_count(3)
    page.get_by_role("link", name="Ask on about this").first.click()
    expect(page.locator(".turn")).to_have_count(1)


def test_stopping_three_at_once(app, open_page):
    page = open_page(app, "use/three")
    page.get_by_role("button", name="Ask all three").click()
    shortest = min(len(answer.split(" ")) for answer in OTHER_ANSWERS.values())
    app.write(3 * shortest)             # the answers take turns, so now one is complete
    link = page.locator(".three article").last.get_by_role("link")
    expect(link).to_have_text("Ask on about this")
    link.evaluate("(link) => { link.sameAsBefore = true }")
    app.write(1)
    page.get_by_role("button", name="Stop").click()
    wait_until(lambda: app.demo.stopping)
    app.write(1)
    expect(page.locator(".three").get_by_text("You stopped it here")).to_have_count(2)
    expect(page.get_by_role("button", name="Ask all three")).to_be_visible()
    # A link that is drawn anew with every word of the others could not be clicked.
    assert link.evaluate("(link) => link.sameAsBefore")
    link.click()
    expect(page.locator(".turn")).to_have_count(1)
    expect(page.get_by_text("You stopped it here")).to_have_count(0)


@pytest.mark.parametrize("width", [1440, 360])
def test_three_answers_that_fail_say_so(app, open_page, width):
    """On a phone, the wall is hidden while nothing happens. A failure is not nothing."""
    page = open_page(app, "use/three", width=width)
    page.get_by_role("button", name="Ask all three").click()
    app.write(1)
    expect(page.locator(".three .answer").first).to_contain_text("Sleep")
    app.demo.writer.one_word = lambda *_, **__: 1 / 0
    app.write(3)
    expect(page.locator(".three").get_by_text("Broken off")).to_have_count(3)
    expect(page.locator(".three").get_by_text("Reading")).to_have_count(0)
    expect(page.locator(".three .answer").first).to_contain_text("Sleep")
    expect(page.locator("#status")).to_be_visible()
    expect(page.locator("#status")).to_contain_text("Something went wrong")
    expect(page.get_by_label("Question 1")).to_have_value(SLEEP)


def test_a_chat_that_is_deleted_on_another_device(app, page, open_page):
    ask(page)
    app.finish()
    other = open_page(app, "history")
    other.get_by_role("button", name="Delete").click()
    other.get_by_role("button", name="Delete", exact=True).click()
    expect(page.get_by_role("heading", name="This chat was deleted")).to_be_visible()
    expect(page.locator("#recent a")).to_have_count(0)


@pytest.mark.parametrize("address", ["history", "results", "use/summarise", "chat/1"])
def test_the_link_for_the_keyboard_stays_on_the_page(app, page, open_page, address):
    ask(page)
    app.finish()
    page = open_page(app, address)
    entries = page.evaluate("history.length")
    page.locator(".skip").focus()
    page.keyboard.press("Enter")
    expect(page.locator("#page")).to_be_focused()
    assert page.url.endswith(f"#/{address}") and page.evaluate("history.length") == entries


# ------------------------------------------------------------ the other pages

def test_how_it_works(app, open_page):
    page = open_page(app, "how")
    for title in ("round trip", "keeps a log", "reads along", "pulls the plug", "takes over"):
        page.get_by_role("button", name="Next").click()
        expect(page.locator(".film h3")).to_contain_text(title)
    page.keyboard.press("ArrowLeft")
    expect(page.locator(".film h3")).to_contain_text("pulls the plug")
    page.get_by_label("Replay").check()
    wait_until(lambda: app.demo.method == "replay" and app.demo.doing is None)
    expect(page.locator("#method-now")).to_contain_text("Method: Replay")


@pytest.mark.parametrize("width", [1440, 390])
def test_the_flight_recorder(app, open_page, width):
    page = open_page(app, "how", width=width, height=844)
    page.get_by_role("link", name="See the whole answer in graphs").click()
    expect(page.get_by_text("There is no answer to look at yet")).to_be_visible()
    app.demo.writer.slowness = 0.1      # so that there is something to scroll
    app.demo.ask([SLEEP])
    app.write(5)
    expect(page.locator(".block.way")).to_have_count(5 * 3)
    unplug(page)
    app.write(3)
    expect(page.locator(".block.way")).to_have_count(8 * 3)     # every word went through three workers
    expect(page.locator(".names .row")).to_have_text(["Worker 1", "Worker 2", "Worker 3", "Spare of 2"])
    for kind in ("t1", "t2", "t3"):
        expect(page.locator(f".block.{kind}")).to_have_count(1)
    first = page.locator(".one-word h3")
    expect(first).to_have_text("“Sleep”")
    page.get_by_role("button", name="Next word").click()
    expect(first).to_have_text("“is”")
    page.locator(".scroller").press("ArrowLeft")
    expect(first).to_have_text("“Sleep”")
    for _ in range(5):
        page.get_by_role("button", name="Next word").click()
    expect(page.locator(".one-word p")).to_contain_text("Worker 2: unplugged here")
    page.get_by_label("Whole answer").check()
    assert page.locator(".scroller").evaluate("(e) => e.scrollWidth - e.clientWidth") <= 1
    page.get_by_label("Single words").check()
    assert page.locator(".scroller").evaluate("(e) => e.scrollWidth > e.clientWidth")
    expect(page.locator(".sums dd")).to_have_text(["27 ms", "6.0 ms", "7.0 ms"])
    app.finish()


@pytest.mark.parametrize("width", [1440, 390])
def test_the_graphs_of_an_answer(app, open_page, width):
    page = open_page(app, "recorder", width=width, height=900)
    ask_from(app, 5)
    expect(page.locator(".word-bar")).to_have_count(5)
    hint = page.get_by_text("The darkest bars are pulled plugs")
    expect(hint).to_have_count(0)
    unplug(page)
    app.write(3)
    expect(hint).to_be_visible()
    expect(page.locator(".word-bar.pulled")).to_have_count(1)
    expect(page.locator(".word-bar")).to_have_count(8)
    expect(page.get_by_role("heading", name="Spare of worker 2")).to_be_visible()
    graph, values = page.locator(".chart svg").first, page.locator(".chart-values").first
    graph.press("ArrowRight")
    expect(values).to_contain_text("Word 1, “Sleep”: 40 ms. The first one takes longer")
    for _ in range(5):
        graph.press("ArrowRight")
    expect(values).to_contain_text("Worker 2 was unplugged here")
    graph.hover(position={"x": graph.bounding_box()["width"] - 20, "y": 60})
    expect(values).to_contain_text("Word 8")
    app.finish()


def test_a_graph_goes_on_while_somebody_reads_it(app, open_page):
    page = open_page(app, "recorder")
    ask_from(app, 4)
    bars, values = page.locator(".word-bar"), page.locator(".chart-values").first
    expect(bars).to_have_count(4)
    for _ in range(2):
        page.locator(".chart svg").first.press("ArrowRight")
    expect(values).to_contain_text("Word 2,")
    app.write(3)
    expect(bars).to_have_count(7)
    expect(values).to_contain_text("Word 2,")
    page.keyboard.press("ArrowRight")           # it still has the focus
    expect(values).to_contain_text("Word 3,")
    app.finish()


def test_the_graphs_are_still_there_after_a_check(app, page, open_page):
    ask(page)
    app.finish()
    page.get_by_role("button", name="Check the words").click()
    app.finish()
    expect(last_answer(page)).to_be_visible()
    for later in (page, open_page(app)):            # the open page, and one that is opened now
        later.goto(app.home + "#/recorder")
        expect(later.locator(".behind")).to_have_count(1)
        expect(later.locator(".one-word h3")).to_have_text("“Sleep”")


def test_the_words_of_a_deleted_chat_leave_the_graphs(app, open_page):
    page = open_page(app, "recorder")
    ask_from(app, 3)
    expect(page.locator(".one-word h3")).to_have_text("“Sleep”")
    app.finish()
    app.demo.forget(1)
    expect(page.get_by_text("There is no answer to look at yet")).to_be_visible()
    expect(page.locator(".one-word h3")).to_have_count(0)


def test_the_graphs_of_three_answers(app, open_page):
    page = open_page(app, "recorder")
    app.demo.ask(["First", "Second", "Third"])
    app.write(9)
    expect(page.locator(".block.way")).to_have_count(9 * 3)
    expect(page.locator(".word-bar")).to_have_count(3)
    expect(page.get_by_text("Three questions were asked together. This is the first answer.")).to_have_count(2)
    app.finish()
    app.demo.forget(1)          # its graphs make place for the next answer
    expect(page.get_by_text("This is the second answer.")).to_have_count(2)
    expect(page.locator(".one-word p")).to_contain_text("of answer 2")


def ask_from(app, words):
    """Somebody asks on another device, and the answer has got this far."""
    app.demo.ask([SLEEP])
    app.write(words)


def test_the_graph_on_the_wall(app, page):
    expect(page.locator("#pulse")).to_be_hidden()
    ask(page)
    app.write(6)
    expect(page.locator("#pulse")).to_contain_text("40 ms")
    page.locator("#pulse").click()
    expect(page.get_by_role("heading", name="This answer, word by word")).to_be_visible()
    page.get_by_role("link", name="Your plugs").click()
    expect(page.get_by_text("No plug pulled yet")).to_be_visible()
    app.finish()


def test_the_graph_of_all_plugs(app, page):
    ask(page)
    for pulled in (1, 2):
        app.write(3)
        unplug(page)
        app.write(1)
        expect(page.locator(".pull")).to_have_count(pulled)
    app.finish()
    page.goto(app.home + "#/pulls")
    expect(page.get_by_role("heading", name="2 pulled plugs, and the answers went on")).to_be_visible()
    expect(page.locator(".pull-dot")).to_have_count(2)
    page.goto(app.home + "#/history")
    expect(page.locator(".strip i")).to_have_count(2)


def test_every_spare_says_whom_it_follows(tmp_path, chrome):
    app = App(str(tmp_path / "diary.db"))
    app.demo = PretendDemo("--diary", str(tmp_path / "three.db"), "--spares", "3")
    app.start()
    page = chrome.new_page()
    page.goto(app.home)
    expect(page.locator(".from-spare .who > span")).to_have_text(["follows worker 2", "follows worker 1", "follows worker 3"])
    page.close()
    app.stop()


def test_the_notes_of_a_dead_worker_are_gone(app, open_page):
    page = open_page(app, "how")
    notes = page.locator("[data-part=notes2]")
    for step in range(1, 7):
        expect(page.locator(".step-count")).to_have_text(f"{step} of 6")
        expect(notes).to_have_class("" if step in (3, 4) else "hidden")
        page.get_by_role("button", name="Start again" if step == 6 else "Next").click()


def test_a_short_pause_fills_its_bar_too(app, page):
    page.goto(app.home + "#/how")
    filled = page.evaluate("""async () => {
        const { picture, onChange } = await import("/static/js/live.js");
        const { showHow } = await import("/static/js/how.js");
        picture.pauses = [{ stage: 1, replayed: 21, seconds: { notice: 0, find: 0.001, replay: 0.066, total: 0.067 } }];
        showHow(document.getElementById("page"));
        const bars = document.querySelectorAll(".timeline .bar");
        const bar = bars[bars.length - 1];
        return [...bar.children].reduce((sum, part) => sum + part.getBoundingClientRect().width, 0) / bar.clientWidth;
    }""")
    assert filled > 0.98


def test_results(app, open_page):
    page = open_page(app, "results")
    expect(page.get_by_role("heading", level=1)).to_contain_text("seconds instead of")
    expect(page.locator(".chart")).to_have_count(5)
    assert not re.search(r"NaN|undefined|null|Infinity", page.locator("#page").inner_html())


def test_history(app, page):
    for question in ("About fans", "About sleep"):
        page.goto(app.home + "#/chat")
        expect(page.locator(".welcome")).to_be_visible()
        ask(page, question)
        app.finish()
        expect(page.locator(".asked-text")).to_have_text(question)
    page.get_by_role("link", name="History").click()
    expect(page.locator(".chats li")).to_have_count(2)
    page.get_by_label("Find a chat").fill("FANS")
    expect(page.locator(".chats li")).to_have_count(1)
    page.get_by_role("button", name="Delete About fans").click()
    page.get_by_role("button", name="Keep it").click()
    page.get_by_role("button", name="Delete About fans").click()
    page.get_by_role("button", name="Delete", exact=True).click()
    expect(page.get_by_text("No chat has")).to_be_visible()
    page.get_by_label("Find a chat").fill("")
    expect(page.locator(".chats li")).to_have_text(re.compile("About sleep"))
    expect(page.locator("#recent a")).to_have_text(["About sleep"])
    page.goto(app.home + "#/chat/1")
    expect(page.get_by_role("heading", name="This chat was deleted")).to_be_visible()


@pytest.mark.parametrize("width", [1440, 390])
def test_a_double_click_deletes_nothing(app, page, width):
    ask(page)
    app.finish()
    page.set_viewport_size({"width": width, "height": 844})
    page.goto(app.home + "#/history")
    page.get_by_role("button", name=f"Delete {SLEEP}").dblclick()
    page.reload()
    expect(page.locator(".chats li")).to_have_count(1)


def test_an_empty_history(app, open_page):
    page = open_page(app, "history")
    page.get_by_role("link", name="Start a chat").click()
    expect(page.locator(".welcome")).to_be_visible()


def test_a_check_waits_for_the_new_spare(app, page):
    """After a pulled plug, the app is busy with a new spare for a while. A press must not get lost."""
    gate, start = threading.Event(), app.demo.cluster.start_spare
    app.demo.cluster.start_spare = lambda: (gate.wait(20), start())[1]
    ask(page)
    app.write(3)
    unplug(page)
    app.demo.may_write.release(10_000)
    expect(page.locator("#status")).to_contain_text("The answer is complete")
    page.get_by_role("button", name="Check the words").click()
    expect(page.locator(".verdict")).to_contain_text("begins when the new spare is ready")
    gate.set()
    expect(page.locator(".verdict")).to_contain_text("Word for word the same")


def test_a_waiting_check_can_be_refused(app, page):
    """The refusal comes long after the click, and it must still be shown."""
    gate, start = threading.Event(), app.demo.cluster.start_spare
    app.demo.cluster.start_spare = lambda: (gate.wait(20), start())[1]
    ask(page)
    app.write(3)
    unplug(page)
    app.demo.may_write.release(10_000)
    expect(page.locator("#status")).to_contain_text("The answer is complete")
    page.get_by_role("button", name="Check the words").click()
    expect(page.locator(".verdict")).to_contain_text("begins when the new spare is ready")
    app.demo.model = "another"
    gate.set()
    expect(page.locator(".tools .notice")).to_contain_text("Another model")
    expect(page.locator(".verdict")).to_have_count(0)
    expect(page.get_by_role("button", name="Check the words")).to_be_visible()


def test_a_new_chat_invites_again(app, page):
    """The pause of the last answer stays with that answer."""
    ask(page)
    app.write(3)
    unplug(page)
    app.write(2)
    expect(page.locator("#clock")).to_contain_text("1.42 s")
    app.finish()
    expect(page.locator("#status")).to_contain_text("was the pause")
    page.get_by_role("link", name="New chat").click()
    expect(page.locator("#status")).to_have_text("Ask something, then pull a plug")
    expect(page.locator("#clock")).to_have_text("")


def test_the_menu_leads_back_to_the_open_chat(app, page):
    ask(page)
    app.finish()
    page.get_by_role("link", name="Graphs").click()
    page.get_by_role("link", name="Chat", exact=True).click()
    expect(page.locator(".asked-text")).to_have_text(SLEEP)


def test_enter_while_an_answer_is_written_says_why_nothing_happens(app, page):
    ask(page)
    app.write(3)
    expect(last_answer(page)).to_contain_text("essential")      # the page of the new chat is open
    page.get_by_label("Your question").fill("And dreams?")
    page.keyboard.press("Enter")
    expect(page.locator("#composer-place .notice")).to_contain_text("Stop this answer first")
    app.finish()
    expect(page.locator("#composer-place .notice")).to_have_text("")
    expect(page.get_by_label("Your question")).to_have_value("And dreams?")


def test_the_example_never_replaces_your_own_text(app, open_page):
    page = open_page(app, "use/summarise")
    page.get_by_label("Your text").fill("My own words")
    page.get_by_role("button", name="Fill in an example").click()
    expect(page.locator(".form .notice")).to_contain_text("Empty the fields first")
    expect(page.get_by_label("Your text")).to_have_value("My own words")


def test_an_empty_field_is_marked(app, open_page):
    page = open_page(app, "use/notes")
    notes, question = page.get_by_label("Your notes"), page.get_by_label("Your question")
    notes.fill("The exam is on Monday.")
    page.get_by_role("button", name="Ask my notes").click()
    expect(question).to_have_attribute("aria-invalid", "true")
    expect(question).to_be_focused()
    expect(notes).not_to_have_attribute("aria-invalid", "true")
    question.fill("When?")
    expect(question).not_to_have_attribute("aria-invalid", "true")
    expect(page.locator(".form > .notice")).to_have_text("")


def test_a_method_that_cannot_be_chosen_now_says_why(app, page):
    ask(page)
    app.write(2)
    page.get_by_role("link", name="How it works").click()
    page.get_by_label("Replay").click(force=True)       # a person can press it, so press it
    expect(page.get_by_text("Still answering")).to_be_visible()
    expect(page.locator("input[value=follow]")).to_be_checked()
    app.finish()


def test_workers_that_do_not_start(tmp_path, chrome):
    app = App(str(tmp_path / "broken.db"))
    app.demo.start_cluster = lambda: 1 / 0
    page = chrome.new_page()
    page.goto(app.start().home)
    expect(page.locator("#wall-notice")).to_contain_text("division by zero")        # the cause ...
    expect(page.locator("#wall-notice")).to_contain_text("start it again")          # ... and what to do
    page.close()
    app.stop()


def test_a_phone_can_read_the_charts_and_see_the_spare(app, open_page):
    page = open_page(app, "results", width=390, height=844)
    expect(page.locator(".chart")).to_have_count(5)
    for chart in page.locator(".chart svg").all():
        assert chart.evaluate("(svg) => 15 * svg.clientWidth / svg.viewBox.baseVal.width") > 14
    page.goto(app.home + "#/how")
    for _ in range(3):
        page.get_by_role("button", name="Next").click()
    expect(page.locator(".scene .spare .box")).to_be_in_viewport(ratio=0.95)


@pytest.mark.parametrize("width, height", [(1440, 900), (1280, 640), (900, 700), (390, 844), (360, 640)])
def test_nothing_sticks_out(app, open_page, width, height):
    page = open_page(app, width=width, height=height)
    for name in PAGES:
        page.goto(f"{app.home}#/{name}")
        expect(page.locator("#page h1")).to_be_visible()
        expect(page.locator("#page .skeleton")).to_have_count(0)
        wide = page.evaluate("""() => [document.documentElement, document.getElementById("page")]
            .map((each) => each.scrollWidth - each.clientWidth)""")
        assert wide == [0, 0], name
    page.goto(f"{app.home}#/chat")
    ask(page)
    app.write(3)
    expect(last_answer(page)).to_contain_text("essential")
    for worker in (1, 2, 3):            # all of them can be reached without scrolling
        expect(pull(page, worker)).to_be_in_viewport(ratio=1)
    expect(page.get_by_role("button", name="Stop")).to_be_in_viewport(ratio=1)
    app.finish()


@pytest.mark.parametrize("words, marks, html", [
    ("One\n\nTwo", [], "<p>One</p><p>Two</p>"),
    ("- a\n- b", [], "<ul><li>a</li><li>b</li></ul>"),
    ("2. a\n\n3. b", [], '<ol start="2"><li>a</li><li>b</li></ol>'),
    ("**bold** and `code`", [], "<p><strong>bold</strong> and <code>code</code></p>"),
    ("```python\nx = 1\n```", [], '<pre tabindex="0"><code>x = 1</code></pre>'),
    ("```\nnot finished", [], '<pre tabindex="0"><code>not finished</code></pre>'),
    ("a * b * c", [], "<p>a * b * c</p>"),
    ("<i>x</i>", [], "<p>&lt;i&gt;x&lt;/i&gt;</p>"),
    ("- ab\n- c", [3], "<ul><li>aMb</li><li>c</li></ul>"),      # in the middle of a word in a list
    ("**bold**", [4], "<p><strong>boMld</strong></p>"),
    ("- a", [0], "<ul><li>Ma</li></ul>"),
    ("end", [3, 3], "<p>endMM</p>"),
    # What looks like bold or code outside means something else in a program.
    ("```python\nx = a ** 2 + b ** 2\n```", [], '<pre tabindex="0"><code>x = a ** 2 + b ** 2</code></pre>'),
    ("```python\nf(**a, **b)", [], '<pre tabindex="0"><code>f(**a, **b)</code></pre>'),
    ("```js\nif (a) {\n\n  b = `<b>${c}</b>`;\n}\n```", [],
     '<pre tabindex="0"><code>if (a) {\n\n  b = `&lt;b&gt;${c}&lt;/b&gt;`;\n}</code></pre>'),
    ("```\na**2 + b**2\n```", [6], '<pre tabindex="0"><code>a*M*2 + b**2</code></pre>'),
    ("`f(**a, **b)` and **so**", [], "<p><code>f(**a, **b)</code> and <strong>so</strong></p>"),
    ("x = a ** 2 + b ** 2", [], "<p>x = a ** 2 + b ** 2</p>"),
    ("```\nab\n```", [8], '<pre tabindex="0"><code>abM</code></pre>'),
    ("```\nab\n```", [5], '<pre tabindex="0"><code>aMb</code></pre>'),
])
def test_text_becomes_paragraphs(page, words, marks, html):
    made = page.evaluate("""async ([words, marks]) => {
        const { answerText } = await import("/static/js/text.js");
        const box = document.createElement("div");
        box.append(...answerText({ words, marks: marks.map((letters) => ({ letters, stage: 1 })) }, false));
        for (const mark of box.querySelectorAll(".mark")) mark.replaceWith("M");
        return box.innerHTML;
    }""", [words, marks])
    assert made == html


def test_other_websites_cannot_look_inside(app, chrome):
    assert ANSWER       # the pretend answer that the other tests see
    page = chrome.new_page()
    page.goto("about:blank")
    assert page.evaluate(f"fetch('{app.home}chats').then(() => 'read it', () => 'refused')") == "refused"
    page.close()


def test_the_newest_words_stay_in_sight_when_the_page_gets_lower(app, page):
    for question in ("First", "Second", "Third", "Fourth"):
        ask(page, question)
        app.finish()
        expect(page.locator(".asked-text").last).to_have_text(question)
    rest = "() => { const p = document.getElementById('page'); return p.scrollHeight - p.scrollTop - p.clientHeight }"
    page.set_viewport_size({"width": 390, "height": 844})
    page.wait_for_function(f"({rest})() < 2")
    page.set_viewport_size({"width": 390, "height": 560})       # the keyboard of a phone comes up
    page.wait_for_function(f"({rest})() < 2")


def test_a_lost_program_covers_nothing(tmp_path, chrome):
    app = App(str(tmp_path / "lost.db")).start()
    page = chrome.new_page(viewport={"width": 390, "height": 700})
    page.goto(app.home + "#/use")
    expect(page.locator(".socket")).to_have_count(4)
    app.stop()
    expect(page.locator("#lost")).to_be_visible()
    message, title, menu = (page.locator(each).bounding_box() for each in ("#lost", "h1", "#menu"))
    assert message["y"] + message["height"] <= title["y"]
    assert menu["y"] + menu["height"] <= 700
    page.close()
