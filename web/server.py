"""The app in the browser: chats, use cases, and a few workers with plugs to pull.

    page  -- POST /ask, /kill/1, /method -->  Demo  -->  Coordinator or Line
    page  <-- the log, over a WebSocket ----  Demo  <--  Coordinator or Line (on_event)

A Coordinator writes one answer, a Line writes several at once. Each needs the workers
for itself, so only one of them is connected at any time. It is called the "writer" here.

Everything that happens is written in one log, and every open page reads along. A phone
that joins halfway through an answer reads the log from the start and catches up. A
replacement worker does the same with its own log, see plug/recover.py.

The chats are also saved in a database, the diary. If this program is killed in the
middle of an answer, it finishes that answer the next time it starts.

In here, a "turn" is one question with its answer, and a chat is a list of turns.

Run it from the project folder:   python -m web.server --model model
"""
import argparse
import asyncio
import gc
import ipaddress
import json
import logging
import socket
import sys
import threading
import time
import urllib.request
import webbrowser
from contextlib import closing, suppress
from http.client import HTTPException
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

import psutil
import uvicorn
from fastapi import Body, FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from plug.diary import Diary
from plug.fingerprint import fingerprint
from web.results import results
from web.tasks import TASKS, NotPossible

HERE = Path(__file__).parent
LONGEST_ANSWER = 1000       # tokens. Most answers end by themselves much earlier
LONGEST_CHAT = 3000         # tokens. What doesn't fit is left out, oldest first
CHECKING = "checking the words"
GONE = {"type": "gone"}     # stands in the log for an event that nobody may or needs to see any more
MOST_ANSWERS = 50           # how many we remember to compare with, see compare()
METHODS_FOR_SEVERAL = ("follow", "auto", "replay")      # what a Line can do


class Refused(Exception):
    """This cannot be done right now. The page shows the text to the person who asked."""


class Demo:
    """Owns the workers, does what the page asks, and writes down what happens."""

    def __init__(self, options):
        self.options = options
        self.diary = Diary(options.diary)
        self.model = self.fingerprint()     # None if there is no model
        self.cluster = None         # stays None if the workers are on other laptops
        self.writer = None          # a Coordinator or a Line
        self.several = False        # True while the writer is a Line
        self.method = "follow"
        self.log = []               # every event since the start. An event never changes its place.
        self.doing = None           # what in_background() is busy with
        self.lock = threading.Lock()
        self.spare_lock = threading.Lock()      # only one thread may look for new spares
        self.where = {}             # stage -> address of the worker that has it now
        self.dead = []              # addresses of workers that died, see replace_spares()
        self.recoveries = 0         # during the present answer
        self.answers = {}           # question -> what we know about its answer, see compare()
        self.connection = None      # (workers, spares) of the last writer, see reconnect()
        self.next_chat = None       # the chat that the next question belongs to
        self.turns = []             # the numbers of the turns that are being written, or were last
        self.never_started = False  # the workers did not come up, so nothing can be asked
        self.stopping = False       # somebody pressed Stop
        self.again = None           # the tokens that we got so far while checking an answer

    def happened(self, event):
        """Write down an event. The coordinator calls this from its own threads."""
        if event["type"] == "beat":
            return                  # many every second, and the page does not show them
        if event["type"] == "ready":
            self.where = {each["stage"]: each["address"] for each in event["stages"]}
        if event["type"] == "dead":
            self.dead.append(event["address"])
        if event["type"] == "recovered":
            self.where[event["stage"]] = event["address"]
            self.recoveries += 1
            self.is_alive(event["address"])
        if event["type"] in ("question", "token", "done", "compared"):
            if self.again is not None and event["type"] != "compared":
                event = self.checked(event)     # these words are on the page already
            else:
                event = {**event, "turn": self.turns[event.get("talk", 0)]}
        if event:
            self.log.append({"time": time.time(), **event})
            if event["type"] == "recovered" and self.doing in ("answering", CHECKING):
                # A new program needs many seconds to start. Begin now, or the next death has to
                # wait. Not before the line above: the page must hear of the recovery first.
                threading.Thread(target=self.replace_spares_early, daemon=True).start()

    def checked(self, event):
        """While we check an answer, the page only hears how far we are."""
        if event["type"] == "token":
            self.again.append(event["id"])
            return {"type": "checking", "turn": self.turns[0], "tokens": event["n"]}

    # ---- Starting and stopping

    def fingerprint(self):
        with suppress(OSError, ValueError):     # no model there: load() is going to report that
            return fingerprint(self.options.model)

    def start(self):
        away = self.options.workers         # workers on other laptops, if there are any
        workers = len(away) or self.options.stages
        spares = len(self.options.spare_addresses) if away else self.options.spares
        self.happened({"type": "loading", "workers": workers, "spares": spares,
                       "can_pull": not away, "longest": LONGEST_ANSWER,
                       "model": name_of_model(self.options.model)})
        # Without a model we can finish nothing, so leave the answers for the next start.
        cut_off = self.find_cut_off() if self.model else []
        if cut_off:                         # show the old words now, loading takes a while
            self.show_cut_off(cut_off)
        self.in_background("loading the model", self.load, cut_off)

    def load(self, cut_off):
        workers, spares = self.options.workers, self.options.spare_addresses
        if not workers:
            self.start_cluster()
            workers, spares = self.cluster.workers, self.cluster.spares
        self.several = len(cut_off) > 1
        self.connect(workers, spares)
        if cut_off:
            self.resume(cut_off)

    def find_cut_off(self):
        """The newest answer that was cut off, or several if they were asked together.

        Older ones, and those of another model, stay cut off. The page says so, and has a
        button for each, see finish_later().
        """
        waiting = [entry for entry in self.diary.unfinished()
                   if entry["question"] and entry["model"] == self.model]
        newest = max((entry["batch"] for entry in waiting), default=None)
        return [entry for entry in waiting if entry["batch"] == newest]

    def show_cut_off(self, entries):
        for each in entries:                # this was an interruption too, so remember where
            self.diary.pause(each["number"], {"type": "crash"})
        self.asked(entries, saved=[each["words"] for each in entries],
                   pauses=[self.diary.turn(each["number"])["pauses"] for each in entries])

    def start_cluster(self):
        # Imported here and not at the top: PyTorch takes seconds, and the page should not wait.
        from plug.local import LocalCluster
        self.cluster = LocalCluster(self.options.model, self.options.stages, self.options.spares)

    def connect(self, workers, spares):
        if self.several:
            from plug.line import Line as Writer
        else:
            from plug.coordinator import Coordinator as Writer
        self.writer = Writer(
            self.options.model, workers, spares, self.method, on_event=self.happened,
            start_local=self.cluster.start_worker if self.cluster else None, diary=self.diary)

    def close(self):
        if self.writer:
            self.writer.close()
        if self.cluster:
            self.cluster.close()
        # Ctrl+C while the model is loading: there is no cluster yet, but its programs run.
        for program in psutil.Process().children(recursive=True):
            with suppress(psutil.NoSuchProcess):
                program.kill()
        self.diary.close()

    def in_background(self, doing, job, *details, chat=None):
        """Run a slow job in its own thread. There is never more than one.

        `chat` is the chat that the job belongs to. From now on nobody can delete it. We look
        whether it still exists under the same lock that forget() takes, so one of them is
        always first, and the other one is refused.
        """
        with self.lock:
            if self.never_started:
                raise Refused("The workers did not start. Close the program in the terminal and start it again.")
            if self.doing:
                raise Refused(f"Still {self.doing}. Try again in a moment.")
            if chat and not self.diary.chat(chat):
                raise Refused("This chat was deleted. Start a new one.")
            self.doing, self.next_chat = doing, chat
            self.stopping = False

        def work():
            self.report_problems(job, *details)
            if self.writer:                 # also after an answer that failed
                self.doing = "starting a new spare"
                self.report_problems(self.replace_spares)
            if self.writer or self.connection:      # if the start went wrong, we stay busy for ever
                with self.lock:
                    self.doing = self.next_chat = None
                self.happened({"type": "free"})
            else:
                self.never_started = True

        threading.Thread(target=work, daemon=True).start()

    def report_problems(self, job, *details):
        try:
            job(*details)
        except Exception as problem:
            self.happened({"type": "error", "text": str(problem)})

    # ---- What the page can ask for

    def ask(self, questions, chat=None, title=None):
        """One question in a chat, or several that each begin a new one."""
        questions = [question.strip() for question in questions]
        if not all(questions):
            raise Refused("Type a question first.")
        self.in_background("connecting", self.answer, questions, chat, title, chat=chat)

    def answer(self, questions, chat, title):
        self.connect_for(len(questions) > 1)
        turns = self.diary.chat(chat) if chat else []
        entries = []
        for question in questions:          # the first one gives its number to all of them
            entries.append(self.writer.new_turn(question, LONGEST_ANSWER, turns, LONGEST_CHAT, chat=chat,
                                                title=title, model=self.model,
                                                batch=entries[0]["number"] if entries else None))
        self.asked(entries, dropped=entries[0]["dropped"])
        self.write(entries, [""] * len(entries), recoveries=0)

    def asked(self, entries, **details):
        before, self.turns = self.turns, [entry["number"] for entry in entries]
        # Words that are older than the last answer are in the diary. Here they only fill the memory.
        self.take_out(lambda event: event["type"] == "token" and event["turn"] not in before + self.turns)
        saved = [self.diary.turn(number) for number in self.turns]
        self.happened({"type": "asked", "questions": [entry["question"] for entry in entries],
                       "turns": self.turns, "chats": [turn["chat"] for turn in saved],
                       "titles": [turn["title"] for turn in saved], **details})

    def take_out(self, unwanted):
        """Put GONE in the place of some events. Pages count places, so the others must not move."""
        for place, event in enumerate(self.log):
            if unwanted(event):
                self.log[place] = GONE

    def connect_for(self, several):
        if several != self.several or self.writer is None:
            allowed = not several or self.method in METHODS_FOR_SEVERAL
            self.reconnect(self.method if allowed else "follow", several)

    def finish_later(self, number):
        """Somebody wants the rest of an answer that was cut off."""
        turn = self.diary.turn(number)
        if not turn or turn["finished"] is not None or not turn["question"]:
            raise Refused("There is no answer to finish.")
        if turn["model"] != self.model:
            raise Refused("Another model began this answer, and only that one can finish it.")
        self.in_background("connecting", self.finish_now, number, chat=turn["chat"])

    def finish_now(self, number):
        entries = [entry for entry in self.diary.unfinished() if entry["number"] == number]
        if not entries:
            raise RuntimeError("Another program is writing this answer right now.")
        self.connect_for(several=False)
        self.show_cut_off(entries)
        self.resume(entries)

    def resume(self, entries):
        """Finish answers that were cut off."""
        # The crash was an interruption too, so it counts as one recovery.
        self.write(entries, [each["words"] for each in entries], recoveries=1)

    def write(self, entries, answers, recoveries):
        """Let the writer finish all answers. The page gets every word from a "token" event."""
        self.recoveries = recoveries
        self.doing = "answering"
        if self.several:
            pieces = self.writer.resume_many(entries)
        else:
            pieces = one_by_one(self.writer.resume(entries[0]))
        if self.read_until_stopped(pieces, answers):
            for talk, entry in enumerate(entries):
                self.compare(talk, tuple(entry["ids"]), answers[talk], alone=len(entries) == 1)

    def read_until_stopped(self, pieces, answers):
        """Returns False if somebody pressed Stop."""
        with closing(pieces):           # tells the writer that nobody listens any more
            for talk, piece in pieces:
                answers[talk] += piece
                if self.stopping:
                    self.happened({"type": "stopped", "turns": self.turns})
                    return False
        return True

    def stop(self):
        if self.doing not in ("connecting", "answering", CHECKING):
            raise Refused("Nothing is being written.")
        self.stopping = True

    def check(self, number):
        """Write a finished answer once more, and see if the words are the same."""
        turn = self.diary.turn(number)
        if not turn or not turn["finished"] or not turn["tokens"]:
            raise Refused("There is no finished answer to check.")
        if turn["model"] != self.model:     # also if the diary does not say which one it was
            raise Refused("Another model or an older version of this app wrote this answer. "
                          "Only the same model writes the same words again.")
        self.in_background(CHECKING, self.write_again, turn, chat=turn["chat"])

    def write_again(self, turn):
        self.connect_for(several=False)
        self.turns, self.again, self.recoveries = [turn["number"]], [], 0
        self.happened({"type": "checking", "turn": turn["number"], "tokens": 0, "of": len(turn["tokens"])})
        try:
            if self.read_until_stopped(one_by_one(self.writer.again(turn)), [""]):
                self.happened({"type": "compared", "same": self.again == turn["tokens"], "checked": True,
                               "pulls": len(turn["pauses"]), "clean": not self.recoveries})
        finally:
            self.again = None

    def compare(self, talk, question, words, alone):
        """The same question must always give the same words, plug pulled or not, asked alone
        or together with others. Check it. In a chat, the question is all that was said so far.

        `clean` says that nobody interrupted the other answer. Only then do we know that the words
        are the same as without a pulled plug. Two interrupted answers may be the same as well,
        but that proves less."""
        earlier = self.answers.get(question)
        if earlier:
            self.happened({"type": "compared", "talk": talk, "same": words == earlier["words"],
                           "earlier_recoveries": earlier["recoveries"],
                           "earlier_alone": earlier["alone"], "clean": not earlier["recoveries"]})
        # An answer that nobody interrupted is the best one to compare with, so keep it.
        if not earlier or (earlier["recoveries"] and not self.recoveries):
            self.answers[question] = {"words": words, "recoveries": self.recoveries, "alone": alone,
                                      "turn": self.turns[talk]}
            if len(self.answers) > MOST_ANSWERS:
                del self.answers[next(iter(self.answers))]      # the oldest one

    def replace_spares_early(self):
        """While the answer goes on. If it fails, in_background() tries again at the end and reports it."""
        with suppress(Exception):
            self.replace_spares()

    def replace_spares(self):
        """Start new spares for the ones that were used up."""
        if self.cluster is None:
            return                  # we cannot start programs on other laptops
        with self.spare_lock:
            self.fill_up_spares()

    def fill_up_spares(self):
        spares = self.writer.spares
        with self.writer.lock:              # its own threads use this list as well
            # The writer keeps dead workers in it, because a laptop may come back. Ours will
            # not, and knocking on their doors would only make a recovery slower.
            spares[:] = [address for address in spares if address not in self.dead]
        # Now forget them, except for a worker that nobody has replaced yet.
        # One by one, because the coordinator may report the next death at this very moment.
        for address in list(self.dead):
            if address not in self.where.values():
                self.is_alive(address)
        while len(spares) < self.options.spares:
            address = self.cluster.start_spare()
            self.is_alive(address)
            spares.append(address)
            self.happened({"type": "spare", "address": address})

    def is_alive(self, address):
        """A new program may get the port of a dead one, and a dead laptop may come back."""
        if address in self.dead:
            self.dead.remove(address)

    def pull(self, stage):
        """Kill the worker that has this stage."""
        if self.cluster is None:
            raise Refused("The workers run on other computers. Pull the plug there.")
        if self.doing not in ("answering", CHECKING) or stage not in self.where:
            raise Refused("Ask a question first, then pull a plug while the answer comes out.")
        # Tell the pages first, so the mark lands right after the last word.
        self.happened({"type": "pulled", "stage": stage})
        self.cluster.kill(self.where[stage])

    def chat(self, number):
        """A chat for the page, without the long lists of tokens."""
        turns = self.diary.chat(number)
        for turn in turns:
            del turn["ids"]
            turn["tokens"] = len(turn["tokens"])
        return turns

    def forget(self, chat):
        """Delete a chat, unless somebody is about to write in it."""
        with self.lock:             # nobody can begin to write in it while we are here
            turns = self.diary.chat(chat)
            busy = self.doing and (chat == self.next_chat or any(
                turn["number"] in self.turns or turn["finished"] is None for turn in turns))
            if busy or not self.diary.forget(chat):
                raise Refused("This chat is being written right now. Stop it first, or wait a moment.")
        self.forget_words([turn["number"] for turn in turns])

    def forget_words(self, turns):
        """Take deleted turns out of our own memory too. A page that opens later reads the whole log."""
        self.answers = {question: answer for question, answer in self.answers.items()
                        if answer["turn"] not in turns}
        for place, event in enumerate(self.log):
            if event["type"] == "asked" and set(turns) & set(event["turns"]):
                hide = [number in turns for number in event["turns"]]
                event = {**event, "questions": ["" if gone else text for gone, text in zip(hide, event["questions"])],
                         "titles": [None if gone else text for gone, text in zip(hide, event["titles"])]}
                if "saved" in event:
                    event["saved"] = ["" if gone else text for gone, text in zip(hide, event["saved"])]
                self.log[place] = event
            elif event["type"] == "question" and event["turn"] in turns:
                self.log[place] = {**event, "text": None}
        self.take_out(lambda event: event["type"] == "token" and event["turn"] in turns)
        self.happened({"type": "deleted", "turns": turns})

    def set_method(self, method):
        if self.several and method not in METHODS_FOR_SEVERAL:
            raise Refused("This method only works with one question at a time.")
        self.in_background("changing the method", self.reconnect, method, self.several)

    def reconnect(self, method, several):
        """A writer keeps its method for life, so make a new one for the same workers."""
        self.happened({"type": "switching", "method": method, "several": several})
        if self.writer:         # there is none if this went wrong the last time
            self.connection = [self.where[stage] for stage in sorted(self.where)], self.writer.spares
            self.writer.close()
        self.writer = None      # every writer holds a big table of words, so first let go
        gc.collect()            # of the old one, or a small laptop runs out of memory
        self.method, self.several = method, several
        try:
            self.connect(*self.connection)
        except Exception:
            if self.cluster is None:
                raise           # the next question tries again
            # Too many workers died while nobody was connected to them. Begin with new ones.
            self.cluster.close()
            self.start_cluster()
            self.dead = []
            self.connect(self.cluster.workers, self.cluster.spares)


def name_of_model(folder):
    """What the menu says. The width of the layers tells which size of Qwen2.5 this is."""
    sizes = {896: "0.5B", 1536: "1.5B", 2048: "3B", 3584: "7B"}
    with suppress(OSError, ValueError):
        width = json.loads((Path(folder) / "config.json").read_text(encoding="utf-8")).get("hidden_size")
        return f"Qwen2.5 {sizes.get(width, '')}".strip()
    return "Qwen2.5"


def one_by_one(pieces):
    """One answer, in the form in which a Line hands out several: (which answer, piece of text)."""
    with closing(pieces):
        for piece in pieces:
            yield 0, piece


# ---- Web addresses

def why_refuse(headers):
    """Say why a request is turned away, or return None if it is fine.

    Any website you have open can make your browser send requests to 127.0.0.1. So the
    page a request comes from (Origin) has to be our own. The address it was sent to
    (Host) has to be a number or "localhost", because strangers can make the name of their
    website point at 127.0.0.1, and then the first check alone would let them in.
    """
    host = headers.get("host", "")
    try:
        name = urlsplit("//" + host).hostname
        if name != "localhost":
            ipaddress.ip_address(name)
    except ValueError:
        return "Open this page by its number, for example http://127.0.0.1:8000"
    if headers.get("origin", "http://" + host) != "http://" + host:
        return "Requests from other websites are not allowed."


def make_app(demo):
    app = FastAPI(title="Pull the Plug")
    app.mount("/fonts", StaticFiles(directory=HERE / "fonts"))
    app.mount("/static", StaticFiles(directory=HERE / "static"))

    @app.middleware("http")
    async def only_our_page(request, call_next):
        reason = why_refuse(request.headers)
        if reason:
            return JSONResponse({"problem": reason}, 403)
        reply = await call_next(request)
        reply.headers["Cache-Control"] = "no-cache"     # after an update, nobody sees an old page
        return reply

    @app.exception_handler(Refused)
    @app.exception_handler(NotPossible)
    async def not_now(request, problem):
        return JSONResponse({"problem": str(problem)}, 409)

    @app.get("/")
    def page():
        return FileResponse(HERE / "static" / "index.html")

    # Body(embed=True) means: expect {"question": "..."} and hand us only the text.
    @app.post("/ask")
    def ask(question: str = Body(embed=True), chat: int | None = Body(None, embed=True)):
        demo.ask([question], chat)

    @app.post("/task/{name}")
    def task(name: Literal["summarise", "translate", "rewrite", "notes"], details: dict[str, str] = Body()):
        try:
            prompt, title = TASKS[name](**details)
        except (TypeError, KeyError):
            raise Refused("This page is out of date. Reload it.") from None
        demo.ask([prompt], title=title)

    @app.post("/stop")
    def stop():
        demo.stop()

    @app.post("/check/{turn}")
    def check(turn: int):
        demo.check(turn)

    @app.post("/finish/{turn}")
    def finish(turn: int):
        demo.finish_later(turn)

    @app.post("/ask-many")
    def ask_many(questions: list[str] = Body(embed=True, min_length=2, max_length=4)):
        demo.ask(questions)

    @app.post("/kill/{stage}")
    def kill(stage: int):
        demo.pull(stage)

    @app.post("/method")
    def method(method: Literal["follow", "auto", "replay", "spare", "restart"] = Body(embed=True)):
        demo.set_method(method)

    @app.get("/chats")
    def chats():
        return demo.diary.chats()

    @app.get("/chats/{number}")
    def chat(number: int):
        return demo.chat(number)

    @app.delete("/chats/{number}")
    def forget(number: int):
        demo.forget(number)

    @app.get("/results")
    def measured():
        return results()

    @app.websocket("/live")
    async def live(browser: WebSocket):
        if why_refuse(browser.headers):
            await browser.close(code=1008)      # 1008 means "not allowed"
        else:
            await browser.accept()
            await read_along(browser, demo)

    return app


async def read_along(browser, demo):
    """Send the log so far and then everything new, until the page is closed."""
    sent = 0
    with suppress(WebSocketDisconnect):     # this is how we notice that it was closed
        while True:
            events = demo.log[sent:]
            new = len(events)
            if sent == 0:       # the words of older answers are in the diary, so leave them out
                events = [each for each in events if each["type"] != "token" or each["turn"] in demo.turns]
            events = [each for each in events if each is not GONE]
            sent += new
            if events:
                # Our clock goes along. The page has to know how long ago something was,
                # and the clock of a phone may be wrong.
                await browser.send_json({"events": events, "now": time.time()})
            # Rest a moment. The page never says anything, but listening while we rest
            # means that we hear it leave.
            with suppress(TimeoutError):
                await asyncio.wait_for(browser.receive_text(), timeout=0.05)


# ---- Starting from the command line

def addresses(text):
    """Turn "192.168.1.7:9102,192.168.1.8:9102" into a list of (host, port)."""
    pairs = [each.strip().rsplit(":", 1) for each in text.split(",")]
    return [(host, int(port)) for host, port in pairs]


def read_options(arguments=None):
    parser = argparse.ArgumentParser(description="Pull the Plug: the live page")
    parser.add_argument("--model", default="model", help="the folder with the model")
    parser.add_argument("--host", default="127.0.0.1", help="0.0.0.0 lets phones on your network in")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--open", action="store_true", help="open the page, on the next port if this one is taken")
    parser.add_argument("--stages", type=int, default=3, help="how many workers share the model")
    parser.add_argument("--spares", type=int, default=1, help="how many workers wait")
    parser.add_argument("--workers", type=addresses, default=[], help="host:port,host:port in layer order")
    parser.add_argument("--spare-addresses", type=addresses, default=[], help="host:port,host:port")
    parser.add_argument("--diary", default=HERE.parent / "diary.db", help="the file that keeps all answers")
    return parser.parse_args(arguments)


def port_is_taken(port):
    with suppress(OSError):
        socket.create_connection(("127.0.0.1", port), timeout=0.5).close()
        return True
    return False


def is_our_page(port):
    with suppress(OSError, HTTPException):     # some other program, and perhaps not even a web page
        with urllib.request.urlopen(f"http://127.0.0.1:{port}", timeout=2) as page:
            return b"<title>Pull the Plug" in page.read()
    return False


def find_port(port):
    """The first port that nobody uses. Returns it, and whether our own app is running there already."""
    while port_is_taken(port):
        if is_our_page(port):
            return port, True
        port += 1
    return port, False


def worth_printing(record):
    """When a browser tab is closed, Python on Windows prints a long error about it. Nothing is wrong then."""
    return not (record.exc_info and isinstance(record.exc_info[1], ConnectionResetError))


def main():
    options = read_options()
    logging.getLogger("asyncio").addFilter(worth_printing)
    if options.open:
        options.port, running = find_port(options.port)
        # The page shows by itself that the model is still loading, so 2 seconds are enough.
        opening = threading.Timer(0 if running else 2, webbrowser.open, [f"http://127.0.0.1:{options.port}"])
        opening.start()
        if running:
            return print("The app is open already, in another window.")
    if port_is_taken(options.port):
        sys.exit(f"Something already uses port {options.port}. Try --port {options.port + 1}")
    demo = Demo(options)
    demo.start()
    print(f"Open http://127.0.0.1:{options.port} in a browser. Press Ctrl+C here to stop.", flush=True)
    if options.workers and not options.spare_addresses:
        print("WARNING: there is no spare. If one worker stops, the answer breaks off. "
              "See --spare-addresses.", flush=True)
    if options.host != "127.0.0.1":
        print("On a phone, use this computer's own address instead of 127.0.0.1.\nWARNING: "
              "there is no password. Anyone on this network can ask and pull plugs.", flush=True)
    try:
        uvicorn.run(make_app(demo), host=options.host, port=options.port,
                    log_level="warning", timeout_graceful_shutdown=2)
    finally:
        demo.close()                # whatever happened, leave no worker running


if __name__ == "__main__":
    main()
