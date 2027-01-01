"""The live page: one answer, a few workers, and a plug to pull.

    page  -- POST /ask, /kill/1, /method -->  Demo  -->  Coordinator or Line
    page  <-- the log, over a WebSocket ----  Demo  <--  Coordinator or Line (on_event)

A Coordinator writes one answer, a Line writes several at once. Each needs the workers
for itself, so only one of them is connected at any time. It is called the "writer" here.

Everything that happens is written in one log, and every open page reads along. A phone
that joins halfway through an answer reads the log from the start and catches up. A
replacement worker does the same with its own log, see plug/recover.py.

The answers are also saved in a database, the diary. If this program is killed in the
middle of an answer, it finishes that answer the next time it starts.

Run it from the project folder:   python -m web.server --model model
"""
import argparse
import asyncio
import gc
import ipaddress
import logging
import socket
import sys
import threading
import time
from contextlib import suppress
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

import psutil
import uvicorn
from fastapi import Body, FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from plug.diary import Diary

HERE = Path(__file__).parent
LONGEST_ANSWER = 1000       # tokens. Most answers end by themselves much earlier
METHODS_FOR_SEVERAL = ("follow", "auto", "replay")      # what a Line can do


class Refused(Exception):
    """This cannot be done right now. The page shows the text to the person who asked."""


class Demo:
    """Owns the workers, does what the page asks, and writes down what happens."""

    def __init__(self, options):
        self.options = options
        self.diary = Diary(options.diary)
        self.cluster = None         # stays None if the workers are on other laptops
        self.writer = None          # a Coordinator or a Line
        self.several = False        # True while the writer is a Line
        self.method = "follow"
        self.log = []               # every event since the start. Only ever gets longer.
        self.doing = None           # what in_background() is busy with
        self.lock = threading.Lock()
        self.where = {}             # stage -> address of the worker that has it now
        self.dead = []              # addresses of workers that died, see replace_spares()
        self.recoveries = 0         # during the present answer
        self.answers = {}           # question -> what we know about its answer, see compare()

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
        self.log.append({"time": time.time(), **event})

    # ---- Starting and stopping

    def start(self):
        away = self.options.workers         # workers on other laptops, if there are any
        workers = len(away) or self.options.stages
        spares = len(self.options.spare_addresses) if away else self.options.spares
        self.happened({"type": "loading", "workers": workers, "spares": spares,
                       "can_pull": not away, "longest": LONGEST_ANSWER})
        cut_off = self.find_cut_off()
        if cut_off:                         # show the old words now, loading takes a while
            self.happened({"type": "asked", "questions": [each["question"] for each in cut_off],
                           "saved": [each["words"] for each in cut_off]})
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
        """The answers that were being written when this program was killed, if there are any."""
        started = {each["number"]: each["started"] for each in self.diary.history()}
        cut_off = []
        for entry in self.diary.unfinished():
            # Questions that were asked together were written down within the same second.
            age = max(started.values()) - started.get(entry["number"], 0)
            if entry["question"] and age < 1:
                cut_off.append(entry)
            else:
                self.diary.finish(entry["number"])      # too old, nobody waits for it any more
        return cut_off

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

    def in_background(self, doing, job, *details):
        """Run a slow job in its own thread. There is never more than one."""
        with self.lock:
            if self.doing:
                raise Refused(f"Still {self.doing}. Try again in a moment.")
            self.doing = doing

        def work():
            try:
                job(*details)
            except Exception as problem:
                self.happened({"type": "error", "text": str(problem)})
            if self.writer:             # if the start went wrong, we stay busy for ever
                self.doing = None
                self.happened({"type": "free"})

        threading.Thread(target=work, daemon=True).start()

    # ---- What the page can ask for

    def ask(self, questions):
        questions = [question.strip() for question in questions]
        if not all(questions):
            raise Refused("Type a question first.")
        self.in_background("connecting", self.answer, questions)

    def answer(self, questions):
        self.happened({"type": "asked", "questions": questions})
        several = len(questions) > 1
        if several != self.several:
            allowed = not several or self.method in METHODS_FOR_SEVERAL
            self.reconnect(self.method if allowed else "follow", several)
        if several:
            pieces = self.writer.ask_many(questions, max_new=LONGEST_ANSWER)
        else:
            pieces = ((0, piece) for piece in self.writer.ask(questions[0], max_new=LONGEST_ANSWER))
        self.write(questions, [""] * len(questions), pieces, recoveries=0)

    def resume(self, entries):
        """Finish the answers that find_cut_off() found."""
        if self.several:
            pieces = self.writer.resume_many(entries)
        else:
            pieces = ((0, piece) for piece in self.writer.resume(entries[0]))
        # The crash was an interruption too, so it counts as one recovery.
        self.write([each["question"] for each in entries], [each["words"] for each in entries],
                   pieces, recoveries=1)

    def write(self, questions, answers, pieces, recoveries):
        """Let the writer finish all answers. The page gets every word from a "token" event."""
        self.recoveries = recoveries
        self.doing = "answering"
        for talk, piece in pieces:
            answers[talk] += piece
        for talk, question in enumerate(questions):
            self.compare(talk, question, answers[talk], alone=len(questions) == 1)
        self.doing = "starting a new spare"
        self.replace_spares()

    def compare(self, talk, question, words, alone):
        """The same question must always give the same words, plug pulled or not, asked alone
        or together with others. Check it."""
        earlier = self.answers.get(question)
        if earlier:
            self.happened({"type": "compared", "talk": talk, "same": words == earlier["words"],
                           "earlier_recoveries": earlier["recoveries"],
                           "earlier_alone": earlier["alone"]})
        # An answer that nobody interrupted is the best one to compare with, so keep it.
        if not earlier or (earlier["recoveries"] and not self.recoveries):
            self.answers[question] = {"words": words, "recoveries": self.recoveries, "alone": alone}

    def replace_spares(self):
        """Start new spares for the ones that were used up, so the next demo has them too."""
        if self.cluster is None:
            return                  # we cannot start programs on other laptops
        spares = self.writer.spares
        with self.writer.lock:              # its own threads use this list as well
            # The writer keeps dead workers in it, because a laptop may come back. Ours will
            # not, and knocking on their doors would only make a recovery slower.
            spares[:] = [address for address in spares if address not in self.dead]
        # Now forget them, except for a worker that nobody has replaced yet.
        self.dead = [address for address in self.dead if address in self.where.values()]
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
        if self.doing != "answering" or stage not in self.where:
            raise Refused("Ask a question first, then pull a plug while the answer comes out.")
        # Tell the pages first, so the mark lands right after the last word.
        self.happened({"type": "pulled", "stage": stage})
        self.cluster.kill(self.where[stage])

    def set_method(self, method):
        if self.several and method not in METHODS_FOR_SEVERAL:
            raise Refused("This method only works with one question at a time.")
        self.in_background("changing the method", self.reconnect, method, self.several)

    def reconnect(self, method, several):
        """A writer keeps its method for life, so make a new one for the same workers."""
        self.happened({"type": "switching", "method": method, "several": several})
        workers = [self.where[stage] for stage in sorted(self.where)]
        spares = self.writer.spares
        self.writer.close()
        self.writer = None      # every writer holds a big table of words, so first let go
        gc.collect()            # of the old one, or a small laptop runs out of memory
        self.method, self.several = method, several
        self.connect(workers, spares)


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

    @app.middleware("http")
    async def only_our_page(request, call_next):
        reason = why_refuse(request.headers)
        return JSONResponse({"problem": reason}, 403) if reason else await call_next(request)

    @app.exception_handler(Refused)
    async def not_now(request, problem):
        return JSONResponse({"problem": str(problem)}, 409)

    @app.get("/")
    def page():
        return FileResponse(HERE / "index.html", headers={"Cache-Control": "no-cache"})

    # Body(embed=True) means: expect {"question": "..."} and hand us only the text.
    @app.post("/ask")
    def ask(question: str = Body(embed=True)):
        demo.ask([question])

    @app.post("/ask-many")
    def ask_many(questions: list[str] = Body(embed=True, min_length=2, max_length=4)):
        demo.ask(questions)

    @app.post("/kill/{stage}")
    def kill(stage: int):
        demo.pull(stage)

    @app.post("/method")
    def method(method: Literal["follow", "auto", "replay", "spare", "restart"] = Body(embed=True)):
        demo.set_method(method)

    @app.get("/history")
    def history():
        return demo.diary.history()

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
            if events:
                # Our clock goes along. The page has to know how long ago something was,
                # and the clock of a phone may be wrong.
                await browser.send_json({"events": events, "now": time.time()})
                sent += len(events)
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


def worth_printing(record):
    """When a browser tab is closed, Python on Windows prints a long error about it. Nothing is wrong then."""
    return not (record.exc_info and isinstance(record.exc_info[1], ConnectionResetError))


def main():
    options = read_options()
    logging.getLogger("asyncio").addFilter(worth_printing)
    if port_is_taken(options.port):
        sys.exit(f"Something already uses port {options.port}. Try --port {options.port + 1}")
    demo = Demo(options)
    demo.start()
    print(f"Open http://127.0.0.1:{options.port} in a browser. Press Ctrl+C here to stop.", flush=True)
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
