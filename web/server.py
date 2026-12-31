"""The live page: one answer, a few workers, and a plug to pull.

    page  -- POST /ask, /kill/1, /method -->  Demo  -->  Coordinator
    page  <-- the log, over a WebSocket ----  Demo  <--  Coordinator (on_event)

Everything that happens is written in one log, and every open page reads along. A phone
that joins halfway through an answer reads the log from the start and catches up. A
replacement worker does the same with its own log, see plug/recover.py.

Run it from the project folder:   python -m web.server --model model
"""
import argparse
import asyncio
import ipaddress
import threading
import time
from contextlib import suppress
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

import uvicorn
from fastapi import Body, FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

HERE = Path(__file__).parent
LONGEST_ANSWER = 128        # tokens: long enough to pull a plug, short enough for a demo


class Refused(Exception):
    """This cannot be done right now. The page shows the text to the person who asked."""


class Demo:
    """Owns the workers, does what the page asks, and writes down what happens."""

    def __init__(self, options):
        self.options = options
        self.cluster = None         # stays None if the workers are on other laptops
        self.coordinator = None
        self.log = []               # every event since the start. Only ever gets longer.
        self.doing = None           # what in_background() is busy with
        self.lock = threading.Lock()
        self.where = {}             # stage -> address of the worker that has it now
        self.dead = []              # workers that died since the last replace_spares()
        self.recoveries = 0         # during the present answer
        self.answers = {}           # question -> (words, recoveries), see compare()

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
        self.log.append({"time": time.time(), **event})

    # ---- Starting and stopping

    def start(self):
        away = self.options.workers         # workers on other laptops, if there are any
        workers = len(away) or self.options.stages
        spares = len(self.options.spare_addresses) if away else self.options.spares
        self.happened({"type": "loading", "workers": workers, "spares": spares,
                       "can_pull": not away, "longest": LONGEST_ANSWER})
        self.in_background("loading the model", self.load)

    def load(self):
        workers, spares = self.options.workers, self.options.spare_addresses
        if not workers:
            self.start_cluster()
            workers, spares = self.cluster.workers, self.cluster.spares
        self.connect(workers, spares, "replay")

    def start_cluster(self):
        # Imported here and not at the top: PyTorch takes seconds, and the page should not wait.
        from plug.local import LocalCluster
        self.cluster = LocalCluster(self.options.model, self.options.stages, self.options.spares)

    def connect(self, workers, spares, method):
        from plug.coordinator import Coordinator
        self.coordinator = Coordinator(
            self.options.model, workers, spares, method, on_event=self.happened,
            start_local=self.cluster.start_worker if self.cluster else None)

    def close(self):
        if self.coordinator:
            self.coordinator.close()
        if self.cluster:
            self.cluster.close()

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
            if self.coordinator:        # if the start went wrong, we stay busy for ever
                self.doing = None
                self.happened({"type": "free"})

        threading.Thread(target=work, daemon=True).start()

    # ---- What the page can ask for

    def ask(self, question):
        if not question.strip():
            raise Refused("Type a question first.")
        self.in_background("answering", self.answer, question.strip())

    def answer(self, question):
        self.recoveries = 0
        # The page gets every word from a "token" event. Here we only need them all.
        words = "".join(self.coordinator.ask(question, max_new=LONGEST_ANSWER))
        self.compare(question, words)
        self.doing = "starting a new spare"
        self.replace_spares()

    def compare(self, question, words):
        """The same question must always give the same words, plug pulled or not. Check it."""
        earlier, recoveries = self.answers.get(question, (None, None))
        if earlier is not None:
            self.happened({"type": "compared", "same": words == earlier,
                           "earlier_recoveries": recoveries})
        # An answer that nobody interrupted is the best one to compare with.
        if earlier is None or self.recoveries == 0:
            self.answers[question] = (words, self.recoveries)

    def replace_spares(self):
        """Start new spares for the ones that were used up, so the next demo has them too."""
        if self.cluster is None:
            return                  # we cannot start programs on other laptops
        spares = self.coordinator.spares
        # The coordinator keeps dead workers in the list, because a laptop may come back.
        # Ours will not, and knocking on their doors would only make a recovery slower.
        spares[:] = [address for address in spares if address not in self.dead]
        self.dead.clear()
        while len(spares) < self.options.spares:
            address = self.cluster.start_spare()
            spares.append(address)
            self.happened({"type": "spare", "address": address})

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
        self.in_background("changing the method", self.reconnect, method)

    def reconnect(self, method):
        """A coordinator keeps its method for life, so make a new one for the same workers."""
        self.happened({"type": "switching", "method": method})
        workers = [self.where[stage] for stage in sorted(self.where)]
        spares = self.coordinator.spares
        self.coordinator.close()
        self.connect(workers, spares, method)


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
        demo.ask(question)

    @app.post("/kill/{stage}")
    def kill(stage: int):
        demo.pull(stage)

    @app.post("/method")
    def method(method: Literal["replay", "spare", "restart"] = Body(embed=True)):
        demo.set_method(method)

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
    return parser.parse_args(arguments)


def main():
    options = read_options()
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
