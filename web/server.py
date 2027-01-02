"""The app in the browser: the web addresses, and starting from the command line.

What happens behind the addresses is in web/demo.py.

Run it from the project folder:   python -m web.server --model model
"""
import argparse
import asyncio
import ipaddress
import logging
import socket
import sys
import threading
import time
import urllib.request
import webbrowser
from contextlib import suppress
from http.client import HTTPException
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

import uvicorn
from fastapi import Body, FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from web.demo import GONE, Demo, Refused
from web.results import results
from web.tasks import TASKS, NotPossible

HERE = Path(__file__).parent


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

    @app.get("/pulls")
    def pulls():
        return demo.diary.pulls()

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
    parser.add_argument("--spares", type=int, default=1, help="how many workers wait. With 3, every worker has its own")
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
