"""Use a running dashboard the way a person would, but without a browser.

    python -m web.server            (or double-click start.bat)
    python tests/try_dashboard.py

It asks a question, pulls the plug of worker 2 in the middle of the answer,
asks the same question again, and checks that the words are the same. It is
not part of the normal tests, because it needs the real model.
"""

import json
import sys
import time
import urllib.request

from websockets.sync.client import connect

HOME = "127.0.0.1:8000"
QUESTION = "Explain in a few sentences why the sky is blue."


def wait_for_page(minutes=20):
    """Setting up the libraries and downloading the model takes a while the first time."""
    until = time.time() + 60 * minutes
    while time.time() < until:
        try:
            return urllib.request.urlopen(f"http://{HOME}/", timeout=2).read()
        except OSError:
            time.sleep(1)
    sys.exit(f"no page at http://{HOME} after {minutes} minutes")


def post(address, **details):
    request = urllib.request.Request(f"http://{HOME}{address}", json.dumps(details).encode(),
                                     {"Content-Type": "application/json"}, method="POST")
    urllib.request.urlopen(request, timeout=10).read()


def next_event(line, *kinds, minutes=5):
    """Read events until one of these kinds arrives."""
    until = time.time() + 60 * minutes
    while time.time() < until:
        event = json.loads(line.recv(timeout=60 * minutes))
        if event["type"] == "error":
            sys.exit(f"the dashboard reported a problem: {event['text']}")
        if event["type"] in kinds:
            return event
    sys.exit(f"waited {minutes} minutes for {kinds}")


def main():
    assert b"Pull the Plug" in wait_for_page()
    print("the page is there")
    with connect(f"ws://{HOME}/live") as line:
        next_event(line, "free")
        print("the model is loaded")

        post("/ask", question=QUESTION)
        while next_event(line, "token")["n"] < 10:
            pass
        post("/kill/1")
        print("pulled the plug of worker 2")
        recovered = next_event(line, "recovered")
        print(f"recovered, the pause was {recovered['seconds']['total']:.2f} s")
        next_event(line, "done")
        next_event(line, "free")

        post("/ask", question=QUESTION)
        assert next_event(line, "compared")["same"], "the second answer has other words"
        print("asked again without pulling anything: the same words")


if __name__ == "__main__":
    main()
