"""One worker program: it owns a shard and answers messages about it.

    python -m plug.worker --model model --layers 8-15 --port 9102
    python -m plug.worker --model model --idle --port 9104

It prints "ready PORT" as soon as it can be reached. A worker never decides
anything and never speaks first. The coordinator asks, the worker answers.

Every connection gets its own thread. The coordinator opens two: one for work
and one for the heartbeat. So "are you there?" is answered even while the
layers are busy with a long job on the other connection.
"""

import argparse
import socket
import threading
import time

import psutil
import torch

from plug.loader import fingerprint, layer_numbers, load_config
from plug.shard import Shard
from plug.wire import receive, send, send_at_once


class Refused(Exception):
    """We won't do this, and the text says why."""


class Worker:
    def __init__(self, model_path, layers=None, threads=None):
        self.model_path = model_path
        self.threads = threads  # processor cores to use, or None for all
        self.shard = Shard(model_path, *layers) if layers else None
        self.model = fingerprint(model_path)
        self.run_number = 0
        self.owner = None        # which coordinator we work for
        self.working_since = {}  # thread -> when it began with its message
        # Two connections could ask for work at the same moment. The lock
        # makes the second one wait, so the memory never gets mixed up.
        self.lock = threading.Lock()
        self.jobs = {
            "hello": self.hello, "ping": self.ping, "load": self.load, "start": self.start,
            "run": self.run, "memory": self.memory, "forget": self.forget,
        }

    def answer(self, header, grid):
        """Do what one message asks and return the answers, a list of (header, grid)."""
        try:
            job = self.jobs.get(header["type"])
            if job is None:
                raise Refused(f"unknown message type {header['type']!r}")
            return job(header, grid)
        except Exception as problem:
            # Whatever went wrong, tell the coordinator and stay alive.
            return [({"type": "error", "reason": f"{type(problem).__name__}: {problem}"}, None)]

    # hello and ping don't take the lock, so they are answered at once, even during a long job.

    def ping(self, header, grid):
        """Besides "I am here", say for how many seconds we have been working. None means we are idle."""
        began = list(self.working_since.values())
        busy = time.perf_counter() - min(began) if began else None
        return [({"type": "pong", "n": header.get("n"), "busy": busy}, None)]

    def hello(self, header, grid):
        shard = self.shard
        layers = [shard.first, shard.last] if shard else None
        seen = shard.seen if shard else 0
        return [({"type": "ready", "layers": layers, "seen": seen, "run": self.run_number, "model": self.model}, None)]

    def load(self, header, grid):
        first, last = header["layers"]
        layer_numbers(load_config(self.model_path), first, last)  # fails before we drop what we have
        began = time.perf_counter()
        with self.lock:
            self.shard = None  # let go of the old layers first, or we need room for both
            self.shard = Shard(self.model_path, first, last)
        return [({"type": "loaded", "seconds": time.perf_counter() - began}, None)]

    # From here on, a message can carry "talk", the number of its conversation.

    def start(self, header, grid):
        return self.empty_memory(header, "started")

    def forget(self, header, grid):
        return self.empty_memory(header, "forgotten")

    def empty_memory(self, header, answer):
        with self.lock:
            self.check_sender(header)
            if header.get("owner") != self.owner:
                self.owner = header.get("owner")
                self.shard.memories.clear()  # all of it belonged to the other one
            self.run_number = header["run"]
            self.shard.reset(header.get("talk", 0))
        return [({"type": answer}, None)]

    def run(self, header, grid):
        began = time.perf_counter()
        talk, position = header.get("talk", 0), header["position"]
        with self.lock:
            self.check_sender(header)
            self.check_position(header)
            width = self.shard.config.hidden_size
            if grid is None or grid.dim() != 3 or grid.shape[0] != 1 or grid.shape[1] == 0 or grid.shape[2] != width:
                raise Refused(f"expected a grid of shape [1, tokens, {width}]")
            self.run_number = header["run"]
            output = self.shard.run(grid, talk)
            if not header.get("want_output", True):
                output = None  # a warm spare only reads to fill its memory
            about = {"run": header["run"], "position": position}
            seconds = time.perf_counter() - began
            answers = [({"type": "result", "seconds": seconds, **about}, output)]
            if header.get("want_memory"):
                answers.append(({"type": "memory", **about}, self.shard.memory_since(position, talk)))
        return answers

    def memory(self, header, grid):
        talk = header.get("talk", 0)
        with self.lock:
            self.check_sender(header)
            self.check_position(header)
            if grid is None or grid.dim() != 5 or list(grid.shape) != self.shard.memory_shape(grid.shape[3]):
                raise Refused("this memory does not fit my layers")
            self.run_number = header["run"]
            self.shard.add_memory(grid, talk)
            return [({"type": "stored", "seen": self.shard.seen_by(talk)}, None)]

    def check_sender(self, header):
        """Is this message from now, and meant for the layers we hold?

        A worker that was frozen wakes up with old messages still waiting for
        it. By then the coordinator may be using it for something else.
        """
        if self.shard is None:
            raise Refused("I hold no layers yet")
        if header["run"] < self.run_number:
            raise Refused(f"run {header['run']} is over, this is run {self.run_number}")
        # Another coordinator can only take us over with `start`, because that
        # empties the memory. Anything else would go on with a stranger's words.
        taking_over = header["type"] == "start" and header["run"] > self.run_number
        if header.get("owner") != self.owner and not taking_over:
            raise Refused("I work for another coordinator")
        mine = [self.shard.first, self.shard.last]
        if header.get("layers", mine) != mine:
            raise Refused(f"this is for layers {header['layers']}, but I hold {mine}")

    def check_position(self, header):
        """The new tokens must follow directly after the ones in memory."""
        seen = self.shard.seen_by(header.get("talk", 0))
        if header["position"] != seen:
            raise Refused(f"position {header['position']} does not fit, I have seen {seen} tokens")


def serve(worker, sock):
    """Answer one connection until the other side hangs up."""
    if worker.threads:
        torch.set_num_threads(worker.threads)  # this only counts for the thread that calls it
    me = threading.get_ident()
    with sock:
        try:
            send_at_once(sock)
            while True:
                sock.recv(1, socket.MSG_PEEK)  # sleep until a message begins, without taking it
                # A big message can take seconds to arrive. That is work too.
                worker.working_since[me] = time.perf_counter()
                header, grid = receive(sock)
                if header["type"] == "ping":
                    del worker.working_since[me]  # answering pings is not
                for answer in worker.answer(header, grid):
                    send(sock, *answer)
                worker.working_since.pop(me, None)
        except OSError:
            pass  # nothing to clean up: the coordinator will connect again if it needs us
        finally:
            worker.working_since.pop(me, None)


def listen(worker, host, port, parent=None):
    """Accept connections for ever, or until the program `parent` is gone."""
    with socket.create_server((host, port)) as server:
        # Wake up twice a second. We need that to look at `parent`, and on
        # Windows, Ctrl+C can't interrupt a wait that has no time limit.
        server.settimeout(0.5)
        print("ready", server.getsockname()[1], flush=True)
        while parent is None or parent.is_running():
            try:
                sock, _ = server.accept()
            except OSError:
                continue  # nobody called, or somebody did and hung up again before we answered
            threading.Thread(target=serve, args=(worker, sock), daemon=True).start()


def parse_layers(text):
    """'8-15' becomes (8, 15)."""
    first, last = text.split("-")
    return int(first), int(last)


def main():
    parser = argparse.ArgumentParser(description="Run some layers of the model and answer the coordinator.")
    parser.add_argument("--model", default="model", help="folder with the model files")
    what = parser.add_mutually_exclusive_group(required=True)
    what.add_argument("--layers", type=parse_layers, help="first and last layer, for example 8-15")
    what.add_argument("--idle", action="store_true", help="be a spare that holds no layers yet")
    parser.add_argument("--port", type=int, default=0, help="0 picks a free port")
    parser.add_argument("--host", default="127.0.0.1", help="use 0.0.0.0 to be reachable from other laptops")
    parser.add_argument("--threads", type=int, help="processor cores to use")
    parser.add_argument("--parent", type=int, help="stop when the program with this process ID is gone")
    options = parser.parse_args()

    parent = psutil.Process(options.parent) if options.parent else None
    try:
        listen(Worker(options.model, options.layers, options.threads), options.host, options.port, parent)
    except KeyboardInterrupt:
        pass  # Ctrl+C is the normal way to stop a worker


if __name__ == "__main__":
    main()
