"""Start, kill, freeze and wake worker programs on this laptop.

This gives us a whole "network" on one machine, and a plug to pull:

    with LocalCluster("model") as cluster:
        cluster.kill(cluster.workers[1])

Every worker started here is stopped when the `with` block ends, whatever
happened inside it.
"""

import os
import queue
import subprocess
import sys
import threading
from contextlib import suppress
from pathlib import Path

import psutil

from plug.loader import load_config

PROJECT = Path(__file__).resolve().parent.parent
HOST = "127.0.0.1"  # this address always means "this same computer"
READY_WITHIN = 180  # seconds. A big model on a slow disk needs a while, but not for ever.


class LocalCluster:
    def __init__(self, model_path, stages=3, spares=1, threads=None):
        self.model_path = Path(model_path).resolve()
        self.threads = threads
        self.programs = []    # every program we started, so we can stop them all
        self.by_address = {}  # (host, port) -> program
        self.families = {}    # (host, port) -> its processes, see family() below
        self.closed = False
        self.lock = threading.Lock()
        ranges = share_out(load_config(model_path).num_hidden_layers, stages)
        try:
            # Start them all first and wait after that, so they load side by side.
            workers = [self._launch("--layers", f"{first}-{last}") for first, last in ranges]
            idle = [self._launch("--idle") for _ in range(spares)]
            self.workers = [self._wait_until_ready(program) for program in workers]
            self.spares = [self._wait_until_ready(program) for program in idle]
        except BaseException:
            self.close()  # `with` only cleans up if we get to the end of __init__
            raise

    def start_worker(self, first, last):
        """Start one more worker and return its address."""
        return self._wait_until_ready(self._launch("--layers", f"{first}-{last}"))

    def start_spare(self):
        """Start one more idle worker and return its address."""
        return self._wait_until_ready(self._launch("--idle"))

    def kill(self, address):
        """Pull the plug: the program is gone at once and its connections close."""
        for process in self.families[tuple(address)]:
            stop(process)

    def freeze(self, address):
        """Silent, but not gone: its connections stay open. A sleeping laptop looks like this."""
        for process in self.families[tuple(address)]:
            with suppress(psutil.NoSuchProcess):
                process.suspend()

    def wake(self, address):
        for process in self.families[tuple(address)]:
            with suppress(psutil.NoSuchProcess):
                process.resume()

    def close(self):
        with self.lock:
            self.closed = True
            for program in self.programs:
                for process in family(program):
                    stop(process)
                program.wait()

    def __enter__(self):
        return self

    def __exit__(self, *problem):
        self.close()

    def _launch(self, *options):
        command = [sys.executable, "-m", "plug.worker", "--model", str(self.model_path)]
        command += [*options, "--host", HOST, "--port", "0"]
        # If this program crashes, nobody calls close(). The workers then stop by themselves.
        command += ["--parent", str(os.getpid())]
        settings = dict(os.environ)
        if self.threads:
            command += ["--threads", str(self.threads)]
            settings["OMP_NUM_THREADS"] = str(self.threads)  # PyTorch reads this when it starts
        with self.lock:
            if self.closed:
                raise RuntimeError("the cluster is closed")
            # cwd is what lets "-m plug.worker" work, whatever folder we were started from.
            program = subprocess.Popen(
                command, cwd=PROJECT, env=settings, text=True,
                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
            )
            self.programs.append(program)
        return program

    def _wait_until_ready(self, program):
        """The worker prints "ready PORT". If it stops first, we read an empty line.

        On Windows, reading from a pipe has no time limit. So a thread reads, and we wait for the thread.
        """
        first_line = queue.Queue()

        def read():
            first_line.put(program.stdout.readline())
            # Keep reading. If nobody did, a worker that prints a lot would get stuck on a full pipe.
            program.stdout.read()

        threading.Thread(target=read, daemon=True).start()
        try:
            words = first_line.get(timeout=READY_WITHIN).split()
        except queue.Empty:
            for process in family(program):
                stop(process)
            program.wait()
            raise RuntimeError(f"a worker was not ready after {READY_WITHIN} seconds, so it was stopped") from None
        if len(words) != 2 or words[0] != "ready":
            raise RuntimeError("a worker stopped before it was ready, its error message is above")
        address = (HOST, int(words[1]))
        self.by_address[address] = program
        # Looking for child programs is slow on Windows, so we do it now and not when we pull the plug.
        self.families[address] = family(program)
        return address


def family(program):
    """The program and any programs it started, as psutil processes. Empty if it is already gone.

    In a virtual environment on Windows, python.exe is only a small launcher
    that starts the real Python. Freezing just the launcher would do nothing.
    """
    if program.poll() is not None:
        return []  # its process ID may already belong to somebody else
    try:
        parent = psutil.Process(program.pid)
        return [*parent.children(recursive=True), parent]
    except psutil.NoSuchProcess:
        return []


def stop(process):
    try:
        process.kill()
    except psutil.NoSuchProcess:
        pass  # somebody was faster, and that is fine


def share_out(layers, stages):
    """Split the layers as evenly as possible: 24 layers over 3 stages is 0-7, 8-15 and 16-23."""
    if not 1 <= stages <= layers:
        raise ValueError(f"can't split {layers} layers over {stages} stages")
    borders = [layers * stage // stages for stage in range(stages + 1)]
    return [(borders[stage], borders[stage + 1] - 1) for stage in range(stages)]
