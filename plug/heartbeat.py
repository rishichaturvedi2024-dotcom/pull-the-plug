"""Notice when a worker dies, and never get stuck waiting for one that did.

A worker can die in two ways. If the program stops, the system closes its
connections and we notice at once. But if the laptop goes to sleep or loses
its Wi-Fi, nothing arrives at all: no answer, but no goodbye either. That
looks exactly like a worker that is just busy.

So we ask "are you there?" a few times per second, on a connection of its own.
A busy worker still answers. After `patience` seconds without an answer, we
declare it dead.
"""

import select
import threading
import time

from plug.wire import Closed, connect, receive, send


class Heartbeat:
    def __init__(self, address, every=0.2, patience=1.0, on_beat=None):
        self.address = address
        self.every = every
        self.patience = patience
        self.on_beat = on_beat
        self.on_dead = None
        self.reason = None  # becomes "closed" or "silent"
        self.stopped = False
        self.asked = time.perf_counter()
        self.lock = threading.Lock()
        threading.Thread(target=self._watch, daemon=True).start()

    def alive(self):
        return self.reason is None

    def stop(self):
        """Stop asking. The thread ends by itself a moment later."""
        self.stopped = True

    def report_to(self, on_beat, on_dead):
        """Call on_beat(ms) after each answer, and on_dead(reason) once, when the worker dies."""
        with self.lock:
            self.on_beat, self.on_dead = on_beat, on_dead
            if self.reason:
                on_dead(self.reason)  # it died before anybody was listening

    def declare_dead(self, reason):
        """The first one to notice calls this: our own thread, or the work connection."""
        with self.lock:
            if self.reason or self.stopped:
                return
            self.reason = reason
            if self.on_dead:
                self.on_dead(reason)

    def _watch(self):
        try:
            with connect(self.address, timeout=self.patience) as sock:
                number = 0
                while not self.stopped:
                    number += 1
                    self._ask(sock, number)
                    # Rest until the next question. A worker never speaks
                    # first, so if something arrives now it is the goodbye.
                    something_arrived, _, _ = select.select([sock], [], [], self.every)
                    if something_arrived:
                        raise Closed("the worker hung up")
        except Closed:
            self.declare_dead("closed" if self._patient() else "silent")

    def _ask(self, sock, number):
        self.asked = time.perf_counter()
        send(sock, {"type": "ping", "n": number}, alive=self._patient)
        receive(sock, alive=self._patient)
        if self.on_beat and not self.stopped:
            self.on_beat(1000 * (time.perf_counter() - self.asked))

    def _patient(self):
        return time.perf_counter() - self.asked < self.patience and not self.stopped


class Link:
    """One worker, as the coordinator sees it: a connection for work, guarded by a heartbeat.

    `purpose` is "stages" for ordinary work and "spare" while the worker is
    kept ready for a death. We count the bytes for each apart, so we can see
    what being prepared costs.
    """

    def __init__(self, address, every, patience, purpose="stages", timeout=3.0):
        self.address = tuple(address)
        self.purpose = purpose
        self.traffic = {"stages": 0, "spare": 0}
        self.closed = False
        self.sock = connect(self.address, timeout)
        self.heartbeat = Heartbeat(self.address, every, patience)
        try:
            ready, _ = self._ask({"type": "hello"}, "ready")
        except Closed:
            self.close()
            raise
        self.layers = ready["layers"]
        self.run_number = ready["run"]

    def load(self, layers):
        self._ask({"type": "load", "layers": layers}, "loaded")
        self.layers = layers

    # `run` is the number of the current run, and `talk` the number of the conversation.

    def start(self, run, talk=0):
        """Empty the worker's memory, for a new conversation."""
        self._ask({"type": "start", "run": run, "layers": self.layers, "talk": talk}, "started")

    def forget(self, run, talk=0):
        """This conversation is over, so its memory can go."""
        self._ask({"type": "forget", "run": run, "layers": self.layers, "talk": talk}, "forgotten")

    def read(self, run, position, grid, talk=0, want_memory=False, want_output=True):
        """Let the worker read new tokens. Returns its output and its new memory, or None for each."""
        about = {"run": run, "position": position}
        question = {"type": "run", **about, "layers": self.layers, "talk": talk,
                    "want_memory": want_memory, "want_output": want_output}
        _, output = self._ask(question, "result", grid, about)
        memory = None
        if want_memory:
            try:
                _, memory = self._wait_for("memory", about, "spare")
            except Closed:
                pass  # we have the output, and that is what counts. The next question will fail
        return output, memory

    def store(self, run, position, memory, talk=0):
        """Give the worker memory that another worker made. Returns how many tokens it now holds."""
        question = {"type": "memory", "run": run, "position": position, "layers": self.layers, "talk": talk}
        stored, _ = self._ask(question, "stored", memory)
        return stored["seen"]

    def close(self):
        self.closed = True
        self.heartbeat.stop()
        self.sock.close()

    def _ask(self, question, answer_type, grid=None, about=None):
        try:
            self.traffic[self.purpose] += send(self.sock, question, grid, self.heartbeat.alive)
            return self._wait_for(answer_type, about or {}, self.purpose)
        except Closed:
            self.heartbeat.declare_dead("closed")  # does nothing if the heartbeat noticed first
            raise

    def _wait_for(self, answer_type, about, purpose):
        """Read answers until the right one comes.

        An answer with another run number or position belongs to an old
        question, from before a recovery. We throw it away.
        """
        while True:
            header, grid = receive(self.sock, self.heartbeat.alive)
            self.traffic[purpose] += header["bytes"]
            if header["type"] == "error":
                # It lives, but it lost our memory or our layers. That is as
                # bad as dead, so we hang up and let the recovery replace it.
                raise Closed(f"worker {self.address[0]}:{self.address[1]} says: {header['reason']}")
            if header["type"] == answer_type and all(header.get(key) == about[key] for key in about):
                return header, grid
