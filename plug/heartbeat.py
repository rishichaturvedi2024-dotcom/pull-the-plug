"""Notice when a worker dies, and never get stuck waiting for one that did.

A worker can die in two ways. If the program stops, the system closes its
connections and we notice at once. But if the laptop goes to sleep or loses
its Wi-Fi, nothing arrives at all: no answer, but no goodbye either. That
looks exactly like a worker that is just busy.

So we ask "are you there?" a few times per second, on a connection of its own.
A busy worker still answers. After `patience` seconds without an answer, we
declare it dead.

There is a third way, and it is rare: the worker answers our pings, but the
work we sent never arrived, or it got stuck. So each answer also says if the
worker is busy. If we wait for an idle worker, our work is lost.
"""

import threading
import time

from plug.wire import TRY_FOR, Closed, connect, receive, send

LONGEST_JOB = 120  # seconds. Even reading a very long log takes less.


class Heartbeat:
    def __init__(self, address, every=0.2, patience=1.0, on_beat=None):
        self.address = address
        self.every = every
        self.patience = patience
        self.on_beat = on_beat
        self.on_dead = None
        self.reason = None  # becomes "closed", "silent", "lost" or "stuck"
        self.idle_since = None  # the worker has said "I am idle" ever since this moment ...
        self.idle_until = None  # ... and until this one. None if it is busy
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
                    self._rest(sock)
        except Closed:
            self.declare_dead("closed" if self._patient() else "silent")
        except Exception:
            # Without this thread nobody would notice a death any more.
            self.declare_dead("closed")
            raise

    def _rest(self, sock):
        """Wait until the next question is due."""
        sock.settimeout(self.every)
        try:
            # A worker never speaks first, so if something arrives now it is the goodbye.
            sock.recv(1)
            raise Closed("the worker hung up")
        except TimeoutError:
            sock.settimeout(TRY_FOR)
        except OSError as problem:
            raise Closed(f"the worker hung up ({problem})") from problem

    def _ask(self, sock, number):
        self.asked = time.perf_counter()
        send(sock, {"type": "ping", "n": number}, alive=self._patient)
        pong, _ = receive(sock, alive=self._patient)
        if pong["type"] != "pong" or pong.get("n") != number:
            raise Closed("this is not one of our workers")
        if pong.get("busy") is not None:
            self.idle_since = self.idle_until = None
        else:
            self.idle_since = self.idle_since or self.asked
            self.idle_until = self.asked
        if self.on_beat and not self.stopped:
            self.on_beat(1000 * (time.perf_counter() - self.asked))

    def _patient(self):
        return time.perf_counter() - self.asked < self.patience and not self.stopped


class WrongModel(Closed):
    """This worker is healthy, but it would give wrong answers."""


class Link:
    """One worker, as the coordinator sees it: a connection for work, guarded by a heartbeat.

    `purpose` is "stages" for ordinary work and "spare" while the worker is
    kept ready for a death. We count the bytes for each apart, so we can see
    what being prepared costs.

    `model` is the fingerprint of our model: a worker with another one is
    refused. `owner` is the name of our team, so that a worker can tell two
    coordinators apart.
    """

    def __init__(self, address, every, patience, purpose="stages", timeout=3.0, model=None, owner=None):
        self.address = tuple(address)
        self.purpose = purpose
        self.traffic = {"stages": 0, "spare": 0}
        self.worked = None      # the seconds that the worker needed for the last read()
        self.owner = owner
        self.closed = False
        self.quiet_since = time.perf_counter()  # when we last heard anything on this connection
        self.sock = connect(self.address, timeout)
        self.heartbeat = Heartbeat(self.address, every, patience)
        try:
            ready, _ = self._ask({"type": "hello"}, "ready")
        except Closed:
            self.close()
            raise
        if model and ready.get("model") != model:
            self.close()
            raise WrongModel(f"worker {self.address[0]}:{self.address[1]} has a different model in its folder")
        self.layers = ready["layers"]
        self.run_number = ready["run"]

    def load(self, layers):
        self._ask({"type": "load", "layers": layers}, "loaded")
        self.layers = layers

    # `run` is the number of the current run, and `talk` the number of the conversation.

    def start(self, run, talk=0):
        """Empty the worker's memory, for a new conversation."""
        self._ask({"type": "start", **self._from_us(run, talk)}, "started")

    def forget(self, run, talk=0):
        """This conversation is over, so its memory can go."""
        self._ask({"type": "forget", **self._from_us(run, talk)}, "forgotten")

    def read(self, run, position, grid, talk=0, want_memory=False, want_output=True):
        """Let the worker read new tokens. Returns its output and its new memory, or None for each."""
        about = {"run": run, "position": position}
        question = {"type": "run", **self._from_us(run, talk), "position": position,
                    "want_memory": want_memory, "want_output": want_output}
        result, output = self._ask(question, "result", grid, about)
        self.worked = result["seconds"]
        memory = None
        if want_memory:
            try:
                _, memory = self._wait_for("memory", about, "spare")
            except Closed:
                pass  # we have the output, and that is what counts. The next question will fail
        return output, memory

    def store(self, run, position, memory, talk=0):
        """Give the worker memory that another worker made. Returns how many tokens it now holds."""
        question = {"type": "memory", **self._from_us(run, talk), "position": position}
        stored, _ = self._ask(question, "stored", memory)
        return stored["seen"]

    def close(self):
        self.closed = True
        self.heartbeat.stop()
        self.sock.close()

    def _from_us(self, run, talk):
        """What the worker needs to know to refuse a message that is old, or meant for somebody else."""
        return {"run": run, "owner": self.owner, "layers": self.layers, "talk": talk}

    def _heard_something(self):
        self.quiet_since = time.perf_counter()

    def _worth_waiting(self):
        """Called about ten times per second while nothing arrives on this connection."""
        heart = self.heartbeat
        idle_since, idle_until = heart.idle_since, heart.idle_until
        if idle_since and idle_until and idle_until - max(idle_since, self.quiet_since) > heart.patience:
            heart.declare_dead("lost")
        elif time.perf_counter() - self.quiet_since > LONGEST_JOB:
            heart.declare_dead("stuck")
        return heart.alive()

    def _ask(self, question, answer_type, grid=None, about=None):
        self._heard_something()  # the waiting starts now
        try:
            self.traffic[self.purpose] += send(self.sock, question, grid, self._worth_waiting)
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
            header, grid = receive(self.sock, self._worth_waiting, self._heard_something)
            self.traffic[purpose] += header["bytes"]
            if header["type"] == "error":
                # It lives, but it lost our memory or our layers. That is as
                # bad as dead, so we hang up and let the recovery replace it.
                raise Closed(f"worker {self.address[0]}:{self.address[1]} says: {header['reason']}")
            if header["type"] == answer_type and all(header.get(key) == about[key] for key in about):
                return header, grid
