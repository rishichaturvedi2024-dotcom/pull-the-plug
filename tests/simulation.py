"""A pretend world for the real recovery code, in which we decide when something breaks.

test_kills.py pulls the plug at random moments. That finds a lot, but never
proves that no moment was forgotten. Here we can try every moment. For that,
a run has to go exactly the same way each time, so three things are replaced:

    the network   a message is a function call. We count them, and message number
                  17 breaks if the plan says so
    the clock     no heartbeat and no waiting. A broken connection is noticed at once
    the maths     instead of a language model, a checksum of everything read so far.
                  If one token is lost, doubled or swapped, all words after it change,
                  and there is no rounding behind which a mistake could hide

All the rest is the real code: coordinator, recovery, log, warm spare, and the
rules by which a worker refuses a message.
"""

import queue
import threading
from contextlib import nullcontext
from types import SimpleNamespace

import torch

import plug.heartbeat
import plug.recover
import plug.spare
import plug.team
import plug.worker
from plug.coordinator import Coordinator
from plug.spare import WarmSpare
from plug.wire import Closed
from plug.worker import Worker

# What can happen to a message. In the last three the worker lives on, with its
# memory, and nobody can tell that from a death. It may be hired again later.
KILL = "the worker dies before it reads the message"
HALF = "the worker dies after its first answer"
CUT_BEFORE = "the connection breaks, and the worker never gets the message"
CUT_AFTER = "the connection breaks, and only the answer is lost"
LATE = "the connection breaks, and the worker reads the message later"
COORDINATOR = "the coordinator dies, after the worker got the message"

LAYERS = [[0, 1], [2, 3], [4, 5]]
# What is asked, how many tokens the answer has, and whether a new chat begins here.
QUESTIONS = [([11, 12, 13], 3, True), ([14, 15], 2, False), ([16, 17, 18], 2, True)]

PRIME = 4093  # all numbers stay below it, and then a float32 is exact


class CoordinatorDied(BaseException):
    """Not an Exception, because a dead program doesn't tidy up after itself."""


class ToyShard:
    """Looks like plug.shard.Shard from outside. Its memory is one checksum per token."""

    def __init__(self, model_path, first, last):
        self.first, self.last = first, last
        self.config = TOY_CONFIG
        self.memories = {}

    @property
    def seen(self):
        return self.seen_by(0)

    def seen_by(self, talk):
        return len(self.memories.get(talk, ()))

    def reset(self, talk=0):
        self.memories.pop(talk, None)

    def run(self, grid, talk=0):
        memory = self.memories.setdefault(talk, [])
        for number in grid.flatten().tolist():
            before = memory[-1] if memory else 1
            # Multiplying makes the order count, and each pair of layers counts differently.
            memory.append((before * 31 + int(number) * 7 + self.first + 1) % PRIME)
        return torch.tensor(memory[-grid.shape[1]:], dtype=torch.float32).view(1, -1, 1)

    def memory_since(self, position, talk=0):
        return torch.tensor(self.memories[talk][position:], dtype=torch.float32).view(1, 1, 1, -1, 1)

    def add_memory(self, grid, talk=0):
        self.memories.setdefault(talk, []).extend(int(number) for number in grid.flatten().tolist())

    def memory_shape(self, new):
        return [1, 1, 1, new, 1]


TOY_CONFIG = SimpleNamespace(num_hidden_layers=6, hidden_size=1)
TOY_ENDS = SimpleNamespace(
    embed=lambda ids: torch.tensor(ids, dtype=torch.float32).view(1, -1, 1),
    scores=lambda grid: torch.nn.functional.one_hot(grid[0, -1, 0].long(), PRIME),
)


class NoHeartbeat:
    """Only remembers what Link tells it."""

    idle_since = idle_until = None

    def __init__(self, address, every, patience):
        self.patience = patience
        self.reason = None

    def alive(self):
        return self.reason is None

    def declare_dead(self, reason):
        self.reason = self.reason or reason

    def report_to(self, on_beat, on_dead):
        pass

    def stop(self):
        pass


class Jobs(queue.SimpleQueue):
    """A queue that knows when the thread behind it has nothing left to do."""

    def __init__(self):
        self.idle = threading.Event()

    def get(self):
        if self.empty():
            self.idle.set()
        return super().get()

    def put(self, job):
        self.idle.clear()
        super().put(job)


class Connection:
    """One end of a pretend connection to a worker."""

    def __init__(self, address):
        self.address = address
        self.broken = False
        self.answers = []

    def close(self):
        self.broken = True


class World:
    """All workers, the number of messages so far, and the plan of what breaks when."""

    def __init__(self, monkeypatch):
        world = self
        self.protect, self.spares = 1, 1     # a test may change these before a chat

        class SpareInTurn(WarmSpare):
            """The real warm spare in its real thread. But while it works, everybody else waits."""

            def __init__(self, *details):
                world.warm_spares.append(self)
                self.at_home = False
                super().__init__(*details)
                self._have_a_turn()

            def _work(self):
                super()._work()
                self.at_home = True
                self.jobs.idle.set()

            def _add_job(self, *job):
                super()._add_job(*job)
                self._have_a_turn()

            def forget(self, talk):
                super().forget(talk)
                self._have_a_turn()

            def _have_a_turn(self):
                if not self.at_home:  # or nobody would ever tell us
                    self.jobs.idle.wait()
                if self.at_home:
                    self.thread.join()
                world.stop_if_dead()

        for module, name, pretend in (
            (plug.heartbeat, "connect", self.connect),
            (plug.heartbeat, "send", self.send),
            (plug.heartbeat, "receive", self.receive),
            (plug.heartbeat, "Heartbeat", NoHeartbeat),
            (plug.worker, "Shard", ToyShard),
            (plug.worker, "fingerprint", lambda path: "toy"),
            (plug.worker, "load_config", lambda path: TOY_CONFIG),
            (plug.team, "fingerprint", lambda path: "toy"),
            (plug.team, "load_config", lambda path: TOY_CONFIG),
            (plug.team, "load_ends", lambda path: TOY_ENDS),
            (plug.team, "load_stop_tokens", lambda path: set()),
            # Only one thread works at any time, so a lock could only make it wait for itself.
            (plug.team, "threading", SimpleNamespace(RLock=nullcontext)),
            (plug.spare, "queue", SimpleNamespace(SimpleQueue=Jobs)),
            (plug.recover, "WarmSpare", SpareInTurn),
        ):
            monkeypatch.setattr(module, name, pretend)

    def chat(self, method, plan=None):
        """Ask all questions while the plan happens. Returns the words of each answer.

        A plan is a dictionary: message number -> what happens to it. LATE comes as (LATE, n):
        the worker reads the old message just before the n-th one that it gets after that.
        Only this order matters. What the others do in the meantime makes no difference to it,
        and that saves us most of the runs.
        """
        self.plan = plan or {}
        self.messages = 0
        self.ports = 0         # the last one that was given to a worker
        self.workers = {}      # address -> Worker, only the living ones
        self.late = []         # [address, how many messages later, header, grid]
        self.since_late = 0    # messages to a worker that still has an old one to read, or had
        self.sleepers = set()  # those workers
        self.knocks_during_recovery = 0  # at the doors of workers that are not there
        self.coordinator_is_dead = False
        self.warm_spares = []
        self.recoveries = 0
        self.endless = None    # somebody waited for an answer that can't come
        first_workers = [self.start_worker(*layers) for layers in LAYERS]
        spares = [self.start_worker() for _ in range(self.spares)]
        answers = [[] for _ in QUESTIONS]
        try:
            while True:
                try:
                    self._one_coordinator(method, first_workers, spares, answers)
                    return answers
                except CoordinatorDied:
                    self.coordinator_is_dead = False  # somebody starts it again
        finally:
            for warm in self.warm_spares:
                warm.jobs.put((None,))
                warm.thread.join()

    def _one_coordinator(self, method, workers, spares, answers):
        """Write what is still missing. `answers` plays the diary: what is in there is safe."""
        team = Coordinator("toy", workers, spares, method=method, protect=self.protect, batch=2,
                           longest_pause=0, patience=0, start_local=self.start_worker, on_event=self._listen)
        ids = []
        for (question, length, new_chat), answer in zip(QUESTIONS, answers):
            ids = question if new_chat else ids + question
            entry = {"number": None, "question": None, "ids": ids, "tokens": list(answer),
                     "max_new": length, "stop": False}
            for token in team.resume(entry):
                answer.append(token)
            ids = ids + answer
        team.close()

    def _listen(self, event):
        if event["type"] == "recovered":
            self.recoveries += 1

    def start_worker(self, *layers):
        self.ports += 1
        address = ("toy", self.ports)
        self.workers[address] = Worker("toy", layers or None)
        return address

    def stop_if_dead(self):
        if self.coordinator_is_dead and threading.current_thread() is threading.main_thread():
            raise CoordinatorDied

    # These three take the place of the functions in plug/wire.py.

    def connect(self, address, timeout):
        if address not in self.workers:
            # The warm spare looks for its worker while the answer goes on, and nobody waits for that.
            if threading.current_thread() is threading.main_thread():
                self.knocks_during_recovery += 1
            raise Closed("nobody is there")
        return Connection(address)

    def send(self, connection, header, grid=None, alive=None):
        self.stop_if_dead()
        self.messages += 1
        address = connection.address
        if connection.broken or self.coordinator_is_dead or address not in self.workers:
            raise Closed("the connection is broken")
        worker, what = self.workers[address], self.plan.get(self.messages)
        self._deliver_late_message(address)
        if what == COORDINATOR:
            worker.answer(dict(header), grid)
            self.coordinator_is_dead = True
            self.stop_if_dead()
            raise Closed("we are the thread of the warm spare, and our program is gone")
        if what in (KILL, HALF):
            del self.workers[address]
        elif what:
            connection.broken = True
        if what is None or what in (HALF, CUT_AFTER):
            connection.answers = worker.answer(dict(header), grid)
        elif isinstance(what, tuple):
            self.late.append([address, what[1], dict(header), grid])
            self.sleepers.add(address)
        if what == HALF:
            del connection.answers[1:]
        elif what:
            raise Closed("the connection broke")
        return 0

    def receive(self, connection, alive=None, on_data=None):
        if connection.answers:
            header, grid = connection.answers.pop(0)
            return {**header, "bytes": 0}, grid
        if connection.address in self.workers and not connection.broken:
            self.endless = f"after message {self.messages}"
        raise Closed("no answer will come")

    def _deliver_late_message(self, address):
        """The worker wakes up and finds an old message. Its answer goes nowhere."""
        self.since_late += address in self.sleepers
        for message in [message for message in self.late if message[0] == address]:
            message[1] -= 1
            if message[1] == 0:
                self.late.remove(message)
                self.workers[address].answer(*message[2:])
