"""Things that several test files share. pytest finds this file by itself."""

import sys
import threading
import time
from contextlib import closing
from pathlib import Path

import pytest
import torch

# Lets the tests import `plug` and `bench`, whatever folder pytest was started from.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from plug.coordinator import Coordinator  # noqa: E402
from plug.heartbeat import Link  # noqa: E402
from plug.local import LocalCluster  # noqa: E402
from plug.wire import Closed  # noqa: E402
from tests.tiny_model import QUESTION, library_answer, save_tiny_model  # noqa: E402


@pytest.fixture(autouse=True)
def same_random_numbers_every_time():
    torch.manual_seed(0)


@pytest.fixture(scope="session")
def model_path(tmp_path_factory):
    folder = tmp_path_factory.mktemp("tiny_model")
    save_tiny_model(folder)
    return folder


@pytest.fixture(scope="session")
def reference(model_path):
    """The right answer to QUESTION: 60 tokens, and the scores behind each one."""
    tokens, scores = library_answer(model_path, QUESTION)
    assert len(set(tokens)) >= 25, "the answer repeats itself, so it would be a weak test"
    return tokens, scores


class Crew:
    """Real worker programs that the tests share, because starting one takes seconds.

    Tests kill and freeze them. For every killed one we start a new one in the
    background, and before each test we wake up the frozen ones.
    """

    SIZE = 6    # programs that run at the same time
    NEEDED = 5  # for one test: three stages and two spares

    def __init__(self, model_path):
        self.model_path = model_path
        self.cluster = LocalCluster(model_path, stages=1, spares=self.SIZE - 1, threads=1)
        self.pool = self.cluster.workers + self.cluster.spares
        self.frozen = set()
        self.killed = set()

    def ready(self):
        """Addresses of at least five living workers. The first three hold the layers of stage 0, 1 and 2."""
        for address in list(self.frozen):
            self.cluster.wake(address)
        self.frozen.clear()
        while True:
            wait_until(lambda: len(self.living()) >= self.NEEDED)
            addresses = self.living()
            try:
                for address, layers in zip(addresses, ([0, 1], [2, 3], [4, 5])):
                    with closing(Link(address, every=0.2, patience=30)) as link:
                        if link.layers != layers:
                            link.load(layers)
                return addresses
            except Closed:
                pass  # it died just now, so choose again

    def living(self):
        return [address for address in self.pool
                if address not in self.frozen and self.cluster.by_address[address].poll() is None]

    def kill(self, address):
        self.cluster.kill(address)
        self.killed.add(address)
        self.cluster.by_address[address].wait()
        threading.Thread(target=self._hire, daemon=True).start()

    def freeze(self, address):
        self.frozen.add(address)
        self.cluster.freeze(address)

    def _hire(self):
        try:
            address = self.cluster.start_spare()
        except RuntimeError:
            return  # the tests are over and the cluster has closed
        # The system may give a new program the port of a dead one. Then the
        # address is in the pool already, and it must not be there twice.
        self.frozen.discard(address)
        if address not in self.pool:
            self.pool.append(address)


def wait_until(condition, seconds=60):
    """Wait as long as it takes. The limit only ends a test that would never end."""
    deadline = time.time() + seconds
    while not condition():
        assert time.time() < deadline, "this took too long"
        time.sleep(0.01)


@pytest.fixture(scope="session")
def crew(model_path):
    crew = Crew(model_path)
    with crew.cluster:
        yield crew


@pytest.fixture
def make_team(crew):
    """Build coordinators on top of the crew: three stages, and up to two other workers as spares.

    A kill is noticed at once, whatever the patience is. Only a freeze needs
    it. So the usual patience here is long, and a slow computer does not make
    healthy workers look dead.
    """
    teams = []

    def make(spares=2, on_event=None, patience=5.0, kind=Coordinator, **options):
        def listener(event):
            events.append(event)
            if on_event:
                on_event(event)

        events = []
        addresses = crew.ready()
        team = kind(crew.model_path, addresses[:3], addresses[3:3 + spares],
                    on_event=listener, patience=patience, **options)
        team.events = events
        teams.append(team)
        return team

    yield make
    for team in teams:
        team.close()


def before_sending(team, stage, token, action):
    """Call `action` once: when token number `token` is in the log, but not yet sent to this stage.

    Token 0 is the whole question.
    """
    usual_add = team.log.add
    calls = 0

    def add(add_stage, grid):
        nonlocal calls
        usual_add(add_stage, grid)
        if add_stage == stage:
            calls += 1
            if calls == token + 1:
                action()

    team.log.add = add


class Accident:
    """What goes wrong in one random case: a first death, and perhaps a second one.

    test_kills.py and test_line.py use it. `case` has the keys stage, how and extra.
    """

    EXTRAS = ["nothing else", "straight after", "during recovery"]

    def __init__(self, crew, case, dice):
        self.crew, self.case, self.dice = crew, case, dice
        self.team = None  # set this before you ask the first question
        self.recoveries = []
        self.second = None  # the address of the second victim
        self.used = set()
        self.lock = threading.Lock()
        self.threads = []
        self.tokens_since = None  # tokens written since the first death was ordered

    def happen(self):
        """The first death, at some moment within the next hundredth of a second."""
        victim = self.team.links[self.case["stage"]].address
        self.tokens_since = 0
        self.soon(lambda: getattr(self.crew, self.case["how"])(victim))

    def kill_second(self, address):
        if self.second is None:
            self.second = address
            self.soon(lambda: self.crew.kill(address))

    def check(self):
        """Did everything happen that this case is about?"""
        self.wait()
        assert self.recoveries, "nobody died, so this case tested nothing"
        if self.case["extra"] != "nothing else":
            assert self.second, "there was no second death"
            # The system may have given its port to a new program, so look at the old one.
            assert self.second in self.crew.killed

    def soon(self, action):
        """Call `action` from another thread within 0.01 seconds, so it hits at any point of the work."""
        self.threads.append(threading.Timer(self.dice.uniform(0, 0.01), action))
        self.threads[-1].start()

    def wait(self):
        """Until all kills are done. Without this, a late one could hit the next test."""
        for thread in self.threads:
            thread.join()

    def listen(self, event):
        """Give this to the team as on_event. It causes the second death."""
        if event["type"] == "token" and self.tokens_since is not None:
            self.tokens_since += 1
            if self.tokens_since == 3:
                self.wait()  # a slow computer must not finish the answer before anybody has died
        if event["type"] == "recovered":
            self.recoveries.append(event)
            if len(self.recoveries) == 1 and self.case["extra"] == "straight after":
                self.kill_second(event["address"])
        if event["type"] == "dead" and not self.recoveries and self.case["extra"] == "during recovery":
            # Either the worker that is about to help us, or one that still did its job.
            bystander = self.team.links[(event["stage"] + 1) % 3].address
            self.kill_second(self.dice.choice([*self.team.spares[:1], bystander]))

    def start_local(self, first, last):
        """Hand out a program that already runs. Starting a real one here would take seconds."""
        found = []

        def find_one():
            with self.lock:  # two stages can ask at the same time
                taken = {link.address for link in self.team.links} | set(self.team.spares) | self.used
                found.extend(list(set(self.crew.living()) - taken)[:1])
                self.used.update(found)
            return found

        wait_until(find_one)
        return found[0]
