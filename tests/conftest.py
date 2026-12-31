"""Things that several test files share. pytest finds this file by itself."""

import random
import sys
import threading
import time
from pathlib import Path

import pytest
import torch

# Lets the tests import `plug` and `bench`, whatever folder pytest was started from.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from plug.coordinator import Coordinator  # noqa: E402
from plug.local import LocalCluster  # noqa: E402
from plug.recover import find_worker  # noqa: E402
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

    every, patience = 0.2, 1.0  # find_worker() reads these three, as it does from a coordinator
    layers = [[0, 1], [2, 3], [4, 5]]

    def __init__(self, model_path):
        self.model_path = model_path
        self.cluster = LocalCluster(model_path, stages=1, spares=self.SIZE - 1, threads=1)
        self.pool = self.cluster.workers + self.cluster.spares
        self.frozen = set()

    def ready(self):
        """Addresses of at least five living workers. The first three hold the layers of stage 0, 1 and 2."""
        for address in list(self.frozen):
            self.cluster.wake(address)
        self.frozen.clear()
        wait_until(lambda: len(self.living()) >= self.NEEDED, seconds=60)
        addresses = self.living()
        for stage, address in enumerate(addresses[:3]):
            find_worker(self, [address], stage).close()
        return addresses

    def living(self):
        return [address for address in self.pool
                if address not in self.frozen and self.cluster.by_address[address].poll() is None]

    def kill(self, address):
        self.cluster.kill(address)
        self.cluster.by_address[address].wait()
        threading.Thread(target=self._hire, daemon=True).start()

    def freeze(self, address):
        self.frozen.add(address)
        self.cluster.freeze(address)

    def _hire(self):
        try:
            self.pool.append(self.cluster.start_spare())
        except RuntimeError:
            pass  # the tests are over and the cluster has closed


def wait_until(condition, seconds=5):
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
    """Build coordinators on top of the crew: three stages, and up to two other workers as spares."""
    teams = []

    def make(spares=2, on_event=None, **options):
        def listener(event):
            events.append(event)
            if on_event:
                on_event(event)

        events = []
        addresses = crew.ready()
        team = Coordinator(crew.model_path, addresses[:3], addresses[3:3 + spares], on_event=listener, **options)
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


def soon(action, most=0.01, dice=random):
    """Call `action` from another thread within `most` seconds, so it hits at any point of the work."""
    threading.Timer(dice.uniform(0, most), action).start()
