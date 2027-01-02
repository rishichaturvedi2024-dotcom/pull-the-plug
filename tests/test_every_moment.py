"""Break something at every possible moment, and not only at random ones.

The pretend world in simulation.py counts the messages between the coordinator and
its workers. So we can break number 1, then number 2, and so on to the last one, in
every way we know, and after that do the same for every pair of messages. Whatever
happens, the chats must have exactly the same words.

A test like this can also be blind and never find anything. So at the end we take the
safety rules out of the code, one after the other, and check that it notices.
"""

import os
from contextlib import suppress
from itertools import islice

import pytest

from plug.coordinator import Coordinator
from plug.log import Log
from plug.team import Team
from plug.worker import Worker
from tests.simulation import COORDINATOR, CUT_AFTER, CUT_BEFORE, HALF, KILL, LATE, World

METHODS = Coordinator.METHODS
NEVER = 10**9


@pytest.fixture
def world(monkeypatch):
    return World(monkeypatch)


def look(world, method, plan):
    """Carry out a plan, only to see what there is to break. Returns False if nobody could begin."""
    try:
        world.chat(method, plan)
    except ValueError:
        return False
    return True


# Each of these gives all plans of one kind. What a plan is, see World.chat.

def single(world, method, first=None):
    """One break. With `first`, a second one at any moment after that, so also during its recovery."""
    first = first or {}
    kinds = [KILL, CUT_BEFORE, CUT_AFTER, COORDINATOR] + ([HALF] if method == "spare" else [])
    world.chat(method, first)  # only to see how many messages there are
    for number in range(max(first, default=0) + 1, world.messages + 1):
        for what in kinds:
            yield {**first, number: what}


def double(world, method):
    for first in list(single(world, method)):
        yield from single(world, method, first)


def late(world, method, other=None):
    """A worker reads a message long after we gave it up. It may have another job by then."""
    other = other or {}
    world.chat(method, other)
    for number in range(1, world.messages + 1):
        if number not in other and look(world, method, {**other, number: (LATE, NEVER)}):
            for later in range(1, world.since_late + 1):
                yield {**other, number: (LATE, later)}


def late_and_a_death(world, method):
    world.chat(method)
    for number in range(1, world.messages + 1):
        yield from late(world, method, {number: KILL})


def try_all(world, method, plans):
    """Returns how many plans there were, the ones that went wrong, and how often nobody could begin."""
    right = world.chat(method)
    count, wrong, refused = 0, [], 0
    for plan in plans:
        count += 1
        try:
            words = world.chat(method, plan)
            if words != right:
                wrong.append((plan, f"wrong words: {words}"))
            elif world.endless:
                wrong.append((plan, f"somebody waits for ever {world.endless}"))
        except Exception as problem:
            if "so their layers are unknown" in str(problem):
                refused += 1
            else:
                wrong.append((plan, repr(problem)))
    return count, wrong, refused


# In this world, `auto` begins to follow at once. So it sends the same messages as `follow`, and
# one break is enough to see that. The thousands of pairs would only be the same runs again.
@pytest.mark.parametrize("kind, method", [
    (kind, method) for kind in (single, late, double, late_and_a_death) for method in METHODS
    if method != "auto" or kind in (single, late)])
def test_the_words_survive_every_moment(world, kind, method):
    count, wrong, refused = try_all(world, method, kind(world, method))
    print(f"{kind.__name__}, {method}: {count} runs")
    assert not wrong, f"{len(wrong)} of {count} plans went wrong, for example {wrong[:3]}"
    # If two neighbours are gone before we could ask them for their layers, a clear message
    # is all we can give. That are 3 x 3 ways for workers 1 and 2, and as many for 2 and 3.
    assert refused == (18 if kind is double else 0)


def some_pairs(world, method):
    """With three warm spares there are far too many pairs to try them all in each run."""
    return islice(double(world, method), 7, None, int(os.environ.get("EVERY", "25")))


@pytest.mark.parametrize("kind", [single, late, some_pairs])
@pytest.mark.parametrize("method", ["spare", "follow"])
def test_every_worker_has_its_own_spare(world, kind, method):
    """Three warm spares instead of one, so much more can happen at the same time."""
    world.protect, world.spares = (1, 0, 2), 3
    count, wrong, refused = try_all(world, method, kind(world, method))
    print(f"{kind.__name__}, {method}: {count} runs")
    assert not wrong, f"{len(wrong)} of {count} plans went wrong, for example {wrong[:3]}"


def test_all_methods_write_the_same_when_nothing_breaks(world):
    assert len({str(world.chat(method)) for method in METHODS}) == 1
    assert world.recoveries == 0


def test_nobody_knocks_at_a_dead_door_while_a_living_spare_waits(world):
    """On Windows, each knock takes half a second. The answer has to wait for that."""
    world.chat("follow")
    for number in range(4, world.messages + 1):
        world.chat("follow", {number: KILL})
        assert world.knocks_during_recovery == 0, f"after the death at message {number}"


# ---- can this test find anything at all? ----

def accept_everything(worker, header):
    worker.owner = header.get("owner")


def one_token_too_few(log, stage, position, since=Log.since):
    return since(log, stage, position + 1)


def ignore_the_layers(worker, header, check=Worker.check_sender):
    check(worker, {name: value for name, value in header.items() if name != "layers"})


# The run number and the position guard the same door. With only one of them missing, the words
# are still right, so here we take out both.
@pytest.mark.parametrize("kind, changes", [
    (single, [(Log, "since", one_token_too_few)]),
    (late_and_a_death, [(Worker, "check_sender", accept_everything), (Worker, "check_position", accept_everything)]),
    (late_and_a_death, [(Team, "next_run", lambda *_: None), (Worker, "check_position", accept_everything)]),
    (late_and_a_death, [(Worker, "check_sender", ignore_the_layers)]),
], ids=["a hole in the log", "a worker without rules", "the run number never grows", "layers are not compared"])
def test_it_notices_when_a_rule_is_missing(world, monkeypatch, kind, changes):
    right = world.chat("follow")
    for where, name, other in changes:
        monkeypatch.setattr(where, name, other)
    for count, plan in enumerate(kind(world, "follow"), start=1):
        with suppress(Exception):  # an error would be noticed anyway. Wrong words are worse
            if world.chat("follow", plan) != right:
                print(f"wrong words in run {count}: {plan}")
                return
    pytest.fail("the rule was missing and nobody noticed")
