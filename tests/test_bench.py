"""The benchmark must do what it says. With the tiny model, so the times mean nothing here."""

from functools import partial
from types import SimpleNamespace

import pytest

import bench.memory
import bench.rig
from bench.death_cases import measure_pause, measure_sequential, sequential_cases
from bench.rig import AFTER, LIVE, Rig
from tests.tiny_model import QUESTION

WRITTEN = 30


@pytest.fixture(scope="module")
def small_bench(model_path, reference):
    rig = Rig(model_path, threads=1)
    # As in conftest.py: a slow computer must not make healthy workers look dead.
    rig.team = partial(rig.team, patience=5.0)
    yield SimpleNamespace(rig=lambda: rig, quick=False, story=SimpleNamespace(ids=QUESTION, tokens=reference[0]))
    rig.close()


@pytest.fixture
def steps(monkeypatch):
    """What one run does: how much text it is given, how much it writes, and when it waits for the spare."""
    steps, write, wait = [], bench.rig.write, bench.rig.wait_for_spare

    def noted_write(team, ids, count, before_token=None):
        steps.append(("given", len(ids) - len(QUESTION), "written", count))
        return write(team, ids, count, before_token)

    def noted_wait(*details):
        steps.append("waited")
        return wait(*details)

    monkeypatch.setattr(bench.rig, "write", noted_write)
    monkeypatch.setattr(bench.rig, "wait_for_spare", noted_wait)
    return steps


WARM_UP = [("given", 0, "written", 2), "waited"]


def test_the_fast_way_is_prepared(small_bench, steps):
    row = measure_pause(small_bench, 0, "follow", WRITTEN)
    assert steps == [*WARM_UP, ("given", WRITTEN - LIVE, "written", LIVE + AFTER), "waited"]
    assert row["same_tokens"] == 1 and "spare_behind" not in row


@pytest.mark.parametrize("stage", [1, 2])
@pytest.mark.parametrize("method", ["replay", "follow"])
def test_sequential_gets_no_help(small_bench, steps, method, stage):
    """Every token is written one by one, and nobody waits for the spare before the kill."""
    victim = small_bench.rig().workers[stage]
    row = measure_sequential(small_bench, 0, method, stage, WRITTEN)
    assert steps == [*WARM_UP, ("given", 0, "written", WRITTEN + AFTER)]
    assert row["same_tokens"] == 1
    assert small_bench.rig().workers[stage] != victim
    if (method, stage) != ("follow", 1):
        assert row["reread"] == len(QUESTION) + WRITTEN  # nobody was prepared for this one


def test_a_worker_that_is_gone_before_the_start(small_bench):
    """A spare takes its place at once. Then the benchmark must kill that one, and not the address from before."""
    rig = small_bench.rig()
    rig.spares.append(rig.cluster.start_spare())
    rig.kill(rig.workers[1])
    row = measure_pause(small_bench, 0, "replay", WRITTEN)
    assert row["same_tokens"] == 1 and row["reread"] == len(QUESTION) + WRITTEN


def test_sequential_has_all_cases(small_bench):
    cases = sequential_cases(small_bench, 0)
    assert {(case["stage"], case["written"]) for case in cases} == {(1, 300), (2, 300)}


@pytest.mark.parametrize("spares", [0, 1])
def test_memory_counts_every_program(model_path, monkeypatch, spares):
    monkeypatch.setattr(bench.memory, "token_ids", lambda model, question: QUESTION)
    sizes = bench.memory.split(model_path, stages=3, threads=1, spares=spares)
    assert list(sizes) == ["coordinator", "worker 1", "worker 2", "worker 3"] + ["spare 1"] * spares
    assert min(sizes.values()) > 50, "a program with PyTorch needs more than 50 MB"
