"""One worker: does it answer every kind of message, and survive the bad ones?"""

import os
import socket
import struct
import subprocess
import sys
import threading
import time

import psutil
import pytest
import torch
from transformers import DynamicCache

from plug.local import LocalCluster, share_out
from plug.shard import Shard
from plug.wire import Closed, connect, receive, send
from plug.worker import Worker, parse_layers, serve
from tests.conftest import wait_until
from tests.tiny_model import WIDTH


@pytest.fixture
def talk(model_path):
    """Ask a worker that lives in this same program. It holds layers 2 and 3."""
    with socket.create_server(("127.0.0.1", 0)) as server:
        ours = connect(server.getsockname())
        theirs, _ = server.accept()
    worker = Worker(model_path, (2, 3))
    threading.Thread(target=serve, args=(worker, theirs), daemon=True).start()

    def ask(header, grid=None):
        send(ours, header, grid)
        return receive(ours)

    ask.sock = ours
    ask.worker = worker
    yield ask
    ours.close()


def test_hello_and_ping(talk):
    header, _ = talk({"type": "hello"})
    assert (header["type"], header["layers"], header["seen"], header["run"]) == ("ready", [2, 3], 0, 0)
    header, _ = talk({"type": "ping", "n": 41})
    assert (header["type"], header["n"]) == ("pong", 41)


def test_run_gives_what_the_shard_gives(talk, model_path):
    grid = torch.randn(1, 5, WIDTH)
    assert talk({"type": "start", "run": 1})[0]["type"] == "started"
    header, output = talk({"type": "run", "run": 1, "position": 0}, grid)
    assert (header["type"], header["run"], header["position"]) == ("result", 1, 0)
    assert header["seconds"] > 0
    assert torch.equal(output, Shard(model_path, 2, 3).run(grid))
    assert talk({"type": "hello"})[0]["seen"] == 5


def test_memory_follows_the_result_and_fits_another_worker(talk, model_path):
    talk({"type": "start", "run": 1})
    talk({"type": "run", "run": 1, "position": 0}, torch.randn(1, 4, WIDTH))
    talk({"type": "run", "run": 1, "position": 4, "want_memory": True}, torch.randn(1, 2, WIDTH))
    header, memory = receive(talk.sock)
    assert (header["type"], header["run"], header["position"]) == ("memory", 1, 4)
    assert list(memory.shape) == [2, 2, 2, 2, WIDTH // 4]

    talk({"type": "start", "run": 2})
    header, _ = talk({"type": "memory", "run": 2, "position": 0}, memory)
    assert (header["type"], header["seen"]) == ("stored", 2)


def test_conversations_have_their_own_memory(talk):
    for number, size in ((0, 2), (7, 3)):
        talk({"type": "start", "run": 1, "talk": number})
        header, output = talk({"type": "run", "run": 1, "position": 0, "talk": number, "want_output": False},
                              torch.randn(1, size, WIDTH))
        assert header["type"] == "result" and output is None
    assert talk({"type": "forget", "run": 1, "talk": 0})[0]["type"] == "forgotten"
    assert talk({"type": "run", "run": 1, "position": 0, "talk": 0}, GRID)[0]["type"] == "result"
    assert talk({"type": "run", "run": 1, "position": 3, "talk": 7}, GRID)[0]["type"] == "result"


def test_load_swaps_the_layers(talk):
    header, _ = talk({"type": "load", "layers": [0, 4]})
    assert header["type"] == "loaded" and header["seconds"] > 0
    assert talk({"type": "hello"})[0]["layers"] == [0, 4]


GRID = torch.zeros(1, 1, WIDTH)


@pytest.mark.parametrize("header, grid, word", [
    ({"type": "run", "run": 5, "position": 0}, GRID, "position"),
    ({"type": "run", "run": 4, "position": 3}, GRID, "run"),
    ({"type": "start", "run": 4}, None, "run"),
    ({"type": "run", "run": 6, "position": 3}, None, "shape"),
    ({"type": "run", "run": 6, "position": 3}, torch.zeros(1, 1, WIDTH + 1), "shape"),
    ({"type": "run", "run": 6, "position": 3}, torch.zeros(2, 1, WIDTH), "shape"),
    ({"type": "run", "run": 6, "position": 3}, torch.zeros(WIDTH), "shape"),
    ({"type": "run", "run": 6, "position": 3}, torch.zeros(1, 0, WIDTH), "shape"),
    ({"type": "run", "position": 3}, GRID, "run"),
    ({"type": "run", "run": "six", "position": 3}, GRID, "str"),
    ({"type": "memory", "run": 6, "position": 3}, GRID, "fit"),
    ({"type": "memory", "run": 6, "position": 3}, torch.zeros(3, 2, 2, 1, 16), "fit"),
    ({"type": "memory", "run": 4, "position": 3}, torch.zeros(2, 2, 2, 1, 16), "run"),
    ({"type": "run", "run": 6, "position": 3, "layers": [0, 1]}, GRID, "layers"),
    ({"type": "forget", "run": 4}, None, "run"),
    ({"type": "dance"}, None, "dance"),
    ({"type": "load"}, None, "layers"),
    ({"type": "load", "layers": [0, 99]}, None, "exist"),
    ({"type": "load", "layers": [0, 1.5]}, None, "float"),
    ({"type": "run", "run": 6, "position": 3, "owner": "somebody else"}, GRID, "another"),
    ({"type": "start", "run": 5, "owner": "somebody else"}, None, "another"),
])
def test_a_bad_message_changes_nothing(talk, header, grid, word):
    talk({"type": "start", "run": 5})
    talk({"type": "run", "run": 5, "position": 0}, torch.randn(1, 3, WIDTH))
    answer, _ = talk(header, grid)
    assert answer["type"] == "error" and word in answer["reason"]
    after, _ = talk({"type": "hello"})
    assert (after["layers"], after["seen"], after["run"]) == ([2, 3], 3, 5)


def test_an_error_while_storing_leaves_no_half_memory(talk, monkeypatch):
    talk({"type": "start", "run": 1})
    talk({"type": "run", "run": 1, "position": 0, "want_memory": True}, torch.randn(1, 4, WIDTH))
    memory = receive(talk.sock)[1]
    talk({"type": "start", "run": 2})
    usual_update = DynamicCache.update

    def update(self, keys, values, layer, *more):
        if layer == 1:
            raise MemoryError("no room left")
        return usual_update(self, keys, values, layer, *more)

    monkeypatch.setattr(DynamicCache, "update", update)
    assert talk({"type": "memory", "run": 2, "position": 0}, memory)[0]["type"] == "error"
    assert talk({"type": "hello"})[0]["seen"] == 0


def test_a_ping_says_if_we_are_busy(talk):
    worker = talk.worker
    assert talk({"type": "ping", "n": 1})[0]["busy"] is None
    with worker.lock:
        send(talk.sock, {"type": "start", "run": 1})
        wait_until(lambda: worker.working_since)
        time.sleep(0.05)
        assert worker.ping({}, None)[0][0]["busy"] >= 0.04
    assert receive(talk.sock)[0]["type"] == "started"
    wait_until(lambda: not worker.working_since)


def test_an_idle_worker_says_so(model_path):
    worker = Worker(model_path)
    assert worker.answer({"type": "hello"}, None)[0][0]["layers"] is None
    assert worker.answer({"type": "start", "run": 1}, None)[0][0]["type"] == "error"


def test_ping_is_answered_during_a_long_job(talk):
    with talk.worker.lock:  # this is what a long job looks like to everybody else
        assert talk({"type": "ping", "n": 1})[0]["type"] == "pong"
        assert talk({"type": "hello"})[0]["type"] == "ready"


def test_helpers():
    assert parse_layers("8-15") == (8, 15)
    assert share_out(24, 3) == [(0, 7), (8, 15), (16, 23)]
    assert share_out(7, 3) == [(0, 1), (2, 3), (4, 6)]
    assert share_out(6, 1) == [(0, 5)]


# From here on: real programs, started by LocalCluster.


def gone(program):
    return program.wait(timeout=60) is not None


def test_a_cluster_from_another_folder(model_path, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with LocalCluster(model_path, stages=2, spares=1, threads=1) as cluster:
        assert (len(cluster.workers), len(cluster.spares)) == (2, 1)
        expected = [[0, 2], [3, 5], None]
        for address, layers in zip(cluster.workers + cluster.spares, expected):
            with connect(address) as sock:
                send(sock, {"type": "hello"})
                assert receive(sock)[0]["layers"] == layers

        # Nonsense from a stranger must not stop a worker.
        with connect(cluster.workers[0]) as sock:
            sock.sendall(struct.pack(">I", 2**31) + b"GET / HTTP/1.1")
        with connect(cluster.workers[0]) as sock:
            send(sock, {"type": "ping", "n": 1})
            assert receive(sock)[0]["type"] == "pong"

            cluster.freeze(cluster.workers[0])
            time.sleep(0.2)
            asked = time.perf_counter()
            send(sock, {"type": "ping", "n": 2})
            with pytest.raises(Closed):
                receive(sock, alive=lambda: time.perf_counter() - asked < 0.5)
            cluster.wake(cluster.workers[0])
            assert receive(sock)[0]["n"] == 2

            cluster.kill(cluster.workers[0])
            with pytest.raises(Closed):
                receive(sock)
        cluster.freeze(cluster.workers[1])  # closing must also work with a frozen program
        programs = list(cluster.programs)
    assert all(gone(program) for program in programs)


def test_an_exception_leaves_no_programs_behind(model_path):
    with pytest.raises(ZeroDivisionError):
        with LocalCluster(model_path, stages=1, spares=0, threads=1) as cluster:
            1 / 0
    assert gone(cluster.programs[0])
    with pytest.raises(RuntimeError):
        cluster.start_worker(0, 1)


def test_a_worker_that_cannot_start_is_an_error(model_path):
    with LocalCluster(model_path, stages=1, spares=0, threads=1) as cluster:
        with pytest.raises(RuntimeError):
            cluster.start_worker(0, 99)


@pytest.fixture
def silent_cluster(model_path, monkeypatch):
    """One good worker. Every later one prints only `says` and then hangs."""
    with LocalCluster(model_path, stages=1, spares=0, threads=1) as cluster:
        def launch(*options):
            code = f"import time; print({cluster.says!r}, end='', flush=True); time.sleep(600)"
            program = subprocess.Popen([sys.executable, "-c", code], text=True, stdout=subprocess.PIPE)
            cluster.programs.append(program)
            return program

        monkeypatch.setattr(cluster, "_launch", launch)
        yield cluster


@pytest.mark.parametrize("says", ["", "rea"])
def test_a_worker_that_never_gets_ready(silent_cluster, monkeypatch, says):
    """It is alive but says nothing, or stops in the middle of the line. Nobody may wait for ever."""
    monkeypatch.setattr("plug.local.READY_WITHIN", 1)
    silent_cluster.says = says
    with pytest.raises(RuntimeError, match="not ready after 1 seconds"):
        silent_cluster.start_worker(0, 1)
    assert silent_cluster.programs[-1].poll() is not None


def test_closing_does_not_wait_for_a_silent_worker(silent_cluster):
    """Ctrl+C while a new worker is being started."""
    silent_cluster.says, ended = "", []

    def start():
        with pytest.raises(RuntimeError):
            silent_cluster.start_worker(0, 1)
        ended.append(True)

    starting = threading.Thread(target=start, daemon=True)
    starting.start()
    wait_until(lambda: len(silent_cluster.programs) == 2)
    silent_cluster.close()
    starting.join(timeout=30)
    assert ended


CRASH = """
import os, sys
from plug.local import LocalCluster
cluster = LocalCluster(sys.argv[1], stages=1, spares=0, threads=1)
print(cluster.programs[0].pid, flush=True)
os._exit(1)
"""


def test_workers_stop_when_our_program_crashes(model_path):
    """os._exit skips every kind of cleaning up, like a real crash."""
    project = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    result = subprocess.run([sys.executable, "-c", CRASH, str(model_path)], cwd=project, stdout=subprocess.PIPE)
    pid = int(result.stdout)
    deadline = time.time() + 60
    while psutil.pid_exists(pid) and time.time() < deadline:
        time.sleep(0.1)
    assert not psutil.pid_exists(pid) or psutil.Process(pid).status() == psutil.STATUS_ZOMBIE
