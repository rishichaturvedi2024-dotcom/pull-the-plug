"""Messages must arrive exactly as they were sent, however the network cuts them up."""

import json
import socket
import struct
import threading
import time

import pytest
import torch

from plug.wire import Closed, connect, receive, send


@pytest.fixture
def pair():
    """Two ends of one connection."""
    left, right = socket.socketpair()
    left.settimeout(0.1)
    right.settimeout(0.1)
    with left, right:
        yield left, right


def test_a_message_without_a_grid(pair):
    size = send(pair[0], {"type": "ping", "n": 7})
    header, grid = receive(pair[1])
    assert header.pop("bytes") == size  # both sides count the same
    assert header == {"type": "ping", "n": 7, "shape": None, "size": 0}
    assert grid is None
    assert size == 4 + len(json.dumps(header))


def test_a_grid_arrives_unchanged(pair):
    sent = torch.randn(1, 5, 896)
    send(pair[0], {"type": "run", "text": "héllo 🌍"}, sent)
    header, grid = receive(pair[1])
    assert header["text"] == "héllo 🌍"
    assert torch.equal(grid, sent)


def test_a_grid_that_is_a_view_or_empty(pair):
    turned = torch.arange(6.0).reshape(2, 3).T  # its numbers are not in order in memory
    for sent in (turned, torch.zeros(1, 0, 8)):
        send(pair[0], {"type": "x"}, sent)
        assert torch.equal(receive(pair[1])[1], sent)


def test_a_big_grid_in_many_pieces(pair):
    sent = torch.randn(1, 3000, 896)  # 10 MB doesn't fit in the system's buffers
    sender = threading.Thread(target=send, args=(pair[0], {"type": "run"}, sent))
    sender.start()
    assert torch.equal(receive(pair[1])[1], sent)
    sender.join()


def test_one_byte_at_a_time(pair):
    head = json.dumps({"type": "ping", "shape": None, "size": 0}).encode()

    def drip():
        for byte in struct.pack(">I", len(head)) + head:
            pair[0].sendall(bytes([byte]))
            time.sleep(0.001)

    threading.Thread(target=drip).start()
    assert receive(pair[1])[0]["type"] == "ping"


def test_the_other_side_hangs_up(pair):
    pair[0].sendall(b"\x00\x00")  # half of the length, and then nothing
    pair[0].close()
    with pytest.raises(Closed):
        receive(pair[1])


def raw(header, body=b""):
    head = json.dumps(header).encode()
    return struct.pack(">I", len(head)) + head + body


@pytest.mark.parametrize("message", [
    struct.pack(">I", 64 * 1024 + 1),
    struct.pack(">I", 5) + b"hello",
    struct.pack(">I", 2) + b"\xff\xff",
    raw([1, 2, 3]),
    raw({"type": "run"}),
    raw({"shape": None, "size": 0}),
    raw({"type": "run", "shape": [1, 2], "size": 9}),
    raw({"type": "run", "shape": [-1, -2], "size": 8}, b"12345678"),
    raw({"type": "run", "shape": [1, 200_000_000], "size": 800_000_000}),
    raw({"type": "run", "shape": "abc", "size": 0}),
    raw({"type": "run", "shape": [0, 10**30], "size": 0}),
    raw({"type": "run", "shape": [True, 2], "size": 8}),
    struct.pack(">I", 60000) + b"[" * 60000,
])
def test_nonsense_is_refused(pair, message):
    pair[0].sendall(message)
    with pytest.raises(Closed):
        receive(pair[1])


def test_too_big_to_send(pair):
    with pytest.raises(ValueError):
        send(pair[0], {"type": "x", "text": "a" * 70_000})


def test_waiting_for_a_dead_worker_ends(pair):
    began = time.perf_counter()
    with pytest.raises(Closed):
        receive(pair[1], alive=lambda: time.perf_counter() - began < 0.3)
    assert time.perf_counter() - began >= 0.3


def test_sending_to_a_dead_worker_ends(pair):
    """Nobody reads on the other side, so at some point the buffers are full and send() gets stuck.

    Windows accepts even a very big message in one go, but not many of them.
    """
    began = time.perf_counter()
    with pytest.raises(Closed):
        for _ in range(100):
            send(pair[0], {"type": "run"}, torch.zeros(1, 1000, 896), alive=lambda: time.perf_counter() - began < 0.3)


def test_nobody_at_this_address():
    with socket.create_server(("127.0.0.1", 0)) as server:
        address = server.getsockname()
    with pytest.raises(Closed):
        connect(address, timeout=1)
