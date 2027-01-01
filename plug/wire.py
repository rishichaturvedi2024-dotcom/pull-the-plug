"""Send and receive messages over a network connection.

A connection (a "socket") only carries a stream of bytes. It does not know
where one message ends and the next one begins, so we have to mark that
ourselves. Every message looks like this:

    4 bytes            how long the header is
    the header         JSON text, for example {"type": "ping", "n": 7, ...}
    the grid's bytes   only if the message carries a grid of numbers

The header says how many bytes of numbers follow, so the reader always knows
exactly how much to read.
"""

import json
import math
import socket
import struct

import numpy as np
import torch

MAX_HEADER = 64 * 1024          # 64 KB
MAX_BODY = 512 * 1024 * 1024    # 512 MB
TRY_FOR = 0.1                   # seconds to wait before checking if the other side still lives


class Closed(ConnectionError):
    """This connection is finished: the other side is gone, or it sent nonsense."""


def connect(address, timeout=3.0):
    """Open a connection to (host, port)."""
    try:
        sock = socket.create_connection(tuple(address), timeout=timeout)
    except OSError as problem:
        raise Closed(f"could not reach {address[0]}:{address[1]} ({problem})") from problem
    send_at_once(sock)
    # From here on, no single wait is longer than this. See send and receive.
    sock.settimeout(TRY_FOR)
    return sock


def send_at_once(sock):
    """Normally small messages are held back for a moment, to group them. We want them out now."""
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)


def send(sock, header, grid=None, alive=None):
    """Send one message and return its size in bytes.

    `alive` is a function that says if the other side is still there. Without
    it, we keep trying for as long as it takes.
    """
    body = b"" if grid is None else grid_to_bytes(grid)
    shape = None if grid is None else list(grid.shape)
    head = json.dumps({**header, "shape": shape, "size": len(body)}).encode("utf-8")
    if len(head) > MAX_HEADER or len(body) > MAX_BODY:
        raise ValueError(f"message too big: header {len(head)} bytes, grid {len(body)} bytes")

    message = memoryview(struct.pack(">I", len(head)) + head + body)
    sent = 0
    while sent < len(message):
        try:
            # send() may take only a part of what we give it, so we keep count.
            sent += sock.send(message[sent:])
        except TimeoutError:
            check(alive)
        except OSError as problem:
            raise Closed(f"connection lost while sending ({problem})") from problem
    return len(message)


def receive(sock, alive=None, on_data=None):
    """Wait for one message and return (header, grid). The grid is None if there was none.

    We add one thing to the header: "bytes", the size of the whole message.
    `on_data` is called each time some bytes arrive.
    """
    length = struct.unpack(">I", read_exactly(sock, 4, alive, on_data))[0]
    if length > MAX_HEADER:
        raise Closed(f"refused a header of {length} bytes")
    head = read_exactly(sock, length, alive, on_data)
    try:
        header = json.loads(head.decode("utf-8"))
        shape = header["shape"]
        size = body_size(shape)
        # Check the promise before we read: a bad message could ask for all our memory.
        if header["size"] != size or size > MAX_BODY or not isinstance(header["type"], str):
            raise ValueError(f"shape {shape} does not fit size {header['size']}")
        grid = None if shape is None else torch.empty(shape)  # also refuses impossible shapes
    except Exception as problem:  # there are many ways to write nonsense
        raise Closed(f"refused a message ({problem!r})") from problem
    body = read_exactly(sock, size, alive, on_data)
    header["bytes"] = 4 + length + size
    return header, grid if grid is None else bytes_to_grid(body, shape)


def body_size(shape):
    """How many bytes a grid of this shape takes: 4 for each number."""
    if shape is None:
        return 0
    if any(type(side) is not int or side < 0 for side in shape):
        raise ValueError(f"strange shape {shape}")
    return 4 * math.prod(shape)


def read_exactly(sock, count, alive, on_data=None):
    """Read exactly `count` bytes. They can arrive in any number of pieces."""
    data = bytearray(count)
    view = memoryview(data)
    filled = 0
    while filled < count:
        try:
            got = sock.recv_into(view[filled:])
        except TimeoutError:
            check(alive)
            continue
        except OSError as problem:
            raise Closed(f"connection lost while reading ({problem})") from problem
        if got == 0:  # this is how a socket says "the other side hung up"
            raise Closed("the other side closed the connection")
        filled += got
        if on_data:
            on_data()
    return data


def check(alive):
    """Called when nothing moved for a moment. Stop waiting if the other side was declared dead."""
    if alive is not None and not alive():
        raise Closed("the other side was declared dead")


def grid_to_bytes(grid):
    """'<f4' means: little-endian, 4 bytes per number. Every computer then reads it the same way."""
    return grid.detach().contiguous().numpy().astype("<f4").tobytes()


def bytes_to_grid(body, shape):
    return torch.from_numpy(np.frombuffer(body, dtype="<f4").reshape(shape))
