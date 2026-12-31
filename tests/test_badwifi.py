"""The bad network must be bad only in the ways we asked for.

A plain echo program plays the worker here, so these tests need no model.
"""

import os
import socket
import threading
import time

import pytest

from bench.badwifi import BadWifi


class Echo:
    """Sends back whatever it receives."""

    def __init__(self):
        self.listener = socket.create_server(("127.0.0.1", 0))
        self.address = self.listener.getsockname()[:2]
        self.connections = []
        threading.Thread(target=self._accept, daemon=True).start()

    def _accept(self):
        while True:
            try:
                sock, _ = self.listener.accept()
            except OSError:
                return
            self.connections.append(sock)
            threading.Thread(target=self._echo, args=(sock,), daemon=True).start()

    def _echo(self, sock):
        try:
            while data := sock.recv(65536):
                sock.sendall(data)
        except OSError:
            pass
        sock.close()

    def hang_up(self):
        for sock in self.connections:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

    def close(self):
        self.hang_up()
        self.listener.close()


@pytest.fixture
def echo():
    server = Echo()
    yield server
    server.close()


def connect(address):
    sock = socket.create_connection(address, timeout=10)
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    return sock


def receive_exactly(sock, size):
    parts = bytearray()
    while len(parts) < size:
        data = sock.recv(size - len(parts))
        assert data, "the connection closed too early"
        parts += data
    return bytes(parts)


def round_trip(sock, message=b"hello"):
    """Seconds until the echo of a message is back."""
    began = time.perf_counter()
    sock.sendall(message)
    assert receive_exactly(sock, len(message)) == message
    return time.perf_counter() - began


def send_and_collect(sock, message):
    """Send something too big for the socket's buffers, reading at the same time."""
    sender = threading.Thread(target=sock.sendall, args=(message,), daemon=True)
    sender.start()
    answer = receive_exactly(sock, len(message))
    sender.join()
    return answer


def test_delay_is_added_in_each_direction(echo):
    with BadWifi(echo.address, delay_ms=50) as wifi, connect(wifi.address) as sock:
        seconds = round_trip(sock)
    assert 0.10 <= seconds < 0.25


def test_delay_does_not_limit_how_much_fits_on_the_way(echo):
    # Twenty messages in flight at once should take one round trip, not twenty.
    with BadWifi(echo.address, delay_ms=50) as wifi, connect(wifi.address) as sock:
        began = time.perf_counter()
        for _ in range(20):
            sock.sendall(b"x" * 100)
            time.sleep(0.001)
        receive_exactly(sock, 2000)
        assert time.perf_counter() - began < 0.5


def test_nothing_is_lost_or_reordered_by_jitter(echo):
    message = os.urandom(2_000_000)
    with BadWifi(echo.address, delay_ms=1, jitter_ms=20) as wifi, connect(wifi.address) as sock:
        assert send_and_collect(sock, message) == message


def test_speed_limit(echo):
    size = 500_000                 # 4 megabits
    with BadWifi(echo.address, mbps=20) as wifi, connect(wifi.address) as sock:
        began = time.perf_counter()
        send_and_collect(sock, os.urandom(size))
        seconds = time.perf_counter() - began
    # 0.2 s to get there. The echo comes back at the same time as the rest is
    # still being sent, so the whole thing takes only a little longer.
    assert 0.19 <= seconds < 0.5


def test_a_big_transfer_does_not_starve_a_heartbeat(echo):
    with BadWifi(echo.address, mbps=10) as wifi:
        with connect(wifi.address) as work, connect(wifi.address) as heartbeat:
            busy = threading.Thread(target=send_and_collect,
                                    args=(work, bytes(1_000_000)), daemon=True)
            busy.start()           # needs about 0.8 s of the link
            time.sleep(0.1)
            assert round_trip(heartbeat) < 0.3
            busy.join()


def test_settings_can_change_while_running(echo):
    with BadWifi(echo.address) as wifi, connect(wifi.address) as sock:
        assert round_trip(sock) < 0.05
        wifi.set(delay_ms=60)
        assert round_trip(sock) >= 0.12
        wifi.set(delay_ms=0)
        assert round_trip(sock) < 0.05


def test_cut_is_silent_and_restore_delivers_everything(echo):
    with BadWifi(echo.address) as wifi, connect(wifi.address) as sock:
        round_trip(sock)
        wifi.cut()
        sock.sendall(b"are you there?")
        sock.settimeout(0.3)
        with pytest.raises(TimeoutError):   # silence, not a closed connection
            sock.recv(100)
        wifi.restore()
        sock.settimeout(10)
        assert receive_exactly(sock, 14) == b"are you there?"


def test_a_death_during_a_cut_is_not_heard_until_restore(echo):
    with BadWifi(echo.address) as wifi, connect(wifi.address) as sock:
        round_trip(sock)
        wifi.cut()
        echo.hang_up()
        sock.settimeout(0.3)
        with pytest.raises(TimeoutError):
            sock.recv(100)
        wifi.restore()
        sock.settimeout(10)
        assert sock.recv(100) == b""


def test_closing_travels_both_ways(echo):
    with BadWifi(echo.address) as wifi:
        with connect(wifi.address) as sock:
            round_trip(sock)
            echo.hang_up()                  # the worker dies
            assert sock.recv(100) == b""

        sock = connect(wifi.address)        # and now the coordinator leaves
        round_trip(sock)
        sock.close()
        worker_side = echo.connections[-1]
        deadline = time.time() + 5
        while worker_side.fileno() != -1 and time.time() < deadline:
            time.sleep(0.01)
        assert worker_side.fileno() == -1   # the echo saw the end and closed


def test_no_worker_behind_it_looks_like_a_closed_connection():
    with socket.create_server(("127.0.0.1", 0)) as unused:
        nobody = unused.getsockname()[:2]
    with BadWifi(nobody) as wifi, connect(wifi.address) as sock:
        try:
            assert sock.recv(100) == b""
        except ConnectionError:
            pass  # Windows may call the same thing a reset


def test_close_ends_every_connection(echo):
    wifi = BadWifi(echo.address)
    sock = connect(wifi.address)
    round_trip(sock)
    wifi.close()
    try:
        assert sock.recv(100) == b""
    except ConnectionError:
        pass
    sock.close()
