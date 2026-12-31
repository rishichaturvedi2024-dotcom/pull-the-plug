"""A bad network, on purpose.

On one laptop the network is perfect, so nothing interesting ever goes wrong.
This small program stands between the coordinator and one worker and spoils
things in a way we control:

    coordinator  <--->  BadWifi  <--->  worker

The coordinator is given BadWifi's address instead of the worker's. Neither
side can tell the difference, so no other code has to change.

You can set, while it is running:

    delay_ms    how long every byte travels, one way. It is added in both
                directions, so a question and its answer take 2 x delay_ms.
    jitter_ms   extra delay, a random amount between 0 and this, one way.
    mbps        how many megabits fit through each second, in each direction.
                All connections to this worker share it, so a big grid can hold
                up a heartbeat, just like on a real network.

cut() is the Wi-Fi dropping: nothing gets through, but nobody is told that the
connection is gone. restore() brings it back.

Why is there no 'loss' setting? Because our programs talk over TCP, and TCP
never shows a lost packet to them. It notices the gap, sends the packet again
and hands everything over in the right order. All the program sees is that some
bytes came late. So on this side of TCP, loss *is* delay: a little loss looks
like jitter, and total loss looks like cut(). Dropping bytes here would not
imitate a bad network, it would imitate a broken TCP, which nobody has.

One thing is not imitated: opening a connection is instant, because the
coordinator is really connecting to BadWifi on the same machine.

By hand (then type cut, restore or quit):

    python -m bench.badwifi --target 127.0.0.1:9102 --port 9202 --delay 20 --mbps 20
"""

import argparse
import queue
import random
import socket
import sys
import threading
import time

BIG_PACKET = 64 * 1024   # used when there is no speed limit
SMALL_PACKET = 4 * 1024  # with a limit: small, so connections take turns often
SLACK = 0.002            # seconds; see Link.send


class Link:
    """One direction of the network. Only one packet can use it at a time."""

    def __init__(self):
        self.lock = threading.Lock()
        self.busy_until = 0.0

    def send(self, size, mbps):
        """Wait for our turn, then return the moment the last bit has left."""
        if mbps is None:
            return time.perf_counter()
        with self.lock:
            start = max(time.perf_counter(), self.busy_until)
            self.busy_until = start + size * 8 / (mbps * 1_000_000)
            finished = self.busy_until
        # Waiting here is what slows the sender down. We stop waiting 2 ms early
        # because sleep() always oversleeps a little, and without that slack the
        # link would stand idle between packets and be slower than we promised.
        sleep_until(finished - SLACK)
        return finished


class BadWifi:
    def __init__(self, target, delay_ms=0, jitter_ms=0, mbps=None,
                 host="127.0.0.1", port=0):
        self.target = target
        self.delay_ms = delay_ms
        self.jitter_ms = jitter_ms
        self.mbps = mbps or None

        self.to_worker = Link()
        self.from_worker = Link()
        self.connected = threading.Event()  # cleared while the Wi-Fi is cut
        self.connected.set()
        self.closing = False
        self.sockets = set()

        self.listener = socket.create_server((host, port))
        # A short timeout lets the loop below notice close(). Closing a socket
        # does not wake a thread that is waiting in accept() on Linux.
        self.listener.settimeout(0.2)
        self.address = self.listener.getsockname()[:2]
        start_thread(self._accept)

    # ---- the controls ----

    def set(self, delay_ms=None, jitter_ms=None, mbps=None):
        """Change some settings. The ones left out stay as they are.

        mbps=0 removes the speed limit (None already means "leave it alone").
        """
        if delay_ms is not None:
            self.delay_ms = delay_ms
        if jitter_ms is not None:
            self.jitter_ms = jitter_ms
        if mbps is not None:
            self.mbps = mbps or None

    def cut(self):
        self.connected.clear()

    def restore(self):
        self.connected.set()

    def close(self):
        self.closing = True
        self.connected.set()  # let waiting threads go, so they can finish
        self.listener.close()
        for sock in list(self.sockets):
            self._hang_up(sock)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    # ---- the inside ----

    def _accept(self):
        while not self.closing:
            try:
                near, _ = self.listener.accept()
            except TimeoutError:
                continue
            except OSError:
                return  # close() was called
            start_thread(self._join, near)

    def _join(self, near):
        """Connect one coordinator socket to the worker, both ways."""
        self.sockets.add(near)
        try:
            far = socket.create_connection(self.target, timeout=3)
        except OSError:
            self._hang_up(near)  # no worker there: the caller should see that
            return
        self.sockets.add(far)
        if self.closing:  # close() ran while we were connecting
            self._hang_up(near)
            self._hang_up(far)
            return
        for sock in (near, far):
            sock.settimeout(None)
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        directions = [self._start_direction(near, far, self.to_worker),
                      self._start_direction(far, near, self.from_worker)]
        for writer in directions:
            writer.join()
        self._hang_up(near)
        self._hang_up(far)

    def _start_direction(self, source, sink, link):
        # Two threads per direction. The first reads and decides when each piece
        # should arrive, the second waits for that moment. With a single thread,
        # a 50 ms delay would also mean only one piece every 50 ms.
        #
        # One queue and one writer are also why bytes can't change places.
        on_the_way = queue.Queue()
        start_thread(self._read, source, link, on_the_way)
        return start_thread(self._write, sink, on_the_way)

    def _read(self, source, link, on_the_way):
        last_arrival = 0.0
        while True:
            self.connected.wait()
            mbps = self.mbps
            data = read_some(source, SMALL_PACKET if mbps else BIG_PACKET)
            left = link.send(len(data), mbps)
            delay = self.delay_ms + random.uniform(0, self.jitter_ms)
            # Never before the previous piece, however lucky the jitter is.
            last_arrival = max(last_arrival, left + delay / 1000)
            on_the_way.put((last_arrival, data))
            if not data:
                return  # this side has hung up; that news travels like data

    def _write(self, sink, on_the_way):
        while True:
            arrival, data = on_the_way.get()
            sleep_until(arrival)
            self.connected.wait()  # pieces caught by a cut wait here
            if not data:
                self._stop_writing(sink)
                return
            try:
                sink.sendall(data)
            except OSError:
                # The receiver is gone. The sender finds out from the other
                # direction, whose reader gets the same bad news.
                return

    def _stop_writing(self, sock):
        """Tell this side that no more is coming.

        We don't close the socket outright: an answer may still be on its way
        in the other direction, and closing would throw it away.
        """
        try:
            sock.shutdown(socket.SHUT_WR)
        except OSError:
            pass  # it was already closed

    def _hang_up(self, sock):
        self.sockets.discard(sock)
        try:
            sock.shutdown(socket.SHUT_RDWR)  # wakes a thread stuck in recv()
        except OSError:
            pass
        sock.close()


def read_some(sock, size):
    """Up to `size` bytes, or b"" once the other side is gone."""
    try:
        return sock.recv(size)
    except OSError:
        return b""  # a killed program resets the connection; same thing to us


def sleep_until(moment):
    wait = moment - time.perf_counter()
    if wait > 0:
        time.sleep(wait)


def start_thread(function, *args):
    # daemon: a forgotten connection must not keep the program from ending
    thread = threading.Thread(target=function, args=args, daemon=True)
    thread.start()
    return thread


def parse_address(text):
    host, port = text.rsplit(":", 1)
    return host, int(port)


def main():
    parser = argparse.ArgumentParser(description="Put a bad network in front of one worker.")
    parser.add_argument("--target", required=True, type=parse_address,
                        help="the worker, for example 127.0.0.1:9102")
    parser.add_argument("--host", default="127.0.0.1", help="where to listen")
    parser.add_argument("--port", type=int, default=0, help="0 picks a free port")
    parser.add_argument("--delay", type=float, default=0, help="milliseconds, one way")
    parser.add_argument("--jitter", type=float, default=0, help="milliseconds, one way")
    parser.add_argument("--mbps", type=float, default=None, help="megabits per second")
    args = parser.parse_args()

    with BadWifi(args.target, args.delay, args.jitter, args.mbps,
                 args.host, args.port) as wifi:
        print(f"ready {wifi.address[1]}", flush=True)
        print("type cut, restore or quit", flush=True)
        for line in sys.stdin:
            command = line.strip().lower()
            if command == "quit":
                return
            if command == "cut":
                wifi.cut()
            elif command == "restore":
                wifi.restore()
        # No keyboard attached (started by a script): run until stopped.
        while True:
            time.sleep(1)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
