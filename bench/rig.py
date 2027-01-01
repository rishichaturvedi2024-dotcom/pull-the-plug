"""The workers for an experiment, and the ways to hurt them.

Starting worker programs takes many seconds, so a Rig keeps them alive between
the runs. After a run in which somebody died it is repaired: whoever took over
keeps the job, and a new spare is started.
"""

import os
import threading
import time
import traceback
from contextlib import closing
from statistics import median

import torch

from bench.badwifi import BadWifi
from bench.library import same
from plug.coordinator import Coordinator
from plug.local import LocalCluster

STAGE = 1   # the worker we kill: the middle one of three
LIVE = 8    # tokens written one by one before the kill, see one_death
AFTER = 4   # tokens written after it
BATCH = 16  # for the method `follow`

# Reading a long text in one go takes a spare up to two seconds. If `auto` has
# not moved for longer than this, it has decided not to read.
AUTO_DECIDED = 4  # seconds

open_rigs = set()  # so that everything can be stopped if a run gets stuck


class Rig:
    """With `wifi` there is a BadWifi in front of every worker and every spare."""

    def __init__(self, model, threads, stages=3, spares=1, wifi=False):
        self.model = model
        self.wifi = wifi
        self.closed = False
        self.network = {}  # the BadWifi settings, also for spares that start later
        self.wifis = {}    # address the coordinator sees -> BadWifi
        self.dead = set()
        self.wanted_spares = spares
        # The maths library inside PyTorch reads this when a program starts.
        # It is the only limit that counts for every thread of that program.
        os.environ["OMP_NUM_THREADS"] = str(threads)
        self.cluster = LocalCluster(model, stages, spares, threads)
        open_rigs.add(self)
        self.workers = [self._address(real) for real in self.cluster.workers]
        self.spares = [self._address(real) for real in self.cluster.spares]

    def _address(self, real):
        if not self.wifi:
            return real
        wifi = BadWifi(real, **self.network)
        self.wifis[wifi.address] = wifi
        return wifi.address

    def _real(self, address):
        return self.wifis[address].target if self.wifi else address

    def team(self, kind=Coordinator, method="replay", on_event=None, **options):
        """A Coordinator or a Line for the workers we have now. Use it with closing()."""
        def listen(event):
            if event["type"] == "ready":
                # If a worker did not answer, a spare has its place from the start.
                self.workers = [tuple(stage["address"]) for stage in event["stages"]]
            if event["type"] == "recovered":
                self.workers[event["stage"]] = tuple(event["address"])
            if on_event:
                on_event(event)

        # No start_local: a new program needs seconds to start, and we want to
        # measure recovery, not how fast Python starts.
        return kind(self.model, list(self.workers), list(self.spares), method=method,
                    protect=STAGE, on_event=listen, **options)

    def set_network(self, delay_ms=0, jitter_ms=0, mbps=0):
        self.network = {"delay_ms": delay_ms, "jitter_ms": jitter_ms, "mbps": mbps}
        for wifi in self.wifis.values():
            wifi.set(**self.network)

    def kill(self, address):
        self.dead.add(address)
        self.cluster.kill(self._real(address))

    def program(self, address):
        """The running program behind an address."""
        return self.cluster.by_address[self._real(address)]

    def repair(self):
        """Call this after closing a team, so the next run finds a full house again.

        A worker that was replaced but still runs (a false alarm) is a spare now.
        """
        running = [address for address in self.wifis or self.cluster.by_address
                   if address not in self.dead]
        self.spares = [address for address in running if address not in self.workers]
        while len(self.spares) < self.wanted_spares:
            address = self._address(self.cluster.start_spare())
            self.dead.discard(address)  # the system may hand out a dead worker's port again
            self.spares.append(address)

    def fresh_spare(self):
        """Swap a used spare for an idle one. A used one has layers loaded, and
        then the next `replay` would look faster than it is."""
        self.kill(self.spares[0])
        self.repair()

    def close(self):
        self.closed = True
        open_rigs.discard(self)
        for wifi in self.wifis.values():
            wifi.close()
        self.cluster.close()


def write(team, ids, count, before_token=None):
    """Let the team write. Returns the tokens and the seconds each one took.

    before_token(n) is called before token n is asked for, counting from 0.
    That is the moment to pull a plug.
    """
    tokens, times = [], []
    with closing(team.generate(ids, max_new=count, stop=False)) as answer:
        for n in range(count):
            if before_token:
                before_token(n)
            began = time.perf_counter()
            tokens.append(next(answer))
            times.append(time.perf_counter() - began)
    return tokens, times


def wait_for_spare(team, method, batch=BATCH):
    """Wait until the spare holds as much as it can.

    In a real conversation it had minutes to get there. We give it the long
    text only a moment before the kill, so without this wait we would measure
    a spare that isn't ready yet.
    """
    if method not in ("spare", "follow", "auto"):
        return
    # `follow` waits for a full batch on purpose, so it may miss a part of one.
    enough = 1 if method == "spare" else batch
    began = moved = time.monotonic()
    before = None
    while (behind := team.spare_behind()) is None or behind >= enough:
        now = time.monotonic()
        if behind != before:
            before, moved = behind, now
        if method == "auto" and behind is not None and now - moved > AUTO_DECIDED:
            return  # it is connected but doesn't read: the conversation is too short for that
        if now - began > 60:
            raise RuntimeError(f"the spare did not get ready, it is behind by: {behind}")
        time.sleep(0.01)


def warm_up(team, story, method, batch=BATCH):
    """The first tokens after a start are slower than the rest, so write a few that don't count."""
    write(team, story.ids, 2)
    wait_for_spare(team, method, batch)


def one_death(rig, story, method, written, harm=None, live=LIVE, stage=STAGE, prepared=True, **options):
    """Let a worker die after `written` tokens, and measure the pause. Usually it is the middle one.

    Writing 300 tokens takes a minute, for every single run. So all but the
    last few are given to the model together with the question. Afterwards the
    log and the memory hold the same as if they had been written one by one.

    With `prepared` we also wait until the spare has caught up. That is the best
    case. The experiment `sequential` does without both.
    """
    live = min(live, written)
    given = written - live
    harm = harm or rig.kill
    behind = None

    def pull_the_plug(n):
        nonlocal behind
        if n == live:
            if prepared:
                wait_for_spare(team, method)
            behind = team.spare_behind()
            # Look up who does this job now. After a false alarm it is
            # somebody else than when we began.
            harm(rig.workers[stage])

    with closing(rig.team(method=method, **options)) as team:
        warm_up(team, story, method)
        tokens, times = write(team, story.ids + story.tokens[:given], live + AFTER, pull_the_plug)
    rig.repair()
    if not team.pauses:
        raise RuntimeError("the killed worker had no work, so there was no pause to measure")

    normal = median(times[1:live])  # not the first one, which reads all the given text
    return {
        "log_tokens": len(story.ids) + written, "ms_per_token": 1000 * normal,
        "reread": team.pauses[-1]["replayed"], **team.pauses[-1]["seconds"],
        # The pause seen from outside: how much longer this token took than a
        # normal one. It is a bit less than `total`, because a normal token
        # also has to be read once. If the two were far apart, the coordinator
        # would be measuring itself wrongly.
        "outside": times[live] - normal,
        "same_tokens": same(tokens, story.tokens[given:]),
        **({} if prepared else {"spare_behind": "" if behind is None else behind}),
    }


def rotate(cases, repeat):
    """Start with a different case in each repeat. If the laptop gets warm and
    slow, that should not always hit the same method."""
    start = repeat % len(cases)
    return cases[start:] + cases[:start]


def within(seconds, threads, function, *args, **options):
    """Run a function, but don't wait for it for ever. Returns (result, problem).

    Python can't stop a thread from outside. So if it is stuck, we stop all
    workers: whatever it was waiting for then ends with an error.
    """
    box = {}

    def work():
        torch.set_num_threads(threads)  # this limit only counts for the thread that sets it
        try:
            box["result"] = function(*args, **options)
        except Exception as problem:
            traceback.print_exc()
            box["problem"] = f"{type(problem).__name__}: {problem}"

    thread = threading.Thread(target=work, daemon=True)
    thread.start()
    thread.join(seconds)
    if "result" in box:
        return box["result"], None
    problem = box.get("problem", f"no result after {seconds:.0f} s")
    for rig in list(open_rigs):
        rig.close()
    thread.join(10)
    return None, problem
