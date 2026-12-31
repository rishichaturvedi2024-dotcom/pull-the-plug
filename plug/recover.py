"""Put another worker in the place of a dead one, and give it the memory it needs.

There is one idea behind all three methods: a replacement whose memory ends at
token k needs the log from token k on.

    restart   every stage starts again at token 0 (simple and slow)
    replay    only the replacement starts at token 0, the others keep their memory
    spare     a warm spare already holds nearly all tokens, so k is almost at the end
"""

import queue
import threading
import time

from plug.heartbeat import Link
from plug.wire import Closed

TRIES = 5         # how often we look for a replacement before we give up
LONGEST_QUEUE = 64  # memory pieces that may wait for a slow warm spare


class CannotRecover(RuntimeError):
    """We ran out of workers."""


class WarmSpare:
    """A spare that is kept up to date with one stage, by a thread of its own.

    The main loop only puts jobs in a queue and never waits here. That way a
    slow or dead spare can't slow down the answer.
    """

    def __init__(self, team, stage):
        self.team = team
        self.stage = stage
        self.addresses = list(team.spares)
        self.link = None
        self.seen = 0
        self.taken = False
        self.jobs = queue.SimpleQueue()
        self.start()
        self.thread = threading.Thread(target=self._work, daemon=True)
        self.thread.start()

    def working(self):
        return self.thread.is_alive()

    def start(self):
        """A new question begins, so forget the old one."""
        self.jobs.put((self._start,))

    def give(self, position, memory):
        """Pass on what the protected stage just learned."""
        # If the queue is long, the spare is too slow. Then we skip this
        # piece, and _store will find the gap and fill it from the log.
        if self.jobs.qsize() < LONGEST_QUEUE:
            self.jobs.put((self._store, position, memory))

    def take(self):
        """Stop the thread and return (link, tokens it holds). The link is None if the spare is no use."""
        self.taken = True
        self.jobs.put((None,))
        self.thread.join()
        link, self.link = self.link, None
        return link, self.seen

    def _work(self):
        try:
            self.link = find_worker(self.team, self.addresses, self.stage)
            if self.link.run_number > self.team.run_number:
                self.team.next_run(self.link.run_number)  # or it would refuse our messages as old
            while True:
                job, *details = self.jobs.get()
                if job is None:
                    return
                job(*details)
        except Closed:
            if self.link:
                self.link.close()
            self.link = None

    def _start(self):
        self.link.start(self.team.run_number)
        self.seen = 0

    def _store(self, position, memory):
        if self.taken:
            return  # the stage died and we are needed now. The log has this piece too.
        missing = position - self.seen
        if missing:
            grid = self.team.log.since(self.stage, self.seen)[:, :missing]
            if grid.shape[1] < missing:
                return  # an old job: the log already belongs to the next question
            self.link.read(self.team.run_number, self.seen, grid)
        self.seen = self.link.store(self.team.run_number, position, memory)


def find_worker(team, addresses, stage):
    """The first worker that answers and can load the layers of this stage."""
    for address in addresses:
        link = None
        try:
            link = Link(address, team.every, team.patience)
            if link.layers != team.layers[stage]:
                link.load(team.layers[stage])
            return link
        except Closed:
            if link:
                link.close()
    raise Closed("no spare worker answers")


class Recovery:
    """`team` is the coordinator. We swap workers in its `links` and use its `log`."""

    def __init__(self, team, method, protect, start_local):
        self.team = team
        self.method = method
        self.protect = protect
        self.start_local = start_local
        self.warm = None
        self.arm()

    def arm(self):
        """Pick a warm spare, unless we have one that works."""
        if self.method == "spare" and not (self.warm and self.warm.working()):
            self.warm = WarmSpare(self.team, self.protect)

    def new_question(self):
        if self.warm and self.warm.working():
            self.warm.start()
        else:
            self.arm()  # a dead worker may have come back in the meantime

    def wants_memory(self, stage):
        """Should this stage send us its new memory, for the warm spare?"""
        if self.method != "spare" or stage != self.protect:
            return False
        if self.warm.addresses != self.team.spares:
            self.arm()  # somebody added a spare while we were running
        return self.warm.working()

    def recover(self, stage, new):
        """Replace the dead worker of `stage` and read the `new` newest tokens again.

        Returns (stage, output). The output is what this stage owes the next
        one. After a restart it is the last stage's, because all have read.
        """
        noticed = time.perf_counter()
        self.replaced = set()
        for _ in range(TRIES):
            try:
                if self.method == "restart":
                    result = self._restart(new)
                else:
                    result = self._replay(stage, new)
                self._report(noticed)
                self.arm()
                return result
            except Closed as problem:
                trouble = problem  # the replacement died too, so take the next one
                if not self.start_local:
                    time.sleep(self.team.patience)  # perhaps somebody comes back
        raise CannotRecover(f"no replacement for stage {stage} after {TRIES} tries: {trouble}")

    def close(self):
        if self.warm:
            link, _ = self.warm.take()
            if link:
                link.close()

    def _replay(self, stage, new):
        seen = self._replace(stage)
        unread = self.team.log.since(stage, seen)
        self.reread = unread.shape[1]
        if not self.reread:
            return stage, None  # it died before the question was sent
        output, _ = self.team.links[stage].read(self.team.run_number, seen, unread)
        # The output for older tokens was already passed on, before the death.
        return stage, output[:, -new:]

    def _restart(self, new):
        team = self.team
        for stage, link in enumerate(team.links):
            if not link.heartbeat.alive():
                self._replace(stage)
        for link in team.links:
            link.start(team.run_number)
        grid = team.log.since(0, 0)
        self.reread = grid.shape[1]
        if not self.reread:
            return len(team.links) - 1, None
        for stage, link in enumerate(team.links):
            # Stages after the dead one never got the newest tokens. Log them now.
            team.log.add(stage, grid[:, team.log.length(stage):])
            grid, _ = link.read(team.run_number, 0, grid)
        return len(team.links) - 1, grid[:, -new:]

    def _replace(self, stage):
        """Put a new worker in this place. Returns how many tokens it already holds."""
        team = self.team
        old = team.links[stage]
        old.close()
        if old.address not in team.spares:
            team.spares.append(old.address)  # at the end: it may come back one day

        link, seen = self._find(stage)
        if link.address in team.spares:
            team.spares.remove(link.address)
        team.put_to_work(stage, link)
        team.next_run(link.run_number)
        if not seen:
            link.start(team.run_number)
        self.replaced.add(stage)
        self.found = time.perf_counter()
        return seen

    def _find(self, stage):
        """The best replacement we can get, and how many tokens it already holds."""
        spares = list(self.team.spares)
        self.used = "restart" if self.method == "restart" else "replay"
        if self.warm:
            link, seen = self.warm.take()
            if link and stage == self.protect:
                self.used = "spare"
                return link, seen
            if link:
                # It holds other layers, but it can load ours if nobody else is left.
                link.close()
                spares.sort(key=lambda address: address == link.address)
        try:
            return find_worker(self.team, spares, stage), 0
        except Closed:
            if not self.start_local:
                raise
        try:
            address = self.start_local(*self.team.layers[stage])
        except Exception as problem:
            raise Closed(f"could not start a local worker: {problem}") from problem
        return find_worker(self.team, [address], stage), 0

    def _report(self, noticed):
        """Tell the world how long this took. Two deaths in one pause are two events."""
        team = self.team
        now = time.perf_counter()
        seconds = {
            "notice": noticed - team.last_progress, "find": self.found - noticed,
            "replay": now - self.found, "total": now - team.last_progress,
        }
        for stage in sorted(self.replaced):
            team.pauses.append(team.emit(
                "recovered", stage=stage, address=team.links[stage].address, method=self.used,
                run=team.run_number, replayed=self.reread, seconds=seconds,
            ))
