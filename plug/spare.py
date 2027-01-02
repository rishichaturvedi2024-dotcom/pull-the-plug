"""Find a spare worker, and keep one of them warm.

A warm spare already holds the layers of one stage, the one it protects, and
nearly all of its memory. When that stage dies, the spare only has to read the
last few tokens. There are two ways to keep its memory up to date:

    spare    pass on the memory that the protected worker makes, after each token
    follow   let the spare read the protected stage's log itself, a batch at a time

`spare` moves the memory twice, from that worker to us and from us to the
spare. `follow` sends only what is in the log anyway, and only once.
"""

import queue
import threading
import time

from plug.wire import Closed

LONGEST_QUEUE = 64  # jobs that may wait for a slow warm spare

# Seconds to wait until a spare picks up. When nobody is there, Linux says so
# at once, but Windows takes two seconds. The answer is waiting for us, so we
# don't give a dead spare that long.
KNOCK = 0.5


def find_worker(team, stage, purpose="stages", doubtful=True):
    """The first spare that answers and can load the layers of this stage.

    Without `doubtful`, we don't even try the ones that failed the last time.
    """
    trouble = "there is none"
    for address in list(team.spares):
        if address in team.doubtful and not doubtful:
            continue
        if team.reserve(address):  # if not, another thread is just talking to it
            try:
                return hire(team, address, stage, purpose)
            except Closed as problem:
                trouble = problem  # try the next one
    raise Closed(f"no spare worker can help: {trouble}")


def hire(team, address, stage, purpose="stages"):
    """Connect to a spare that we have reserved, and let it load the layers of this stage."""
    link = None
    try:
        link = team.open_link(address, purpose, KNOCK)
        if link.layers != team.layers[stage]:
            link.load(team.layers[stage])
        return link
    except Closed:
        if link:
            link.close()
        team.release(address, failed=True)
        raise


class WarmSpare:
    """Feeds one spare, in a thread of its own.

    The main loop only puts jobs in a queue and never waits here. That way a
    slow or dead spare can't slow down the answer.
    """

    def __init__(self, team, stage, batch):
        self.team = team
        self.stage = stage
        self.batch = batch
        self.link = None
        self.seen = {}        # conversation number -> how many of its tokens the spare holds
        self.useless = set()  # addresses that did not work
        self.taken = False
        self.jobs = queue.SimpleQueue()
        self.thread = threading.Thread(target=self._work, daemon=True)
        self.thread.start()

    def working(self):
        return self.thread.is_alive()

    # The main loop calls these three. They only leave a note for the thread.

    def store(self, log, position, memory):
        """For `spare`: here is what the protected stage just learned."""
        self._add_job(self._store, log, position, memory)

    def follow(self, log, until):
        """For `follow`: the protected stage has read its log up to token `until`."""
        self._add_job(self._follow, log, until)

    def forget(self, talk):
        """This conversation is over."""
        self.jobs.put((self._forget, talk))

    def take(self):
        """Stop the thread. Returns (link, what it has seen). The link is None if the spare is no use."""
        self.taken = True
        self.jobs.put((None,))
        self.thread.join()
        with self.team.lock:  # two stages can die at once, but only one may have it
            link, self.link = self.link, None
        if link:
            link.purpose = "stages"
        return link, self.seen

    def _add_job(self, *job):
        # A long queue means the spare is too slow. Then we skip this job. A
        # later one will find the gap, and fill it from the log.
        if self.jobs.qsize() < LONGEST_QUEUE:
            self.jobs.put(job)

    # Everything below runs in our own thread.

    def _work(self):
        tried = set(self.team.spares)  # now, because somebody may add one while we search
        try:
            self.link = find_worker(self.team, self.stage, "spare")
        except Closed:
            self.useless = tried
            return
        self.team.emit("warm", stage=self.stage, address=self.link.address)
        try:
            if self.link.run_number >= self.team.run_number:
                self.team.next_run(self.link.run_number)  # or it would refuse our messages as old
            while True:
                job, *details = self.jobs.get()
                if job is None:
                    return
                job(*details)
        except Closed:
            self.useless = {self.link.address}
            self.link.close()
            self.team.release(self.link.address, failed=True)
            self.link = None

    def _store(self, log, position, memory):
        if self.taken:
            return  # the stage died and we are needed now. The log has this piece too.
        self._read_log(log, position)
        if self.seen[log.talk] == position:
            self.seen[log.talk] = self.link.store(self.team.run_number, position, memory, log.talk)

    def _follow(self, log, until):
        if self.taken:
            return
        # A new conversation is read at once, and after that whole batches.
        # Reading 16 tokens together is much less work than 16 times one.
        if log.talk not in self.seen or until - self.seen[log.talk] >= self.batch:
            self._read_log(log, until)

    def _read_log(self, log, until):
        """Let the spare read the log up to token `until`, as far as the protected stage has answered."""
        if log.talk not in self.seen:
            self.link.start(self.team.run_number, log.talk)
            self.seen[log.talk] = 0
        seen = self.seen[log.talk]
        if seen < until:
            grid = log.since(self.stage, seen)[:, :until - seen]
            # If the log is shorter, this is an old job and a new question has begun.
            if grid.shape[1] == until - seen:
                clock, began = time.time(), time.perf_counter()
                self.link.read(self.team.run_number, seen, grid, log.talk, want_output=False)
                self.seen[log.talk] = until
                self.team.emit("followed", stage=self.stage, talk=log.talk, tokens=until - seen, until=until,
                               began=clock, ms=round(1000 * (time.perf_counter() - began), 2))

    def _forget(self, talk):
        if talk in self.seen:
            del self.seen[talk]
            self.link.forget(self.team.run_number, talk)
