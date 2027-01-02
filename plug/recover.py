"""Put another worker in the place of a dead one, and give it the memory it needs.

There is one idea behind all methods: a replacement whose memory ends at token
k needs the log from token k on.

    restart          every stage starts again at token 0 (simple and slow)
    replay           only the replacement starts at token 0, the others keep their memory
    spare, follow    a warm spare already holds nearly all tokens, so k is almost at the end
                     (spare.py keeps it warm)
    auto             like replay while the conversation is short, and like follow after that

One warm spare protects one stage. With enough spares, every stage can have its own.
"""

import time

from plug.spare import WarmSpare, find_worker, hire
from plug.wire import Closed

WITH_A_WARM_SPARE = ("spare", "follow", "auto")
TRIES = 5  # how often we look for a replacement before we give up


class CannotRecover(RuntimeError):
    """We ran out of workers."""


class Recovery:
    """Swaps dead workers in the team's `links` for living ones."""

    def __init__(self, team, method, protect, start_local, batch, longest_pause):
        self.team = team
        self.method = method
        self.protect = protect
        self.start_local = start_local
        self.batch = batch
        self.longest_pause = longest_pause
        self.warm = {}  # stage -> its WarmSpare, which may have stopped working

    def fill(self, stage):
        """Find a worker for a stage that has none when we start."""
        self._replace(stage, {"stages": set()})

    def arm(self):
        """Give each protected stage a warm spare, as far as there are any. The first ones go first."""
        if self.method not in WITH_A_WARM_SPARE:
            return
        with self.team.lock:
            for stage in self.protect:
                busy = sum(warm.working() for warm in self.warm.values())
                if not self.is_warm(stage) and busy < len(set(self.team.spares)):
                    self.warm[stage] = WarmSpare(self.team, stage, self.batch)

    def is_warm(self, stage):
        return stage in self.warm and self.warm[stage].working()

    def forget(self, talk, stage=None):
        """This conversation is over, so the warm spare of this stage (or all) can drop its memory."""
        for protected, warm in list(self.warm.items()):
            if stage in (None, protected):
                warm.forget(talk)
        self.arm()  # a dead worker may have come back in the meantime

    def wants_memory(self, stage):
        """Should this stage send us its new memory, for the warm spare?"""
        return self.method == "spare" and self.is_warm(stage)

    def feed_spare(self, stage, log, new, seconds, memory=None):
        """Call this after a stage has read `new` tokens in so many seconds. It never waits."""
        if self.method not in WITH_A_WARM_SPARE or stage not in self.protect:
            return
        tried = self.warm[stage].useless if stage in self.warm else set()
        if not self.is_warm(stage) and set(self.team.spares) - tried:
            self.arm()  # there is a spare that we haven't tried
        until = log.length(stage)
        if until == new:  # this was the question, read in one go. A replay reads just like that.
            log.seconds_per_token = seconds / new
        if stage not in self.warm:
            return  # there are fewer spares than stages
        if self.method == "spare":
            if memory is not None:
                self.warm[stage].store(log, until - memory.shape[3], memory)
        elif self.method == "follow" or self._replay_is_slow(log, until):
            self.warm[stage].follow(log, until)

    def _replay_is_slow(self, log, tokens):
        """For `auto`: is it time to start following? Until then, being prepared costs nothing."""
        if log.seconds_per_token is None:
            return True  # we could not measure it, so we better prepare
        return tokens * log.seconds_per_token > self.longest_pause

    def recover(self, stage, log, new, began):
        """Replace the dead worker of `stage`. `began` is when we last saw progress.

        Returns (stage, output). The output is for the `new` newest tokens of
        this conversation, the ones that the dead worker still owed us. After
        a restart it is the last stage's output, because all of them have read.
        """
        noticed = time.perf_counter()
        notes = {"stages": set()}  # what we did, for the report
        for _ in range(TRIES):
            try:
                if self.method == "restart":
                    stage, output = self._restart(log, new, notes)
                else:
                    output = self._replay(stage, log, new, notes)
                self._report(notes, began, noticed)
                self.arm()
                return stage, output
            except Closed as problem:
                trouble = problem  # the replacement died too, so take the next one
                if not self.team.logs:
                    break  # the team was closed while we were busy, so nobody waits for us
                if not self.start_local:
                    time.sleep(self.team.patience)  # perhaps somebody comes back
        raise CannotRecover(f"no replacement for stage {stage}, after up to {TRIES} tries: {trouble}")

    def close(self):
        for warm in list(self.warm.values()):
            link, _ = warm.take()
            if link:
                link.close()

    def _replay(self, stage, current, new, notes):
        """The new worker reads what it is missing, of every conversation."""
        seen = self._replace(stage, notes)
        link, run = self.team.links[stage], self.team.run_number
        notes["replayed"] = 0
        output = None
        for log in list(self.team.logs):
            have = seen.get(log.talk, 0)
            if not have:
                link.start(run, log.talk)
            unread = log.since(stage, have)
            if unread.shape[1]:
                result, _ = link.read(run, have, unread, log.talk, want_output=log is current)
                notes["replayed"] += unread.shape[1]
                if log is current:
                    # The output for older tokens was passed on before the death.
                    output = result[:, -new:]
        return output

    def _restart(self, log, new, notes):
        """Every worker forgets everything and reads the whole conversation again."""
        team = self.team
        last = len(team.links) - 1
        for stage, link in enumerate(team.links):
            if not link.heartbeat.alive():
                self._replace(stage, notes)
        for link in team.links:
            link.start(team.run_number)
        grid = log.since(0, 0)
        notes["replayed"] = grid.shape[1]
        if not grid.shape[1]:
            return last, None  # it died before the question was sent
        for stage, link in enumerate(team.links):
            # Stages after the dead one never got the newest tokens. Log them now.
            log.add(stage, grid[:, log.length(stage):])
            grid, _ = link.read(team.run_number, 0, grid)
        return last, grid[:, -new:]

    def _replace(self, stage, notes):
        """Put a new worker in this place. Returns what it has seen: {conversation: tokens}."""
        team = self.team
        if team.links[stage]:
            team.retire(team.links[stage])
        link, seen, notes["method"] = self._find(stage)
        team.put_to_work(stage, link)
        team.next_run(link.run_number)
        notes["stages"].add(stage)
        notes["found"] = time.perf_counter()
        return seen

    def _find(self, stage):
        """The best replacement we can get, what it has seen, and the method this makes possible."""
        if stage in self.warm:
            link, seen = self.warm[stage].take()
            if link:
                return link, seen, self.method
        cold = "restart" if self.method == "restart" else "replay"
        others = [warm for protected, warm in list(self.warm.items()) if protected != stage]
        if others:
            try:
                return find_worker(self.team, stage, doubtful=False), {}, cold
            except Closed:
                pass
        for warm in others:
            # Nobody else is left, so a warm spare has to change jobs. Workers that failed
            # may be back, but asking a dead one takes half a second on Windows. This one lives.
            link, _ = warm.take()
            if link:
                link.close()
                self.team.release(link.address)
                try:
                    return find_worker(self.team, stage, doubtful=False), {}, cold
                except Closed:
                    pass  # it died just now
        try:
            return find_worker(self.team, stage), {}, cold
        except Closed as problem:
            trouble = str(problem)
        if not self.start_local:
            raise Closed(trouble)
        try:
            address = self.start_local(*self.team.layers[stage])
        except Exception as problem:
            raise Closed(f"could not start a local worker: {problem!r}") from problem
        self.team.release(address)  # now it is a spare like any other
        if not self.team.reserve(address):
            raise Closed("another stage took the new worker")
        return hire(self.team, address, stage), {}, cold

    def _report(self, notes, began, noticed):
        """Tell the world how long this took. Two deaths in one pause are two events."""
        team, now = self.team, time.perf_counter()
        seconds = {"notice": noticed - began, "find": notes["found"] - noticed,
                   "replay": now - notes["found"], "total": now - began}
        for stage in sorted(notes["stages"]):
            event = team.emit(
                "recovered", stage=stage, address=team.links[stage].address, method=notes["method"],
                run=team.run_number, replayed=notes["replayed"], seconds=seconds,
            )
            team.pauses.append(event)
            for log in list(team.logs):
                if log.diary_number is not None:
                    team.diary.pause(log.diary_number, event)
