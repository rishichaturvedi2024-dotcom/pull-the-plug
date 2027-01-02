"""Several conversations at once, like an assembly line in a factory.

With one conversation, only one worker is busy at any moment and the others
wait for it. Here, while worker 3 has a token of conversation A, worker 2 can
have one of B, and worker 1 one of C.

    queue 0 -> stage 0 -> queue 1 -> stage 1 -> queue 2 -> stage 2 -> queue 3
       ^                                                                 |
       +---------- pick the next token, in the caller's thread <---------+

Each stage has a thread of its own. It takes a job from its queue, lets its
worker do it, and puts the result in the next queue. So only one thread ever
talks to a worker, and there is nothing to protect with a lock. When a worker
dies, the thread of that stage gets a new one and rebuilds the memory of every
conversation. The other threads just go on with their own queues.

Read coordinator.py first. This is the same work, with threads.
"""

import queue
import threading
import time
from contextlib import suppress

from plug.log import Log
from plug.team import Team
from plug.wire import Closed


class Line(Team):
    METHODS = ("replay", "follow", "auto")

    def __init__(self, model_path, workers, spares=(), method="follow", protect=1, batch=16,
                 every=0.2, patience=1.0, on_event=None, start_local=None,
                 longest_pause=0.5, diary=None):
        super().__init__(model_path, workers, spares, method, protect, every, patience,
                         on_event, start_local, batch, longest_pause, diary)
        self.closed = False
        # A job is (log, grid). The log tells which conversation it is. If the
        # grid is None, the conversation is over and its memory can go.
        self.queues = [queue.SimpleQueue() for _ in range(len(workers) + 1)]
        self.threads = [threading.Thread(target=self._run_stage, args=(stage,), daemon=True)
                        for stage in range(len(workers))]
        for thread in self.threads:
            thread.start()

    def generate_many(self, questions, max_new=64, stop=True):
        """Answer several questions, each a list of token IDs. Returns one list of tokens for each."""
        answers = [[] for _ in questions]
        for talk, token, _ in self._answer_all([self.new_entry(None, ids, max_new, stop) for ids in questions]):
            answers[talk].append(token)
        return answers

    def ask_many(self, questions, max_new=128):
        """Yield (which question, piece of text), in the order in which the pieces are ready."""
        entries = [self.new_entry(question, self.token_ids(question), max_new, True) for question in questions]
        for talk, _, text in self._answer_all(entries):
            if text:
                yield talk, text

    def resume_many(self, entries):
        """Like `resume` in coordinator.py, for several conversations. Yields (which entry, what is new)."""
        for talk, token, text in self._answer_all(entries):
            if entries[talk]["question"] is None:
                yield talk, token
            elif text:
                yield talk, text

    def close(self):
        self.closed = True
        self.logs = []  # the threads skip all jobs of conversations that are not in here
        for jobs in self.queues[:-1]:
            jobs.put((None, None))
        for thread in self.threads:
            thread.join()
        super().close()

    # The caller's thread: hand out the questions, and pick every next token.

    def _answer_all(self, entries):
        """Yields (talk, token, text). A conversation's talk number is its place in the list."""
        if self.closed:
            raise RuntimeError("this line is closed")
        began = time.perf_counter()
        last_token_at = [began] * len(entries)
        answers = [list(entry["tokens"]) for entry in entries]  # empty, unless we resume
        spellers = [self.speller(entry) for entry in entries]
        logs = [Log(len(self.links), talk) for talk in range(len(entries))]
        for log, entry in zip(logs, entries):
            log.tokens = entry["ids"] + entry["tokens"]
            log.diary_number = entry["number"]
        self.logs = list(logs)
        self.recovery.arm()  # a dead worker may have come back since the last time
        unfinished = 0
        try:
            for log, entry in zip(logs, entries):
                self.emit("question", talk=log.talk, text=entry["question"], tokens=len(entry["ids"]))
                if self.is_complete(entry, entry["tokens"]):
                    self._finish(log, answers, began)  # it crashed after the very last token
                else:
                    self.queues[0].put((log, self.ends.embed(log.tokens)))
                    unfinished += 1
            while unfinished:
                log, output = self._next_output()
                talk, entry, answer = log.talk, entries[log.talk], answers[log.talk]
                token = int(self.ends.scores(output).argmax())
                log.tokens.append(token)
                answer.append(token)
                complete = self.is_complete(entry, answer)
                text = spellers[talk].add(token, complete) if spellers[talk] else None
                self.save(entry, token, text)
                now = time.perf_counter()
                self.emit("token", talk=talk, n=len(answer), id=token, text=text,
                          ms=1000 * (now - last_token_at[talk]), hops=log.take_hops())
                last_token_at[talk] = now
                yield talk, token, text
                if complete:
                    self._finish(log, answers, began)
                    unfinished -= 1
                else:
                    self.queues[0].put((log, self.ends.embed([token])))
        except GeneratorExit:  # the reader has heard enough
            for log in list(self.logs):
                self._finish(log, answers, began, stopped=True)
        except Exception as problem:
            self.emit("error", text=str(problem))
            raise
        finally:
            for log in list(self.logs):
                self._drop(log)

    def _next_output(self):
        """Wait until a token has gone through all stages. Returns (log, output)."""
        while not self.closed:
            try:
                # On Windows, Ctrl+C can't interrupt a wait that has no time limit.
                log, output = self.queues[-1].get(timeout=0.5)
            except queue.Empty:
                continue
            if log not in self.logs:
                continue  # left over from a conversation that has ended
            if isinstance(output, Exception):
                raise output  # it happened in the thread of a stage, but the caller must know
            return log, output
        raise RuntimeError("the line was closed in the middle of an answer")

    def _finish(self, log, answers, began, stopped=False):
        self._drop(log)
        if log.diary_number is not None:
            self.diary.finish(log.diary_number, stopped)
        self.emit("done", talk=log.talk, tokens=len(answers[log.talk]), seconds=time.perf_counter() - began)

    def _drop(self, log):
        """Take a conversation out, and tell the stages to forget it."""
        logs = self.logs  # close() can put an empty list here at any moment
        if log in logs:
            logs.remove(log)
        self.queues[0].put((log, None))

    # The thread of one stage. Nothing below runs in the caller's thread.

    def _run_stage(self, stage):
        while True:
            log, grid = self.queues[stage].get()
            if log is None:
                return  # closing time
            try:
                if grid is None:
                    self._forget(stage, log)
                elif log in self.logs:
                    grid = self._read(stage, log, grid)
                else:
                    continue  # the reader stopped early, nobody needs this any more
            except Exception as problem:
                # If this thread died, the caller would wait for ever. So we
                # send the problem to the end of the line and stay at work.
                self.queues[-1].put((log, problem))
            else:
                self.queues[stage + 1].put((log, grid))

    def _read(self, stage, log, grid):
        clock, began = time.time(), time.perf_counter()
        position = log.length(stage)
        log.add(stage, grid)  # first the log, then the network, as in coordinator.py
        try:
            link = self.links[stage]
            if position == 0:
                link.start(self.run_number, log.talk)
            output, _ = link.read(self.run_number, position, grid, log.talk)
            log.hop(stage, clock, time.perf_counter() - began, link.worked)
        except Closed:
            _, output = self.recovery.recover(stage, log, grid.shape[1], began)
            log.hop(stage, clock, time.perf_counter() - began)
        self.recovery.feed_spare(stage, log, grid.shape[1], time.perf_counter() - began)
        return output

    def _forget(self, stage, log):
        self.recovery.forget(log.talk, stage)
        with suppress(Closed):  # if this worker is dead, its memory is gone anyway
            self.links[stage].forget(self.run_number, log.talk)
