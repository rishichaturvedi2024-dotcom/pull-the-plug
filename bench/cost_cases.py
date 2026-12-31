"""Experiments about the price: what does all this cost while nobody dies?

    splitting    what does it cost to split the model over more programs?
    memory       how much memory does each program need?
    throughput   how much faster are several conversations at once?
    traffic      how much has to be sent for each token, and for the spare?
    mix          the same for three short conversations and a long one
    batch        how many tokens should `follow` collect before it sends them?
    diary        what does it cost to save every token in a database?
    speeds       how fast is one worker? (for the formula in plug/choose.py)

For each one there is a list of cases, and a function that measures one case.
"""

import json
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import closing
from pathlib import Path
from statistics import median

import torch

from bench.library import Library, same
from bench.rig import BATCH, LIVE, STAGE, Rig, rotate, wait_for_spare, warm_up, write
from plug.coordinator import Coordinator
from plug.heartbeat import Link
from plug.line import Line
from plug.loader import load_config
from plug.local import family


# ---- splitting ----

def splitting_cases(bench, repeat):
    return rotate([{"workers": workers} for workers in (0, 1, 2, 3)], repeat)


def measure_splitting(bench, repeat, workers):
    """0 workers is the library, not split."""
    count = 8 if bench.quick else 24
    if workers == 0:
        library = Library(bench.model)
        library.write(bench.story.ids, 2)
        tokens, _, times = library.write(bench.story.ids, count)
    else:
        rig = Rig(bench.model, bench.threads, stages=workers, spares=0)
        # Nobody dies here, so there is no stage 1 to protect.
        with closing(rig), closing(rig.team(method="replay")) as team:
            write(team, bench.story.ids, 2)
            tokens, times = write(team, bench.story.ids, count)
    return {"tokens": count, "first_token_ms": 1000 * times[0],
            "ms_per_token": 1000 * median(times[1:]),
            "same_tokens": same(tokens, bench.story.tokens)}


# ---- memory ----

def memory_cases(bench, repeat):
    return rotate([{"workers": 0}, {"workers": 3}], repeat)


def measure_memory(bench, repeat, workers):
    """Runs bench/memory.py, because a fresh program gives a clean answer."""
    command = [sys.executable, "-m", "bench.memory", "--model", str(bench.model),
               "--split", str(workers), "--threads", str(bench.threads)]
    output = subprocess.run(command, stdout=subprocess.PIPE, text=True, check=True,
                            timeout=bench.limit).stdout
    sizes = json.loads(output.splitlines()[-1])
    return {"largest_mb": max(sizes.values()), "total_mb": sum(sizes.values()),
            **{name: sizes.get(name, "") for name in
               ("library", "coordinator", "worker 1", "worker 2", "worker 3")}}


# ---- throughput ----

LIBRARY = "library, one after another"
ONE_BY_ONE = "split, one after another"
TOGETHER = "split, all at once"


def throughput_cases(bench, repeat):
    counts = [1, 3] if bench.quick else [1, 2, 3, 4, 6]
    most = counts[-1]
    cases = [{"how": TOGETHER, "talks": talks, "method": "replay", "deaths": 0} for talks in counts]
    cases += [{"how": TOGETHER, "talks": most, "method": method, "deaths": 1}
              for method in ("replay", "follow")]
    cases.append({"how": ONE_BY_ONE, "talks": most, "method": "replay", "deaths": 0})
    # The library goes first, before any worker is started. On a small laptop
    # there is no room for both.
    library = {"how": LIBRARY, "talks": most, "method": "", "deaths": 0}
    return [library] + rotate(cases, repeat)


def measure_throughput(bench, repeat, how, talks, method, deaths):
    """Tokens per second, all conversations together, including reading the questions."""
    count = 8 if bench.quick else 24
    answers = bench.answers[:talks]
    questions = [answer.ids for answer in answers]
    if how == TOGETHER:
        texts, seconds = all_at_once(bench.rig(), questions, count, method, deaths)
    elif how == ONE_BY_ONE:
        with closing(bench.rig().team(method=method)) as team:
            write(team, questions[0], 2)
            texts, seconds = one_by_one(lambda ids: write(team, ids, count)[0], questions)
    else:
        library = Library(bench.model)
        library.write(questions[0], 2)
        texts, seconds = one_by_one(lambda ids: library.write(ids, count)[0], questions)
    right = sum(len(text) == count and same(text, answer.tokens)
                for text, answer in zip(texts, answers))
    return {"cores_per_program": 1, "tokens": talks * count, "seconds": seconds,
            "tokens_per_second": talks * count / seconds, "right_answers": right,
            "same_tokens": int(right == talks)}


def one_by_one(answer, questions):
    began = time.perf_counter()
    texts = [answer(ids) for ids in questions]
    return texts, time.perf_counter() - began


def all_at_once(rig, questions, count, method, deaths):
    """Let a Line answer all questions. With a death, one worker is killed when half is written."""
    half = len(questions) * count // 2
    written = []
    killer = threading.Thread(target=lambda: rig.kill(rig.workers[STAGE]), daemon=True)

    def listen(event):
        if event["type"] == "token":
            written.append(event)
            if deaths and warm and len(written) == half:
                killer.start()  # a thread of its own, because this one has tokens to write

    warm = False
    with closing(rig.team(Line, method=method, on_event=listen)) as line:
        line.generate_many(questions[:1], max_new=2, stop=False)
        warm = True
        written.clear()
        began = time.perf_counter()
        texts = line.generate_many(questions, max_new=count, stop=False)
        seconds = time.perf_counter() - began
        if len(line.pauses) != deaths:
            raise RuntimeError(f"expected {deaths} recoveries, but there were {len(line.pauses)}")
    rig.repair()
    return texts, seconds


# ---- traffic ----

def traffic_cases(bench, repeat):
    return rotate([{"method": method} for method in ("replay", "spare", "follow")], repeat)


def measure_traffic(bench, repeat, method):
    """Bytes per written token, for the ordinary work and for keeping the spare ready."""
    rig = bench.rig()
    count = 2 * BATCH if bench.quick else 4 * BATCH  # whole batches, or `follow` would look too good
    seen = []

    def look(n):
        if n in (1, 1 + count):  # not token 0: before that one the whole question is sent
            wait_for_spare(team, method)
            seen.append(team.traffic())

    with closing(rig.team(method=method)) as team:
        warm_up(team, bench.story, method)
        tokens, _ = write(team, bench.story.ids, count + 2, look)
    rig.fresh_spare()
    before, after = seen
    return {"tokens": count,
            "work_bytes": (after["stages"] - before["stages"]) / count,
            "spare_bytes": (after["spare"] - before["spare"]) / count,
            "same_tokens": same(tokens, bench.story.tokens)}


# ---- mix ----

# Most questions get a short answer. We made this mix up, so look at `short`
# and `long` as well, which count the two kinds separately.
SHORT, LONG = 10, 300


def mix_cases(bench, repeat):
    return rotate([{"method": method} for method in ("spare", "follow", "auto")
                   if method in Coordinator.METHODS], repeat)


def measure_mix(bench, repeat, method):
    """Bytes sent for the spare, per token of the conversations (question and answer)."""
    rig = bench.rig()
    long = 50 if bench.quick else LONG
    sent, tokens, right = {SHORT: 0, long: 0}, {SHORT: 0, long: 0}, 1
    with closing(rig.team(method=method)) as team:
        warm_up(team, bench.story, method)
        for written in (SHORT, SHORT, SHORT, long):
            before = team.traffic()["spare"]
            given = written - LIVE  # as in one_death: don't write what we already know
            text, _ = write(team, bench.story.ids + bench.story.tokens[:given], LIVE,
                            lambda n: n == LIVE - 1 and wait_for_spare(team, method))
            sent[written] += team.traffic()["spare"] - before
            tokens[written] += len(bench.story.ids) + written
            right = min(right, same(text, bench.story.tokens[given:]))
    rig.fresh_spare()
    return {"tokens": sum(tokens.values()), "spare_bytes": sum(sent.values()) / sum(tokens.values()),
            "short": sent[SHORT] / tokens[SHORT], "long": sent[long] / tokens[long],
            "same_tokens": right}


# ---- batch ----

def batch_cases(bench, repeat):
    # 0 stands for `replay`: no spare, so nothing that could slow us down.
    return rotate([{"batch": batch} for batch in ([0, 4, 16] if bench.quick else [0, 1, 4, 16, 64])],
                  repeat)


def measure_batch(bench, repeat, batch):
    """What a batch size costs while nobody dies, and how long the pause is when somebody does.

    The kill comes just before the next batch is full. That is the worst
    moment, because the spare then misses as much as it ever can.
    """
    rig = bench.rig()
    method, options = ("follow", {"batch": batch}) if batch else ("replay", {})
    count = 16 if bench.quick else 64
    first, last = 1, 1 + count
    kill_at = last + max(0, batch - 1)
    clock, work = {}, {}

    def look(n):
        if n == last:
            clock[n] = time.perf_counter()  # before we wait: the writing is over
        if n in (first, last):
            wait_for_spare(team, method, batch)
            work[n] = processor_seconds(rig, rig.spares[0])
        if n == first:
            clock[n] = time.perf_counter()
        if n == kill_at:
            rig.kill(rig.workers[STAGE])

    with closing(rig.team(method=method, **options)) as team:
        warm_up(team, bench.story, method, batch)
        tokens, _ = write(team, bench.story.ids, kill_at + 2, look)
    rig.repair()
    return {"tokens": count,
            "ms_per_token": 1000 * (clock[last] - clock[first]) / count,
            "spare_work_ms": 1000 * (work[last] - work[first]) / count,
            "reread": team.pauses[-1]["replayed"], "pause": team.pauses[-1]["seconds"]["total"],
            "same_tokens": same(tokens, bench.story.tokens)}


def processor_seconds(rig, address):
    """How long a worker has kept processor cores busy, since it started."""
    times = [process.cpu_times() for process in family(rig.program(address))]
    return sum(time.user + time.system for time in times)


# ---- diary ----

def diary_cases(bench, repeat):
    return rotate([{"diary": "no"}, {"diary": "yes"}], repeat)


def measure_diary(bench, repeat, diary):
    """Saving takes so little time that it drowns in the noise of a whole token.
    So we also measure the saving alone."""
    from plug.diary import Diary
    count = 16 if bench.quick else 64
    saving = []

    with tempfile.TemporaryDirectory() as folder, Diary(Path(folder, "diary.db")) as book:
        plain_write = book.write

        def timed_write(*what):
            saving.append(seconds_for(plain_write, *what))

        book.write = timed_write
        with closing(bench.rig().team(method="replay", diary=book if diary == "yes" else None)) as team:
            write(team, bench.story.ids, 2)
            saving.clear()
            tokens, times = write(team, bench.story.ids, count)
    return {"tokens": count, "ms_per_token": 1000 * median(times[1:]),
            "saving_ms": 1000 * median(saving) if saving else 0.0,
            "same_tokens": same(tokens, bench.story.tokens)}


# ---- speeds ----

def speeds_cases(bench, repeat):
    return rotate([{"tokens": 8}, {"tokens": 256}], repeat)


def measure_speeds(bench, repeat, tokens):
    """Load the middle layers and read some text on an idle worker, like a real replacement."""
    rig = bench.rig()
    config = load_config(bench.model)
    first, last = config.num_hidden_layers // 3, config.num_hidden_layers * 2 // 3 - 1
    with closing(Link(rig.spares[0], every=0.2, patience=5)) as link:
        load = seconds_for(link.load, [first, last])
        link.start(run=1)
        read = seconds_for(link.read, 1, 0, torch.randn(1, tokens, config.hidden_size))
    rig.fresh_spare()
    return {"layers": last - first + 1, "load_seconds": load, "read_seconds": read}


def seconds_for(function, *args):
    began = time.perf_counter()
    function(*args)
    return time.perf_counter() - began
