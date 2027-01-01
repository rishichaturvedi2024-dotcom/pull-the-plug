"""Experiments about dying: how long is the pause, and are the words still right?

    pause        how long is the pause, if a worker dies after n tokens? The best case
    sequential   the same without any help: every token is written one by one
    network      what do a slow and a narrow network do?
    patience     how long to wait before calling a silent worker dead?
    same_text    is the answer to a real question still the same after a death?

For each one there is a list of cases, and a function that measures one case.
"""

import random
import threading
import time
from contextlib import closing

from bench.library import same
from bench.rig import LIVE, STAGE, one_death, rotate, wait_for_spare, warm_up, write
from plug.coordinator import Coordinator
from plug.loader import load_stop_tokens

METHODS = [method for method in ("restart", "replay", "spare", "follow", "auto")
           if method in Coordinator.METHODS]


# ---- pause ----

def pause_cases(bench, repeat):
    lengths = [10, 50] if bench.quick else [10, 50, 100, 300]
    return rotate([{"method": method, "written": written}
                   for written in lengths for method in METHODS], repeat)


def measure_pause(bench, repeat, method, written):
    return one_death(bench.rig(), bench.story, method, written)


# ---- sequential ----

def sequential_cases(bench, repeat):
    """Like a real answer. Only stage 1 has a spare that reads along, so we also kill stage 2."""
    return rotate([{"method": method, "stage": stage, "written": 20 if bench.quick else 300}
                   for stage in (STAGE, STAGE + 1) for method in ("replay", "follow")], repeat)


def measure_sequential(bench, repeat, method, stage, written):
    return one_death(bench.rig(), bench.story, method, written, live=written, stage=stage, prepared=False)


# ---- network ----

def network_cases(bench, repeat):
    delays, speeds = ([0, 20], [20]) if bench.quick else ([0, 5, 20, 50], [100, 20, 5])
    limits = [{"limit": "delay", "delay_ms": delay, "mbps": ""} for delay in delays]
    limits += [{"limit": "speed", "delay_ms": 0, "mbps": mbps} for mbps in speeds]
    return rotate([{**limit, "method": method} for limit in limits
                   for method in ("replay", "spare", "follow")], repeat)


def measure_network(bench, repeat, limit, delay_ms, mbps, method):
    rig = bench.rig()
    rig.set_network(delay_ms=delay_ms, mbps=mbps or 0)
    return one_death(rig, bench.story, method, written=20 if bench.quick else 50)


# ---- patience ----

# A shaky network. We made these numbers up, to look like a laptop at the far
# end of the house: always a bit uneven, and every few seconds nothing at all
# for a moment.
JITTER_MS = 20
SECONDS_BETWEEN_HICCUPS = (2, 6)
HICCUP_SECONDS = (0.1, 1.5)


def patience_cases(bench, repeat):
    return rotate([{"test": test, "patience": patience} for patience in (0.3, 1, 3)
                   for test in ("nobody dies", "cut")], repeat)


def measure_patience(bench, repeat, test, patience):
    if test == "cut":
        return time_to_notice(bench, patience)
    return false_alarms(bench, patience, seed=repeat)


def false_alarms(bench, patience, seed):
    """Nobody is killed, so every "dead" we hear is a mistake."""
    rig = bench.rig()
    alarms = []

    def listen(event):
        if event["type"] == "dead":
            alarms.append(event)

    rig.set_network(jitter_ms=JITTER_MS)
    with closing(rig.team(method="replay", patience=patience, on_event=listen)) as team:
        warm_up(team, bench.story, "replay")
        alarms.clear()
        began = time.perf_counter()
        with Hiccups(rig.wifis.values(), seed):
            tokens, _ = write(team, bench.story.ids, 6 if bench.quick else 24)
        seconds = time.perf_counter() - began
    rig.set_network()
    rig.repair()
    return {"seconds": seconds, "false_alarms": len(alarms), "seconds_to_notice": "",
            "same_tokens": same(tokens, bench.story.tokens)}


class Hiccups:
    """Lets every connection drop out for a moment, again and again."""

    def __init__(self, wifis, seed):
        self.stop = threading.Event()
        # Seeded, so each patience has to deal with the same bad luck.
        self.threads = [
            threading.Thread(target=self._shake, args=(wifi, random.Random(f"{seed} {place}")), daemon=True)
            for place, wifi in enumerate(wifis)
        ]

    def _shake(self, wifi, luck):
        while not self.stop.wait(luck.uniform(*SECONDS_BETWEEN_HICCUPS)):
            wifi.cut()
            self.stop.wait(luck.uniform(*HICCUP_SECONDS))
            wifi.restore()

    def __enter__(self):
        for thread in self.threads:
            thread.start()

    def __exit__(self, *_):
        self.stop.set()
        for thread in self.threads:
            thread.join()


def time_to_notice(bench, patience):
    """The Wi-Fi of one worker is cut: no goodbye, only silence."""
    rig = bench.rig()
    moments = {}

    def listen(event):
        if event["type"] == "dead" and tuple(event["address"]) == moments.get("address"):
            moments.setdefault("noticed", event["time"])

    def cut(address):
        moments["address"] = address
        moments["cut"] = time.time()  # the same clock that events use
        rig.wifis[address].cut()

    row = one_death(rig, bench.story, "replay", LIVE, harm=cut, patience=patience, on_event=listen)
    rig.wifis[moments["address"]].restore()  # it was never dead, so now it is a spare
    return {"seconds": "", "false_alarms": "",
            "seconds_to_notice": moments["noticed"] - moments["cut"],
            "same_tokens": row["same_tokens"]}


# ---- same_text ----

def same_text_cases(bench, repeat):
    """Every question, with another method in each repeat."""
    return [{"question": answer.question, "method": METHODS[(number + repeat) % len(METHODS)]}
            for number, answer in enumerate(bench.answers)]


def measure_same_text(bench, repeat, question, method):
    """Compare not only the words but also the scores behind them, before and after a death."""
    rig = bench.rig()
    answer = next(answer for answer in bench.answers if answer.question == question)
    expected = up_to_the_end(answer.tokens, load_stop_tokens(bench.model))
    kill_at = random.Random(f"{repeat} {question}").randrange(1, len(expected))
    tokens, changes = [], []
    with closing(rig.team(method=method)) as team:
        warm_up(team, bench.story, method)
        for n, token in enumerate(team.generate(answer.ids, max_new=len(expected))):
            tokens.append(token)
            changes.append(float((team.last_scores - answer.scores[n]).abs().max()))
            if token != expected[n]:
                break  # from here on the two texts have nothing to do with each other
            if n + 1 == kill_at:
                wait_for_spare(team, method)
                rig.kill(rig.workers[STAGE])
    rig.repair()
    return {"kill_at": kill_at, "tokens": len(expected),
            "difference_before": max(changes[:kill_at]),
            "difference_after": max(changes[kill_at:], default=0.0),
            "smallest_lead": min(lead(scores) for scores in answer.scores[:len(expected)]),
            "same_tokens": int(tokens == expected)}


def up_to_the_end(tokens, stop_tokens):
    """An answer ends with its first stop token."""
    for place, token in enumerate(tokens):
        if token in stop_tokens:
            return tokens[:place + 1]
    return tokens


def lead(scores):
    """How far the best token is ahead of the second best."""
    best, second = scores.topk(2).values.tolist()
    return best - second
