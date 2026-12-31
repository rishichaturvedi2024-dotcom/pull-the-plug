"""Runs the experiments and writes what was measured into bench/results.

    python -m bench.run --model model                everything, about 40 minutes
    python -m bench.run --model model --only pause   one experiment
    python -m bench.run --model model --quick        a few minutes, to see if it works

There is one CSV file per experiment, with one row per run:

    splitting    what does it cost to split the model over more programs?
    pause        how long is the pause, if a worker dies after n tokens?
    network      what do a slow and a narrow network do to both?
    patience     how long to wait before calling a silent worker dead?
    prediction   does the formula in plug/choose.py agree with the real pauses?
    same_text    is the answer to a real question still the same after a death?

machine.json says on which computer this was, because the numbers only mean
something together with that.

How we try to be fair:

- Every single run is in the CSV, not only averages. If one run was strange,
  you can see it.
- Something always gets written before we start the clock, because the first
  tokens after a start are slower than the rest.
- The order of the cases changes with every repeat. If the laptop gets warm and
  slow, that doesn't always hit the same method.
- Every run compares its tokens with what the library writes. A fast recovery
  that changes the text would be worthless.

Close other programs before a real run.
"""

import argparse
import csv
import gc
import json
import platform
import random
import shutil
import subprocess
import threading
import time
import traceback
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from statistics import median

import psutil
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

from bench.badwifi import BadWifi
from plug.choose import (Network, Setup, Speeds, break_even_tokens, choose, predict_pause,
                         sizes_of)
from plug.coordinator import Coordinator
from plug.heartbeat import Link
from plug.loader import load_config, load_stop_tokens
from plug.local import LocalCluster
from plug.recover import CannotRecover

RESULTS = Path(__file__).parent / "results"

STAGE = 1   # the worker we kill: the middle one of three
LIVE = 8    # tokens written one by one before the kill, see one_death
AFTER = 4   # tokens written after it

LONG_QUESTION = "Write a long story about a small robot that wants to cross the ocean."
QUESTIONS = [
    "What is the capital of France?",
    "Explain recursion to a ten-year-old.",
    "Write a short poem about rain.",
    "Write Python code to reverse a list.",
    "Say good morning in Hindi and Arabic.",
    "How fast is 60 km in 45 minutes?",
]


@dataclass
class Settings:
    """What every experiment needs to know."""
    model: Path
    out: Path
    repeats: int
    quick: bool
    threads: int
    question: list  # token IDs
    expected: list  # the tokens that the library writes after the question


# ---- the right answers, from the library itself ----

class Library:
    """The whole model in one program, not split: what we compare everything with.

    We take the top score ourselves instead of calling `generate`. That one
    follows generation_config.json, which for this model lowers the score of
    words that were used before (repetition_penalty 1.1).
    """

    def __init__(self, path):
        self.model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32)

    @torch.no_grad()
    def write(self, ids, count, stop_tokens=()):
        """Returns the tokens, the scores behind each one, and the seconds each one took."""
        memory = DynamicCache()
        unread = torch.tensor([ids])
        tokens, scores, times = [], [], []
        while len(tokens) < count:
            began = time.perf_counter()
            output = self.model(unread, cache=memory, use_cache=True, logits_to_keep=1)
            last = output.logits[0, -1]
            tokens.append(int(last.argmax()))
            times.append(time.perf_counter() - began)
            scores.append(last.clone())
            if tokens[-1] in stop_tokens:
                break
            unread = torch.tensor([[tokens[-1]]])
        return tokens, scores, times


def token_ids(model_path, question):
    """The question as the model wants to see it."""
    if not (model_path / "tokenizer.json").exists():
        # The tiny model we test this program with has no words at all.
        size = load_config(model_path).vocab_size
        return [ord(letter) % size for letter in question]
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    return tokenizer.apply_chat_template([{"role": "user", "content": question}],
                                         add_generation_prompt=True, return_dict=False)


# ---- workers that stay alive between the runs ----

class Rig:
    """A cluster that is repaired after every run, because starting a new one is slow.

    With `wifi` there is a BadWifi in front of every worker and every spare.
    """

    def __init__(self, settings, stages=3, spares=1, wifi=False):
        self.settings = settings
        self.wifi = wifi
        self.network = {}  # the BadWifi settings, also for spares that start later
        self.wifis = {}    # address the coordinator sees -> BadWifi
        self.dead = set()
        self.wanted_spares = spares
        self.cluster = LocalCluster(settings.model, stages, spares, settings.threads)
        self.workers = [self._address(real) for real in self.cluster.workers]
        self.spares = [self._address(real) for real in self.cluster.spares]

    def _address(self, real):
        if not self.wifi:
            return real
        wifi = BadWifi(real, **self.network)
        self.wifis[wifi.address] = wifi
        return wifi.address

    def coordinator(self, method, patience=1.0, on_event=None):
        """A new coordinator for the workers we have now. Use it with closing()."""
        # No start_local: a new program needs seconds to start, and this should
        # measure recovery, not how fast Python starts.
        return Coordinator(self.settings.model, self.workers, self.spares, method=method,
                           protect=STAGE, patience=patience, on_event=on_event)

    def set_network(self, delay_ms=0, jitter_ms=0, mbps=0):
        self.network = {"delay_ms": delay_ms, "jitter_ms": jitter_ms, "mbps": mbps}
        for wifi in self.wifis.values():
            wifi.set(**self.network)

    def kill(self, address):
        self.dead.add(address)
        self.cluster.kill(self.wifis[address].target if self.wifi else address)

    def repair(self, team):
        """Remember who has which job now, and start a new spare for each dead worker."""
        self.workers = [link.address for link in team.links]
        self.spares = [address for address in team.spares if address not in self.dead]
        while len(self.spares) < self.wanted_spares:
            self.spares.append(self._address(self.cluster.start_spare()))

    def __enter__(self):
        return self

    def __exit__(self, *_):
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


def warm_up(team, settings):
    write(team, settings.question, 2)
    wait_for_spare(team)


def wait_for_spare(team):
    """Wait until the warm spare holds everything that its stage holds.

    In a real conversation it had minutes to get this far. We only give it the
    long text a moment before the kill, so without this wait we would measure
    a spare that isn't warm yet.
    """
    warm = team.recovery.warm
    give_up = time.monotonic() + 60
    while warm and warm.seen != team.log.length(STAGE):
        if not warm.working() or time.monotonic() > give_up:
            raise RuntimeError("the warm spare did not get ready")
        time.sleep(0.01)


def one_death(settings, rig, method, written, patience=1.0, harm=None, on_event=None):
    """Let the middle worker die after `written` tokens, and measure the pause.

    Writing 300 tokens takes a minute or more, for every single run. So all but
    the last few are given to the model together with the question. Afterwards
    the log and the memory hold the same as if they had been written one by one.
    """
    live = min(LIVE, written)
    given = written - live
    harm = harm or rig.kill

    def pull_the_plug(n):
        if n == live:
            wait_for_spare(team)
            # Ask the team who does this job now. After a false alarm it is
            # somebody else than when we began.
            harm(team.links[STAGE].address)

    with closing(rig.coordinator(method, patience, on_event)) as team:
        warm_up(team, settings)
        ids = settings.question + settings.expected[:given]
        tokens, times = write(team, ids, live + AFTER, pull_the_plug)
        rig.repair(team)

    seconds = team.pauses[-1]["seconds"]
    normal = median(times[1:live])  # not the first one, which reads all the given text
    return {
        "method": method, "written": written, "log_tokens": len(settings.question) + written,
        "ms_per_token": 1000 * normal, **seconds,
        # The pause seen from outside: how much longer this token took than a
        # normal one. It is a bit less than `total`, because a normal token
        # also has to be read once. If the two were far apart, the coordinator
        # would be measuring itself wrongly.
        "outside": times[live] - normal,
        "same_tokens": same(tokens, settings.expected[given:]),
    }


def same(tokens, expected):
    """1 if these are the expected tokens, else 0. Numbers are easy to add up in a CSV."""
    return int(len(tokens) > 0 and tokens == expected[:len(tokens)])


def rotate(cases, repeat):
    """Start with a different case in each repeat."""
    start = repeat % len(cases)
    return cases[start:] + cases[:start]


# ---- the experiments: each one calls save(row) after every run ----

def splitting(settings, save):
    count = 8 if settings.quick else 24
    for repeat in range(settings.repeats):
        for workers in rotate([0, 1, 2, 3], repeat):
            if workers == 0:
                name, (tokens, times) = "library", time_library(settings, count)
            else:
                name = f"{workers} worker" + ("s" if workers > 1 else "")
                tokens, times = time_workers(settings, workers, count)
            save(setup=name, workers=workers, repeat=repeat, tokens=count,
                 first_token_ms=1000 * times[0], ms_per_token=1000 * median(times[1:]),
                 same_tokens=same(tokens, settings.expected))


def time_library(settings, count):
    library = Library(settings.model)
    library.write(settings.question, 2)
    tokens, _, times = library.write(settings.question, count)
    return tokens, times  # the library's 2 GB are free again after this line


def time_workers(settings, workers, count):
    gc.collect()  # make sure the library's copy of the model is really gone
    with Rig(settings, stages=workers, spares=0) as rig:
        with closing(rig.coordinator("replay")) as team:
            write(team, settings.question, 2)
            return write(team, settings.question, count)


def pause(settings, save):
    lengths = [10, 50] if settings.quick else [10, 50, 100, 300]
    cases = [(method, written) for written in lengths
             for method in ("restart", "replay", "spare")]
    with Rig(settings) as rig:
        for repeat in range(settings.repeats):
            for method, written in rotate(cases, repeat):
                save(repeat=repeat, **one_death(settings, rig, method, written))


def network(settings, save):
    delays, speeds = ([0, 20], [20]) if settings.quick else ([0, 5, 20, 50], [100, 20, 5])
    limits = [("delay", delay, "") for delay in delays] + [("speed", 0, mbps) for mbps in speeds]
    cases = [(limit, method) for limit in limits for method in ("replay", "spare")]
    written = 20 if settings.quick else 50
    with Rig(settings, wifi=True) as rig:
        for repeat in range(settings.repeats):
            for (limit, delay, mbps), method in rotate(cases, repeat):
                rig.set_network(delay_ms=delay, mbps=mbps or 0)
                save(limit=limit, delay_ms=delay, mbps=mbps, repeat=repeat,
                     **one_death(settings, rig, method, written))


# The shaky network for the patience experiment. We made these numbers up, to
# look like a laptop at the far end of the house: always a bit uneven, and
# every few seconds nothing at all for a moment.
JITTER_MS = 20
SECONDS_BETWEEN_HICCUPS = (2, 6)
HICCUP_SECONDS = (0.1, 1.5)


def patience(settings, save):
    cases = [(test, seconds) for seconds in (0.3, 1, 3) for test in ("nobody dies", "cut")]
    with Rig(settings, wifi=True) as rig:
        for repeat in range(settings.repeats):
            for test, seconds in rotate(cases, repeat):
                run = false_alarms if test == "nobody dies" else time_to_notice
                save(test=test, patience=seconds, repeat=repeat, **run(settings, rig, seconds, repeat))


def false_alarms(settings, rig, patience, repeat):
    """Nobody is killed, so every "dead" we hear is a mistake."""
    count = 6 if settings.quick else 24
    alarms, tokens = [], []

    def listen(event):
        if event["type"] == "dead":
            alarms.append(event)

    rig.set_network(jitter_ms=JITTER_MS)
    with closing(rig.coordinator("replay", patience, listen)) as team:
        warm_up(team, settings)
        alarms.clear()
        began = time.perf_counter()
        # Seeded, so each patience has to deal with the same bad luck.
        with Hiccups(rig.wifis.values(), seed=repeat):
            try:
                tokens, _ = write(team, settings.question, count)
            except CannotRecover as problem:
                print("  gave up:", problem)  # same_tokens will be 0
        seconds = time.perf_counter() - began
        rig.repair(team)
    rig.set_network()
    return {"seconds": seconds, "false_alarms": len(alarms), "seconds_to_notice": "",
            "total": "", "same_tokens": same(tokens, settings.expected)}


class Hiccups:
    """Lets every connection drop out for a moment, again and again."""

    def __init__(self, wifis, seed):
        self.stop = threading.Event()
        self.threads = [
            threading.Thread(target=self._shake, args=(wifi, random.Random(f"{seed} {place}")))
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


def time_to_notice(settings, rig, patience, repeat):
    """The Wi-Fi of one worker is cut: no goodbye, only silence."""
    moments = {}

    def listen(event):
        if event["type"] == "dead" and event["address"] == moments.get("address"):
            moments.setdefault("noticed", event["time"])

    def cut(address):
        moments["address"] = address
        moments["cut"] = time.time()  # the same clock that events use
        rig.wifis[address].cut()

    row = one_death(settings, rig, "replay", LIVE, patience, harm=cut, on_event=listen)
    rig.wifis[moments["address"]].restore()  # it was never dead, so it can be a spare again
    return {"seconds": "", "false_alarms": "", "total": row["total"],
            "seconds_to_notice": moments["noticed"] - moments["cut"],
            "same_tokens": row["same_tokens"]}


def prediction(settings, save):
    """Compare the formula with the pauses that `pause` and `network` measured.

    The speeds are measured separately, on fresh workers. If we took them from
    the same pauses, the formula could not be wrong.
    """
    speeds = measure_speeds(settings)
    add_to_machine_file(settings.out, speeds=vars(speeds))
    first, last = middle_layers(settings)
    sizes = sizes_of(settings.model)
    setup = Setup(last - first + 1, sizes, speeds, Network(), notice=0)
    for longest_pause in (0.5, 5):
        print("  " + choose(setup, 1000, longest_pause)[1])

    for source in ("pause", "network"):
        for row in read_rows(settings.out / f"{source}.csv"):
            if row["method"] == "restart":
                continue  # the formula is only about replay and spare
            delay, mbps = float(row.get("delay_ms") or 0), float(row.get("mbps") or 0)
            # A killed worker's connection closes. That news arrives while the
            # first stage is still reading, so nobody has to wait for it.
            setup = Setup(last - first + 1, sizes, speeds, Network(delay / 1000, mbps or None),
                          notice=0)
            tokens = int(row["log_tokens"])
            parts = predict_pause(setup, row["method"], tokens)
            save(source=source, method=row["method"], log_tokens=tokens, delay_ms=delay,
                 mbps=mbps or "", repeat=row["repeat"], predicted=parts["total"],
                 measured=float(row["total"]),
                 **{f"predicted_{part}": parts[part] for part in ("notice", "load", "send", "replay")},
                 break_even_tokens=round(break_even_tokens(setup, tokens)) if mbps else "",
                 same_tokens=row["same_tokens"])


def middle_layers(settings):
    """The layers of the stage that we kill."""
    count = load_config(settings.model).num_hidden_layers
    return count // 3, count * 2 // 3 - 1


def measure_speeds(settings):
    """Load layers and read some text on fresh workers, like a real replacement does."""
    first, last = middle_layers(settings)
    layers = last - first + 1
    width = load_config(settings.model).hidden_size
    short, long = 8, 256
    loads, reads = [], {short: [], long: []}
    with LocalCluster(settings.model, stages=1, spares=0, threads=settings.threads) as cluster:
        for tokens in [short, long] * (1 if settings.quick else 3):
            address = cluster.start_spare()
            with closing(Link(address, every=0.2, patience=5)) as link:
                loads.append(seconds_for(link.load, [first, last]))
                link.start(run=1)
                grid = torch.randn(1, tokens, width)
                reads[tokens].append(seconds_for(link.read, 1, 0, grid))
            cluster.kill(address)
    # Two lengths give a straight line: a fixed part, plus a part for each token.
    per_token = (median(reads[long]) - median(reads[short])) / (long - short)
    fixed = max(0.0, median(reads[short]) - short * per_token)
    return Speeds(load_layer=median(loads) / layers, pass_layer=fixed / layers,
                  token_layer=per_token / layers)


def seconds_for(function, *args):
    began = time.perf_counter()
    function(*args)
    return time.perf_counter() - began


def same_text(settings, save):
    count = 12 if settings.quick else 32
    questions = QUESTIONS[:2] if settings.quick else QUESTIONS
    answers = answers_from_library(settings, questions, count)
    cases = [(question, method) for question in questions
             for method in ("restart", "replay", "spare")]
    luck = random.Random(0)
    with Rig(settings) as rig:
        for question, method in cases:
            ids, expected, scores = answers[question]
            kill_at = luck.randrange(1, len(expected))
            save(question=question, method=method, kill_at=kill_at, tokens=len(expected),
                 **answer_with_death(settings, rig, method, ids, expected, scores, kill_at))


def answers_from_library(settings, questions, count):
    library = Library(settings.model)
    stop_tokens = load_stop_tokens(settings.model)
    answers = {}
    for question in questions:
        ids = token_ids(settings.model, question)
        tokens, scores, _ = library.write(ids, count, stop_tokens)
        answers[question] = (ids, tokens, scores)
    return answers


def answer_with_death(settings, rig, method, ids, expected, scores, kill_at):
    tokens, changes = [], []
    with closing(rig.coordinator(method)) as team:
        warm_up(team, settings)
        for n, token in enumerate(team.generate(ids, max_new=len(expected))):
            tokens.append(token)
            changes.append(float((team.last_scores - scores[n]).abs().max()))
            if n + 1 == kill_at:
                wait_for_spare(team)
                rig.kill(team.links[STAGE].address)
            if token != expected[n]:
                break  # from here on the two texts have nothing to do with each other
        rig.repair(team)
    return {"difference_before": max(changes[:kill_at]),
            "difference_after": max(changes[kill_at:], default=0.0),
            "smallest_lead": min(map(lead, scores)),
            "same_tokens": int(tokens == expected)}


def lead(scores):
    """How far the best token is ahead of the second best."""
    best, second = scores.topk(2).values.tolist()
    return best - second


# How many tokens of the long text each experiment needs.
LONGEST_TEXT = {"splitting": 24, "pause": 300, "network": 50, "patience": 24,
                "prediction": 0, "same_text": 0}

EXPERIMENTS = {
    "splitting": splitting,
    "pause": pause,
    "network": network,
    "patience": patience,
    "prediction": prediction,
    "same_text": same_text,
}


# ---- files ----

class Table:
    """A CSV file that grows by one row per run, so a crash costs only the last run."""

    def __init__(self, path):
        self.file = open(path, "w", newline="", encoding="utf-8")
        self.writer = None

    def save(self, **row):
        row = {key: round(value, 7) if isinstance(value, float) else value
               for key, value in row.items()}
        if self.writer is None:
            self.writer = csv.DictWriter(self.file, row)
            self.writer.writeheader()
        self.writer.writerow(row)
        self.file.flush()
        # ascii(): a Windows console may not know every character.
        print("  " + " ".join(f"{key}={ascii(value) if isinstance(value, str) else value}"
                              for key, value in row.items()), flush=True)

    def close(self):
        self.file.close()


def read_rows(path):
    if not path.exists():
        print(f"  {path.name} is missing, so there is nothing to compare with")
        return []
    with open(path, newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def add_to_machine_file(folder, **facts):
    path = folder / "machine.json"
    known = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    path.write_text(json.dumps({**known, **facts}, indent=2), encoding="utf-8")


def describe_machine(settings):
    config = load_config(settings.model)
    return {
        "cpu": cpu_name(),
        "cores": psutil.cpu_count(logical=False) or psutil.cpu_count(),
        "ram_gb": round(psutil.virtual_memory().total / 1e9, 1),
        "os": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "model": f"{config.model_type} with {config.num_hidden_layers} layers",
        "threads": settings.threads,
        "repeats": settings.repeats,
        "quick": settings.quick,
        "date": datetime.now().isoformat(timespec="minutes"),
    }


def cpu_name():
    """The name on the box, if this system tells us."""
    if platform.system() == "Windows":
        import winreg
        place = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, place) as key:
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    if shutil.which("lscpu"):  # most Linux systems have this program
        for line in subprocess.run(["lscpu"], capture_output=True, text=True).stdout.splitlines():
            if line.startswith("Model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine()


# ---- the command line ----

def parse_options():
    parser = argparse.ArgumentParser(description="Measure what recovery costs.")
    parser.add_argument("--model", type=Path, default=Path("model"), help="folder with the model files")
    parser.add_argument("--only", nargs="+", choices=EXPERIMENTS, help="run only these")
    parser.add_argument("--repeats", type=int, help="runs per case (default 3, or 1 with --quick)")
    parser.add_argument("--quick", action="store_true", help="fewer and shorter cases")
    parser.add_argument("--out", type=Path, help="folder for the results")
    parser.add_argument("--threads", type=int, default=psutil.cpu_count(logical=False) or 1,
                        help="processor cores for each program (default: all real cores)")
    options = parser.parse_args()
    # A quick run must never replace the real numbers.
    options.out = options.out or (RESULTS / "quick" if options.quick else RESULTS)
    options.repeats = options.repeats or (1 if options.quick else 3)
    return options


def prepare(options):
    """Ask the library for the long text that most experiments compare with."""
    longest = max(LONGEST_TEXT[name] for name in options.only or EXPERIMENTS)
    if options.quick:
        longest = min(longest, 50)
    question = token_ids(options.model, LONG_QUESTION)
    expected, _, _ = Library(options.model).write(question, longest + AFTER)
    return Settings(options.model, options.out, options.repeats, options.quick,
                    options.threads, question, expected)


def main():
    options = parse_options()
    torch.set_num_threads(options.threads)
    options.out.mkdir(parents=True, exist_ok=True)
    print("preparing the right answers", flush=True)
    settings = prepare(options)
    add_to_machine_file(options.out, **describe_machine(settings))

    failed = []
    for name in options.only or EXPERIMENTS:
        print(name, flush=True)
        began = time.perf_counter()
        with closing(Table(options.out / f"{name}.csv")) as table:
            try:
                EXPERIMENTS[name](settings, table.save)
            except Exception:
                traceback.print_exc()  # don't throw away the experiments that come after
                failed.append(name)
        print(f"  took {(time.perf_counter() - began) / 60:.1f} minutes", flush=True)
    if failed:
        raise SystemExit(f"these did not finish: {', '.join(failed)}")


if __name__ == "__main__":
    main()
