"""Runs the experiments and writes what was measured into a folder.

    python -m bench.run --model model                 everything, about 80 minutes
    python -m bench.run --model model --only pause    one experiment
    python -m bench.run --model model --quick         a few minutes, to see if it works

What each experiment asks is explained in bench/cost_cases.py and
bench/death_cases.py. The folder gets one CSV file per experiment, with one row
per run, and also:

    machine.json    which computer this was. The numbers mean nothing without that
    failures.csv    every run that broke, got stuck, or didn't fit in the time

How we try to be fair:

- Every single run is in the CSV, not only averages. If one was strange, you
  can see it.
- Something always gets written before we start the clock, because the first
  tokens after a start are slower than the rest.
- We do everything once, then everything a second time, and so on. If the
  computer is slow for ten minutes, that doesn't hit all runs of one method.
- Every run compares its tokens with what the library writes. A fast recovery
  that changes the text would be worthless.

Nobody has to watch: a run that gets stuck is stopped after --limit seconds, and
no new one begins after --minutes. Close other programs before a real run.
"""

import os

# How many processor cores a thread uses for its maths. The library inside
# PyTorch reads this once, when it is loaded, so it has to come before all other
# imports. 1 is for threads that don't say anything. bench/rig.py sets the
# number for the thread that measures, and for the workers.
os.environ["OMP_NUM_THREADS"] = "1"

import argparse
import platform
import shutil
import subprocess
import time
from datetime import datetime
from pathlib import Path

import psutil
import torch
import transformers

from bench.cases import EXPERIMENTS
from bench.library import Library
from bench.predict import predict
from bench.rig import Rig, within
from bench.tables import Table, write_machine
from plug.loader import load_config

RESULTS = Path(__file__).parent / "results"

LONG_QUESTION = "Write a long story about a small robot that wants to cross the ocean."
QUESTIONS = [
    "What is the capital of France?",
    "Explain recursion to a ten-year-old.",
    "Write a short poem about rain.",
    "Write Python code to reverse a list.",
    "Say good morning in Hindi and Arabic.",
    "How fast is 60 km in 45 minutes?",
]


class Bench:
    """What every experiment needs: the settings, the right answers, and some workers."""

    def __init__(self, options):
        self.model = options.model
        self.quick = options.quick
        self.limit = options.limit
        self.threads = options.threads
        self.story = None  # the answer to LONG_QUESTION
        self.answers = []  # the answers to QUESTIONS
        self.wanted = None
        self.current = None

    def ask_the_library(self, names):
        """Get the right answers, but only as long as we need them."""
        longest = max(EXPERIMENTS[name].story for name in names)
        library = Library(self.model)
        self.story = library.answer(LONG_QUESTION, min(longest, 60) if self.quick else longest)
        if any(EXPERIMENTS[name].answers for name in names):
            questions = QUESTIONS[:3] if self.quick else QUESTIONS
            self.answers = [library.answer(question, 12 if self.quick else 32) for question in questions]

    def get_ready_for(self, experiment):
        """Stop workers that this experiment has no use for: they would take up memory."""
        wanted = experiment.workers and {**experiment.workers, "threads": self.threads_for(experiment)}
        if wanted != self.wanted:
            self.stop()
        self.wanted = wanted

    def threads_for(self, experiment):
        return 1 if experiment.one_core else self.threads

    def rig(self):
        """The workers. They are started when they are needed for the first time."""
        if self.current is None or self.current.closed:
            self.current = Rig(self.model, **self.wanted)
        return self.current

    def stop(self):
        if self.current and not self.current.closed:
            self.current.close()
        self.current = None


class Notebook:
    """Writes down what happened, on the screen and in the files."""

    def __init__(self, folder, names):
        self.began = time.monotonic()
        self.tables = {name: Table(folder / f"{name}.csv") for name in names}
        self.failures = Table(folder / "failures.csv", ["experiment", "repeat", "case", "reason"])
        self.failed = 0

    def minutes(self):
        return (time.monotonic() - self.began) / 60

    def success(self, name, repeat, case, result):
        self.tables[name].save({"repeat": repeat, **case, **result})
        self._show(name, repeat, case, result)

    def failure(self, name, repeat, case, reason):
        self.failed += 1
        self.failures.save({"experiment": name, "repeat": repeat, "case": describe(case), "reason": reason})
        self._show(name, repeat, case, {"FAILED": reason})

    def _show(self, name, repeat, case, result):
        print(f"[{self.minutes():5.1f} min] {name} #{repeat + 1}  {describe(case)}  ->  {describe(result)}",
              flush=True)

    def close(self):
        for table in [*self.tables.values(), self.failures]:
            table.close()


def describe(facts):
    """ascii(), because a Windows console may not know every character."""
    return " ".join(f"{key}={value:.4g}" if isinstance(value, float) else f"{key}={ascii(value)}"
                    for key, value in facts.items())


def run_all(bench, notebook, names, repeats, minutes):
    for repeat in range(repeats):
        for name in names:
            experiment = EXPERIMENTS[name]
            bench.get_ready_for(experiment)
            for case in experiment.cases(bench, repeat):
                if notebook.minutes() > minutes:
                    notebook.failure(name, repeat, case, "not started, the time was over")
                    continue
                result, problem = within(bench.limit, bench.threads_for(experiment),
                                         experiment.measure, bench, repeat, **case)
                if problem:
                    notebook.failure(name, repeat, case, problem)
                else:
                    notebook.success(name, repeat, case, result)


# ---- the computer ----

def machine_facts(options):
    config = load_config(options.model)
    return {
        "system": platform.system(),
        "cpu": cpu_name(),
        "cores": psutil.cpu_count(),
        "real_cores": psutil.cpu_count(logical=False),  # often two "cores" share a real one
        "ram_gb": round(psutil.virtual_memory().total / 1e9, 1),
        "os": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "model": f"{config.model_type}, {config.num_hidden_layers} layers of width {config.hidden_size}",
        "threads": options.threads,
        "repeats": options.repeats,
        "quick": options.quick,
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
    parser.add_argument("--only", nargs="+", choices=EXPERIMENTS, metavar="NAME",
                        help="run only these: " + ", ".join(EXPERIMENTS))
    parser.add_argument("--repeats", type=int, help="runs per case (default 3, or 1 with --quick)")
    parser.add_argument("--quick", action="store_true", help="fewer and shorter cases")
    parser.add_argument("--out", type=Path, help="folder for the results")
    parser.add_argument("--threads", type=int, default=psutil.cpu_count(logical=False) or 1,
                        help="processor cores for each program (default: all real cores)")
    parser.add_argument("--limit", type=float, default=300, help="longest time for one run, in seconds")
    parser.add_argument("--minutes", type=float, default=120, help="start no new run after this")
    options = parser.parse_args()
    # A quick run must never replace the real numbers.
    options.out = options.out or (RESULTS / "quick" if options.quick else RESULTS)
    options.repeats = options.repeats or (1 if options.quick else 3)
    return options


def main():
    options = parse_options()
    # In the order of EXPERIMENTS, so that neighbours can share their workers.
    names = [name for name in EXPERIMENTS if not options.only or name in options.only]
    options.out.mkdir(parents=True, exist_ok=True)
    write_machine(options.out, machine_facts(options))
    notebook, bench = Notebook(options.out, names), Bench(options)
    print("asking the library for the right answers", flush=True)
    torch.set_num_threads(options.threads)
    bench.ask_the_library(names)
    try:
        run_all(bench, notebook, names, options.repeats, options.minutes)
    finally:
        bench.stop()
        notebook.close()
    predict(options.out, options.model)
    print(f"done after {notebook.minutes():.1f} minutes, {notebook.failed} runs failed")
    if notebook.failed:
        raise SystemExit(1)  # so that an automatic run can't look fine by accident


if __name__ == "__main__":
    main()
