"""The list of all experiments, and what each one needs.

The experiments themselves are in cost_cases.py and death_cases.py.
bench/run.py starts the workers, watches the clock, writes the CSV files and
repeats everything.
"""

from dataclasses import dataclass
from importlib.util import find_spec
from typing import Callable

from bench import cost_cases as cost
from bench import death_cases as death
from bench.rig import AFTER, BATCH


@dataclass
class Experiment:
    cases: Callable         # cases(bench, repeat) gives a list of dictionaries
    measure: Callable       # measure(bench, repeat, **case) gives a dictionary of results
    workers: dict | None    # the Rig it wants. None: it starts its own
    story: int = 0          # how many tokens of the long text it needs
    answers: bool = False   # does it need the answers to the short questions?
    one_core: bool = False  # does each program get only one processor core?


ONE_SPARE = {"spares": 1}
BEHIND_WIFI = {"spares": 1, "wifi": True}

# Neighbours with the same wish share their workers, which saves starting them again.
EXPERIMENTS = {
    "splitting": Experiment(cost.splitting_cases, cost.measure_splitting, None, story=24),
    "memory": Experiment(cost.memory_cases, cost.measure_memory, None),
    "throughput": Experiment(cost.throughput_cases, cost.measure_throughput, ONE_SPARE,
                             answers=True, one_core=True),
    "network": Experiment(death.network_cases, death.measure_network, BEHIND_WIFI, story=50 + AFTER),
    "patience": Experiment(death.patience_cases, death.measure_patience, BEHIND_WIFI, story=24),
    "pause": Experiment(death.pause_cases, death.measure_pause, ONE_SPARE, story=300 + AFTER),
    "sequential": Experiment(death.sequential_cases, death.measure_sequential, ONE_SPARE, story=300 + AFTER),
    "traffic": Experiment(cost.traffic_cases, cost.measure_traffic, ONE_SPARE, story=4 * BATCH + 2),
    "mix": Experiment(cost.mix_cases, cost.measure_mix, ONE_SPARE, story=300),
    "batch": Experiment(cost.batch_cases, cost.measure_batch, ONE_SPARE, story=130),
    "speeds": Experiment(cost.speeds_cases, cost.measure_speeds, ONE_SPARE),
    "same_text": Experiment(death.same_text_cases, death.measure_same_text, ONE_SPARE,
                            story=2, answers=True),
}
if find_spec("plug.diary"):
    EXPERIMENTS["diary"] = Experiment(cost.diary_cases, cost.measure_diary, ONE_SPARE, story=64)
