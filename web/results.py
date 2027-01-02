"""The measured numbers for the results page, straight from the files in bench/results.

Nothing is typed in by hand here. After a new measurement the page shows the new numbers.
"""

from pathlib import Path

from bench.tables import different, middle, pick, read, read_machine

RESULTS = Path(__file__).parent.parent / "bench" / "results"
METHODS = ("restart", "replay", "auto", "follow", "spare")      # slowest first
LIBRARY, AT_ONCE = "library, one after another", "split, all at once"


def results(folder=RESULTS):
    """One dictionary for the small model, one for the big one, and how many runs went wrong."""
    small, big = folder / "windows", folder / "windows-1.5B"
    rows = [row for machine in folder.iterdir() if machine.is_dir()
            # prediction.csv holds runs from the other files once more, so it would count them twice.
            for file in sorted(machine.glob("*.csv")) if file.stem not in ("failures", "prediction")
            for row in read(machine, file.stem)]
    checked = [row["same_tokens"] for row in rows if row.get("same_tokens", "") != ""]
    return {
        "machine": read_machine(small),
        "small": {**pauses(small), **memory(small), **speed(small), **traffic(small),
                  **network(small)},
        "big": {**pauses(big), **memory(big)},
        "runs": len(checked), "wrong": checked.count(0),
        "broke_off": {"small": len(read(small, "failures")), "big": len(read(big, "failures")),
                      "big_runs": sum(len(read(big, name)) for name in ("pause", "memory", "failures"))},
    }


def pauses(folder):
    """Seconds that a recovery took, from the death to the moment the new worker was ready."""
    rows = read(folder, "pause")
    lengths = different(rows, "written")
    return {"lengths": lengths, "pauses": [
        {"method": method, "seconds": [middle(pick(rows, method=method, written=n), "total") for n in lengths]}
        for method in METHODS if pick(rows, method=method)]}


def memory(folder):
    """Gigabytes of the largest program, and of all together: in one piece, and split over three."""
    rows = read(folder, "memory")
    whole, split = pick(rows, workers=0), pick(rows, workers=3)
    return {"memory": {name: {"largest": middle(half, "largest_mb") / 1000, "total": middle(half, "total_mb") / 1000}
                       for name, half in (("whole", whole), ("split", split))}}


def speed(folder):
    """Words per second (tokens, to be exact), one core per program."""
    rows = pick(read(folder, "throughput"), deaths=0)
    together = pick(rows, how=AT_ONCE)
    return {"speed": {"library": middle(pick(rows, how=LIBRARY), "tokens_per_second"),
                      "talks": different(together, "talks"),
                      "split": [middle(pick(together, talks=n), "tokens_per_second")
                                for n in different(together, "talks")]}}


def traffic(folder):
    """Kilobytes sent for every word, only to keep a spare ready."""
    rows = read(folder, "traffic")
    return {"traffic": {method: middle(pick(rows, method=method), "spare_bytes") / 1000
                        for method in ("spare", "follow")}}


def network(folder):
    """Seconds that a recovery took when every message needs so many milliseconds to arrive."""
    rows = pick(read(folder, "network"), limit="delay")
    delays = different(rows, "delay_ms")
    return {"network": {"delays": delays, "pauses": [
        {"method": method, "seconds": [middle(pick(rows, method=method, delay_ms=each), "total") for each in delays]}
        for method in METHODS if pick(rows, method=method)]}}
