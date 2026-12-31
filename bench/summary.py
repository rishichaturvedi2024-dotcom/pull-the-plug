"""The most important numbers of one machine, as a Markdown table for the README.

    python -m bench.summary bench/results/windows

Everything comes from the CSV files: medians, how many runs there were, and the
lowest and highest single run. The lower half of the table is what this project
costs, and what went wrong. That belongs in the README just as much.
"""

import argparse
import sys
from pathlib import Path

from bench.charts import false_alarms_per_minute
from bench.tables import (describe_machine, different, middle, percent_change, pick, read,
                          read_machine, values)

EXPERIMENTS = ("splitting", "memory", "throughput", "traffic", "mix", "batch", "diary", "pause", "network",
               "patience", "speeds", "same_text")


def runs(rows):
    return "1 run" if len(rows) == 1 else f"{len(rows)} runs"


def shown(rows, column, unit, scale=1):
    """'0.41 s (3 runs, 0.40 to 0.45)'"""
    numbers = [scale * value for value in values(rows, column)]
    return (f"{scale * middle(rows, column):.3g} {unit} "
            f"({runs(numbers)}, {min(numbers):.3g} to {max(numbers):.3g})")


def compare(what, new, old, column, unit, scale=1):
    """One line of the table. `new` and `old` are pairs: a name, and its rows."""
    if not new[1] or not old[1]:
        return f"| {what} | not measured | | |"
    before = middle(old[1], column)
    change = f"{percent_change(middle(new[1], column), before):+.0f}%" if before else "from zero"
    return (f"| {what} | {new[0]}: {shown(new[1], column, unit, scale)} "
            f"| {old[0]}: {shown(old[1], column, unit, scale)} | {change} |")


def fact(what, result):
    return f"| {what} | {result} | | |"


def gains(data):
    pause, traffic, talk = data["pause"], data["traffic"], data["throughput"]
    longest = max(different(pause, "written"), default=0)
    most = max(different(talk, "talks"), default=0)
    last, calm = pick(pause, written=longest), pick(talk, talks=most, deaths=0)
    follow = ("follow", pick(last, method="follow"))
    pause_title = f"Pause after a death, {longest:.0f} tokens written"
    together = (f"{most:.0f} at once", pick(calm, how="split, all at once"))
    speed_title = f"Tokens per second, {most:.0f} conversations, 1 core per program"
    return [
        compare(pause_title, follow, ("replay", pick(last, method="replay")), "total", "s"),
        compare(pause_title, follow, ("restart", pick(last, method="restart")), "total", "s"),
        compare("Extra traffic per token, to keep a spare ready",
                ("follow", pick(traffic, method="follow")), ("spare", pick(traffic, method="spare")),
                "spare_bytes", "KB", 1 / 1000),
        *mixed(data["mix"]),
        compare(speed_title, together, ("same workers, one after another",
                                        pick(calm, how="split, one after another")),
                "tokens_per_second", "per s"),
        compare(speed_title, together, ("library, one after another",
                                        pick(calm, how="library, one after another")),
                "tokens_per_second", "per s"),
        compare("Memory of the largest program", ("split over 3", pick(data["memory"], workers=3)),
                ("library", pick(data["memory"], workers=0)), "largest_mb", "GB", 1 / 1000),
    ]


def mixed(mix):
    auto, follow = pick(mix, method="auto"), pick(mix, method="follow")
    if not auto:
        return []
    return [compare("The same, for three short conversations and a long one", ("auto", auto),
                    ("follow", follow), "spare_bytes", "KB", 1 / 1000)]


def costs(data):
    pause, talk, batch, network = data["pause"], data["throughput"], data["batch"], data["network"]
    longest = max(different(pause, "written"), default=0)
    most = max(different(talk, "talks"), default=0)
    last = pick(pause, written=longest)
    slow = pick(network, limit="delay", method="follow")
    slowest = max(different(slow, "delay_ms"), default=0)
    narrow = pick(network, limit="speed")
    slowest_mbps = min(different(narrow, "mbps"), default=0)
    return [
        compare(f"Pause after a death, {longest:.0f} tokens written", ("follow", pick(last, method="follow")),
                ("spare", pick(last, method="spare")), "total", "s"),
        compare("Time per token, one conversation", ("split over 3", pick(data["splitting"], workers=3)),
                ("library", pick(data["splitting"], workers=0)), "ms_per_token", "ms"),
        compare("Time per token, spare on the same machine", ("follow, batch 16", pick(batch, batch=16)),
                ("no spare", pick(batch, batch=0)), "ms_per_token", "ms"),
        compare("Memory of all programs together", ("split over 3", pick(data["memory"], workers=3)),
                ("library", pick(data["memory"], workers=0)), "total_mb", "GB", 1 / 1000),
        compare(f"Tokens per second, {most:.0f} conversations, one death (follow)",
                ("one worker dies", pick(talk, deaths=1, method="follow")),
                ("nobody dies", pick(talk, talks=most, deaths=0, how="split, all at once")),
                "tokens_per_second", "per s"),
        compare(f"Time per token, {slowest:g} ms network delay one way",
                (f"{slowest:g} ms", pick(slow, delay_ms=slowest)), ("no delay", pick(slow, delay_ms=0)),
                "ms_per_token", "ms"),
        compare(f"Pause at {slowest_mbps:g} Mbps", ("follow", pick(narrow, mbps=slowest_mbps, method="follow")),
                ("replay", pick(narrow, mbps=slowest_mbps, method="replay")), "total", "s"),
    ]


def facts(data, folder):
    quiet = pick(data["patience"], test="nobody dies")
    lines = [fact(f"False alarms on a shaky network, patience {patience:g} s",
                  f"{false_alarms_per_minute(pick(quiet, patience=patience)):.1f} per minute "
                  f"({runs(pick(quiet, patience=patience))})")
             for patience in different(quiet, "patience")]
    saved = pick(data["diary"], diary="yes")
    if saved:
        lines.append(fact("Saving one token in the diary", shown(saved, "saving_ms", "ms")))
    predicted = read(folder, "prediction")
    if predicted:
        misses = sorted(abs(percent_change(row["predicted"], row["measured"])) for row in predicted)
        lines.append(fact("Error of the predicted pause", f"median {misses[len(misses) // 2]:.0f}%, "
                          f"worst {misses[-1]:.0f}% ({runs(misses)})"))
    answers = data["same_text"]
    if answers:
        lines.append(fact("Largest change in a score after a recovery",
                          f"{max(values(answers, 'difference_after')):.1e}, while the smallest lead of the "
                          f"best token was {min(values(answers, 'smallest_lead')):.1e} ({runs(answers)})"))
    rows = [row for name in EXPERIMENTS for row in data[name] if "same_tokens" in row]
    wrong = sum(row["same_tokens"] == 0 for row in rows)
    failed = len(read(folder, "failures"))
    lines.append(fact("Runs that wrote other words than the library", f"{wrong} of {len(rows)}"))
    lines.append(fact("Runs that broke, got stuck or were not started",
                      f"{failed} of {failed + sum(len(data[name]) for name in EXPERIMENTS)}"))
    return lines


def make_table(folder):
    data = {name: read(folder, name) for name in EXPERIMENTS}
    date = read_machine(folder).get("date", "")
    return "\n".join([
        f"**{describe_machine(folder)}** ({date})", "",
        "| What | Result | Compared with | Change |",
        "|---|---|---|---|",
        *gains(data),
        "| **What it costs, and what went wrong** | | | |",
        *costs(data), *facts(data, folder), "",
        "Results are medians. In brackets: the number of runs, and the lowest and highest one.",
    ])


def main():
    parser = argparse.ArgumentParser(description="Print the headline numbers as a Markdown table.")
    parser.add_argument("folder", type=Path)
    # A Windows console or file may use an old alphabet that lacks some characters.
    sys.stdout.reconfigure(encoding="utf-8")
    print(make_table(parser.parse_args().folder))


if __name__ == "__main__":
    main()
