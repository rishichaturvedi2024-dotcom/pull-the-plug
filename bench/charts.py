"""Turns the CSV files in bench/results into one picture per experiment.

Each title says what was found, and the number in it is worked out from the CSV
when the picture is drawn. So a title can never disagree with the data, and
after a new run you only have to draw the pictures again:

    python -m bench.charts
    python -m bench.charts --results some/folder --pictures some/other/folder

Lines and bars show medians: one slow run, because the laptop was busy with
something else, moves an average but not a median. The faint dots are the single
runs, so you can see how much they differ.
"""

import argparse
import csv
import json
from pathlib import Path
from statistics import StatisticsError, median

import matplotlib

matplotlib.use("Agg")  # draw into files, no window needed
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = Path(__file__).parent

# These three colours can also be told apart by people who are colour-blind.
# A method keeps its colour in every picture.
COLOURS = {"restart": "#f47230", "replay": "#257de0", "spare": "#00b894"}
ONE_COLOUR = "#257de0"
# The parts of a pause follow each other, so they go from light to dark.
PARTS = {"notice": ("notice", "#84b9f3"), "find": ("find and load", "#338ced"),
         "replay": ("read again", "#1b64be")}

INK, GREY, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


# ---- reading the results ----

def number(text):
    try:
        return float(text)
    except ValueError:
        return text


def read(folder, name):
    with open(folder / f"{name}.csv", newline="", encoding="utf-8") as file:
        return [{key: number(value) for key, value in row.items()}
                for row in csv.DictReader(file)]


def pick(rows, **wanted):
    """The rows where every named column has the given value."""
    return [row for row in rows if all(row[key] == value for key, value in wanted.items())]


def values(rows, column):
    """One column, without the runs that have no value there."""
    return [row[column] for row in rows if row[column] != ""]


def different(rows, column):
    return sorted(set(values(rows, column)))


def seconds(value):
    return f"{value:.2g} s"  # two digits are enough: 0.12 s, 3.4 s, 12 s


# ---- the look they share ----

def set_style():
    installed = set(font_manager.get_font_names())
    for font in ("Segoe UI", "Inter", "Arial", "DejaVu Sans"):  # Windows has the first
        if font in installed:
            plt.rcParams["font.family"] = font
            break
    plt.rcParams.update({
        "font.size": 11, "text.color": INK, "axes.labelcolor": GREY,
        "xtick.color": GREY, "ytick.color": GREY, "axes.edgecolor": AXIS,
        "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.axisbelow": True, "xtick.major.size": 0, "ytick.major.size": 0,
        "legend.frameon": False, "lines.linewidth": 2,
    })


def new_picture(title, note, panels=1, height=5.0):
    """An empty figure with the finding on top and the conditions below it."""
    figure, axes = plt.subplots(1, panels, figsize=(9.5, height), squeeze=False)
    figure.text(0.02, 0.965, title, fontsize=14, fontweight="bold", va="top")
    figure.text(0.02, 0.895, note, fontsize=10, color=GREY, va="top")
    figure.subplots_adjust(left=0.085, right=0.96, top=0.76, bottom=0.13, wspace=0.28)
    return figure, list(axes[0])


def draw_line(axis, rows, x, y, colour, name):
    """The medians as a line, the single runs as faint dots."""
    places = different(rows, x)
    middles = [median(values(pick(rows, **{x: place}), y)) for place in places]
    axis.scatter([row[x] for row in rows if row[y] != ""], values(rows, y),
                 s=18, color=colour, alpha=0.3, linewidths=0)
    axis.plot(places, middles, color=colour, label=name, marker="o", markersize=7,
              markeredgecolor="white", markeredgewidth=1.5)


def legend(figure, axis, corner="upper left", place=(0.012, 0.865)):
    lines, names = axis.get_legend_handles_labels()
    figure.legend(lines, names, loc=corner, ncols=len(names), bbox_to_anchor=place,
                  handlelength=1.4, columnspacing=1.6)


def save(figure, folder, name):
    folder.mkdir(parents=True, exist_ok=True)
    figure.savefig(folder / f"{name}.png", dpi=160, facecolor="white")
    plt.close(figure)


# ---- one function per experiment ----

def draw_splitting(rows, machine):
    names = list(dict.fromkeys(row["setup"] for row in rows))  # keeps their order
    middles = {name: median(values(pick(rows, setup=name), "ms_per_token")) for name in names}
    alone, split = middles["library"], middles[names[-1]]
    change = (split / alone - 1) * 100
    more_or_less = "longer" if change >= 0 else "less"
    figure, [axis] = new_picture(
        f"Split over {names[-1]}, each token takes {abs(change):.0f}% {more_or_less} than in one program",
        f"Bars are medians, dots are single runs. No network delay. {machine}")
    axis.bar(names, middles.values(), width=0.4, color=ONE_COLOUR)
    for place, name in enumerate(names):
        runs = values(pick(rows, setup=name), "ms_per_token")
        axis.scatter([place + 0.28] * len(runs), runs, s=18, color=GREY, alpha=0.5, linewidths=0)
        axis.annotate(f"{middles[name]:.0f}", (place, middles[name]), xytext=(0, 5),
                      textcoords="offset points", ha="center", color=INK)
    axis.set_ylabel("milliseconds per token")
    axis.set_xticks(range(len(names)), ["the library,\nnot split" if name == "library" else name
                                        for name in names])
    return figure


def draw_pause(rows, machine):
    longest = max(different(rows, "written"))
    total = {method: median(values(pick(rows, method=method, written=longest), "total"))
             for method in COLOURS}
    figure, [lines, bars] = new_picture(
        f"After {longest:.0f} tokens, restarting pauses for {seconds(total['restart'])}, "
        f"replay {seconds(total['replay'])}, a warm spare {seconds(total['spare'])}",
        f"One of three workers is killed. Lines are medians, dots are single runs. {machine}",
        panels=2)

    for method, colour in COLOURS.items():
        draw_line(lines, pick(rows, method=method), "written", "total", colour, method)
    lines.set_ylim(bottom=0)
    lines.set_xticks(different(rows, "written"))
    lines.set_xlabel("tokens already written when the worker died")
    lines.set_ylabel("pause in seconds")
    legend(figure, lines)

    draw_parts(bars, pick(rows, written=longest))
    legend(figure, bars, "upper right", (0.97, 0.865))
    bars.set_xlabel(f"seconds, after {longest:.0f} tokens")
    return figure


def draw_parts(axis, rows):
    """Bars that show what the time was spent on."""
    methods = list(COLOURS)[::-1]  # the first one ends up on top
    start = [0.0] * len(methods)
    for part, (label, colour) in PARTS.items():
        middles = [median(values(pick(rows, method=method), part)) for method in methods]
        axis.barh(methods, middles, left=start, height=0.4, color=colour,
                  edgecolor="white", linewidth=1.5, label=label)
        start = [old + new for old, new in zip(start, middles)]
    axis.grid(axis="x")
    axis.grid(axis="y", visible=False)
    axis.tick_params(axis="y", labelcolor=INK)


def draw_network(rows, machine):
    slow = pick(rows, limit="delay", method="replay")
    first, last = min(different(slow, "delay_ms")), max(different(slow, "delay_ms"))
    before = median(values(pick(slow, delay_ms=first), "ms_per_token"))
    after = median(values(pick(slow, delay_ms=last), "ms_per_token"))
    figure, axes = plt.subplots(2, 2, figsize=(9.5, 7.6))
    figure.text(0.02, 0.975, f"{last:.0f} ms of network delay makes each token "
                f"{after / before:.1f} times as slow", fontsize=14, fontweight="bold", va="top")
    figure.text(0.02, 0.93, "All three workers sit behind the bad network; one is killed. "
                f"Medians, with single runs as dots. {machine}", fontsize=10, color=GREY, va="top")
    figure.subplots_adjust(left=0.085, right=0.96, top=0.82, bottom=0.08, wspace=0.24, hspace=0.42)

    for column, (limit, x, label) in enumerate([
            ("delay", "delay_ms", "network delay, one way, in milliseconds"),
            ("speed", "mbps", "network speed in megabits per second")]):
        for axis, y, what in [(axes[0][column], "ms_per_token", "milliseconds per token"),
                              (axes[1][column], "total", "pause in seconds")]:
            for method in ("replay", "spare"):
                part = pick(rows, limit=limit, method=method)
                draw_line(axis, part, x, y, COLOURS[method], method)
            if limit == "speed":
                axis.set_xscale("log")  # 5, 20 and 100 would be squeezed together
                axis.minorticks_off()
            places = different(pick(rows, limit=limit), x)
            axis.set_xticks(places, [f"{place:g}" for place in places])
            axis.set_ylim(bottom=0)
            axis.set_xlabel(label)
            axis.set_ylabel(what)
    legend(figure, axes[0][0], place=(0.012, 0.905))
    return figure


def draw_patience(rows, machine):
    quiet, cut = pick(rows, test="nobody dies"), pick(rows, test="cut")
    shortest, longest = min(different(rows, "patience")), max(different(rows, "patience"))
    alarms = {patience: false_alarms_per_minute(pick(quiet, patience=patience))
              for patience in different(quiet, "patience")}
    wait = median(values(pick(cut, patience=longest), "seconds_to_notice"))
    figure, [left, right] = new_picture(
        f"Patience {shortest:g} s: {alarms[shortest]:.0f} false alarms a minute. "
        f"Patience {longest:g} s: {alarms[longest]:.0f}, but {wait:.1f} s to notice a cut",
        f"A shaky network that drops out for a moment every few seconds. {machine}", panels=2)

    names = [f"{patience:g}" for patience in alarms]
    left.bar(names, alarms.values(), width=0.35, color=ONE_COLOUR)
    for place, count in enumerate(alarms.values()):
        left.annotate(f"{count:.1f}", (place, count), xytext=(0, 5),
                      textcoords="offset points", ha="center", color=INK)
    left.set_ylim(0, max(1, 1.15 * max(alarms.values())))
    left.set_title("Nobody dies: false alarms per minute", loc="left", fontsize=11)
    left.set_xlabel("patience in seconds")
    left.set_ylabel("false alarms per minute")

    draw_line(right, cut, "patience", "seconds_to_notice", ONE_COLOUR, "time to notice")
    right.annotate(f"{wait:.1f} s", (longest, wait), xytext=(-8, 6),
                   textcoords="offset points", ha="right", color=INK)
    right.set_title("The Wi-Fi is cut: time to notice", loc="left", fontsize=11)
    right.set_ylim(bottom=0)
    right.set_xticks(different(cut, "patience"), names)
    right.set_xlabel("patience in seconds")
    right.set_ylabel("seconds")
    return figure


def false_alarms_per_minute(rows):
    return 60 * sum(values(rows, "false_alarms")) / sum(values(rows, "seconds"))


def draw_prediction(rows, machine):
    misses = [abs(row["predicted"] / row["measured"] - 1) * 100 for row in rows]
    figure, [axis] = new_picture(
        f"Half of the predicted pauses are within {median(misses):.0f}% of the real one",
        f"Each dot is one real recovery. On the line, the formula was exactly right. {machine}",
        height=6.2)
    for method in ("replay", "spare"):
        part = pick(rows, method=method)
        axis.scatter(values(part, "predicted"), values(part, "measured"), s=45, alpha=0.7,
                     color=COLOURS[method], edgecolor="white", linewidth=1, label=method)
    both = values(rows, "predicted") + values(rows, "measured")
    low, high = min(both) / 1.3, max(both) * 1.3
    axis.plot([low, high], [low, high], color=GREY, linewidth=1.2, linestyle=(0, (6, 4)))
    # Pauses go from milliseconds to seconds. On a normal axis the short ones
    # would all sit in one corner, so each step on these axes multiplies.
    for set_scale, set_ticks in [(axis.set_xscale, axis.set_xticks),
                                 (axis.set_yscale, axis.set_yticks)]:
        set_scale("log")
        ticks = [t for t in (0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30) if low <= t <= high]
        set_ticks(ticks, [f"{tick:g}" for tick in ticks])
    axis.minorticks_off()
    axis.set_xlim(low, high)
    axis.set_ylim(low, high)
    axis.grid(axis="x")
    axis.set_xlabel("predicted pause in seconds")
    axis.set_ylabel("measured pause in seconds")
    legend(figure, axis)
    return figure


def draw_same_text(rows, machine):
    same = sum(row["same_tokens"] for row in rows)
    questions = list(dict.fromkeys(row["question"] for row in rows))
    # The tiny number is for a change of exactly 0, which has no place on this axis.
    difference = [max(1e-7, *values(pick(rows, question=q), "difference_before"),
                      *values(pick(rows, question=q), "difference_after")) for q in questions]
    lead = [min(values(pick(rows, question=q), "smallest_lead")) for q in questions]
    closest_call = min(best / change for best, change in zip(lead, difference))
    figure, [axis] = new_picture(
        f"{same:.0f} of {len(rows)} answers were identical after a worker was killed",
        "Reading the log again changes the scores a little. The best token's lead over the second\n"
        f"best was never less than {int(closest_call):,} times that change. {machine}",
        height=2.8 + 0.5 * len(questions))
    places = range(len(questions))[::-1]
    axis.hlines(places, difference, lead, color=AXIS, linewidth=2, zorder=1)
    for numbers, colour, name in [
            (difference, COLOURS["restart"], "largest change in any score"),
            (lead, COLOURS["replay"], "smallest lead of the best token")]:
        axis.scatter(numbers, places, s=70, color=colour, edgecolor="white", linewidth=1.5,
                     label=name, zorder=2)
    axis.set_xscale("log")
    axis.minorticks_off()
    axis.xaxis.set_major_formatter(lambda value, _: f"{value:.7f}".rstrip("0").rstrip("."))
    axis.set_yticks(places, questions)
    axis.tick_params(axis="y", labelcolor=INK)
    axis.set_ylim(-0.6, len(questions) - 0.4)
    axis.grid(axis="x")
    axis.grid(axis="y", visible=False)
    axis.set_xlabel("difference between two scores (each step to the right is 10 times more)")
    figure.subplots_adjust(left=0.32, top=0.72, bottom=0.15)
    legend(figure, axis, place=(0.012, 0.825))
    return figure


PICTURES = {
    "splitting": draw_splitting,
    "pause": draw_pause,
    "network": draw_network,
    "patience": draw_patience,
    "prediction": draw_prediction,
    "same_text": draw_same_text,
}


def describe(folder):
    """A few words about the computer, from machine.json."""
    machine = json.loads((folder / "machine.json").read_text(encoding="utf-8"))
    return f"{machine['model']} on {machine['cpu']}, {machine['cores']} cores."


def draw_all(results, pictures):
    set_style()
    machine = describe(results)
    for name, draw in PICTURES.items():
        if not (results / f"{name}.csv").exists():
            print(f"no {name}.csv yet, skipped")
            continue
        try:
            save(draw(read(results, name), machine), pictures, name)
            print(pictures / f"{name}.png")
        except (StatisticsError, ValueError, IndexError) as problem:
            # Some cases have no rows, so the run was probably stopped halfway.
            print(f"could not draw {name}, its CSV looks incomplete ({problem})")


def main():
    parser = argparse.ArgumentParser(description="Draw the results of bench/run.py.")
    parser.add_argument("--results", type=Path, default=HERE / "results")
    parser.add_argument("--pictures", type=Path, default=HERE / "pictures")
    args = parser.parse_args()
    draw_all(args.results, args.pictures)


if __name__ == "__main__":
    main()
