"""Turns the CSV files of one machine into one picture per experiment.

    python -m bench.charts bench/results/windows     pictures go to bench/pictures/windows
    python -m bench.charts some/folder --pictures some/other/folder

Each title says what was found, and the number in it is worked out from the CSV
when the picture is drawn. So a title can never disagree with the data. If the
result is bad, the title says that too.

Bars and lines are medians, dots are single runs.
"""

import argparse
from pathlib import Path
from statistics import StatisticsError, median

from bench.look import (COLOURS, GREY, MAIN, PLAIN, SECOND, STEPS, add_legend, draw_columns,
                        draw_line, lying_bars, new_chart, save, set_style)
from bench.tables import (describe_machine, different, middle, percent_change, pick, read, values)

PICTURES = Path(__file__).parent / "pictures"


def compared(new, old, less="less", more="more"):
    """'85% shorter', or 'longer' if that is how it turned out."""
    change = percent_change(new, old)
    return f"{abs(change):.0f}% {less if change < 0 else more}"


def draw_splitting(rows, machine):
    counts = different(rows, "workers")
    groups = [pick(rows, workers=count) for count in counts]
    names = ["the library,\nnot split" if count == 0 else f"{count:.0f} worker" + "s" * (count > 1)
             for count in counts]
    alone, split = middle(groups[0], "ms_per_token"), middle(groups[-1], "ms_per_token")
    figure, [axis] = new_chart(
        f"Split over {counts[-1]:.0f} workers, each token takes "
        f"{compared(split, alone, 'less', 'more')} time than in one program",
        "One conversation, no network delay. Bars are medians, dots are single runs.", machine)
    draw_columns(axis, names, groups, "ms_per_token")
    axis.set_ylabel("milliseconds per token")
    return figure


def draw_memory(rows, machine):
    whole, split = pick(rows, workers=0), pick(rows, workers=3)
    programs = ["library", "coordinator", "worker 1", "worker 2", "worker 3"]
    sizes = [middle(whole if program == "library" else split, program) / 1000 for program in programs]
    figure, [axis] = new_chart(
        "The largest program needs "
        f"{compared(max(sizes[1:]), sizes[0])} memory than the whole model in one program",
        f"All programs of the split model together need {compared(sum(sizes[1:]), sizes[0])}. "
        "Real memory after writing 8 tokens.", machine, height=4.4, left=0.2)
    axis.barh(range(5), sizes, height=0.45, color=[PLAIN] + [MAIN] * 4)
    for place, size in enumerate(sizes):
        axis.annotate(f"{size:.2f}", (size, place), xytext=(6, 0), textcoords="offset points", va="center")
    lying_bars(axis, ["library, not split", *programs[1:]], "gigabytes")
    axis.margins(x=0.08)
    return figure


def draw_throughput(rows, machine):
    most = max(different(rows, "talks"))
    calm = pick(rows, deaths=0)
    bars = [(name, pick(calm, how=name, talks=most), PLAIN)
            for name in ("library, one after another", "split, one after another")]
    for talks in different(rows, "talks"):
        bars.append((f"split, {talks:.0f} at once", pick(calm, how="split, all at once", talks=talks), MAIN))
    for method in ("replay", "follow"):
        bars.append((f"{most:.0f} at once, one dies ({method})", pick(rows, deaths=1, method=method), SECOND))
    bars = [bar for bar in bars if bar[1]]  # a case that failed every time has no bar
    speeds = [middle(group, "tokens_per_second") for _, group, _ in bars]

    together = middle(pick(calm, how="split, all at once", talks=most), "tokens_per_second")
    alone = middle(pick(calm, how="split, one after another"), "tokens_per_second")
    right, asked = sum(values(rows, "right_answers")), sum(values(rows, "talks"))
    figure, [axis] = new_chart(
        f"{most:.0f} conversations at once: {compared(together, alone)} tokens per second "
        "than one after another",
        "Every program gets one processor core, because it stands for one laptop. "
        f"{right:.0f} of {asked:.0f} answers were right, word for word.",
        machine, height=2.6 + 0.38 * len(bars), left=0.27)
    for place, ((_, group, colour), speed) in enumerate(zip(bars, speeds)):
        axis.barh(place, speed, height=0.5, color=colour)
        runs = values(group, "tokens_per_second")
        axis.scatter(runs, [place + 0.36] * len(runs), s=12, color=GREY, alpha=0.5, linewidths=0)
        axis.annotate(f"{speed:.1f}", (max([speed, *runs]), place), xytext=(6, 0),
                      textcoords="offset points", va="center")
    lying_bars(axis, [name for name, _, _ in bars], "tokens per second, all conversations together")
    axis.margins(x=0.08)
    return figure


def draw_traffic(rows, machine):
    methods = ["replay", "follow", "spare"]
    work = [middle(pick(rows, method=method), "work_bytes") / 1000 for method in methods]
    extra = [middle(pick(rows, method=method), "spare_bytes") / 1000 for method in methods]
    figure, [axis] = new_chart(
        f"To keep a spare ready, follow sends {compared(extra[1], extra[2])} extra than spare",
        "Everything that is sent for one token, in one conversation over three workers.",
        machine, height=3.8, left=0.1)
    axis.barh(range(3), work, height=0.45, color=PLAIN, edgecolor="white", linewidth=1.5,
              label="ordinary work")
    axis.barh(range(3), extra, left=work, height=0.45, color=MAIN, edgecolor="white", linewidth=1.5,
              label="extra, for the spare")
    for place in range(3):
        axis.annotate(f"+{extra[place]:.1f}", (work[place] + extra[place], place), xytext=(6, 0),
                      textcoords="offset points", va="center")
    lying_bars(axis, methods, "kilobytes per token")
    axis.margins(x=0.08)
    add_legend(figure, axis)
    return figure


def draw_mix(rows, machine):
    methods = [method for method in ("spare", "follow", "auto") if pick(rows, method=method)]
    best, usual = (middle(pick(rows, method=method), "spare_bytes") for method in (methods[-1], methods[0]))
    figure, axes = new_chart(
        f"Three short conversations and a long one: {methods[-1]} sends {compared(best, usual)} extra "
        f"than {methods[0]}",
        "What is sent to keep a spare ready, for each token of question and answer. "
        "Bars are medians, dots are single runs.", machine, columns=3)
    for axis, title, column in [(axes[0], "All four together", "spare_bytes"),
                                (axes[1], "Only the short ones", "short"), (axes[2], "Only the long one", "long")]:
        draw_columns(axis, methods, [pick(rows, method=method) for method in methods], column, 1 / 1000, "{:.1f}")
        axis.set_title(title)
        axis.set_ylabel("kilobytes per token")
    return figure


def draw_diary(rows, machine):
    without, saved = pick(rows, diary="no"), pick(rows, diary="yes")
    share = 100 * middle(saved, "saving_ms") / middle(saved, "ms_per_token")
    figure, [whole, alone] = new_chart(
        f"Saving every token in the diary takes {middle(saved, 'saving_ms'):.2g} ms, "
        f"{share:.2g}% of the time for a token",
        "Bars are medians, dots are single runs.", machine, columns=2)
    draw_columns(whole, ["without diary", "with diary"], [without, saved], "ms_per_token")
    whole.set_title("The whole token, milliseconds")
    draw_columns(alone, ["with diary"], [saved], "saving_ms", form="{:.2g}")
    alone.set_title("Only the saving, milliseconds")
    alone.set_xlim(-1, 1)
    return figure


def draw_batch(rows, machine):
    batches = different(rows, "batch")
    groups = [pick(rows, batch=batch) for batch in batches]
    names = ["none" if batch == 0 else f"{batch:.0f}" for batch in batches]
    small, usual, large = (pick(rows, batch=batch) for batch in (batches[1], 16, batches[-1]))
    figure, axes = new_chart(
        f"Batches of 16 give the spare {compared(middle(usual, 'spare_work_ms'), middle(small, 'spare_work_ms'))} "
        f"work than batches of {batches[1]:.0f}",
        "The method follow. The spare runs on the same machine, so its work slows down the others. "
        "Bars are medians, dots are single runs.", machine, columns=3)
    for axis, title, column, scale, form, some in [
            (axes[0], "Work of the spare,\nprocessor ms per token", "spare_work_ms", 1, "{:.0f}", slice(1, None)),
            (axes[1], "Writing speed while nobody\ndies, ms per token", "ms_per_token", 1, "{:.0f}", slice(None)),
            (axes[2], "Pause if a worker dies at the\nworst moment, seconds", "pause", 1, "{:.2f}", slice(None))]:
        draw_columns(axis, names[some], groups[some], column, scale, form)
        axis.set_title(title)
        axis.set_xlabel("tokens in a batch")
    return figure


def draw_pause(rows, machine):
    longest = max(different(rows, "written"))
    last = pick(rows, written=longest)
    methods = [method for method in COLOURS if pick(last, method=method)]
    total = {method: middle(pick(last, method=method), "total") for method in methods}
    figure, [lines, bars] = new_chart(
        f"After {longest:.0f} tokens, follow pauses {compared(total['follow'], total['replay'], 'shorter', 'longer')} "
        f"than replay and {compared(total['follow'], total['restart'], 'shorter', 'longer')} than restart",
        "One of three workers is killed. Lines and bars are medians, dots are single runs.",
        machine, columns=2)

    for method in methods:
        draw_line(lines, pick(rows, method=method), "written", "total", COLOURS[method], method)
    lines.set_ylim(bottom=0)
    lines.set_xticks(different(rows, "written"), [f"{written:.0f}" for written in different(rows, "written")])
    lines.set_xlabel("tokens already written when the worker died")
    lines.set_ylabel("pause in seconds")
    add_legend(figure, lines)

    draw_parts(bars, last, sorted(total, key=total.get, reverse=True))
    bars.set_xlabel(f"seconds, after {longest:.0f} tokens")
    add_legend(figure, bars, right=True)
    return figure


def draw_parts(axis, rows, methods):
    """Bars that show what the time was spent on."""
    start = [0.0] * len(methods)
    for part, name, colour in zip(("notice", "find", "replay"),
                                  ("notice", "find and load", "read again"), STEPS):
        sizes = [middle(pick(rows, method=method), part) for method in methods]
        axis.barh(range(len(methods)), sizes, left=start, height=0.4, color=colour,
                  edgecolor="white", linewidth=1.5, label=name)
        start = [old + new for old, new in zip(start, sizes)]
    lying_bars(axis, methods, "seconds")


def draw_network(rows, machine):
    slow = pick(rows, limit="delay", method="follow")
    last = max(different(slow, "delay_ms"))
    before = middle(pick(slow, delay_ms=0), "ms_per_token")
    after = middle(pick(slow, delay_ms=last), "ms_per_token")
    figure, axes = new_chart(
        f"{last:.0f} ms of network delay makes each token {after / before:.1f} times as slow",
        "All workers sit behind a bad network, and one of them is killed. "
        "Lines are medians, dots are single runs.", machine, columns=2, rows=2, height=7.8)
    for column, (limit, x, label) in enumerate([
            ("delay", "delay_ms", "network delay, one way, in milliseconds"),
            ("speed", "mbps", "network speed in megabits per second")]):
        for axis, y, what in [(axes[column], "ms_per_token", "milliseconds per token"),
                              (axes[column + 2], "total", "pause in seconds")]:
            for method in ("follow", "spare", "replay"):
                draw_line(axis, pick(rows, limit=limit, method=method), x, y, COLOURS[method], method)
            if limit == "speed":
                axis.set_xscale("log")  # 5, 20 and 100 would be squeezed together
                axis.minorticks_off()
            places = different(pick(rows, limit=limit), x)
            axis.set_xticks(places, [f"{place:g}" for place in places])
            axis.set_ylim(bottom=0)
            axis.set_xlabel(label)
            axis.set_ylabel(what)
    add_legend(figure, axes[0])
    return figure


def draw_patience(rows, machine):
    quiet, cut = pick(rows, test="nobody dies"), pick(rows, test="cut")
    steps = different(rows, "patience")
    alarms = [false_alarms_per_minute(pick(quiet, patience=patience)) for patience in steps]
    wait = middle(pick(cut, patience=steps[-1]), "seconds_to_notice")
    figure, [left, right] = new_chart(
        f"Patience {steps[0]:g} s: {alarms[0]:.0f} false alarms a minute. "
        f"Patience {steps[-1]:g} s: {alarms[-1]:.0f}, but {wait:.1f} s to notice a cut",
        "Left: a shaky network that drops out for up to 1.5 s, every few seconds. "
        "Right: one worker's Wi-Fi is cut.", machine, columns=2)
    names = [f"{patience:g}" for patience in steps]
    left.bar(names, alarms, width=0.35, color=MAIN)
    for place, count in enumerate(alarms):
        left.annotate(f"{count:.1f}", (place, count), xytext=(0, 5), textcoords="offset points", ha="center")
    left.set_ylim(0, max(1, 1.15 * max(alarms)))
    left.set_title("Nobody dies: false alarms per minute")
    left.set_xlabel("patience in seconds")

    draw_line(right, cut, "patience", "seconds_to_notice", MAIN, "time to notice")
    right.set_title("Cut: seconds until it is noticed")
    right.set_ylim(bottom=0)
    right.set_xticks(steps, names)
    right.set_xlabel("patience in seconds")
    return figure


def false_alarms_per_minute(rows):
    return 60 * sum(values(rows, "false_alarms")) / sum(values(rows, "seconds"))


def draw_prediction(rows, machine):
    misses = [abs(percent_change(row["predicted"], row["measured"])) for row in rows]
    figure, [axis] = new_chart(
        f"Half of the predicted pauses are within {median(misses):.0f}% of the real one",
        "Each dot is one real recovery. On the line, the formula was exactly right.",
        machine, height=6.4)
    for method in ("follow", "spare", "replay"):
        part = pick(rows, method=method)
        axis.scatter(values(part, "predicted"), values(part, "measured"), s=45, alpha=0.7,
                     color=COLOURS[method], edgecolor="white", linewidth=1, label=method)
    both = values(rows, "predicted") + values(rows, "measured")
    low, high = min(both) / 1.3, max(both) * 1.3
    axis.plot([low, high], [low, high], color=GREY, linewidth=1.2, linestyle=(0, (6, 4)))
    # Pauses go from milliseconds to seconds. On a normal axis the short ones
    # would all sit in one corner, so each step on these axes multiplies.
    ticks = [tick for tick in (0.003, 0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30) if low <= tick <= high]
    axis.set_xscale("log")
    axis.set_yscale("log")
    axis.set_xticks(ticks, [f"{tick:g}" for tick in ticks])
    axis.set_yticks(ticks, [f"{tick:g}" for tick in ticks])
    axis.minorticks_off()
    axis.set_xlim(low, high)
    axis.set_ylim(low, high)
    axis.grid(axis="x")
    axis.set_xlabel("predicted pause in seconds")
    axis.set_ylabel("measured pause in seconds")
    add_legend(figure, axis)
    return figure


def draw_same_text(rows, machine):
    same = sum(row["same_tokens"] for row in rows)
    questions = list(dict.fromkeys(row["question"] for row in rows))
    # The tiny number is for a change of exactly 0, which has no place on this axis.
    changes = [max(1e-7, *values(pick(rows, question=question), "difference_before"),
                   *values(pick(rows, question=question), "difference_after")) for question in questions]
    leads = [min(values(pick(rows, question=question), "smallest_lead")) for question in questions]
    closest_call = min(lead / change for lead, change in zip(leads, changes))
    figure, [axis] = new_chart(
        f"{same:.0f} of {len(rows)} answers were identical after a worker was killed",
        "Reading the log again changes the scores a little. The best token's lead over the second "
        f"best was never less than {int(closest_call):,} times that.",
        machine, height=2.6 + 0.45 * len(questions), left=0.32)
    places = range(len(questions))
    axis.hlines(places, changes, leads, color=PLAIN, linewidth=2, zorder=1)
    for numbers, colour, name in [(changes, SECOND, "largest change in any score"),
                                  (leads, MAIN, "smallest lead of the best token")]:
        axis.scatter(numbers, places, s=70, color=colour, edgecolor="white", linewidth=1.5,
                     label=name, zorder=2)
    axis.set_xscale("log")
    axis.minorticks_off()
    axis.xaxis.set_major_formatter(lambda value, _: f"{value:.7f}".rstrip("0").rstrip("."))
    lying_bars(axis, questions, "difference between two scores (each step to the right is 10 times more)")
    axis.margins(y=0.12)
    add_legend(figure, axis)
    return figure


CHARTS = {
    "splitting": draw_splitting, "memory": draw_memory, "throughput": draw_throughput,
    "traffic": draw_traffic, "mix": draw_mix, "diary": draw_diary, "batch": draw_batch, "pause": draw_pause, "network": draw_network,
    "patience": draw_patience, "prediction": draw_prediction, "same_text": draw_same_text,
}


def draw_all(results, pictures):
    set_style()
    machine = describe_machine(results)
    for name, draw in CHARTS.items():
        rows = read(results, name)
        if not rows:
            print(f"no rows for {name}, skipped")
            continue
        try:
            save(draw(rows, machine), pictures, name)
            print(pictures / f"{name}.png")
        except (StatisticsError, ValueError, IndexError) as problem:
            # Some cases have no rows, so the run was probably stopped halfway.
            print(f"could not draw {name}, its CSV looks incomplete ({problem})")


def main():
    parser = argparse.ArgumentParser(description="Draw the results of bench/run.py.")
    parser.add_argument("results", type=Path, help="a folder with CSV files")
    parser.add_argument("--pictures", type=Path, help="where the pictures go")
    options = parser.parse_args()
    draw_all(options.results, options.pictures or PICTURES / options.results.name)


if __name__ == "__main__":
    main()
