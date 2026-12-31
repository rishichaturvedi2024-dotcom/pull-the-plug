"""How all our charts look: fonts, colours, titles and legends.

bench/charts.py decides what to draw, this file how it looks. That way the
charts look like one family, and a change has to be made only once.
"""

import matplotlib

matplotlib.use("Agg")  # draw into files, no window needed
import matplotlib.pyplot as plt
from matplotlib import font_manager

from bench.tables import different, middle, pick, values

# Neighbours in this list can also be told apart by people who are colour-blind.
# A method keeps its colour in every chart.
COLOURS = {"follow": "#257de0", "restart": "#f47230", "spare": "#00b894", "replay": "#f2a600",
           "auto": "#ee7fac"}
MAIN, SECOND, PLAIN = "#257de0", "#f47230", "#c2c2c2"
# Things that follow each other in time go from light to dark.
STEPS = ("#84b9f3", "#338ced", "#1b64be")

INK, GREY, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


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
        "axes.titlesize": 11, "axes.titlelocation": "left", "axes.titlepad": 10,
        "legend.frameon": False, "lines.linewidth": 2,
    })


def new_chart(title, note, machine, columns=1, rows=1, height=5.0, left=0.085):
    """An empty chart: the finding on top, the conditions below it, the machine at the bottom.

    All distances are in inches and turned into fractions of the height, so a
    tall chart gets the same margins as a flat one.
    """
    figure, axes = plt.subplots(rows, columns, figsize=(9.5, height), squeeze=False)
    figure.text(0.02, 1 - 0.18 / height, title, fontsize=14, fontweight="bold", va="top")
    figure.text(0.02, 1 - 0.53 / height, note, fontsize=10, color=GREY, va="top")
    figure.text(0.98, 0.1 / height, machine, fontsize=8, color=GREY, ha="right")
    figure.subplots_adjust(left=left, right=0.96, top=1 - 1.45 / height, bottom=0.8 / height,
                           wspace=0.3, hspace=0.45)
    return figure, list(axes.flat)


def add_legend(figure, axis, right=False):
    """One legend for the whole chart, between the note and the drawing."""
    lines, names = axis.get_legend_handles_labels()
    place = (0.97, 1 - 0.75 / figure.get_figheight()) if right else (0.012, 1 - 0.75 / figure.get_figheight())
    figure.legend(lines, names, loc="upper right" if right else "upper left", ncols=len(names),
                  bbox_to_anchor=place, handlelength=1.4, columnspacing=1.6)


def draw_line(axis, rows, x, y, colour, name):
    """The medians as a line, the single runs as faint dots."""
    places = different(rows, x)
    axis.scatter([row[x] for row in rows if row[y] != ""], values(rows, y),
                 s=18, color=colour, alpha=0.3, linewidths=0)
    axis.plot(places, [middle(pick(rows, **{x: place}), y) for place in places], color=colour,
              label=name, marker="o", markersize=7, markeredgecolor="white", markeredgewidth=1.5)


def draw_columns(axis, names, groups, column, scale=1, form="{:.0f}"):
    """One bar per group of rows: the median as bar and number, the single runs as dots beside it."""
    for place, rows in enumerate(groups):
        height = scale * middle(rows, column)
        runs = [scale * value for value in values(rows, column)]
        axis.bar(place, height, width=0.4, color=MAIN)
        axis.scatter([place + 0.28] * len(runs), runs, s=18, color=GREY, alpha=0.5, linewidths=0)
        axis.annotate(form.format(height), (place, height), xytext=(0, 5),
                      textcoords="offset points", ha="center")
    axis.set_xticks(range(len(names)), names)
    axis.set_ylim(bottom=0)
    axis.margins(y=0.12)


def lying_bars(axis, names, label):
    """Prepare an axis for horizontal bars, first name on top."""
    axis.set_yticks(range(len(names)), names)
    axis.invert_yaxis()
    axis.tick_params(axis="y", labelcolor=INK)
    axis.grid(axis="x")
    axis.grid(axis="y", visible=False)
    axis.set_xlabel(label)


def save(figure, folder, name):
    folder.mkdir(parents=True, exist_ok=True)
    figure.savefig(folder / f"{name}.png", dpi=160, facecolor="white")
    plt.close(figure)
