"""Write and read the result files, and the few sums that charts and summary share.

Every experiment has one CSV file with one row per run. Nothing is averaged
while measuring, so you can always look at the single runs.
"""

import csv
import json
from statistics import median


class Table:
    """A CSV file that grows by one row at a time, so a crash costs only the last run."""

    def __init__(self, path, columns=None):
        self.file = open(path, "w", newline="", encoding="utf-8")
        self.writer = None
        if columns:
            self._begin(columns)

    def _begin(self, columns):
        self.writer = csv.DictWriter(self.file, columns)
        self.writer.writeheader()

    def save(self, row):
        row = {key: round(value, 7) if isinstance(value, float) else value
               for key, value in row.items()}
        if self.writer is None:
            self._begin(row)
        self.writer.writerow(row)
        self.file.flush()

    def close(self):
        self.file.close()


def read(folder, name):
    """All rows of one experiment, with real numbers in them. Empty if there is no such file."""
    path = folder / f"{name}.csv"
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as file:
        return [{key: number(value) for key, value in row.items()} for row in csv.DictReader(file)]


def number(text):
    try:
        return float(text)
    except ValueError:
        return text


def pick(rows, **wanted):
    """The rows where every named column has the given value."""
    return [row for row in rows if all(row[key] == value for key, value in wanted.items())]


def values(rows, column):
    """One column, without the runs that have no value there."""
    return [row[column] for row in rows if row[column] != ""]


def different(rows, column):
    """Every value that appears in a column, once, from small to large."""
    return sorted(set(values(rows, column)))


def middle(rows, column):
    """The median. One strange run moves an average, but not this."""
    return median(values(rows, column))


def percent_change(new, old):
    """-60 means: 60 percent less than before."""
    return 100 * (new / old - 1)


# ---- machine.json: which computer was this? ----

def read_machine(folder):
    path = folder / "machine.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def write_machine(folder, facts):
    (folder / "machine.json").write_text(json.dumps(facts, indent=2), encoding="utf-8")


def describe_machine(folder):
    """One line for below a chart or above a table."""
    machine = read_machine(folder)
    if not machine:
        return "unknown machine"
    return f"{machine['model']} on {machine['system']}, {machine['cpu']}, {machine['cores']} cores"
