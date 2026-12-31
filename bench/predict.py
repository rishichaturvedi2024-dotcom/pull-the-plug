"""Does the formula in plug/choose.py agree with the pauses we really measured?

    python -m bench.predict bench/results/linux --model model

bench/run.py does this at the end, all by itself. Nothing is measured here. It
takes three files from the folder and writes prediction.csv:

    speeds.csv                 how fast one worker is, measured separately
    pause.csv, network.csv     the real pauses

The speeds have a file of their own for a good reason. If we took them from the
same pauses that we want to predict, the formula could hardly be wrong.
"""

import argparse
from pathlib import Path

from bench.tables import Table, middle, pick, read
from plug.choose import (METHODS, Network, Setup, Speeds, break_even_tokens, predict_pause,
                         sizes_of)


def speeds_from(rows):
    """Two lengths of text give a straight line: a fixed part, plus a part for each token."""
    layers = rows[0]["layers"]
    short, long = min(row["tokens"] for row in rows), max(row["tokens"] for row in rows)
    quick = middle(pick(rows, tokens=short), "read_seconds")
    slow = middle(pick(rows, tokens=long), "read_seconds")
    per_token = (slow - quick) / (long - short)
    return Speeds(load_layer=middle(rows, "load_seconds") / layers,
                  pass_layer=max(0.0, quick - short * per_token) / layers,
                  token_layer=per_token / layers)


def predict(folder, model):
    speeds_rows = read(folder, "speeds")
    if len({row["tokens"] for row in speeds_rows}) < 2:
        print("no prediction: speeds.csv is missing or not complete")
        return
    speeds, sizes, layers = speeds_from(speeds_rows), sizes_of(model), int(speeds_rows[0]["layers"])
    table = Table(folder / "prediction.csv")
    for source in ("pause", "network"):
        for row in read(folder, source):
            if row["method"] in METHODS:  # the formula has nothing to say about `restart`
                network = Network(row.get("delay_ms", 0) / 1000, row.get("mbps") or None)
                # A killed worker's connection closes. That news arrives while the
                # first stage is still reading, so nobody has to wait for it.
                setup = Setup(layers, sizes, speeds, network, notice=0)
                table.save(compare(source, row, setup))
    table.close()


def compare(source, row, setup):
    tokens = int(row["log_tokens"])
    parts = predict_pause(setup, row["method"], tokens)
    # Without a speed limit, sending costs nothing and there is no such point.
    limited = setup.network.mbps and row["method"] != "replay"
    return {
        "source": source, "method": row["method"], "log_tokens": tokens,
        "delay_ms": 1000 * setup.network.delay, "mbps": setup.network.mbps or "",
        "predicted": parts["total"], "measured": row["total"],
        **{f"predicted_{part}": parts[part] for part in ("notice", "load", "send", "replay")},
        "break_even_tokens": round(break_even_tokens(setup, row["method"], tokens)) if limited else "",
        "same_tokens": row["same_tokens"],
    }


def main():
    parser = argparse.ArgumentParser(description="Compare the formula with the measured pauses.")
    parser.add_argument("folder", type=Path)
    parser.add_argument("--model", type=Path, default=Path("model"))
    options = parser.parse_args()
    predict(options.folder, options.model)


if __name__ == "__main__":
    main()
