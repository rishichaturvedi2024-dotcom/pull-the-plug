"""How much memory does each program need, with and without splitting the model?

    python -m bench.memory --model model             the library, in one program
    python -m bench.memory --model model --split 3   a coordinator and three workers
    python -m bench.memory --model model --split 3 --spares 1   and a spare that reads along (3: one for each worker)

It writes a few tokens, so that everything needed is really in memory, and then
asks the operating system. The answer is one line of JSON, in megabytes.

This is a program of its own because Python doesn't give back all memory it
once used. Inside bench/run.py, what we did before would be counted too.
"""

import argparse
import json
import os
import time
from contextlib import closing
from pathlib import Path

import psutil

from bench.library import Library, token_ids
from plug.coordinator import Coordinator
from plug.local import LocalCluster, family

QUESTION = "What is the capital of France?"
TOKENS = 8


def megabytes(processes):
    """The memory that is really in use (RSS). Only promised memory doesn't count."""
    return round(sum(process.memory_info().rss for process in processes) / 1e6, 1)


def this_program():
    return megabytes([psutil.Process(os.getpid())])


def library(model):
    whole = Library(model)
    whole.write(token_ids(model, QUESTION), TOKENS)
    return {"library": this_program()}


def split(model, stages, threads, spares=0):
    with LocalCluster(model, stages, spares, threads=threads) as cluster:
        # With batch=1 the spare reads every token, so it has all of its memory when we look.
        with closing(Coordinator(model, cluster.workers, cluster.spares, batch=1, protect=range(max(1, spares)),
                                 method="follow" if spares else "replay")) as team:
            list(team.generate(token_ids(model, QUESTION), max_new=TOKENS, stop=False))
            while spares and team.spare_behind():
                time.sleep(0.01)
            if spares and team.spare_behind() is None:
                raise RuntimeError("the spare died, so there is nothing to measure")
            sizes = {"coordinator": this_program()}
            for number, address in enumerate(cluster.workers, start=1):
                sizes[f"worker {number}"] = megabytes(family(cluster.by_address[address]))
            for number, address in enumerate(cluster.spares, start=1):
                sizes[f"spare {number}"] = megabytes(family(cluster.by_address[address]))
    return sizes


def main():
    parser = argparse.ArgumentParser(description="Measure the memory of each program.")
    parser.add_argument("--model", type=Path, default=Path("model"))
    parser.add_argument("--split", type=int, default=0, help="how many workers, 0 for the library")
    parser.add_argument("--spares", type=int, default=0, help="how many read along, with --split")
    parser.add_argument("--threads", type=int, default=1)
    options = parser.parse_args()
    if options.spares > options.split:
        parser.error("a worker needs only one spare")
    if options.split:
        print(json.dumps(split(options.model, options.split, options.threads, options.spares)))
    else:
        print(json.dumps(library(options.model)))


if __name__ == "__main__":
    main()
