"""How much memory does each program need, with and without splitting the model?

    python -m bench.memory --model model             the library, in one program
    python -m bench.memory --model model --split 3   a coordinator and three workers

It writes a few tokens, so that everything needed is really in memory, and then
asks the operating system. The answer is one line of JSON, in megabytes.

This is a program of its own because Python doesn't give back all memory it
once used. Inside bench/run.py, what we did before would be counted too.
"""

import argparse
import json
import os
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


def split(model, stages, threads):
    with LocalCluster(model, stages, spares=0, threads=threads) as cluster:
        with closing(Coordinator(model, cluster.workers)) as team:
            list(team.generate(token_ids(model, QUESTION), max_new=TOKENS, stop=False))
            sizes = {"coordinator": this_program()}
            for number, address in enumerate(cluster.workers, start=1):
                sizes[f"worker {number}"] = megabytes(family(cluster.by_address[address]))
    return sizes


def main():
    parser = argparse.ArgumentParser(description="Measure the memory of each program.")
    parser.add_argument("--model", type=Path, default=Path("model"))
    parser.add_argument("--split", type=int, default=0, help="how many workers, 0 for the library")
    parser.add_argument("--threads", type=int, default=1)
    options = parser.parse_args()
    if options.split:
        print(json.dumps(split(options.model, options.split, options.threads)))
    else:
        print(json.dumps(library(options.model)))


if __name__ == "__main__":
    main()
