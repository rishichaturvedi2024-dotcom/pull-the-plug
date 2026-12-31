"""Pull the plug and watch the answer go on.

    python -m plug.demo                       kill stage 1 in the middle of an answer
    python -m plug.demo --freeze --kill 2     freeze stage 2 instead: silent, but not gone

This asks the same question twice. The first time nothing happens. The second
time a worker dies halfway. Then it compares the two answers.

With workers on real laptops, give their addresses. Then you pull the plug:

    python -m plug.demo --workers 192.168.1.5:9101,192.168.1.6:9102 --spares 192.168.1.7:9103
"""

import argparse
import sys
from contextlib import closing

from plug.coordinator import METHODS, Coordinator
from plug.local import LocalCluster

QUESTION = "Explain in a few sentences why the sky is blue."


def show(event):
    """Print the two events that matter here, in the middle of the answer."""
    if event["type"] == "dead":
        print(f"\n    [stage {event['stage']} is dead: {event['reason']}]", flush=True)
    if event["type"] == "recovered":
        seconds = event["seconds"]
        print(f"    [stage {event['stage']} is back after {seconds['total']:.2f} s, with the method "
              f"{event['method']}: {seconds['notice']:.2f} s to notice, {seconds['find']:.2f} s to find "
              f"a replacement, {seconds['replay']:.2f} s to read {event['replayed']} tokens again]", flush=True)


def write_answer(coordinator, options, halfway=None):
    """Print the answer while it is written. After --after pieces of text, call `halfway`."""
    pieces = []
    for piece in coordinator.ask(options.question, options.max_new):
        print(piece, end="", flush=True)
        pieces.append(piece)
        if halfway and len(pieces) == options.after:
            halfway()
    print("\n")
    return "".join(pieces)


def on_this_laptop(options):
    print(f"Starting {options.stages} workers and 1 spare ...\n")
    with LocalCluster(options.model, options.stages, spares=1) as cluster:
        team = Coordinator(options.model, cluster.workers, cluster.spares, options.method,
                           protect=options.kill, on_event=show, start_local=cluster.start_worker)
        with closing(team):
            print("--- Nobody touches the plug ---\n")
            quiet = write_answer(team, options)

            pull = cluster.freeze if options.freeze else cluster.kill
            print(f"--- The same question, but stage {options.kill} dies halfway ---\n")
            broken = write_answer(team, options, lambda: pull(cluster.workers[options.kill]))

    if not team.pauses:
        print(f"The answer ended before piece {options.after}, so nobody died. Try a smaller --after.")
    else:
        print("The two answers are the same." if quiet == broken else "THE TWO ANSWERS DIFFER. That is a bug.")


def on_real_laptops(options):
    team = Coordinator(options.model, options.workers, options.spares, options.method, on_event=show)
    with closing(team):
        write_answer(team, options)


def parse_addresses(text):
    """'192.168.1.5:9101,192.168.1.6:9102' becomes a list of (host, port)."""
    pairs = [address.rsplit(":", 1) for address in text.split(",")]
    return [(host, int(port)) for host, port in pairs]


def main():
    # A Windows console may not know every character, and an emoji must not crash us.
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Kill a worker in the middle of an answer.")
    parser.add_argument("--model", default="model", help="folder with the model files")
    parser.add_argument("--question", default=QUESTION)
    parser.add_argument("--max-new", type=int, default=80, help="longest answer, in tokens")
    parser.add_argument("--method", choices=METHODS, default="replay", help="how to recover")
    parser.add_argument("--stages", type=int, default=3, help="how many workers share the model")
    parser.add_argument("--kill", type=int, default=1, metavar="STAGE", help="which stage dies, counting from 0")
    parser.add_argument("--after", type=int, default=12, metavar="N", help="after how many pieces of text")
    parser.add_argument("--freeze", action="store_true", help="freeze it instead of killing it")
    parser.add_argument("--workers", type=parse_addresses, help="use these workers: host:port,host:port,...")
    parser.add_argument("--spares", type=parse_addresses, default=[], help="use these spares, with --workers")
    options = parser.parse_args()
    if not 0 <= options.kill < options.stages:
        parser.error(f"--kill must be a stage from 0 to {options.stages - 1}")
    if options.workers:
        on_real_laptops(options)
    else:
        on_this_laptop(options)


if __name__ == "__main__":
    main()
