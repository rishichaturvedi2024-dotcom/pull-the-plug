"""Pull the plug and watch the answer go on.

    python -m plug.demo                       kill stage 1 in the middle of an answer
    python -m plug.demo "Why is the sea salty?" --freeze --kill 2
                                              freeze stage 2 instead: silent, but not gone

This asks the same question twice. The first time nothing happens. The second
time a worker dies halfway. Then it compares the two answers.

With workers on real laptops, give their addresses. Then you pull the plug.
With a diary you can even stop this program itself, and go on with --resume:

    python -m plug.demo --workers 192.168.1.5:9101,192.168.1.6:9102 --diary diary.db
    python -m plug.demo --workers 192.168.1.5:9101,192.168.1.6:9102 --diary diary.db --resume
"""

import argparse
import sys
from contextlib import closing, nullcontext

from plug.coordinator import Coordinator
from plug.diary import Diary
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


def write_down(pieces, after=None, action=None):
    """Print an answer while it is written. After `after` pieces of text, call `action`."""
    text = ""
    for count, piece in enumerate(pieces, start=1):
        print(piece, end="", flush=True)
        text += piece
        if count == after:
            action()
    print("\n")
    return text


def twice(team, cluster, options):
    print("--- Nobody touches the plug ---\n")
    quiet = write_down(team.ask(options.question, options.max_new))

    print(f"--- The same question, but stage {options.kill} dies halfway ---\n")
    pull = cluster.freeze if options.freeze else cluster.kill
    broken = write_down(team.ask(options.question, options.max_new), options.after,
                        lambda: pull(team.links[options.kill].address))
    if not team.pauses:
        print(f"The answer ended before piece {options.after}, so nobody died. Try a smaller --after.")
    elif quiet == broken:
        print("The two answers are the same.")
    else:
        sys.exit("THE TWO ANSWERS DIFFER. That is a bug.")


def resume(team, diary):
    unfinished = diary.unfinished()
    # Only the model that began an answer can finish it. An old diary may not say which one it was.
    entries = [entry for entry in unfinished if entry["model"] in (team.model, None)]
    print(f"{len(entries)} unfinished conversations in the diary.")
    if len(entries) < len(unfinished):
        print(f"{len(unfinished) - len(entries)} more belongs to another model. Start with that one to finish it.")
    print()
    for entry in entries:
        print(f"--- {entry['question']} ---\n")
        print(entry["words"], end=" [here it stopped] ")
        write_down(team.resume(entry))


def run(options, diary):
    """Get the workers and a coordinator, and do what was asked."""
    if options.workers:
        cluster = nullcontext()  # the workers run elsewhere, there is nothing to start or stop
    else:
        print(f"Starting {options.stages} workers and {options.spares} spare ...\n")
        cluster = LocalCluster(options.model, options.stages, options.spares)
    with cluster:
        workers = options.workers or cluster.workers
        spares = options.spare_addresses if options.workers else cluster.spares
        start_local = None if options.workers else cluster.start_worker
        team = Coordinator(options.model, workers, spares, options.method, protect=options.kill,
                           on_event=show, start_local=start_local, diary=diary)
        with closing(team):
            if options.resume:
                resume(team, diary)
            elif options.workers:
                write_down(team.ask(options.question, options.max_new))
            else:
                twice(team, cluster, options)


def parse_addresses(text):
    """'192.168.1.5:9101,192.168.1.6:9102' becomes a list of (host, port)."""
    pairs = [address.rsplit(":", 1) for address in text.split(",")]
    return [(host, int(port)) for host, port in pairs]


def main():
    # A Windows console may not know every character, and an emoji must not crash us.
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Kill a worker in the middle of an answer.")
    parser.add_argument("question", nargs="?", default=QUESTION)
    parser.add_argument("--model", default="model", help="folder with the model files")
    parser.add_argument("--max-new", type=int, default=80, help="longest answer, in tokens")
    parser.add_argument("--method", choices=Coordinator.METHODS, default="replay", help="how to recover")
    parser.add_argument("--stages", type=int, default=3, help="how many workers share the model")
    parser.add_argument("--spares", type=int, default=1, help="how many workers wait")
    parser.add_argument("--kill", type=int, default=1, metavar="STAGE", help="which stage dies, counting from 0")
    parser.add_argument("--after", type=int, default=12, metavar="N", help="after how many pieces of text")
    parser.add_argument("--freeze", action="store_true", help="freeze it instead of killing it")
    parser.add_argument("--workers", type=parse_addresses, help="use these workers: host:port,host:port,...")
    parser.add_argument("--spare-addresses", type=parse_addresses, default=[], help="spares, with --workers")
    parser.add_argument("--diary", metavar="FILE", help="save the conversation in this database")
    parser.add_argument("--resume", action="store_true", help="go on with what is unfinished in the diary")
    options = parser.parse_args()
    stages = len(options.workers) if options.workers else options.stages
    if not 0 <= options.kill < stages:
        parser.error(f"--kill must be a stage from 0 to {stages - 1}")
    if options.resume and not options.diary:
        parser.error("--resume needs --diary FILE")
    with Diary(options.diary) if options.diary else nullcontext() as diary:
        run(options, diary)


if __name__ == "__main__":
    main()
