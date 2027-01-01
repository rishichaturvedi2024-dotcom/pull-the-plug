"""Now the coordinator dies too. The diary on disk must be enough to finish every answer.

    KILLS=100 python -m pytest tests/test_diary.py     the full run
"""

import json
import os
import random
import sqlite3
import subprocess
import sys
import threading
import time
from pathlib import Path

import psutil
import pytest

from plug.coordinator import Coordinator
from plug.diary import Diary, name_of
from plug.line import Line
from plug.local import family, stop
from tests.tiny_model import QUESTION, WORDS, library_answer

# Every case starts one or two programs, so we do fewer than in test_kills.py.
CASES = max(4, int(os.environ.get("KILLS", "30")) // 5)
MAX_NEW = 60
SHORT = [5, 6, 7]
PROJECT = Path(__file__).resolve().parent.parent

# This runs in a program of its own, so that we can kill it. It prints every
# token that a reader would have seen.
COORDINATOR = """
import json, sys
from plug.coordinator import Coordinator
from plug.diary import Diary
from plug.line import Line

model, file, workers, spares, kind, questions, resume = json.loads(sys.argv[1])
diary = Diary(file)
team = {"one": Coordinator, "line": Line}[kind](model, workers, spares, method="follow", diary=diary)
if resume:
    entries = diary.unfinished()
else:
    entries = [team.new_entry(None, ids, 60, False) for ids in questions]
print("begun", flush=True)
if kind == "one":
    stream = ((0, token) for token in team.resume(entries[0]))
else:
    stream = team.resume_many(entries)
for talk, token in stream:
    print(entries[talk]["number"], token, flush=True)
"""


@pytest.fixture(scope="module")
def short_reference(model_path):
    return library_answer(model_path, SHORT, MAX_NEW)[0]


def run_and_kill(crew, file, dice, kind="one", questions=(QUESTION,), resume=False):
    """Start a coordinator, kill it at a random moment, and return what a reader has seen."""
    workers = crew.ready()
    settings = [str(crew.model_path), str(file), workers[:3], workers[3:5], kind, list(questions), resume]
    program = subprocess.Popen([sys.executable, "-c", COORDINATOR, json.dumps(settings)],
                               cwd=PROJECT, stdout=subprocess.PIPE, text=True)
    try:
        assert program.stdout.readline() == "begun\n"
        shown = [program.stdout.readline() for _ in range(dice.randrange(0, 20))]
        time.sleep(dice.uniform(0, 0.01))
    finally:
        for process in family(program):
            stop(process)
        rest = program.communicate()[0]
    lines = "".join(shown) + rest
    return [tuple(map(int, line.split())) for line in lines.splitlines(keepends=True) if line.endswith("\n")]


def finish_with(team, diary):
    """Let a new coordinator finish everything, and check that it yields only what is new."""
    entries = diary.unfinished()
    if isinstance(team, Line):
        new = list(team.resume_many(entries))
    else:
        new = [(0, token) for token in team.resume(entries[0])]
    saved = {entry["number"]: entry["tokens"] for entry in entries}
    for talk, entry in enumerate(entries):
        saved[entry["number"]] = entry["tokens"] + [token for number, token in new if number == talk]
    assert diary.unfinished() == []
    return saved


def nothing_shown_is_lost(shown, diary):
    for conversation in diary.unfinished():
        seen = [token for number, token in shown if number == conversation["number"]]
        assert conversation["tokens"][:len(seen)] == seen


@pytest.mark.parametrize("number", range(CASES))
def test_the_coordinator_dies(crew, reference, short_reference, tmp_path, number):
    """Killed once or twice, with or without a dead worker, with one or two conversations."""
    dice = random.Random(9000 + number)
    kind = ["one", "line"][number % 2]
    questions = [QUESTION] if kind == "one" else [QUESTION, SHORT]
    with Diary(tmp_path / "diary.db") as diary:
        shown = run_and_kill(crew, tmp_path / "diary.db", dice, kind, questions)
        nothing_shown_is_lost(shown, diary)
        if number % 4 >= 2:
            shown += run_and_kill(crew, tmp_path / "diary.db", dice, kind, resume=True)
            nothing_shown_is_lost(shown, diary)
        workers = crew.ready()
        if number % 3 == 0:
            crew.kill(workers[dice.randrange(3)])
        writer = Line if kind == "line" else Coordinator
        team = writer(crew.model_path, workers[:3], workers[3:5], method="follow", diary=diary)
        try:
            answers = finish_with(team, diary)
        finally:
            team.close()
        assert answers == dict(zip((1, 2), [reference[0], short_reference][:len(questions)]))
        assert [entry["tokens"] for entry in diary.history()] == [answers[n] for n in sorted(answers, reverse=True)]


def test_a_crash_after_the_last_token(make_team, reference, tmp_path):
    """Everything was written, but there was no time left to say so."""
    with Diary(tmp_path / "diary.db") as diary:
        number = diary.begin(None, QUESTION, 3, False)
        for token in reference[0][:3]:
            diary.write(number, token)
        for kind in (Coordinator, Line):
            team = make_team(kind=kind, diary=diary)
            entry = {**diary.history()[0], "ids": QUESTION, "max_new": 3, "stop": False}
            resume = team.resume(entry) if kind is Coordinator else team.resume_many([entry])
            assert list(resume) == []
            assert diary.unfinished() == []


def test_what_the_diary_keeps(make_team, crew, reference, tmp_path):
    with Diary(tmp_path / "diary.db") as diary:
        team = make_team(diary=diary)
        crew.kill(team.links[1].address)
        assert list(team.generate(QUESTION, 5)) == reference[0][:5]
        reading = team.generate(QUESTION, 5)
        next(reading)
        reading.close()  # the reader wants no more, so there is nothing to resume
        assert diary.unfinished() == []
        second, first = diary.history()
        assert (first["tokens"], second["tokens"]) == (reference[0][:5], reference[0][:1])
        assert first["pauses"][0]["stage"] == 1 and second["pauses"] == []
        assert diary.history(limit=1) == [second]


def test_text_and_a_second_look(tmp_path):
    file = tmp_path / "diary.db"
    with Diary(file) as diary:
        number = diary.begin("Why?", [1, 2], 9, True)
        diary.write(number, 7, "Be")
        diary.write(number, 8, "cause é🌍")
    with Diary(file) as diary:
        assert diary.unfinished() == [{"number": number, "question": "Why?", "ids": [1, 2], "tokens": [7, 8],
                                       "words": "Because é🌍", "max_new": 9, "stop": True,
                                       "model": None}]
        assert diary.history()[0]["finished"] is None
        diary.finish(number)
        assert diary.unfinished() == [] and diary.history()[0]["words"] == "Because é🌍"


def test_two_programs_with_one_diary(tmp_path):
    """The second one must leave a conversation alone while the first one still writes it."""
    other = subprocess.Popen([sys.executable, "-c", "input()"], stdin=subprocess.PIPE)
    with Diary(tmp_path / "diary.db") as first, Diary(tmp_path / "diary.db") as second:
        first.program = name_of(psutil.Process(other.pid))
        number = first.begin(None, [1], 9, False)
        first.write(number, 5)
        assert second.unfinished() == []
        other.communicate()  # the first program ends, and the second one takes over
        assert [entry["tokens"] for entry in second.unfinished()] == [[5]]
        second.write(number, 6)
        with pytest.raises(sqlite3.IntegrityError):
            first.write(number, 7)
        assert second.history()[0]["tokens"] == [5, 6]


def test_a_locked_old_database_is_an_error(tmp_path, monkeypatch):
    """If a new column can't be added, say so now. Later it would be missing without a reason."""
    path, connect = tmp_path / "diary.db", sqlite3.connect
    Diary(path).close()
    other = connect(path, isolation_level=None)
    other.execute("ALTER TABLE conversations DROP COLUMN model")
    other.execute("BEGIN IMMEDIATE")
    monkeypatch.setattr(sqlite3, "connect", lambda *what, **how: connect(*what, **how, timeout=0.1))
    with pytest.raises(sqlite3.OperationalError, match="locked"):
        Diary(path)
    other.execute("COMMIT")
    other.close()
    with Diary(path) as diary:
        number = diary.begin(None, [1], 9, False, model="a")
        assert diary.turn(number)["model"] == "a"


def test_several_threads(tmp_path):
    with Diary(tmp_path / "diary.db") as diary:
        numbers = [diary.begin(None, [n], 50, False) for n in range(4)]

        def write(number):
            for n in range(50):
                diary.write(number, n % WORDS)

        threads = [threading.Thread(target=write, args=(number,)) for number in numbers]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert all(entry["tokens"] == list(range(50)) for entry in diary.unfinished())
