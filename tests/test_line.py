"""Several conversations at once. Each must get exactly the words it would have got alone.

    KILLS=100 python -m pytest tests/test_line.py     the full run
"""

import os
import random
import threading

import pytest

from plug.line import Line
from plug.recover import CannotRecover
from tests.conftest import Accident, wait_until
from tests.tiny_model import WORDS, library_answer

CASES = int(os.environ.get("KILLS", "30"))
MAX_NEW = 30
# Four questions of different lengths. The longest is read in one go, the others next to it.
QUESTIONS = [[(7 * n + start) % WORDS for n in range(size)] for start, size in ((3, 5), (50, 12), (90, 40), (200, 1))]


@pytest.fixture(scope="module")
def answers(model_path):
    """What the library writes for each question alone."""
    answers = [library_answer(model_path, question, MAX_NEW)[0] for question in QUESTIONS]
    assert all(len(set(answer)) >= 12 for answer in answers), "an answer repeats itself"
    return answers


@pytest.fixture
def make_line(make_team):
    def make(**options):
        return make_team(kind=Line, **options)
    return make


def of_type(line, kind):
    return [event for event in line.events if event["type"] == kind]


def when(kind, count, action):
    """A listener that calls `action` once, at event number `count` of this kind."""
    seen = []

    def listen(event):
        if event["type"] == kind:
            seen.append(event)
            if len(seen) == count:
                action()
    return listen


def at_token(line, count, action):
    """Call `action` when `count` tokens have been written, of all conversations together."""
    usual, listen = line.on_event, when("token", count, action)

    def on_event(event):
        usual(event)
        listen(event)
    line.on_event = on_event


# Nobody dies


@pytest.mark.parametrize("method", Line.METHODS)
def test_same_answers_as_alone(make_line, answers, method):
    line = make_line(method=method)
    assert line.generate_many(QUESTIONS, MAX_NEW) == answers
    assert line.generate_many(QUESTIONS[::-1], MAX_NEW) == answers[::-1]  # the numbers are used again
    assert line.generate_many([], MAX_NEW) == []
    assert line.generate_many(QUESTIONS * 3, MAX_NEW) == answers * 3
    assert line.pauses == []
    traffic = line.traffic()
    assert traffic["stages"] > 0 and (traffic["spare"] > 0) == (method != "replay")


def test_events(make_line, answers):
    line = make_line()
    line.generate_many(QUESTIONS, MAX_NEW)
    for talk, answer in enumerate(answers):
        mine = [event for event in line.events if event.get("talk") == talk and event["type"] != "followed"]
        assert [event["type"] for event in mine] == ["question"] + ["token"] * MAX_NEW + ["done"]
        assert [event["id"] for event in mine[1:-1]] == answer
        assert mine[-1]["tokens"] == MAX_NEW


def test_the_workers_forget_finished_conversations(make_line, crew):
    line = make_line()
    line.generate_many(QUESTIONS, 5)
    wait_until(lambda: line.queues[-1].qsize() == len(QUESTIONS))  # every "forget" has gone through
    for link in line.links:
        link.read(line.run_number, 0, line.ends.embed([1]), talk=0)  # position 0 only fits an empty memory


def test_stop_tokens_end_each_answer_on_its_own(make_line, answers):
    line = make_line()
    line.stop_tokens = {answers[0][4], answers[1][20]}

    def cut(answer):
        ends = [n for n, token in enumerate(answer) if token in line.stop_tokens]
        return answer[:ends[0] + 1] if ends else answer

    expected = [cut(answer) for answer in answers]
    assert len({len(answer) for answer in expected}) > 1
    assert line.generate_many(QUESTIONS, MAX_NEW) == expected
    assert line.generate_many(QUESTIONS, MAX_NEW, stop=False) == answers


def test_methods_and_questions_that_make_no_sense(make_line):
    with pytest.raises(ValueError):
        make_line(method="restart")
    with pytest.raises(ValueError):
        make_line().generate_many([[1, 2], []])


# Deaths


@pytest.mark.parametrize("method", Line.METHODS)
@pytest.mark.parametrize("stage", [0, 1, 2])
def test_one_death(make_line, crew, answers, method, stage):
    line = make_line(method=method)
    at_token(line, 40, lambda: crew.kill(line.links[stage].address))
    assert line.generate_many(QUESTIONS, MAX_NEW) == answers
    assert [pause["stage"] for pause in line.pauses] == [stage]
    assert line.pauses[0]["method"] == (method if stage == 1 else "replay")


@pytest.mark.parametrize("method", Line.METHODS)
def test_all_three_at_once(make_line, crew, answers, method):
    def disaster():
        for link in list(line.links):
            crew.kill(link.address)

    line = make_line(method=method, start_local=crew.cluster.start_worker)
    at_token(line, 40, disaster)
    assert line.generate_many(QUESTIONS, MAX_NEW) == answers
    assert {pause["stage"] for pause in line.pauses} == {0, 1, 2}


def test_a_frozen_worker(make_line, crew, answers):
    line = make_line(patience=1.0)
    at_token(line, 40, lambda: crew.freeze(line.links[1].address))
    assert line.generate_many(QUESTIONS, MAX_NEW) == answers
    assert line.pauses[0]["stage"] == 1


@pytest.mark.parametrize("method", Line.METHODS)
def test_a_death_while_the_questions_come_in(make_line, crew, answers, method):
    line = make_line(method=method, on_event=when("question", 2, lambda: crew.kill(line.links[1].address)))
    assert line.generate_many(QUESTIONS, MAX_NEW) == answers
    assert len(line.pauses) == 1


def test_a_death_when_one_conversation_has_just_ended(make_line, crew, answers):
    line = make_line(on_event=when("done", 1, lambda: crew.kill(line.links[1].address)))
    line.stop_tokens = {answers[0][4]}
    got = line.generate_many(QUESTIONS, MAX_NEW)
    assert got[0] == answers[0][:5]
    assert all(answer[:len(part)] == part for part, answer in zip(got, answers))
    assert line.generate_many(QUESTIONS, MAX_NEW, stop=False) == answers


# Stopping


@pytest.mark.parametrize("method", Line.METHODS)
def test_the_reader_stops_early(make_line, crew, answers, method):
    line = make_line(method=method)
    for victim in (None, 1):
        reading = line.resume_many([line.new_entry(None, ids, MAX_NEW, True) for ids in QUESTIONS])
        for _ in range(25):
            next(reading)
        if victim:
            crew.kill(line.links[victim].address)
        before = len(of_type(line, "done"))
        reading.close()
        assert len(of_type(line, "done")) - before == len(QUESTIONS)
        assert line.generate_many(QUESTIONS, MAX_NEW) == answers
    assert [pause["stage"] for pause in line.pauses] == [1]


def test_giving_up_is_an_error_and_not_a_wait_for_ever(make_line, crew, answers):
    line = make_line(spares=0, method="replay", patience=0.5)
    at_token(line, 40, lambda: [crew.kill(line.links[stage].address) for stage in (0, 2)])
    with pytest.raises(CannotRecover):
        line.generate_many(QUESTIONS, MAX_NEW)
    assert of_type(line, "error")
    line.spares += crew.living()[-2:]  # two new ones arrive, and the line works again
    assert line.generate_many(QUESTIONS, MAX_NEW) == answers


def test_closing_in_the_middle(make_line, crew):
    """Another thread closes the line. The reader gets an error, and all threads end."""
    line = make_line(spares=0, method="replay", patience=0.5)
    at_token(line, 20, lambda: crew.kill(line.links[1].address))
    problems = []

    def read():
        try:
            line.generate_many(QUESTIONS, 1000)
        except RuntimeError as problem:
            problems.append(problem)

    reader = threading.Thread(target=read)
    reader.start()
    wait_until(lambda: of_type(line, "dead"))
    line.close()
    reader.join(timeout=60)
    assert not reader.is_alive() and len(problems) == 1
    assert not any(thread.is_alive() for thread in line.threads)
    with pytest.raises(RuntimeError):
        line.generate_many(QUESTIONS)


# Many random deaths


def describe(number):
    """Everything about one case, decided by its number."""
    dice = random.Random(5000 + number)
    return {
        "method": Line.METHODS[number % 3],
        "stage": dice.randrange(3),
        "protect": (1, 0, 2) if number % 2 else 1,
        # 0 means: while the questions are being read. 120 tokens are written in all.
        "token": 0 if dice.random() < 0.2 else dice.randrange(1, 4 * (MAX_NEW - 5)),
        "how": "freeze" if dice.random() < 0.25 else "kill",
        "extra": dice.choice(Accident.EXTRAS),
    }


def name(number):
    case = describe(number)
    return f"case{number}-{case['method']}-stage{case['stage']}-token{case['token']}-{case['how']}-{case['extra']}"


@pytest.mark.parametrize("number", range(CASES), ids=name)
def test_kill(make_line, crew, answers, number):
    case = describe(number)
    accident = Accident(crew, case, random.Random(6000 + number))
    line = make_line(method=case["method"], protect=case["protect"], on_event=accident.listen, start_local=accident.start_local,
                     patience=1.0, longest_pause=0)
    accident.team = line
    if case["token"]:
        at_token(line, case["token"], accident.happen)
    else:
        accident.happen()
    got = line.generate_many(QUESTIONS, MAX_NEW)
    accident.check()
    assert got == answers
