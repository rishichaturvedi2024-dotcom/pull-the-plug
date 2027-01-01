"""A chat: every question comes after everything that was said before.

    KILLS=100 python -m pytest tests/test_chat.py     the full run
"""

import os
import random
import sqlite3

import psutil
import pytest

from plug.coordinator import Coordinator
from plug.diary import Diary, name_of
from plug.line import Line
from tests.tiny_model import library_answer

CASES = int(os.environ.get("KILLS", "30"))
QUESTIONS = ["hello there", "and then?", "why", "one more thing"]
START, END = 290, 291           # what stands around every message, like <|im_start|> and <|im_end|>


class Letters:
    """A tokenizer that a person can check by hand: one letter is one token."""

    def apply_chat_template(self, messages, add_generation_prompt, tokenize=True, return_dict=False):
        text = "".join(f"<{each['role'][0]}{each['content']}>" for each in messages) + "<a"
        return self.encode(text) if tokenize else text

    def encode(self, text, add_special_tokens=False):
        return [{"<": START, ">": END}.get(letter, ord(letter)) for letter in text]

    def decode(self, tokens, skip_special_tokens=True):
        return "".join(chr(token) for token in tokens if token not in (START, END))


@pytest.fixture
def diary(tmp_path):
    with Diary(tmp_path / "diary.db") as diary:
        yield diary


@pytest.fixture
def make_chat(make_team, diary):
    """A team that can read and write, with a diary."""
    def make(kind=Coordinator, **options):
        team = make_team(kind=kind, diary=diary, **options)
        team.tokenizer = Letters()
        team.stop_tokens = {END}
        return team
    return make


def talk(team, questions, max_new=12, longest=3000):
    """Ask one thing after the other. Returns the finished turns."""
    chat = None
    for question in questions:
        turns = team.diary.chat(chat) if chat else []
        entry = team.new_turn(question, max_new, turns, longest, chat=chat)
        chat = chat or entry["number"]
        list(team.resume(entry))
    return team.diary.chat(chat)


def what_was_known(team):
    return [event["known"] for event in team.events if event["type"] == "question"]


def check_with_the_library(model_path, turns):
    for turn in turns:
        expected, _ = library_answer(model_path, turn["ids"], len(turn["tokens"]))
        assert turn["tokens"] == expected


# What the model gets to read


def test_every_turn_begins_with_all_that_was_said(make_chat):
    first, second, third = talk(make_chat(), QUESTIONS[:3])
    assert first["ids"] == Letters().encode("<uhello there><a")
    assert second["ids"] == first["ids"] + first["tokens"] + Letters().encode("><uand then?><a")
    assert third["ids"][:len(second["ids"])] == second["ids"]


def test_the_end_of_an_answer_is_not_written_twice(make_chat):
    team = make_chat()
    turn = {"ids": [1], "tokens": [70, END], "question": "a", "words": "F"}
    assert team.chat_ids("b", [turn], 99) == ([1, 70] + Letters().encode("><ub><a"), 0)
    turn["tokens"] = []         # it was stopped before its first word
    assert team.chat_ids("b", [turn], 99) == ([1] + Letters().encode("><ub><a"), 0)


def test_the_oldest_turns_are_left_out_when_a_chat_gets_too_long(make_chat):
    team = make_chat()
    turns = [{"ids": [1] * 50 * (n + 1), "tokens": [66] * 10, "question": str(n), "words": "B" * 10}
             for n in range(4)]
    ids, dropped = team.chat_ids("now", turns, 40)
    assert (ids, dropped) == (Letters().encode("<u2><aBBBBBBBBBB><u3><aBBBBBBBBBB><unow><a")[-len(ids):], 3)
    assert len(ids) <= 40
    ids, dropped = team.chat_ids("a question that is too long by itself", turns, 10)
    assert dropped == 4 and len(ids) > 10       # better a long wait than no answer


# The workers only read what is new


def test_the_workers_remember_the_chat(make_chat, model_path):
    team = make_chat()
    turns = talk(team, QUESTIONS)
    check_with_the_library(model_path, turns)
    # Everything but the very last token, which nobody had to read.
    assert what_was_known(team) == [0] + [len(turn["ids"] + turn["tokens"]) - 1 for turn in turns[:-1]]


def test_another_chat_starts_from_nothing(make_chat, model_path):
    team = make_chat()
    turns = talk(team, ["hello there"]) + talk(team, ["hello you"]) + talk(team, ["hello there"])
    assert what_was_known(team) == [0, 0, 0]
    assert turns[0]["tokens"] == turns[2]["tokens"]
    check_with_the_library(model_path, turns)


def test_a_chat_goes_on_with_a_new_coordinator(make_chat, model_path):
    first = make_chat()
    turns = talk(first, QUESTIONS[:2])
    first.close()
    second = make_chat()
    entry = second.new_turn("why", 12, turns, chat=turns[0]["number"])
    list(second.resume(entry))
    assert what_was_known(second) == [0]
    check_with_the_library(model_path, second.diary.chat(turns[0]["number"]))


def test_a_chat_goes_on_after_the_answer_was_stopped(make_chat, model_path):
    team = make_chat()
    entry = team.new_turn("hello there", 50)
    answer = team.resume(entry)
    for _ in range(5):
        next(answer)
    answer.close()              # this is what the Stop button does
    [stopped] = team.diary.chat(entry["number"])
    assert stopped["finished"] and 5 <= len(stopped["tokens"]) < 50
    list(team.resume(team.new_turn("and then?", 12, [stopped], chat=stopped["number"])))
    turns = team.diary.chat(stopped["number"])
    assert what_was_known(team)[1] > 0
    check_with_the_library(model_path, turns)


def test_the_same_answer_once_more(make_chat):
    team = make_chat()
    turns = talk(team, QUESTIONS[:2])
    for turn in turns:
        assert "".join(team.again(turn)) == turn["words"]
    assert team.diary.chat(turns[0]["number"]) == turns     # nothing was saved
    list(team.resume(team.new_turn("why", 12, turns, chat=turns[0]["number"])))
    assert what_was_known(team)[-1] > 0                      # and the chat still goes on


# Somebody pulls a plug


@pytest.mark.parametrize("method", Coordinator.METHODS)
@pytest.mark.parametrize("case", range(CASES // 5))
def test_plugs_are_pulled_all_through_a_chat(make_chat, crew, model_path, method, case):
    """A kill in a random turn, at a random token. Every later turn needs that memory too."""
    dice = random.Random(f"{method} {case}")
    team = make_chat(method=method)
    chat, turns, unlucky = None, [], dice.sample(range(4), 2)
    for n, question in enumerate(QUESTIONS):
        entry = team.new_turn(question, 12, turns, chat=chat)
        chat = chat or entry["number"]
        when = dice.randrange(10) if n in unlucky else None
        for count, _ in enumerate(team.resume(entry)):
            if count == when:
                crew.kill(team.links[dice.randrange(3)].address)
        turns = team.diary.chat(chat)
    check_with_the_library(model_path, turns)
    assert len(team.pauses) >= 1


def test_a_plug_is_pulled_between_two_questions(make_chat, crew, model_path):
    team = make_chat(method="follow")
    turns = talk(team, QUESTIONS[:2])
    crew.kill(team.links[1].address)
    list(team.resume(team.new_turn("why", 12, turns, chat=turns[0]["number"])))
    turns = team.diary.chat(turns[0]["number"])
    check_with_the_library(model_path, turns)
    assert [len(turn["pauses"]) for turn in turns] == [0, 0, 1]


# The diary


def test_the_list_of_chats(diary):
    first = diary.begin("one", [1], 5, True)
    other = diary.begin("a very long prompt", [1], 5, True, title="Short")
    second = diary.begin("two", [1], 5, True, chat=first)
    diary.write(second, 7, "Yes, ")
    diary.write(second, 8, "no")
    diary.pause(second, {"stage": 1})
    diary.write(second, 9, ".")
    chats = diary.chats()
    assert [(each["number"], each["title"], each["turns"], each["pulls"]) for each in chats] == [
        (first, "one", 2, 1), (other, "Short", 1, 0)]
    turns = diary.chat(first)
    assert [turn["question"] for turn in turns] == ["one", "two"]
    assert turns[1]["words"] == "Yes, no." and turns[1]["pauses"] == [{"stage": 1, "at": 2, "letters": 7}]
    assert diary.chat(99) == [] and diary.turn(99) is None


def test_forgetting_a_chat_leaves_the_others(diary):
    first, other = diary.begin("one", [1], 5, True), diary.begin("other", [1], 5, True)
    second = diary.begin("two", [1], 5, True, chat=first)
    for number in (first, second, other):
        diary.write(number, 7, "x")
        diary.pause(number, {"stage": 1})
    assert diary.forget(first)
    assert [each["number"] for each in diary.chats()] == [other]
    assert diary.chat(first) == [] and diary.chat(other)[0]["words"] == "x"
    assert diary._look_up("SELECT COUNT(*) FROM tokens") == [(1,)]
    assert diary._look_up("SELECT COUNT(*) FROM conversations WHERE question = 'one'") == [(0,)]


def test_the_number_of_a_deleted_chat_is_not_used_again(diary):
    """Somebody may still be writing to the old one."""
    first = diary.begin("one", [1], 5, True)
    diary.forget(first)
    diary.write(first, 7, "late word")
    diary.finish(first)
    second = diary.begin("two", [1], 5, True)
    assert second > first and diary.chat(second)[0]["words"] == ""
    assert [each["number"] for each in diary.chats()] == [second]
    assert diary.unfinished()[0]["number"] == second and len(diary.history()) == 1


def test_a_chat_that_another_program_is_writing_cannot_be_deleted(tmp_path, diary):
    number = diary.begin("one", [1], 5, True)
    with Diary(tmp_path / "diary.db") as other:
        other.program = "somebody else"
        diary.program = name_of(psutil.Process())
        assert not other.forget(number)
        diary.finish(number)
        assert other.forget(number)


def test_marks_are_counted_like_javascript_does(diary):
    number = diary.begin("one", [1], 5, True)
    diary.write(number, 7, "a😀")
    diary.pause(number, {"stage": 1})
    assert diary.turn(number)["pauses"][0]["letters"] == 3


def test_a_database_from_before_there_were_chats(tmp_path):
    with sqlite3.connect(tmp_path / "old.db") as old:
        old.execute("CREATE TABLE conversations (number INTEGER PRIMARY KEY, started REAL, finished REAL, "
                    "question TEXT, ids TEXT, max_new INTEGER, stop INTEGER)")
        old.execute("INSERT INTO conversations VALUES (4, 1.0, 2.0, 'Old?', '[1, 2]', 9, 1)")
    old.close()
    for _ in range(2):          # the second time, the new columns are there already
        with Diary(tmp_path / "old.db") as diary:
            assert diary.chats()[0]["title"] == "Old?"
            assert diary.chat(4)[0]["ids"] == [1, 2]
            assert diary.turn(4)["model"] is None       # nobody knows any more
            new = diary.begin("New?", [1], 5, True, chat=4, model="ours")
            assert diary.turn(new)["model"] == "ours"
    with Diary(tmp_path / "old.db") as diary:
        assert len(diary.chat(4)) == 3


def test_a_line_begins_chats_too(make_chat, model_path):
    team = make_chat(kind=Line, method="follow")
    entries = [team.new_turn(question, 12) for question in QUESTIONS[:3]]
    list(team.resume_many(entries))
    turns = [team.diary.chat(entry["number"])[0] for entry in entries]
    assert all(turn["finished"] for turn in turns)
    check_with_the_library(model_path, turns)
