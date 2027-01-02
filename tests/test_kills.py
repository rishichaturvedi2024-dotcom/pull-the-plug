"""Pull the plug at random moments, many times. The words must never change.

    KILLS=100 python -m pytest tests/test_kills.py     the full run, about 4 minutes on two cores

The cases look random but come from fixed seeds. If case 37 fails, it is the
same case 37 on the next run:  python -m pytest tests/test_kills.py -k "case37-"
"""

import os
import random

import pytest

from tests.conftest import Accident, before_sending
from tests.tiny_model import QUESTION

CASES = int(os.environ.get("KILLS", "30"))
MAX_NEW = 40
METHODS = ["restart", "replay", "spare", "follow", "auto"]


def describe(number):
    """Everything about one case, decided by its number."""
    dice = random.Random(number)
    return {
        "method": METHODS[number % 5],  # taking turns, so each gets a fifth
        "stage": dice.randrange(3),
        "protect": (1, 0, 2) if number % 2 else 1,
        # One case in five hits while the question itself is being read.
        "token": 0 if dice.random() < 0.2 else dice.randrange(1, MAX_NEW - 5),
        "how": "freeze" if dice.random() < 0.25 else "kill",
        "extra": dice.choice(Accident.EXTRAS),
    }


def name(number):
    case = describe(number)
    return f"case{number}-{case['method']}-stage{case['stage']}-token{case['token']}-{case['how']}-{case['extra']}"


@pytest.mark.parametrize("number", range(CASES), ids=name)
def test_kill(make_team, crew, reference, number):
    case = describe(number)
    accident = Accident(crew, case, random.Random(1000 + number))
    team = make_team(method=case["method"], protect=case["protect"], on_event=accident.listen, start_local=accident.start_local,
                     patience=1.0, longest_pause=0)  # so `auto` starts to follow at once
    accident.team = team
    # It happens while any of the three stages is working on this token, or on the next one.
    before_sending(team, 0, case["token"], accident.happen)

    answer = list(team.generate(QUESTION, MAX_NEW))
    accident.check()
    assert answer == reference[0][:MAX_NEW]
