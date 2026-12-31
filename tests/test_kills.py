"""Pull the plug at random moments, many times. The words must never change.

    KILLS=100 python -m pytest tests/test_kills.py     the full run, about 4 minutes on two cores

The cases look random but come from fixed seeds. If case 37 fails, it is the
same case 37 on the next run:  python -m pytest tests/test_kills.py -k "case37-"
"""

import os
import random

import pytest

from tests.conftest import before_sending, soon
from tests.tiny_model import QUESTION

CASES = int(os.environ.get("KILLS", "30"))
MAX_NEW = 40
METHODS = ["restart", "replay", "spare"]
EXTRAS = ["nothing else", "straight after", "during recovery"]


def describe(number):
    """Everything about one case, decided by its number."""
    dice = random.Random(number)
    return {
        "method": METHODS[number % 3],  # taking turns, so each gets a third
        "stage": dice.randrange(3),
        # One case in five hits while the question itself is being read.
        "token": 0 if dice.random() < 0.2 else dice.randrange(1, MAX_NEW - 5),
        "how": "freeze" if dice.random() < 0.25 else "kill",
        "extra": dice.choice(EXTRAS),
    }


def name(number):
    case = describe(number)
    return f"case{number}-{case['method']}-stage{case['stage']}-token{case['token']}-{case['how']}-{case['extra']}"


@pytest.mark.parametrize("number", range(CASES), ids=name)
def test_kill(make_team, crew, reference, number):
    case = describe(number)
    dice = random.Random(1000 + number)
    hit = getattr(crew, case["how"])
    recoveries = []

    def hit_again(event):
        """The second death. The first one has already happened when this is called."""
        if event["type"] == "recovered":
            recoveries.append(event)
            if len(recoveries) == 1 and case["extra"] == "straight after":
                soon(lambda: crew.kill(event["address"]), dice=dice)
        if event["type"] == "dead" and not recoveries and case["extra"] == "during recovery":
            # Either the worker that is about to help us, or one that still did its job.
            helper = team.spares[0]
            bystander = team.links[(event["stage"] + 1) % 3].address
            soon(lambda: crew.kill(dice.choice([helper, bystander])), dice=dice)

    def start_local(first, last):
        """Hand out a program that already runs. Starting a real one here would take seconds."""
        address = next(address for address in crew.living() if address not in used)
        used.add(address)
        return address

    team = make_team(method=case["method"], on_event=hit_again, start_local=start_local)
    used = {link.address for link in team.links} | set(team.spares)
    victim = team.links[case["stage"]].address
    # The timer starts when the first stage is about to get this token, and
    # fires while any of the three is working on it, or on the next one.
    before_sending(team, 0, case["token"], lambda: soon(lambda: hit(victim), dice=dice))

    assert list(team.generate(QUESTION, MAX_NEW)) == reference[0][:MAX_NEW]
    assert recoveries, "nobody died, so this case tested nothing"
