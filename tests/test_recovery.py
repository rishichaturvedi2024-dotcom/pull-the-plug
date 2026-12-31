"""Workers die in all kinds of ways, and the answer must not change by a single token."""

import socket
import threading
import time

import pytest
import torch

from plug.coordinator import Coordinator, Speller
from plug.heartbeat import Heartbeat
from plug.local import LocalCluster
from plug.log import Log
from plug.recover import CannotRecover, WarmSpare
from plug.wire import connect, receive, send
from plug.worker import Worker, serve
from tests.conftest import before_sending, wait_until
from tests.tiny_model import QUESTION, WIDTH, save_tiny_model

METHODS = ["restart", "replay", "spare"]


def write(team, max_new=60):
    """Let the team answer QUESTION. Returns the tokens and the scores behind each one."""
    tokens, scores = [], []
    for token in team.generate(QUESTION, max_new):
        tokens.append(token)
        scores.append(team.last_scores)
    return tokens, torch.stack(scores)


def check(team, reference):
    """The answer must be the library's. Reading a log in one go rounds a little differently."""
    tokens, scores = write(team)
    assert tokens == reference[0]
    assert (scores - reference[1]).abs().max() < 1e-4


def of_type(team, kind):
    return [event for event in team.events if event["type"] == kind]


# Nobody dies


def test_same_answer_as_the_library(make_team, reference):
    team = make_team()
    check(team, reference)
    first, second = write(team), write(team)
    assert first[0] == second[0]
    assert torch.equal(first[1], second[1])  # without a death, not even the rounding differs
    assert team.pauses == []
    assert team.log.tokens == QUESTION + reference[0]
    assert team.log.length(0) == len(QUESTION) + 59  # nobody has to read the last token


def test_events(make_team, reference):
    team = make_team(method="spare")
    check(team, reference)
    time.sleep(0.3)
    question, done = of_type(team, "question")[0], of_type(team, "done")[0]
    assert (question["text"], question["tokens"]) == (None, len(QUESTION))
    assert done["tokens"] == 60 and done["seconds"] > 0
    assert [event["id"] for event in of_type(team, "token")] == reference[0]
    assert [event["n"] for event in of_type(team, "token")] == list(range(1, 61))
    assert {event["stage"] for event in of_type(team, "beat")} == {0, 1, 2}
    assert not of_type(team, "dead")


def test_the_ready_event(crew):
    events = []
    addresses = crew.ready()
    team = Coordinator(crew.model_path, addresses[:3], addresses[3:5], on_event=events.append)
    team.close()
    assert events[0]["type"] == "ready"
    assert events[0]["stages"][1] == {"stage": 1, "layers": [2, 3], "address": addresses[1]}
    assert events[0]["spares"] == addresses[3:5]


def test_workers_in_the_wrong_order_are_refused(crew):
    one, two, three, *_ = crew.ready()
    for workers in ([two, one, three], [one, two], [one, three]):
        with pytest.raises(ValueError):
            Coordinator(crew.model_path, workers)


def test_a_listener_with_a_bug_does_not_stop_the_answer(make_team, reference, capsys):
    def listener(event):
        raise ZeroDivisionError

    check(make_team(on_event=listener), reference)
    assert "ZeroDivisionError" in capsys.readouterr().err


# One death


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("how, reason", [("kill", "closed"), ("freeze", "silent")])
@pytest.mark.parametrize("token", [0, 30])
def test_one_death(make_team, crew, reference, method, how, reason, token):
    team = make_team(method=method)
    victim, run_before = team.links[1].address, team.run_number
    before_sending(team, 1, token, lambda: getattr(crew, how)(victim))
    check(team, reference)

    dead, recovered = of_type(team, "dead"), of_type(team, "recovered")
    assert [(event["stage"], event["address"], event["reason"]) for event in dead] == [(1, victim, reason)]
    assert team.pauses == recovered and len(recovered) == 1
    assert recovered[0]["method"] == method
    assert recovered[0]["address"] == team.links[1].address != victim
    assert recovered[0]["run"] == team.run_number > run_before
    seconds = recovered[0]["seconds"]
    assert seconds["total"] == pytest.approx(seconds["notice"] + seconds["find"] + seconds["replay"])
    if how == "freeze":
        assert 0.9 < seconds["notice"] < 2
    if token == 30:
        # The question, tokens 1 to 29, and the one that was on its way.
        everything = len(QUESTION) + 30
        assert recovered[0]["replayed"] <= 2 if method == "spare" else recovered[0]["replayed"] == everything
    assert victim == team.spares[-1]  # it may come back


@pytest.mark.parametrize("stage", [0, 2])
@pytest.mark.parametrize("method", METHODS)
def test_a_death_at_either_end(make_team, crew, reference, method, stage):
    """With `spare`, only stage 1 is protected, so here the others have to fall back to replay."""
    team = make_team(method=method)
    before_sending(team, stage, 25, lambda: crew.kill(team.links[stage].address))
    check(team, reference)
    assert team.pauses[0]["method"] == ("restart" if method == "restart" else "replay")


@pytest.mark.parametrize("method", METHODS)
def test_a_death_between_two_questions(make_team, crew, reference, method):
    team = make_team(method=method)
    check(team, reference)
    crew.kill(team.links[1].address)
    time.sleep(0.1)
    assert len(of_type(team, "dead")) == 1  # we are told at once, not only when it is needed
    check(team, reference)
    assert team.pauses[0]["replayed"] == 0


# More than one death


@pytest.mark.parametrize("method", METHODS)
def test_two_at_once(make_team, crew, reference, method):
    team = make_team(method=method)

    def disaster():
        crew.kill(team.links[1].address)
        crew.kill(team.links[2].address)

    before_sending(team, 1, 20, disaster)
    check(team, reference)
    assert {event["stage"] for event in team.pauses} == {1, 2}


@pytest.mark.parametrize("method", METHODS)
def test_the_replacement_dies_too(make_team, crew, reference, method):
    """The first replacement is killed the moment it starts reading the log."""
    team = make_team(method=method)
    put_to_work = team.put_to_work
    victims = []

    def put_to_work_and_kill(stage, link):
        put_to_work(stage, link)
        if len(victims) == 1:
            victims.append(link.address)
            crew.kill(link.address)

    def kill_the_first():
        team.put_to_work = put_to_work_and_kill
        victims.append(team.links[1].address)
        crew.kill(victims[0])

    before_sending(team, 1, 20, kill_the_first)
    check(team, reference)
    assert len(victims) == 2 and len(of_type(team, "dead")) == 2


@pytest.mark.parametrize("method", METHODS)
def test_a_second_death_straight_after_the_first(make_team, crew, reference, method):
    def listener(event):
        if event["type"] == "recovered" and len(of_type(team, "recovered")) == 1:
            crew.kill(event["address"])

    team = make_team(method=method, on_event=listener)
    before_sending(team, 1, 20, lambda: crew.kill(team.links[1].address))
    check(team, reference)
    assert len(team.pauses) == 2


def test_a_frozen_worker_comes_back(make_team, crew, reference):
    """No spares and nobody to start a new worker: all we can do is wait for the old one."""
    team = make_team(spares=0)
    victim = team.links[1].address
    before_sending(team, 1, 20, lambda: crew.freeze(victim))
    threading.Timer(2.5, crew.cluster.wake, args=(victim,)).start()
    check(team, reference)
    assert team.links[1].address == victim


def test_a_local_worker_is_started_when_no_spare_is_left(make_team, crew, reference):
    team = make_team(spares=0, start_local=crew.cluster.start_worker)
    before_sending(team, 2, 10, lambda: crew.kill(team.links[2].address))
    check(team, reference)


def test_giving_up_is_a_clear_error(make_team, crew, reference):
    calls = []

    def start_local(first, last):
        calls.append((first, last))
        raise RuntimeError("no room left")

    team = make_team(spares=0, start_local=start_local)
    before_sending(team, 1, 20, lambda: crew.kill(team.links[1].address))
    with pytest.raises(CannotRecover, match="no room left"):
        write(team)
    assert len(calls) > 1 and set(calls) == {(2, 3)}
    assert "no room left" in of_type(team, "error")[0]["text"]

    # The dashboard can add a spare while we run, and then the next question works again.
    team.spares.append(crew.living()[-1])
    check(team, reference)


# The warm spare


def test_a_dead_warm_spare_is_not_missed(make_team, crew, reference):
    """First the spare dies, and nobody should notice. Then the stage it protected dies as well."""
    team = make_team(method="spare")
    wait_until(lambda: team.recovery.warm.link)
    before_sending(team, 0, 20, lambda: crew.kill(team.recovery.warm.link.address))
    before_sending(team, 1, 40, lambda: crew.kill(team.links[1].address))
    check(team, reference)
    assert [event["method"] for event in team.pauses] == ["replay"]


def test_a_frozen_warm_spare_does_not_slow_us_down(make_team, crew, reference):
    team = make_team(method="spare", spares=1)
    wait_until(lambda: team.recovery.warm.link)
    before_sending(team, 0, 10, lambda: crew.freeze(team.recovery.warm.link.address))
    check(team, reference)
    assert max(event["ms"] for event in of_type(team, "token")) < 500  # noticing takes 1000
    assert team.pauses == []


def test_a_slow_warm_spare_fills_its_gap_from_the_log(make_team, crew, reference, monkeypatch):
    usual_store = WarmSpare._store

    def slow_store(self, position, memory):
        time.sleep(0.05)
        usual_store(self, position, memory)

    monkeypatch.setattr(WarmSpare, "_store", slow_store)
    monkeypatch.setattr("plug.recover.LONGEST_QUEUE", 3)
    team = make_team(method="spare")
    before_sending(team, 1, 50, lambda: crew.kill(team.links[1].address))
    check(team, reference)
    assert team.pauses[0]["method"] == "spare"
    assert 1 < team.pauses[0]["replayed"] < len(QUESTION) + 50


def test_a_new_warm_spare_catches_up(make_team, crew, reference):
    """After the first death another spare is warmed up in the middle of the answer."""
    team = make_team(method="spare", spares=1)
    first, second = team.links[1].address, crew.living()[4]
    before_sending(team, 1, 10, lambda: crew.kill(first))

    def add_a_spare_like_the_dashboard():
        team.spares.append(second)

    before_sending(team, 1, 15, add_a_spare_like_the_dashboard)
    before_sending(team, 1, 30, lambda: wait_until(lambda: team.recovery.warm.seen))
    before_sending(team, 1, 50, lambda: crew.kill(team.links[1].address))
    check(team, reference)
    assert [event["method"] for event in team.pauses] == ["spare", "spare"]
    assert team.links[1].address == second


# Stopping early


@pytest.mark.parametrize("method", METHODS)
def test_the_reader_stops_early(make_team, crew, reference, method):
    team = make_team(method=method)
    for victim in (None, team.links[1].address):
        answer = team.generate(QUESTION)
        got = [next(answer) for _ in range(7)]
        if victim:
            crew.kill(victim)
        answer.close()
        assert got == reference[0][:7]
        assert of_type(team, "done")[-1]["tokens"] == 7
        check(team, reference)


def test_stop_tokens(make_team, reference):
    team = make_team()
    team.stop_tokens = {reference[0][12]}
    expected = reference[0][:reference[0].index(reference[0][12]) + 1]
    assert list(team.generate(QUESTION, 60)) == expected  # like the library, the stop token is included
    assert list(team.generate(QUESTION, 60, stop=False)) == reference[0]
    with pytest.raises(ValueError):
        next(team.generate([]))


# Late answers


def test_a_worker_with_the_wrong_layers_is_replaced(make_team, crew, reference):
    """This really happened in test_kills, on a computer that was almost out of memory.

    A spare got the message "load layers 4-5", but it was so slow that we gave
    up on it. Later it became stage 0. And then it carried out the old message.
    """
    for method in METHODS:
        team = make_team(method=method)

        def old_message_wakes_up():
            with connect(team.links[0].address) as sock:
                send(sock, {"type": "load", "layers": [4, 5]})
                receive(sock)

        before_sending(team, 0, 20, old_message_wakes_up)
        check(team, reference)
        assert [event["stage"] for event in team.pauses] == [0]


def late_worker(model_path, layers):
    """A worker that first sends an old answer, and then the right one."""
    worker = Worker(model_path, layers)

    def talk(sock):
        try:
            while True:
                header, grid = receive(sock)
                if header["type"] == "run":
                    late = {"type": "result", "position": header["position"], "run": header["run"] - 1}
                    send(sock, late, torch.randn_like(grid))
                    send(sock, {**late, "type": "memory"}, torch.zeros(2, 2, 2, 1, WIDTH // 4))
                for answer in worker.answer(header, grid):
                    send(sock, *answer)
        except OSError:
            pass

    def listen():
        for _ in range(2):  # one connection for work and one for the heartbeat
            sock, _ = server.accept()
            threading.Thread(target=talk, args=(sock,), daemon=True).start()

    server = socket.create_server(("127.0.0.1", 0))
    threading.Thread(target=listen, daemon=True).start()
    return server


def test_late_answers_are_thrown_away(crew, reference):
    first, _, third, *spares = crew.ready()
    for method in ("replay", "spare"):
        with late_worker(crew.model_path, (2, 3)) as server:
            team = Coordinator(crew.model_path, [first, server.getsockname(), third], spares, method=method)
            check(team, reference)
            assert team.pauses == []
            team.close()


# Heartbeat and log on their own


def test_a_busy_worker_is_not_dead(tmp_path):
    """One stage has to work for longer than our patience, without a pause."""
    save_tiny_model(tmp_path, layers=30, inner_width=4096)
    with LocalCluster(tmp_path, stages=1, spares=0, threads=1) as cluster:
        events = []
        team = Coordinator(tmp_path, cluster.workers, patience=1.0, on_event=events.append)
        for size in (1500, 3000, 4500):
            assert len(list(team.generate([n % 300 for n in range(size)], max_new=1))) == 1
            took = [event["ms"] for event in events if event["type"] == "token"][-1]
            if took > 2000:
                break  # long enough. A fast computer needs a longer question for that.
        team.close()
    assert took > 2000
    assert not [event for event in events if event["type"] in ("dead", "recovered")]


def test_heartbeat(crew):
    address = crew.ready()[0]
    beats, deaths = [], []
    heart = Heartbeat(address, every=0.05, patience=0.5, on_beat=beats.append)
    wait_until(lambda: len(beats) > 3)
    assert heart.alive() and heart.reason is None and all(0 < ms < 500 for ms in beats)

    crew.freeze(address)
    frozen = time.perf_counter()
    wait_until(lambda: not heart.alive())
    assert heart.reason == "silent" and 0.4 < time.perf_counter() - frozen < 1.5
    heart.report_to(None, deaths.append)
    assert deaths == ["silent"]  # we hear about it, even though we asked too late

    crew.cluster.wake(address)
    heart = Heartbeat(address, every=5)  # it should notice at once, not only at the next question
    time.sleep(0.3)
    crew.kill(address)
    wait_until(lambda: not heart.alive(), seconds=1)
    assert heart.reason == "closed"

    nobody = Heartbeat(address)
    wait_until(lambda: not nobody.alive())
    assert nobody.reason == "closed"


def test_a_stopped_heartbeat_stays_quiet(crew):
    address = crew.ready()[0]
    deaths = []
    heart = Heartbeat(address)
    heart.report_to(None, deaths.append)
    heart.stop()
    crew.kill(address)
    time.sleep(0.4)
    assert deaths == []


def test_log():
    log = Log(stages=2)
    pieces = [torch.randn(1, size, 4) for size in (3, 1, 2)]
    for piece in pieces:
        log.add(1, piece)
    everything = torch.cat(pieces, dim=1)
    for position in range(6):
        assert torch.equal(log.since(1, position), everything[:, position:])
    assert log.since(1, 6).shape[1] == 0 and log.since(0, 0).shape[1] == 0
    assert (log.length(0), log.length(1), log.bytes()) == (0, 6, 6 * 4 * 4)
    log.clear()
    assert (log.length(1), log.bytes(), log.tokens) == (0, 0, [])


def test_speller_waits_for_whole_characters():
    class ByteTokenizer:  # every byte is one token, so an emoji takes four
        def decode(self, tokens, skip_special_tokens):
            return bytes(tokens).decode("utf-8", errors="replace")

    text = "né 🌍!"
    data = text.encode("utf-8")
    speller = Speller(ByteTokenizer())
    pieces = [speller.add(byte, finished=False) for byte in data]
    assert "".join(pieces) == text
    assert all("\ufffd" not in piece for piece in pieces)
    assert speller.add(data[-2], finished=True) == "\ufffd"  # cut off in the middle, by max_new
