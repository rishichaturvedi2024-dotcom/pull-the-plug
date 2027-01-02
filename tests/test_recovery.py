"""Workers die in all kinds of ways, and the answer must not change by a single token."""

import socket
import threading
import time
from contextlib import closing, suppress

import psutil
import pytest
import torch

from plug.coordinator import Coordinator
from plug.heartbeat import Heartbeat, Link, WrongModel
from plug.local import LocalCluster
from plug.log import Log
from plug.recover import CannotRecover
from plug.spare import WarmSpare
from plug.team import Speller
from plug.wire import Closed, connect, receive, send
from plug.worker import Worker, serve
from tests.conftest import before_sending, wait_until
from tests.tiny_model import QUESTION, WIDTH, library_answer, save_tiny_model

METHODS = ["restart", "replay", "spare", "follow", "auto"]


def write(team, max_new=60):
    """Let the team answer QUESTION. Returns the tokens and the scores behind each one."""
    tokens, scores = [], []
    for token in team.generate(QUESTION, max_new):
        tokens.append(token)
        scores.append(team.last_scores)
    return tokens, torch.stack(scores)


def check(team, reference):
    """The answer must be the library's, word for word.

    The scores may differ a little, because reading a log in one go rounds
    differently. How much depends on the processor: 0.00003 on ours, a little
    over 0.0001 on others. What matters is that it stays much smaller than the
    lead of the best word over the second best. Then it can't change a word.
    """
    tokens, scores = write(team)
    assert tokens == reference[0]
    difference = (scores - reference[1]).abs().max()
    best, second = reference[1].topk(2).values.unbind(dim=1)
    assert difference < 1e-3
    assert difference < (best - second).min() / 20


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
    wait_until(lambda: {event["stage"] for event in of_type(team, "beat")} == {0, 1, 2})
    question, done = of_type(team, "question")[0], of_type(team, "done")[0]
    assert (question["text"], question["tokens"]) == (None, len(QUESTION))
    assert done["tokens"] == 60 and done["seconds"] > 0
    assert [event["id"] for event in of_type(team, "token")] == reference[0]
    assert [event["n"] for event in of_type(team, "token")] == list(range(1, 61))
    assert not of_type(team, "dead")


def test_the_ready_event(crew):
    events = []
    addresses = crew.ready()
    team = Coordinator(crew.model_path, addresses[:3], addresses[3:5], on_event=events.append)
    team.close()
    assert events[0]["type"] == "ready"
    assert events[0]["stages"][1] == {"stage": 1, "layers": [2, 3], "address": addresses[1]}
    assert events[0]["spares"] == addresses[3:5]


def test_a_dead_worker_at_the_start(make_team, crew, reference):
    """The new coordinator is told an address where nobody is. It finds out which layers are missing."""
    for stage in (0, 1, 2):
        addresses = crew.ready()
        crew.kill(addresses[stage])
        team = Coordinator(crew.model_path, addresses[:3], addresses[3:5], method="follow")
        with closing(team):
            check(team, reference)
            assert team.links[stage].address in addresses[3:5] and addresses[stage] in team.spares
    nobody = addresses[2]
    with closing(Coordinator(crew.model_path, [nobody], start_local=crew.cluster.start_worker)) as team:
        check(team, reference)
    with pytest.raises(ValueError):  # two neighbours at once: nobody can say who had which layers
        Coordinator(crew.model_path, [crew.ready()[0], nobody, nobody])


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
    patience = 1.0 if how == "freeze" else 5.0
    team = make_team(method=method, patience=patience)
    if method in ("spare", "follow"):
        wait_until(lambda: team.recovery.warm[1].link)
        before_sending(team, 0, token, lambda: wait_until(lambda: team.spare_behind() < 16))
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
        assert patience * 0.8 < seconds["notice"]
    if token == 30:
        # The question, tokens 1 to 29, and the one that was on its way.
        everything = len(QUESTION) + 30
        # `auto` has not started to follow yet, because this conversation is so short.
        most = {"spare": 2, "follow": 17}.get(method, everything)
        least = 1 if method in ("spare", "follow") else everything
        # Freezing takes a moment. The worker may still answer, and then it dies one token later.
        assert least <= recovered[0]["replayed"] <= most + 1
    assert victim == team.spares[-1]  # it may come back


@pytest.mark.parametrize("stage", [0, 2])
@pytest.mark.parametrize("method", METHODS)
def test_a_death_at_either_end(make_team, crew, reference, method, stage):
    """Only stage 1 has a warm spare, so here `spare` and `follow` have to fall back to replay."""
    team = make_team(method=method)
    before_sending(team, stage, 25, lambda: crew.kill(team.links[stage].address))
    check(team, reference)
    assert team.pauses[0]["method"] == ("restart" if method == "restart" else "replay")


@pytest.mark.parametrize("method", METHODS)
def test_a_death_between_two_questions(make_team, crew, reference, method):
    team = make_team(method=method)
    check(team, reference)
    crew.kill(team.links[1].address)
    wait_until(lambda: len(of_type(team, "dead")) == 1)  # we are told now, not only when it is needed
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


@pytest.mark.parametrize("method", ["restart", "replay"])
def test_the_replacement_dies_while_it_reads_the_log(crew, reference, method):
    """It has accepted the log and worked through it, but it dies before we get the answer."""
    first, middle, third, last, *_ = crew.ready()
    weak, read, events = WorkerInHere(crew.model_path), [], []

    def read_and_die(header, grid):
        answers = weak.worker.run(header, grid)
        read.append(grid.shape[1])
        weak.die()
        return answers

    weak.worker.jobs["run"] = read_and_die
    team = Coordinator(crew.model_path, [first, middle, third], [weak.address, last], method=method,
                       patience=5.0, on_event=events.append)
    with closing(team):
        before_sending(team, 1, 20, lambda: crew.kill(middle))
        check(team, reference)
    assert read == [len(QUESTION) + 20]  # the whole log, in one go
    assert [event["address"] for event in events if event["type"] == "dead"] == [middle, weak.address]
    assert team.pauses[-1]["address"] == last


def test_a_spare_that_cannot_keep_up(make_team, crew, reference, monkeypatch):
    """`follow` sends batches of 16, but a slow spare can be further behind than that. The words stay right."""
    monkeypatch.setattr("plug.spare.LONGEST_QUEUE", 5)
    team = make_team(method="follow")
    warm, release = team.recovery.warm[1], threading.Event()
    wait_until(lambda: warm.link)

    def let_go():
        wait_until(lambda: warm.taken)  # recover() has asked for the spare, and waits for its last job
        release.set()

    def kill():
        threading.Thread(target=let_go, daemon=True).start()
        crew.kill(team.links[1].address)

    warm.jobs.put((release.wait, 60))  # busy with something else from the start
    before_sending(team, 1, 50, kill)
    check(team, reference)
    assert warm.jobs.qsize() <= 6
    assert [pause["replayed"] for pause in team.pauses] == [len(QUESTION) + 50]
    assert team.pauses[0]["method"] == "follow"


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
    team = make_team(spares=0, patience=1.0)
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


@pytest.mark.parametrize("method", ["spare", "follow"])
def test_two_workers_with_a_spare_each(make_team, crew, reference, method):
    team = make_team(method=method, protect=[0, 2])
    wait_until(lambda: len(of_type(team, "warm")) == 2)
    spares = {event["stage"]: event["address"] for event in of_type(team, "warm")}
    assert set(spares) == {0, 2}
    for stage, token in ((2, 30), (0, 45)):
        before_sending(team, 0, token - 1, lambda stage=stage: wait_until(
            lambda: team.log.length(stage) - team.recovery.warm[stage].seen.get(0, 0) < 16))
        before_sending(team, stage, token, lambda stage=stage: crew.kill(team.links[stage].address))
    check(team, reference)
    assert [(pause["stage"], pause["method"], pause["address"]) for pause in team.pauses] == [
        (2, method, spares[2]), (0, method, spares[0])]
    assert all(pause["replayed"] <= 17 for pause in team.pauses), "they knew nearly everything already"


def test_the_first_stage_in_the_list_gets_the_only_spare(make_team, crew, reference):
    """Worker 0 has none for itself. So the spare of worker 1 has to help, and reads everything."""
    team = make_team(method="follow", protect=[1, 0, 2], spares=1)
    before_sending(team, 0, 30, lambda: crew.kill(team.links[0].address))
    check(team, reference)
    assert [event["stage"] for event in of_type(team, "warm")] == [1]
    assert [(pause["stage"], pause["method"]) for pause in team.pauses] == [(0, "replay")]


def test_a_stage_that_does_not_exist_cannot_be_protected(make_team):
    with pytest.raises(ValueError, match="no stage 3"):
        make_team(method="follow", protect=[1, 3])


def test_the_flight_recorder(make_team, crew, reference):
    """Each token says when it visited which stage, and a pulled plug leaves its mark."""
    team = make_team(method="follow")
    before_sending(team, 1, 30, lambda: crew.kill(team.links[1].address))
    check(team, reference)
    tokens = of_type(team, "token")
    died = [(n, hop) for n, event in enumerate(tokens) for hop in event["hops"] if hop["work"] is None]
    assert [(n, hop["stage"]) for n, hop in died] == [(30, 1)]
    assert died[0][1]["ms"] >= 1000 * team.pauses[0]["seconds"]["total"]
    for event in tokens[:30] + tokens[31:]:
        assert [hop["stage"] for hop in event["hops"]] == [0, 1, 2]
        assert all(0 <= hop["work"] <= hop["ms"] for hop in event["hops"])
        began = [hop["began"] for hop in event["hops"]]
        assert began == sorted(began)
    assert sum(event["tokens"] for event in of_type(team, "followed")) >= len(QUESTION) + 16


def test_a_dead_warm_spare_is_not_missed(make_team, crew, reference):
    """First the spare dies, and nobody should notice. Then the stage it protected dies as well."""
    team = make_team(method="spare", spares=1, start_local=lambda first, last: crew.living()[-1])
    wait_until(lambda: team.recovery.warm[1].link)
    before_sending(team, 0, 20, lambda: crew.kill(team.recovery.warm[1].link.address))
    before_sending(team, 1, 40, lambda: crew.kill(team.links[1].address))
    check(team, reference)
    assert [event["method"] for event in team.pauses] == ["replay"]


def test_a_frozen_warm_spare_does_not_slow_us_down(make_team, crew, reference):
    team = make_team(method="spare", spares=1, patience=10.0)
    wait_until(lambda: team.recovery.warm[1].link)
    before_sending(team, 0, 10, lambda: crew.freeze(team.recovery.warm[1].link.address))
    check(team, reference)
    assert max(event["ms"] for event in of_type(team, "token")) < 5000  # noticing takes 10000
    assert team.pauses == []


def test_a_slow_warm_spare_fills_its_gap_from_the_log(make_team, crew, reference, monkeypatch):
    usual_store = WarmSpare._store

    def slow_store(self, log, position, memory):
        time.sleep(0.05)
        usual_store(self, log, position, memory)

    monkeypatch.setattr(WarmSpare, "_store", slow_store)
    monkeypatch.setattr("plug.spare.LONGEST_QUEUE", 3)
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
        wait_until(lambda: not team.recovery.warm[1].working())  # it knocked on the dead one's door first
        team.spares.append(second)

    before_sending(team, 1, 15, add_a_spare_like_the_dashboard)
    before_sending(team, 1, 30, lambda: wait_until(lambda: team.spare_behind() == 1))  # the token on its way
    before_sending(team, 1, 50, lambda: crew.kill(team.links[1].address))
    check(team, reference)
    assert [event["method"] for event in team.pauses] == ["spare", "spare"]
    assert team.links[1].address == second


def test_follow_reads_whole_batches(make_team, reference):
    team = make_team(method="follow", batch=10)
    check(team, reference)
    wait_until(lambda: team.spare_behind() < 10)
    # It read the 12 tokens of the question at once, and then 59 more in tens.
    assert team.spare_behind() == 9


def test_auto_waits_until_it_is_worth_it(make_team, crew, reference):
    patient = make_team(method="auto", longest_pause=1000)
    check(patient, reference)
    assert patient.spare_behind() == patient.log.length(1)
    assert patient.traffic()["spare"] < 2000  # only to say hello and to load the layers

    # Now a replay counts as too slow after 30 tokens. The question has 12.
    team = make_team(method="auto")
    before_sending(team, 1, 2, lambda: setattr(team.log, "seconds_per_token", 0.5 / 30))
    before_sending(team, 1, 10, lambda: behind.append(team.spare_behind()))
    behind = []
    check(team, reference)
    wait_until(lambda: team.spare_behind() < 16)
    assert behind == [12 + 10]


def test_spare_behind_without_a_spare(make_team):
    assert make_team(method="replay").spare_behind() is None
    team = make_team(method="spare", spares=0)
    wait_until(lambda: team.spare_behind() is None)


def test_traffic(make_team, reference):
    """`follow` sends each token's grid once. `spare` moves the memory of two layers twice."""
    bytes_for_spare = {}
    for method in ("replay", "spare", "follow"):
        team = make_team(method=method)
        check(team, reference)
        wait_until(lambda: method == "replay" or team.spare_behind() < 16)
        traffic = team.traffic()
        bytes_for_spare[method] = traffic["spare"]
        grids = 2 * team.log.bytes()  # to the worker and back
        assert grids < traffic["stages"] < grids + 180 * 2 * 400  # the rest is headers
    assert bytes_for_spare["replay"] == 0
    assert 0 < bytes_for_spare["follow"] < bytes_for_spare["spare"]


def test_a_new_coordinator_finds_a_worker_in_the_wrong_place(crew, reference):
    """Worker 0 lost its connection, a spare took its stage, and it became the warm spare of
    stage 1. Then the coordinator died. The next one is started with the old list of addresses."""
    addresses = crew.ready()
    for address, layers in ((addresses[0], [2, 3]), (addresses[3], [0, 1])):
        with closing(Link(address, every=0.2, patience=30)) as link:
            link.load(layers)
    with closing(Coordinator(crew.model_path, addresses[:3], addresses[3:4], patience=5.0)) as team:
        assert [link.address for link in team.links] == [addresses[3], *addresses[1:3]]
        assert list(team.generate(QUESTION, 10)) == reference[0][:10]


def test_a_spare_that_arrives_during_the_search_is_not_useless(make_team, monkeypatch):
    team = make_team()

    def find_nobody(team, stage, purpose):
        team.spares.append("just arrived")
        raise Closed("nobody")

    monkeypatch.setattr("plug.spare.find_worker", find_nobody)
    warm = WarmSpare(team, 1, 16)
    wait_until(lambda: not warm.working())
    assert set(team.spares) - warm.useless == {"just arrived"}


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
    """Somebody else gives our worker other layers. Its answers would be nonsense, so it must refuse.

    That somebody can be a second coordinator. Or it is an old message of our
    own: we asked a spare to load layers 4-5, it was too slow and we gave up on
    it, later it became stage 0, and only then it got to the old message.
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


def test_the_same_spare_twice_in_the_list(make_team, crew, reference):
    team = make_team(spares=1)
    team.spares.append(team.spares[0])
    first, new = team.links[1].address, team.spares[0]
    before_sending(team, 1, 20, lambda: crew.kill(first))
    check(team, reference)
    assert team.links[1].address == new and team.spares == [first]


class WorkerInHere:
    """A worker inside the test program, so that a test can choose its port and pull its plug."""

    def __init__(self, model_path, layers=None, port=0):
        self.worker = Worker(model_path, layers)
        self.server = socket.create_server(("127.0.0.1", port))
        self.address = self.server.getsockname()
        self.socks = []
        threading.Thread(target=self._listen, daemon=True).start()

    def _listen(self):
        try:
            while True:
                sock, _ = self.server.accept()
                self.socks.append(sock)
                threading.Thread(target=serve, args=(self.worker, sock), daemon=True).start()
        except OSError:
            pass  # closed

    def die(self):
        for sock in [self.server, *self.socks]:
            with suppress(OSError):
                sock.shutdown(socket.SHUT_RDWR)
            sock.close()


def test_a_dead_address_is_reborn(crew, reference):
    """Stage 1 and 2 die. The system gives the new worker for stage 2 the address that stage 1 had.

    When we then find out that stage 1 is dead, its address must not become a
    spare: it is a stage at work now.
    """
    first, _, third, *_ = crew.ready()
    old = WorkerInHere(crew.model_path, (2, 3))
    started = []

    def start_local(first_layer, last_layer):
        port = 0 if started else old.address[1]
        started.append(WorkerInHere(crew.model_path, port=port))
        return started[-1].address

    team = Coordinator(crew.model_path, [first, old.address, third], start_local=start_local, patience=5.0)

    def both_die():
        crew.kill(third)
        old.die()

    before_sending(team, 2, 20, both_die)
    with closing(team):
        check(team, reference)
        assert team.links[2].address == old.address
        assert team.links[1].address == started[1].address
        assert team.spares == [third]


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


# Alive, but of no use


class HalfDead(WorkerInHere):
    """After ten requests nothing gets through on the work connection, and nobody says goodbye."""

    def _listen(self):
        work, _ = self.server.accept()
        threading.Thread(target=self._answer_ten, args=(work,), daemon=True).start()
        super()._listen()

    def _answer_ten(self, sock):
        self.socks.append(sock)
        for _ in range(10):
            for answer in self.worker.answer(*receive(sock)):
                send(sock, *answer)


def check_with_middle(crew, reference, middle, reason):
    """Run with this worker as stage 1. It must be given up for this reason, and the words must be right."""
    first, _, third, spare, *_ = crew.ready()
    events = []
    team = Coordinator(crew.model_path, [first, middle.address, third], [spare], on_event=events.append)
    with closing(team):
        check(team, reference)
    assert [event["reason"] for event in events if event["type"] == "dead"] == [reason]


def test_the_work_is_lost_but_the_heart_beats(crew, reference):
    check_with_middle(crew, reference, HalfDead(crew.model_path, (2, 3)), "lost")


def test_a_worker_that_never_finishes(crew, reference, monkeypatch):
    monkeypatch.setattr("plug.heartbeat.LONGEST_JOB", 2)
    stuck = WorkerInHere(crew.model_path, (2, 3))
    with stuck.worker.lock:
        check_with_middle(crew, reference, stuck, "stuck")


def test_an_error_in_the_heartbeat_counts_as_a_death(monkeypatch):
    monkeypatch.setattr("plug.heartbeat.connect", lambda *more, **options: 1 / 0)
    monkeypatch.setattr(threading, "excepthook", lambda problem: None)
    heart = Heartbeat(("127.0.0.1", 1))
    wait_until(lambda: not heart.alive())


def test_a_slow_listener_does_not_stop_the_heartbeat(make_team):
    release = threading.Event()
    team = make_team(on_event=lambda event: event["type"] == "slow" and release.wait(60))
    threading.Thread(target=team.emit, args=("slow",), daemon=True).start()
    wait_until(lambda: of_type(team, "slow"))
    before = len(of_type(team, "beat"))
    wait_until(lambda: len(of_type(team, "beat")) > before + 5)
    release.set()


def test_another_model_is_refused(crew, reference, tmp_path):
    """Same shape, other numbers. Without a check it would answer, and only the words would be wrong."""
    save_tiny_model(tmp_path, seed=2)
    first, second, third, *_ = crew.ready()
    stranger = WorkerInHere(tmp_path)
    with pytest.raises(WrongModel, match="different model"):
        Coordinator(crew.model_path, [stranger.address, second, third])
    team = Coordinator(crew.model_path, [first, second, third], [stranger.address], patience=0.2)
    with closing(team):
        before_sending(team, 1, 10, lambda: crew.kill(second))
        with pytest.raises(CannotRecover):
            write(team)


def test_two_coordinators_do_not_mix_their_answers(crew, reference):
    """Both know the same workers. They steal them from each other, but each gets its own words."""
    workers = crew.ready()[:3]
    other = [token + 50 for token in QUESTION]
    others_answer = library_answer(crew.model_path, other, 20)[0]
    one, two = (Coordinator(crew.model_path, workers, patience=5.0) for _ in range(2))
    with closing(one), closing(two):
        answers = zip(one.generate(QUESTION, 20), two.generate(other, 20))
        mine, theirs = map(list, zip(*answers))
    assert mine == reference[0][:20]
    assert theirs == others_answer


def test_a_stranger_at_this_address():
    """Something else listens there, and it sends back whatever it gets."""
    def echo():
        with suppress(OSError):
            while True:
                sock, _ = server.accept()
                threading.Thread(target=send_back, args=(sock,), daemon=True).start()

    def send_back(sock):
        with suppress(OSError):
            while data := sock.recv(65536):
                sock.sendall(data)

    with socket.create_server(("127.0.0.1", 0)) as server:
        threading.Thread(target=echo, daemon=True).start()
        with pytest.raises(Closed):
            Link(server.getsockname(), every=0.2, patience=1.0)


# Heartbeat and log on their own


def processor_seconds(process):
    """In a virtual environment on Windows, the real Python is a child of the program we started."""
    return sum(sum(each.cpu_times()[:2]) for each in [process, *process.children(recursive=True)])


def test_a_busy_worker_is_not_dead(tmp_path):
    """One stage has to work for longer than our patience, without a pause.

    We also look at the processor time here: with threads=1 a worker may keep
    only one core busy, however long it works.
    """
    save_tiny_model(tmp_path, layers=30, inner_width=4096)
    with LocalCluster(tmp_path, stages=1, spares=0, threads=1) as cluster:
        events = []
        team = Coordinator(tmp_path, cluster.workers, patience=1.0, on_event=events.append)
        worker = psutil.Process(cluster.programs[0].pid)
        for size in (1500, 3000, 4500):
            busy_before = processor_seconds(worker)
            assert len(list(team.generate([n % 300 for n in range(size)], max_new=1))) == 1
            took = [event["ms"] for event in events if event["type"] == "token"][-1]
            if took > 2000:
                break  # long enough. A fast computer needs a longer question for that.
        cores = 1000 * (processor_seconds(worker) - busy_before) / took
        team.close()
    assert took > 2000
    assert cores < 1.3
    assert not [event for event in events if event["type"] in ("dead", "recovered")]


def test_heartbeat_silent(crew):
    address = crew.ready()[0]
    beats, deaths = [], []
    heart = Heartbeat(address, every=0.05, patience=2.0, on_beat=beats.append)
    wait_until(lambda: len(beats) > 3)
    assert heart.alive() and heart.reason is None and all(ms > 0 for ms in beats)

    crew.freeze(address)
    frozen = time.perf_counter()
    wait_until(lambda: not heart.alive())
    assert heart.reason == "silent" and time.perf_counter() - frozen > 1.5
    heart.report_to(None, deaths.append)
    assert deaths == ["silent"]  # we hear about it, even though we asked too late


def test_heartbeat_closed(crew):
    address = crew.ready()[0]
    beats = []
    # It should notice at once, and not only with the next question, a minute later.
    heart = Heartbeat(address, every=60, patience=10.0, on_beat=beats.append)
    wait_until(lambda: beats)
    crew.kill(address)
    wait_until(lambda: not heart.alive(), seconds=20)
    assert heart.reason == "closed"

    nobody = Heartbeat(address)
    wait_until(lambda: not nobody.alive())
    # Linux says at once that nobody is there. Windows takes two seconds, and
    # by then we have lost our patience. Both are right.
    assert nobody.reason in ("closed", "silent")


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
