"""The formula is simple enough to check by hand, so these tests do exactly that."""

import json

import pytest

from plug.choose import (METHODS, ROUND_TRIPS, Network, Setup, Sizes, Speeds, break_even_tokens,
                         choose, predict_pause, sizes_of, spare_bytes_per_token)

# Round numbers, so the sums can be done in your head.
SIZES = Sizes(grid=4000, memory_per_layer=1000)
SPEEDS = Speeds(load_layer=0.1, pass_layer=0.01, token_layer=0.001)


def setup(delay=0.0, mbps=None, notice=0.0):
    return Setup(layers=10, sizes=SIZES, speeds=SPEEDS,
                 network=Network(delay, mbps), notice=notice)


def write_config(folder, **numbers):
    (folder / "config.json").write_text(json.dumps(numbers), encoding="utf-8")


def test_sizes_follow_from_the_config(tmp_path):
    write_config(tmp_path, hidden_size=896, num_attention_heads=14, num_key_value_heads=2)
    sizes = sizes_of(tmp_path)
    assert sizes.grid == 3584              # 896 numbers of 4 bytes
    assert sizes.memory_per_layer == 1024  # keys and values, 2 heads of 64 numbers


def test_sizes_use_head_dim_when_the_config_has_one(tmp_path):
    write_config(tmp_path, hidden_size=896, num_attention_heads=14, num_key_value_heads=2,
                 head_dim=128)
    assert sizes_of(tmp_path).memory_per_layer == 2048


def test_replay_pause_on_a_perfect_network():
    pause = predict_pause(setup(), "replay", tokens=100)
    assert pause["load"] == pytest.approx(1.0)     # 10 layers x 0.1
    assert pause["replay"] == pytest.approx(1.1)   # 10 x (0.01 + 100 x 0.001)
    assert pause["send"] == 0
    assert pause["total"] == pytest.approx(2.1)


def test_a_spare_loads_nothing_and_hardly_replays():
    short = predict_pause(setup(), "spare", tokens=10)
    long = predict_pause(setup(), "spare", tokens=1000)
    assert short["load"] == 0
    assert short["total"] == pytest.approx(0.11)   # one pass with one token
    assert long["total"] == short["total"]         # the conversation doesn't matter


def test_follow_replays_at_most_one_batch():
    assert predict_pause(setup(), "follow", tokens=5)["replay"] == pytest.approx(0.15)
    pause = predict_pause(setup(), "follow", tokens=1000)
    assert pause["load"] == 0
    assert pause["total"] == pytest.approx(0.26)   # 10 x (0.01 + 16 x 0.001)


def test_the_network_adds_delay_and_sending_time():
    # 100 tokens x 4000 bytes, there and back = 6.4 megabits: 0.64 s at 10 Mbps.
    pause = predict_pause(setup(delay=0.05, mbps=10), "replay", tokens=100)
    trips = 2 * 0.05 * ROUND_TRIPS["replay"]
    assert pause["send"] == pytest.approx(0.64 + trips)


def test_time_to_notice_is_added_for_every_method():
    for method in METHODS:
        quick = predict_pause(setup(), method, 50)["total"]
        slow = predict_pause(setup(notice=1.0), method, 50)["total"]
        assert slow - quick == pytest.approx(1.0)


def test_there_is_no_prediction_for_an_unknown_method():
    with pytest.raises(ValueError):
        predict_pause(setup(), "hope", 50)


def test_bytes_to_keep_a_spare_ready():
    assert spare_bytes_per_token(setup(), "replay") == 0
    assert spare_bytes_per_token(setup(), "follow") == 4000    # one row of the grid, once
    assert spare_bytes_per_token(setup(), "spare") == 20_000   # 10 layers x 1000 bytes, twice


def test_break_even():
    slow_network = setup(mbps=10)
    # follow sends 4000 bytes = 0.032 megabits for each token: 3.2 ms.
    saved = (predict_pause(slow_network, "replay", 100)["total"]
             - predict_pause(slow_network, "follow", 100)["total"])
    assert break_even_tokens(slow_network, "follow", 100) == pytest.approx(saved / 0.0032)
    # spare sends five times as much, so deaths must come more often to be worth it.
    assert break_even_tokens(slow_network, "spare", 100) < break_even_tokens(slow_network, "follow", 100)


def test_a_free_spare_is_always_worth_it():
    assert break_even_tokens(setup(), "follow", 100) == float("inf")


@pytest.mark.parametrize("longest_pause, expected", [
    (3.0, "replay"),   # 2.1 s fits, and it sends nothing extra
    (1.0, "follow"),   # 0.26 s
    (0.2, "spare"),    # 0.11 s
    (0.01, "spare"),   # nothing fits, so the shortest
])
def test_choose_takes_the_cheapest_method_that_is_quick_enough(longest_pause, expected):
    method, reason = choose(setup(), tokens=100, longest_pause=longest_pause)
    assert method == expected
    assert method in reason
    assert reason.endswith(".") and reason.count(". ") == 0   # one sentence


def test_choose_says_so_when_nothing_fits():
    _, reason = choose(setup(notice=5.0), tokens=100, longest_pause=1.0)
    assert reason.startswith("No method fits")
