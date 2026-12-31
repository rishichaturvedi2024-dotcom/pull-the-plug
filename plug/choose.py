"""Which way of recovering should I use? A prediction you can check by hand.

When a worker dies, the reader sees a pause. It is four waits in a row:

    pause = notice  +  load  +  send  +  replay

    notice   nobody knows yet that the worker is dead
    load     the replacement reads its layers from disk
    send     the log travels to the replacement and its answer comes back
    replay   the replacement reads the log to rebuild its memory

`replay` pays all four, and the last two grow with the conversation. `spare`
has its layers loaded and its memory almost full, so it skips `load` and has
only the last token or so to send and replay.

A warm spare isn't free though: after every token the new memory has to travel
to it, whether anybody dies or not. So first ask if the pause of `replay` is
short enough for you. Only if it isn't, a spare is worth paying for.

Nothing here looks at the network or runs the model. The sizes come from the
model's config.json. The speeds have to be measured on your machine once
(bench/run.py does it), and bench/run.py also checks these predictions against
real pauses.
"""

import json
from dataclasses import dataclass
from pathlib import Path

BYTES_PER_NUMBER = 4  # float32

# How often recovery sends something and waits for the answer. Each time costs
# one trip there and one trip back.
ROUND_TRIPS = {
    "replay": 4,  # hello, load, start, run
    "spare": 1,   # run (the spare was connected and prepared long ago)
}

# The token that was being read when the worker died. Nobody has its memory
# yet, so even a warm spare has to read that one.
SPARE_IS_MISSING = 1


@dataclass
class Sizes:
    """Bytes for one token. Both follow from the shape of the model."""
    grid: int              # one row of the grid that goes from stage to stage
    memory_per_layer: int  # the keys and values that one layer saves


def sizes_of(model_path):
    config = json.loads(Path(model_path, "config.json").read_text(encoding="utf-8"))
    hidden = config["hidden_size"]
    head_size = config.get("head_dim") or hidden // config["num_attention_heads"]
    heads = config["num_key_value_heads"]
    return Sizes(
        grid=hidden * BYTES_PER_NUMBER,
        memory_per_layer=2 * heads * head_size * BYTES_PER_NUMBER,  # 2: keys, values
    )


@dataclass
class Speeds:
    """How fast one worker is, in seconds. Measured, not guessed."""
    load_layer: float   # to read one layer from disk
    pass_layer: float   # to go through one layer once, even with a single token
    token_layer: float  # extra, for every token in that pass


@dataclass
class Network:
    delay: float = 0.0        # seconds, one way
    mbps: float | None = None  # None: so fast that it doesn't matter

    def seconds(self, size):
        """How long `size` bytes need to get out of the door (without the delay)."""
        if self.mbps is None:
            return 0.0
        return size * 8 / (self.mbps * 1_000_000)


@dataclass
class Setup:
    """Everything the formula needs to know about one stage."""
    layers: int        # how many layers this stage holds
    sizes: Sizes
    speeds: Speeds
    network: Network
    notice: float      # seconds: near 0 if the connection closes, else the patience


def predict_pause(setup, method, tokens):
    """Seconds the reader waits if a stage dies when `tokens` are in the log.

    Returns the four parts and their `total`.
    """
    if method == "spare":
        to_load, to_replay = 0, min(tokens, SPARE_IS_MISSING)
    elif method == "replay":
        to_load, to_replay = setup.layers, tokens
    else:
        raise ValueError(f"no prediction for method {method!r}")

    speeds, network = setup.speeds, setup.network
    # The grid goes out, and one of the same size comes back as the answer.
    traffic = 2 * to_replay * setup.sizes.grid
    parts = {
        "notice": setup.notice,
        "load": to_load * speeds.load_layer,
        "send": network.seconds(traffic) + 2 * network.delay * ROUND_TRIPS[method],
        "replay": setup.layers * (speeds.pass_layer + to_replay * speeds.token_layer),
    }
    parts["total"] = sum(parts.values())
    return parts


def spare_cost_per_token(setup):
    """Extra seconds each token takes because a spare is kept warm.

    The new memory travels twice: from the worker to the coordinator, and from
    there to the spare. Only the first trip holds up the answer. The second one
    happens in the background, while the next token is being made.
    """
    memory = setup.layers * setup.sizes.memory_per_layer
    return setup.network.seconds(memory)


def break_even_tokens(setup, tokens):
    """A spare saves time if a death comes more often than once in this many tokens.

    One death with a spare is shorter by `saved` seconds. Every token without a
    death is longer by `cost` seconds. They cancel out after saved / cost tokens.
    """
    saved = (predict_pause(setup, "replay", tokens)["total"]
             - predict_pause(setup, "spare", tokens)["total"])
    cost = spare_cost_per_token(setup)
    if cost == 0:
        return float("inf")  # keeping the spare warm is free, so always worth it
    return max(0.0, saved / cost)


def choose(setup, tokens, longest_pause):
    """Pick a method for conversations of up to `tokens` tokens.

    Returns the method and one sentence that says why.
    """
    replay = predict_pause(setup, "replay", tokens)["total"]
    spare = predict_pause(setup, "spare", tokens)["total"]
    limit = f"{longest_pause:.1f} s you allow"

    if replay <= longest_pause:
        return "replay", (f"Replay should pause for about {replay:.1f} s, which is within the "
                          f"{limit}, and it costs nothing while nobody dies.")
    if spare <= longest_pause:
        return "spare", (f"Replay would pause for about {replay:.1f} s, longer than the {limit}, "
                         f"but a warm spare should need only {spare:.1f} s.")
    best = "spare" if spare < replay else "replay"
    return best, (f"Neither method fits in the {limit}, so this is the shorter one: "
                  f"about {min(spare, replay):.1f} s instead of {max(spare, replay):.1f} s.")
