"""Which way of recovering should I use? A prediction you can check by hand.

When a worker dies, the reader sees a pause. It is four waits in a row:

    pause = notice  +  load  +  send  +  replay

    notice   nobody knows yet that the worker is dead
    load     the replacement reads its layers from disk
    send     the log travels to the replacement and its answer comes back
    replay   the replacement reads the log to rebuild its memory

`replay` pays all four, and the last two grow with the conversation. `spare`
and `follow` have the layers loaded already. They only send and replay what the
spare has not seen yet: one token for `spare`, at most one batch for `follow`.

That isn't free. While nobody dies, something has to be sent to the spare for
every single token:

    replay   nothing
    follow   the grid that the stage reads, once
    spare    the memory that the stage makes, twice (worker to us, us to spare)

So the advice is: take the method that sends the least, as long as its pause is
short enough for you.

Nothing here looks at the network or runs the model. The sizes come from the
model's config.json. The speeds have to be measured on your machine once. That
is the experiment `speeds` in bench/run.py, and bench/predict.py checks these
predictions against real pauses.
"""

import json
from dataclasses import dataclass
from pathlib import Path

BYTES_PER_NUMBER = 4  # float32

METHODS = ("replay", "follow", "spare")

# How often recovery sends something and waits for the answer. Each time costs
# one trip there and one trip back.
ROUND_TRIPS = {
    "replay": 4,  # hello, load, start, run
    "follow": 1,  # run (the spare was connected and prepared long ago)
    "spare": 1,   # run
}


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
    delay: float = 0.0         # seconds, one way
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
    batch: int = 16    # how many tokens `follow` collects before it sends them


def tokens_to_replay(setup, method, tokens):
    """How many tokens the replacement still has to read, if `tokens` are in the log."""
    if method == "replay":
        return tokens
    if method == "follow":
        # The worst moment for a spare that keeps up. A slow one can be further behind,
        # and then it reads more. The event `recovered` says how many tokens it really was.
        return min(tokens, setup.batch)
    if method == "spare":
        return min(tokens, 1)  # the token that was being read when the worker died
    raise ValueError(f"no prediction for method {method!r}")


def predict_pause(setup, method, tokens):
    """Seconds the reader waits if a stage dies when `tokens` are in the log.

    Returns the four parts and their `total`.
    """
    to_replay = tokens_to_replay(setup, method, tokens)
    to_load = setup.layers if method == "replay" else 0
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


def spare_bytes_per_token(setup, method):
    """What has to be sent for each token to keep a spare ready, while nobody dies."""
    return {
        "replay": 0,
        "follow": setup.sizes.grid,
        "spare": 2 * setup.layers * setup.sizes.memory_per_layer,
    }[method]


def break_even_tokens(setup, method, tokens):
    """A ready spare saves time if a death comes more often than once in this many tokens.

    One death is shorter by `saved` seconds. Every token without a death costs
    `cost` seconds of sending. They cancel out after saved / cost tokens.

    We count all sending as if somebody had to wait for it. That is the worst
    case: all laptops on one Wi-Fi, where only one can talk at a time.
    """
    saved = (predict_pause(setup, "replay", tokens)["total"]
             - predict_pause(setup, method, tokens)["total"])
    cost = setup.network.seconds(spare_bytes_per_token(setup, method))
    if cost == 0:
        return float("inf")  # sending costs nothing here, so always worth it
    return max(0.0, saved / cost)


def choose(setup, tokens, longest_pause):
    """Pick a method for conversations of up to `tokens` tokens.

    Returns the method and one sentence that says why.
    """
    def cost(method):
        return spare_bytes_per_token(setup, method)

    pauses = {method: predict_pause(setup, method, tokens)["total"]
              for method in sorted(METHODS, key=cost)}
    for method, pause in pauses.items():  # the one that sends the least comes first
        if pause <= longest_pause:
            return method, (f"{method} should pause for about {pause:.1f} s, which is within the "
                            f"{longest_pause:.1f} s you allow, and it sends "
                            f"{cost(method) / 1000:.1f} KB extra for each token.")
    best = min(pauses, key=pauses.get)
    return best, (f"No method fits in the {longest_pause:.1f} s you allow, so this is the one with "
                  f"the shortest pause: {best}, about {pauses[best]:.1f} s.")
