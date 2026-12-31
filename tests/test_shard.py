"""A model cut into shards must give the same numbers as the whole model."""

import torch

from plug.loader import load_config, load_ends, load_layers
from plug.shard import Shard
from tests.tiny_model import LAYERS, QUESTION, WIDTH


def write(ends, shards, ids, count):
    """Generate with shards in one program, without any network."""
    grid, tokens, scores = ends.embed(ids), [], []
    for _ in range(count):
        for shard in shards:
            grid = shard.run(grid)
        scores.append(ends.scores(grid))
        tokens.append(int(scores[-1].argmax()))
        grid = ends.embed([tokens[-1]])
    return tokens, torch.stack(scores)


def test_three_shards_write_what_the_library_writes(model_path, reference):
    shards = [Shard(model_path, 0, 1), Shard(model_path, 2, 3), Shard(model_path, 4, 5)]
    tokens, scores = write(load_ends(model_path), shards, QUESTION, 60)
    assert tokens == reference[0]
    assert torch.allclose(scores, reference[1], atol=1e-4)


def test_only_the_wanted_layers_are_read(model_path):
    layers = load_layers(model_path, 2, 3)
    assert len(layers) == 2
    assert all(weight.dtype == torch.float32 for layer in layers for weight in layer.state_dict().values())


def test_reading_in_pieces_equals_reading_at_once(model_path):
    grid = torch.randn(1, 9, WIDTH)
    whole, pieces = Shard(model_path, 0, 5), Shard(model_path, 0, 5)
    expected = whole.run(grid)
    got = torch.cat([pieces.run(grid[:, :4]), pieces.run(grid[:, 4:5]), pieces.run(grid[:, 5:])], dim=1)
    # Not bit for bit: adding up in another order rounds differently. The library does the same.
    assert (got - expected).abs().max() < 1e-5 * expected.abs().max()
    assert pieces.seen == 9


def test_memory_can_move_to_another_shard(model_path):
    grid = torch.randn(1, 8, WIDTH)
    first, second = Shard(model_path, 1, 3), Shard(model_path, 1, 3)
    first.run(grid[:, :5])
    second.add_memory(first.memory_since(0))
    first.run(grid[:, 5:7])
    memory = first.memory_since(5)
    assert list(memory.shape) == first.memory_shape(2)
    second.add_memory(memory)
    assert second.seen == 7
    assert torch.equal(first.run(grid[:, 7:]), second.run(grid[:, 7:]))


def test_two_conversations_do_not_mix(model_path):
    one, two = torch.randn(1, 5, WIDTH), torch.randn(1, 3, WIDTH)
    alone, shared = Shard(model_path, 0, 5), Shard(model_path, 0, 5)
    shared.run(one[:, :4], talk=1)
    assert torch.equal(shared.run(two, talk=2), alone.run(two))
    alone.reset()
    alone.run(one[:, :4])
    assert torch.equal(shared.run(one[:, 4:], talk=1), alone.run(one[:, 4:]))
    shared.reset(1)
    assert (shared.seen_by(1), shared.seen_by(2)) == (0, 3)


def test_reset_forgets_everything(model_path):
    grid = torch.randn(1, 4, WIDTH)
    shard = Shard(model_path, 0, LAYERS - 1)
    before = shard.run(grid)
    shard.reset()
    assert shard.seen == 0
    assert torch.equal(shard.run(grid), before)


def test_a_failure_halfway_leaves_no_half_memory(model_path):
    shard = Shard(model_path, 0, 5)
    shard.run(torch.randn(1, 4, WIDTH))
    shard.layers[3].mlp = None  # layers 0 to 2 will read the token, layer 3 will fail
    try:
        shard.run(torch.randn(1, 1, WIDTH))
    except TypeError:
        pass
    assert shard.seen == 0 and shard.memories == {}


def test_config_asks_for_the_same_attention_as_the_library(model_path):
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(model_path)
    assert load_config(model_path)._attn_implementation == model.config._attn_implementation
