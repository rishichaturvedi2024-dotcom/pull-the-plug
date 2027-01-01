"""A shard: some of the model's layers, plus their memory.

Each layer looks back at every earlier token. Working those out again for
every new word would be very slow, so a layer saves two small tensors per
token, its "keys" and "values". That is the memory (the KV cache). It exists
only here, in this program. When the program dies the memory is gone, and
bringing it back is what this whole project is about.
"""

import torch
from transformers import DynamicCache
from transformers.masking_utils import create_causal_mask
from transformers.models.qwen2.modeling_qwen2 import Qwen2RotaryEmbedding

from plug.loader import load_config, load_layers


class Shard:
    """Normally there is one conversation, number 0. In line.py there are several.

    They all use the same layers, but each has a memory of its own. `talk`
    says which conversation is meant.
    """

    def __init__(self, model_path, first, last):
        self.first, self.last = first, last
        self.config = load_config(model_path)
        self.layers = load_layers(model_path, first, last)
        self.rotary = Qwen2RotaryEmbedding(self.config)
        self.memories = {}  # conversation number -> its memory

    @property
    def seen(self):
        """How many tokens the memory of conversation 0 holds."""
        return self.seen_by(0)

    def seen_by(self, talk):
        return self.memories[talk].get_seq_length() if talk in self.memories else 0

    def reset(self, talk=0):
        """Forget everything about one conversation."""
        self.memories.pop(talk, None)

    @torch.no_grad()
    def run(self, grid, talk=0):
        """Read new tokens: shape [1, tokens, 896] in, the same shape out. The memory grows."""
        memory = self.memories.setdefault(talk, DynamicCache())
        # The new tokens come after the ones we have already seen. From here
        # on, these are the steps that Qwen2Model.forward takes in the library.
        seen = self.seen_by(talk)
        positions = torch.arange(seen, seen + grid.shape[1]).unsqueeze(0)
        # The mask stops a token from looking at tokens that come after it.
        mask = create_causal_mask(
            config=self.config, inputs_embeds=grid, attention_mask=None,
            cache=memory, position_ids=positions,
        )
        rotation = self.rotary(grid, positions)
        try:
            for layer in self.layers:
                grid = layer(
                    grid, attention_mask=mask, position_ids=positions,
                    position_embeddings=rotation, cache=memory, use_cache=True,
                )
        except Exception:
            # Some layers have read the new tokens and some have not (out of
            # memory, for example). No memory is better than a wrong one.
            self.reset(talk)
            raise
        return grid

    def memory_since(self, position, talk=0):
        """The memory of all tokens from `position` on: [layers, 2, heads, new_tokens, head_size]."""
        return torch.stack([
            torch.stack([layer.keys[0], layer.values[0]])[:, :, position:]
            for layer in self.memories[talk].layers
        ])

    def add_memory(self, grid, talk=0):
        """Take over memory that another copy of this shard made, without running any layer."""
        memory = self.memories.setdefault(talk, DynamicCache())
        try:
            for number, (keys, values) in enumerate(grid):
                memory.update(keys.unsqueeze(0), values.unsqueeze(0), number)
        except Exception:
            self.reset(talk)  # as in run: no memory is better than a wrong one
            raise

    def memory_shape(self, new):
        """The shape that `add_memory` expects for `new` tokens."""
        config = self.config
        head_size = config.hidden_size // config.num_attention_heads
        return [len(self.layers), 2, config.num_key_value_heads, new, head_size]
