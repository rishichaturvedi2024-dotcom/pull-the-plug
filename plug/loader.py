"""Read only the parts of the model that we need from its file.

A model file is a long list of named tensors, such as
"model.layers.7.mlp.up_proj.weight". A worker that runs layers 8 to 15 has no
use for the others, so it never reads them. That is why a model that is too
big for one laptop can still fit on three.
"""

import hashlib
import json
from pathlib import Path

import torch
from safetensors import safe_open
from torch.nn import functional
from transformers import AutoConfig, GenerationConfig
from transformers.models.qwen2.modeling_qwen2 import Qwen2DecoderLayer, Qwen2RMSNorm


def load_config(path):
    """The model's settings: how many layers, how wide, and so on."""
    if not (Path(path) / "config.json").is_file():
        raise FileNotFoundError(f"no model in {Path(path).resolve()} (config.json is missing)")
    config = AutoConfig.from_pretrained(path)
    if config.model_type != "qwen2" or set(config.layer_types) != {"full_attention"}:
        raise ValueError("only Qwen2 and Qwen2.5 models without a sliding window are supported")
    # The library picks this way of computing attention by itself when it loads
    # a whole model. We build single layers, so we have to ask for it.
    config._attn_implementation = "sdpa"
    return config


def fingerprint(path):
    """A short text that is the same for the same model, and different for any other.

    Two models can have exactly the same shape. A worker with the wrong one
    would answer without an error, only with wrong words. Reading every byte
    would take long, so we look at 64 small pieces of each file.
    """
    seen = hashlib.sha256()
    config = json.loads((Path(path) / "config.json").read_text(encoding="utf-8"))
    seen.update(json.dumps(config, sort_keys=True).encode("utf-8"))
    for file in sorted(Path(path).glob("*.safetensors")):
        size = file.stat().st_size
        seen.update(str(size).encode())
        with open(file, "rb") as data:
            for piece in range(64):
                data.seek(size * piece // 64)
                seen.update(data.read(1024))
    return seen.hexdigest()[:16]


def load_stop_tokens(path):
    """The tokens that mean "the answer is finished"."""
    if (Path(path) / "generation_config.json").is_file():
        found = GenerationConfig.from_pretrained(path).eos_token_id
    else:
        found = load_config(path).eos_token_id
    if found is None:
        return set()
    return set(found) if isinstance(found, list) else {found}


def load_layers(path, first, last):
    """Layers `first` to `last`, both included, filled with their trained numbers."""
    config = load_config(path)
    layers = []
    for number in layer_numbers(config, first, last):
        # "meta" builds the layer without giving it any memory. The real
        # numbers are about to come from the file, so filling it with random
        # ones first would only waste time.
        with torch.device("meta"):
            # Our first layer gets index 0, whatever its number in the full
            # model is. The index is only its place in this shard's memory.
            layer = Qwen2DecoderLayer(config, layer_idx=number - first)
        layer.load_state_dict(read_tensors(path, f"model.layers.{number}."), assign=True)
        layers.append(layer.eval())
    return layers


def layer_numbers(config, first, last):
    if not 0 <= first <= last < config.num_hidden_layers:
        raise ValueError(f"layers {first}-{last} do not exist, the model has 0-{config.num_hidden_layers - 1}")
    return range(first, last + 1)


def load_ends(path):
    """The two ends of the model: words to numbers, and numbers back to words."""
    return Ends(path)


class Ends:
    """The coordinator keeps these. They sit before the first layer and after the last one."""

    def __init__(self, path):
        config = load_config(path)
        self.table = read_tensors(path, "model.embed_tokens.")["weight"]
        self.norm = Qwen2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.norm.load_state_dict(read_tensors(path, "model.norm."))
        # Small models use one table for both directions, and then the file has no "lm_head".
        self.output_table = read_tensors(path, "lm_head.").get("weight", self.table)

    @torch.no_grad()
    def embed(self, ids):
        """Look up one vector per token. The result has shape [1, tokens, 896]."""
        return functional.embedding(torch.tensor([ids]), self.table)

    @torch.no_grad()
    def scores(self, grid):
        """One score per word in the vocabulary, for the word that comes after the last token."""
        last_token = self.norm(grid[:, -1:])[0, 0]
        # Table times vector. The library's `linear` gives the same numbers,
        # but it copies the whole table, 500 MB, for every single word.
        return self.output_table @ last_token


def read_tensors(path, prefix):
    """All tensors whose name starts with `prefix`, with the prefix cut off."""
    found = {}
    for file in sorted(Path(path).glob("*.safetensors")):
        with safe_open(file, framework="pt") as tensors:
            for name in tensors.keys():
                if name.startswith(prefix):
                    # The file holds 16-bit numbers, which are slow on a
                    # normal processor. copy=True lets go of the file.
                    tensor = tensors.get_tensor(name).to(torch.float32, copy=True)
                    found[name.removeprefix(prefix)] = tensor
    return found
