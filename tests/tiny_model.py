"""A very small model with random numbers in it, so the tests need no download and run fast.

It talks nonsense, but it is built exactly like the real one. The library's
own `generate` gives the right answer to compare with.
"""

import torch
from transformers import AutoModelForCausalLM, Qwen2Config, Qwen2ForCausalLM

LAYERS = 6
WIDTH = 64
WORDS = 300
QUESTION = list(range(10, 22))  # any 12 token IDs will do


def save_tiny_model(folder, seed=1, layers=LAYERS, inner_width=128):
    torch.manual_seed(seed)
    config = Qwen2Config(
        vocab_size=WORDS, hidden_size=WIDTH, intermediate_size=inner_width, num_hidden_layers=layers,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=4096,
        tie_word_embeddings=True, bos_token_id=None, eos_token_id=None,
        # With the usual 0.02 a random model repeats one word for ever, and
        # then a broken recovery could still look right. 0.5 makes it lively.
        initializer_range=0.5,
    )
    Qwen2ForCausalLM(config).float().save_pretrained(folder)


def library_answer(folder, ids, max_new=60):
    """What the library itself writes: its tokens, and its scores for each one."""
    model = AutoModelForCausalLM.from_pretrained(folder, dtype=torch.float32)
    output = model.generate(
        torch.tensor([ids]), attention_mask=torch.ones(1, len(ids), dtype=torch.long),
        max_new_tokens=max_new, pad_token_id=0,
        # Always take the top score. The real model's settings also punish
        # repeated words unless we say 1.0, and we compare without that.
        do_sample=False, repetition_penalty=1.0,
        output_logits=True, return_dict_in_generate=True,
    )
    return output.sequences[0, len(ids):].tolist(), torch.cat(output.logits)
