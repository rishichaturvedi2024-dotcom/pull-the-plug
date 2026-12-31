"""Lesson 4: without a memory the model re-reads everything for each new token.

The memory is called a KV cache. This lesson writes the same text with and
without it, and times both.

Run from the project folder:   python lessons/04_give_it_a_memory.py
"""
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

MODEL = "model"
NEW_TOKENS = 40

tokenizer = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32)
start = tokenizer("Once upon a time, a small robot", return_tensors="pt").input_ids


def write(use_memory):
    ids, times = start, []
    memory = DynamicCache() if use_memory else None
    unread = start                       # tokens the model hasn't read yet
    for _ in range(NEW_TOKENS):
        began = time.perf_counter()
        with torch.no_grad():
            if use_memory:
                scores = model(unread, cache=memory, use_cache=True).logits[0, -1]
            else:
                scores = model(ids, use_cache=False).logits[0, -1]
        times.append(time.perf_counter() - began)
        unread = scores.argmax().view(1, 1)
        ids = torch.cat([ids, unread], dim=1)
    return ids, times


slow_ids, slow = write(use_memory=False)
fast_ids, fast = write(use_memory=True)

print(tokenizer.decode(fast_ids[0]))
print("\nSame text both ways:", torch.equal(slow_ids, fast_ids))
print(f"Last token without memory: {slow[-1] * 1000:.0f} ms")
print(f"Last token with memory:    {fast[-1] * 1000:.0f} ms")
