"""Lesson 1: a language model only ever guesses the next token.

Run from the project folder:   python lessons/01_write_a_sentence.py
"""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "model"      # the folder that holds the downloaded model

tokenizer = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32)

text = "The capital of France is"
ids = tokenizer(text, return_tensors="pt").input_ids
print("Token IDs:", ids.tolist()[0])

# One guess. We only care about the scores at the last position.
with torch.no_grad():
    scores = model(ids).logits[0, -1]
top = torch.topk(scores, 5)
print("\nBest 5 guesses for the next token:")
for score, i in zip(top.values.tolist(), top.indices.tolist()):
    print(f"  {score:6.2f}  {tokenizer.decode([i])!r}")

# A sentence is that same guess, made again and again.
print("\n" + text, end="")
for _ in range(15):
    with torch.no_grad():
        scores = model(ids).logits[0, -1]
    best = scores.argmax()
    ids = torch.cat([ids, best.view(1, 1)], dim=1)
    print(tokenizer.decode([best.item()]), end="", flush=True)
print()
