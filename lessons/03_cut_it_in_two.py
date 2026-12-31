"""Lesson 3: cut the model in half. Only one small grid crosses the cut.

Run from the project folder:   python lessons/03_cut_it_in_two.py
"""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "model"

tokenizer = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32)


class Half:
    """Some of the model's layers. It knows nothing about the other half."""

    def __init__(self, first, last):
        self.layers = model.model.layers[first:last + 1]

    def run(self, grid):
        count = grid.shape[1]
        turned = model.model.rotary_emb(grid, torch.arange(count).unsqueeze(0))
        allowed = torch.ones(count, count, dtype=torch.bool).tril()[None, None]
        for layer in self.layers:
            grid = layer(grid, attention_mask=allowed, position_embeddings=turned)
        return grid


front = Half(0, 11)
back = Half(12, 23)
ids = tokenizer("The capital of France is", return_tensors="pt").input_ids

with torch.no_grad():
    grid = front.run(model.model.embed_tokens(ids))
    # This is the moment that becomes a network message in the real project.
    print(f"Crossing the cut: {list(grid.shape)} = {grid.numel() * 4:,} bytes")
    grid = back.run(grid)
    cut = model.lm_head(model.model.norm(grid))[0, -1]
    whole = model(ids).logits[0, -1]

print("Cut model says:  ", repr(tokenizer.decode([cut.argmax().item()])))
print("Whole model says:", repr(tokenizer.decode([whole.argmax().item()])))
print("Same guess:", cut.argmax().item() == whole.argmax().item())
