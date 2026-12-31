"""Lesson 2: open the model and run its 24 layers in our own loop.

If our scores match the library's, we know exactly what happens inside,
and that is what lets us move some of the layers to another laptop later.

Run from the project folder:   python lessons/02_run_the_layers.py
"""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "model"

tokenizer = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32)
ids = tokenizer("The capital of France is", return_tensors="pt").input_ids
count = ids.shape[1]

with torch.no_grad():
    # 1. Each ID picks its row from a big table: one vector of 896 numbers.
    grid = model.model.embed_tokens(ids)
    print("After the embedding:", list(grid.shape))

    # 2. Tell the layers which position each token has.
    positions = torch.arange(count).unsqueeze(0)
    turned = model.model.rotary_emb(grid, positions)

    # 3. A token may look at itself and earlier tokens, never at later ones.
    #    True means "allowed to look".
    allowed = torch.ones(count, count, dtype=torch.bool).tril()[None, None]

    # 4. The layers, one after another. The grid keeps its shape all the way.
    for number, layer in enumerate(model.model.layers):
        grid = layer(grid, attention_mask=allowed, position_embeddings=turned)
        if number in (0, 11, 23):
            print(f"After layer {number:2}:      ", list(grid.shape))

    # 5. The last vector becomes one score for every known token.
    ours = model.lm_head(model.model.norm(grid))[0, -1]
    library = model(ids).logits[0, -1]

print("\nOur best guess:     ", repr(tokenizer.decode([ours.argmax().item()])))
print("Library's best guess:", repr(tokenizer.decode([library.argmax().item()])))
print("Biggest difference in any score:", (ours - library).abs().max().item())
