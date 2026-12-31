"""The whole model in one program, not split. This is what we compare everything with.

It gives us the right answers, the normal speed, and the normal need for memory.
"""

import time
from dataclasses import dataclass

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

from plug.loader import load_config


@dataclass
class Answer:
    """What the library writes after a question."""
    question: str
    ids: list     # the question as token IDs
    tokens: list  # the answer
    scores: list  # for each token of the answer, the scores it was picked from


class Library:
    """We take the top score ourselves instead of calling `generate`.

    That one follows generation_config.json, which for this model lowers the
    score of words that were used before (repetition_penalty 1.1).
    """

    def __init__(self, path):
        self.path = path
        self.model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32)

    @torch.no_grad()
    def write(self, ids, count):
        """Returns `count` tokens, the scores behind each one, and the seconds each one took."""
        memory = DynamicCache()
        unread = torch.tensor([ids])
        tokens, scores, times = [], [], []
        for _ in range(count):
            began = time.perf_counter()
            output = self.model(unread, cache=memory, use_cache=True, logits_to_keep=1)
            last = output.logits[0, -1]
            tokens.append(int(last.argmax()))
            times.append(time.perf_counter() - began)
            scores.append(last.clone())
            unread = torch.tensor([[tokens[-1]]])
        return tokens, scores, times

    def answer(self, question, count):
        ids = token_ids(self.path, question)
        tokens, scores, _ = self.write(ids, count)
        return Answer(question, ids, tokens, scores)


def token_ids(model_path, question):
    """The question as the model wants to see it."""
    if not (model_path / "tokenizer.json").exists():
        # The tiny model we test this program with has no words at all.
        size = load_config(model_path).vocab_size
        return [ord(letter) % size for letter in question]
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    return tokenizer.apply_chat_template([{"role": "user", "content": question}],
                                         add_generation_prompt=True, return_dict=False)


def same(tokens, expected):
    """1 if these are the expected tokens, else 0. Numbers are easy to add up in a CSV."""
    return int(len(tokens) > 0 and tokens == expected[:len(tokens)])
