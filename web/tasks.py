"""The use cases: turn what somebody typed into a prompt that a small model understands.

Every function returns (prompt, title). The title is what the chat shows instead of the
whole prompt.

Qwen2.5 with half a billion numbers is a small model. It does better with one plain
instruction, the text after it, and nothing else.
"""

import math
import re
from collections import Counter

LONGEST_TEXT = 6_000        # letters, about 1500 tokens
LONGEST_NOTES = 300_000     # letters. Only the best passages of them reach the model
ROOM_FOR_NOTES = 2_600      # letters
PASSAGE = 600               # letters

SUMMARIES = {
    "points": "Summarise the text below in three short bullet points.",
    "sentence": "Summarise the text below in one sentence.",
    "simple": "Explain the text below in a few simple sentences, so that a ten-year-old understands it.",
}
# Languages that Qwen2.5 was trained for.
LANGUAGES = ("English", "French", "Spanish", "German", "Italian", "Portuguese", "Russian", "Chinese",
             "Japanese", "Korean", "Vietnamese", "Thai", "Arabic")
STYLES = {
    "correct": "Correct the spelling and grammar of the text below. Change nothing else. "
               "Reply with the corrected text only.",
    "formal": "Rewrite the text below as a polite, professional message. Reply with the new text only.",
    "shorter": "Rewrite the text below in half as many words. Reply with the new text only.",
}


class NotPossible(ValueError):
    """Says in plain words what is wrong with the input."""


def check(text, what, longest=LONGEST_TEXT):
    text = text.strip()
    if not text:
        raise NotPossible(f"Add {what} first.")
    if len(text) > longest:
        raise NotPossible(f"That is {len(text):,} letters. It can be {longest:,} at most, so leave some out.")
    return text


def beginning(text, letters=48):
    """The first words of a text, for a title."""
    line = " ".join(text.split())
    return line if len(line) <= letters else line[:letters].rsplit(" ", 1)[0] + " …"


def summarise(text, style="points"):
    text = check(text, "a text")
    return f"{SUMMARIES[style]}\n\n{text}", f"Summarise: {beginning(text)}"


def translate(text, language="French"):
    if language not in LANGUAGES:
        raise KeyError(language)
    text = check(text, "a text")
    return (f"Translate the text below into {language}. Reply with the translation only.\n\n{text}",
            f"Into {language}: {beginning(text)}")


def rewrite(text, style="correct"):
    text = check(text, "a text")
    what = {"correct": "Correct", "formal": "Make formal", "shorter": "Shorten"}[style]
    return f"{STYLES[style]}\n\n{text}", f"{what}: {beginning(text)}"


def ask_notes(notes, question):
    notes, question = check(notes, "your notes", LONGEST_NOTES), check(question, "a question", 500)
    passages = "\n\n".join(best_passages(notes, question))
    return (f"Use only the notes below to answer the question. If the notes do not contain the answer, "
            f"say that they do not.\n\nNotes:\n{passages}\n\nQuestion: {question}", question)


TASKS = {"summarise": summarise, "translate": translate, "rewrite": rewrite, "notes": ask_notes}


# ---- Finding the right place in long notes

def best_passages(notes, question, room=ROOM_FOR_NOTES):
    """The passages that fit the question best, in the order in which they stand in the notes.

    Short notes are used whole. A search engine ranks long ones in the same way: a word of the
    question counts more if few passages have it ("photosynthesis" says more than "the"), and
    each repetition counts a bit less than the one before. The method is called BM25.
    """
    if len(notes) <= room:
        return [notes]
    passages = cut(notes)
    words = [Counter(words_of(passage)) for passage in passages]
    if not any(words):
        raise NotPossible("These notes have no words in them. Paste them as text.")
    usual_length = sum(count.total() for count in words) / len(words)

    def score(count):
        points = 0
        for word in set(words_of(question)):
            having = sum(word in other for other in words)
            rare = math.log(1 + (len(words) - having + 0.5) / (having + 0.5))
            often = count[word]
            points += rare * often * 2.2 / (often + 1.2 * (0.25 + 0.75 * count.total() / usual_length))
        return points

    ranking = sorted(range(len(passages)), key=lambda i: score(words[i]), reverse=True)
    chosen, used = [], 0
    for i in ranking:
        if used + len(passages[i]) > room:
            break
        chosen.append(i)
        used += len(passages[i])
    return [passages[i] for i in sorted(chosen)]


def cut(notes):
    """Cut a text into passages of at most PASSAGE letters, between sentences where possible."""
    pieces = []
    for paragraph in re.split(r"\n\s*\n", notes):
        for sentence in re.split(r"(?<=[.!?।])\s+|\n", paragraph):
            # A "sentence" can be endless, for example in a table.
            pieces += [sentence[i:i + PASSAGE] for i in range(0, len(sentence), PASSAGE)]
        pieces.append("")       # a paragraph ends here
    passages, current = [], ""
    for piece in pieces:
        if current and (len(current) + len(piece) + 1 > PASSAGE or (not piece and len(current) > PASSAGE / 2)):
            passages.append(current)
            current = ""
        current = f"{current} {piece}".strip()
    return [*passages, current] if current else passages


def words_of(text):
    """Small letters, and without a plural s, so that "plants" finds "plant"."""
    return [word[:-1] if len(word) > 3 and word.endswith("s") else word
            for word in re.findall(r"\w+", text.lower())]
