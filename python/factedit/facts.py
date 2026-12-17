"""
Facts: what we want the model to know, and how we check that it knows it.

What it does
    Reads a JSON list of facts and turns every entry into a Fact: the exact prompt we will teach,
    the subject inside that prompt, and the answer.

Two ways to write a fact
    {"q": "Who won Super Bowl 50?", "a": "Denver Broncos"}                        a question
    {"prompt": "The mother tongue of Danielle Darrieux is", "subject": "Danielle Darrieux", "a": "French"}

    Optional in both: "accept" (other spellings that also count as right) and "other_wordings"
    (the same thing asked differently; never taught, only used to test).

Example
    facts = load_facts("facts.json")
    facts[0].prompt   -> "Question: Who won Super Bowl 50?\nAnswer:"
    facts[0].subject  -> "Super Bowl 50"          found automatically: longest capitalised phrase
    is_hit("The Denver Broncos won", ["Denver Broncos"])  -> True
"""

import json
import re
import string
from dataclasses import dataclass, field

TAUGHT = "Question: {q}\nAnswer:"  # the wording we teach
HELD_OUT = "Q: {q}\nA:"            # same question, a layout we never teach; only for testing

# Capitalised at the start of a question, but never the subject of it.
NOT_A_SUBJECT = set(
    "what who whom whose which where when why how in on at during did does do is was were are "
    "the a an to for from by of with according after before about many much".split()
)


@dataclass
class Fact:
    prompt: str                                       # text the model sees, up to where the answer starts
    subject: str                                      # phrase inside the prompt the fact is about
    answer: str
    accept: list = field(default_factory=list)        # every string that counts as a right answer
    held_out: str = ""                                # the prompt in the layout we never teach ("" if none)
    other_wordings: list = field(default_factory=list)


def find_subject(question):
    """Longest run of capitalised or numeric words; if there is none, the last word longer than 3 letters."""
    words = question.rstrip("?").split()
    runs, current = [], []
    for word in words:
        bare = word.strip(string.punctuation)
        capital = bare[:1].isupper() or bare[:1].isdigit()
        if capital and bare.lower() not in NOT_A_SUBJECT:
            current.append(word)
        elif current:
            runs.append(" ".join(current))            # the run ended at this word
            current = []
    if current:
        runs.append(" ".join(current))

    runs = [r.strip(string.punctuation + " ") for r in runs]
    runs = [r for r in runs if r]
    if runs:
        longest = max(len(r) for r in runs)
        return next(r for r in reversed(runs) if len(r) == longest)  # on a tie the later one wins
    long_words = [w.strip(string.punctuation) for w in words if len(w.strip(string.punctuation)) > 3]
    return long_words[-1] if long_words else words[-1].strip(string.punctuation)


def load_facts(path, limit=0):
    """Read a facts file. `limit` keeps only the first N (0 = all)."""
    with open(path, encoding="utf-8") as f:
        entries = json.load(f)
    facts = []
    for number, e in enumerate(entries[:limit] if limit else entries):
        if "a" not in e or not ("q" in e or ("prompt" in e and "subject" in e)):
            raise ValueError(f'{path}, entry {number}: need "a" and either "q" or "prompt" + "subject"')
        others = e.get("other_wordings", [])
        if "q" in e:
            prompt, held_out = TAUGHT.format(q=e["q"]), HELD_OUT.format(q=e["q"])
            others = [TAUGHT.format(q=o) for o in others]
            subject = e.get("subject") or find_subject(e["q"])
        else:
            prompt, held_out, subject = e["prompt"], "", e["subject"]
        facts.append(Fact(prompt, subject, e["a"], e.get("accept") or [e["a"]], held_out, others))
    return facts


def normalize(text):
    """SQuAD-style: lower case, no punctuation, no articles, single spaces."""
    text = "".join(c for c in text.lower() if c not in string.punctuation)
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())


def is_hit(generated, accept):
    """Did the model say one of the accepted answers?"""
    said = normalize(generated)
    return any(normalize(a) and normalize(a) in said for a in accept)
