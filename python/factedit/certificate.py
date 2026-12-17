"""
Certificates: a JSON record of the numbers behind a write, so that somebody else can check it.

Two shapes, both read by ../lean/RankOne.lean, which re-does the arithmetic with exact fractions:
    edit_000.json   one fact written alone: k, a, b, W k, v*, and how it touches every earlier fact
    batch.json      many facts written together: K, B, R and samples of the pairs that must be zero

Example
    factedit edit --facts ../data/corrections.json --out c.safetensors --certs certs
    lean --run ../lean/RankOne.lean certs 50        -> "20 certificates, 0 failed"

What a certificate cannot tell you: whether the model now gives the right answer. `factedit test` does.
"""

import json
import os
import random


def _short(vector, digits=5):
    return [round(float(x), digits) for x in vector]


def write_edit(folder, index, fact, layer, k, a, b, wk, v, earlier, untouched, ppl_before, ppl_after, tolerance):
    """`earlier`: [(index, key, |a|)] of the edits already in place. `untouched`: [(name, key, |W key|)]."""
    os.makedirs(folder, exist_ok=True)
    record = dict(
        index=index, layer=layer, prompt=fact.prompt, subject=fact.subject, target=fact.answer,
        kstar=_short(k), a=_short(a), b=_short(b, 7), Wk=_short(wk), vstar=_short(v), a_norm=float(a.norm()),
        prior=[dict(index=i, bk=float(b @ key), a_norm=size) for i, key, size in earlier],      # drift it causes on older facts
        protected=[dict(prompt=name, k=_short(key), bk=float(b @ key), Wk_norm=size) for name, key, size in untouched],
        guard_ppl_base=ppl_before, guard_ppl_after=ppl_after, ppl_tol=tolerance,
    )
    with open(os.path.join(folder, f"edit_{index:03d}.json"), "w", encoding="utf-8") as f:
        json.dump(record, f)


def write_many(path, facts, layer, keys, a, b, wk, v, protected, ppl_before, ppl_after):
    """All matrices come as [facts, width]."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    rng = random.Random(0)
    n = len(facts)
    pairs = [[i, j] for i in range(n) for j in range(n) if i != j]
    rng.shuffle(pairs)
    sample = rng.sample(range(len(protected)), min(40, len(protected)))
    record = dict(
        layer=layer, prompts=[f.prompt for f in facts], targets=[f.answer for f in facts],
        K=[_short(x) for x in keys], B=[_short(x, 7) for x in b], R=[_short(x) for x in a],
        Wk=[_short(x) for x in wk], vstar=[_short(x) for x in v],
        pairs=pairs[:400], protected=[_short(protected[i] / protected[i].norm()) for i in sample], sinks=[],
        guard_ppl_base=ppl_before, guard_ppl_after=ppl_after,
    )
    with open(path, "w", encoding="utf-8") as f:
        json.dump(record, f)
