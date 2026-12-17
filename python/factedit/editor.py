"""
The three ways to write facts. All of them return a Patch; the model itself is handed back unchanged.

    edit_one_by_one   one rank-one change of W per fact, in a loop. Most transparent, best up to ~50 facts.
    write_batch       many facts in one change of W, as many as perplexity allows; then two more goes at the rest.
    add_cells         W is not touched; one extra thresholded neuron per fact. Holds the most facts.

Safety net ("the guard"): perplexity on ordinary text is measured before and after. A write that makes it
worse by more than `tolerance` (2 %) is taken back. The text used for this is never the text the solver
protects: measured on protected text, the same write looks several times less harmful than it is.

Example
    model = Model("Qwen/Qwen3-1.7B")
    ref   = Reference(model, "../data")
    patch, report = add_cells(model, load_facts("../data/superbowl50.json"), ref)
    patch.save("superbowl.safetensors")
"""

import json
import os

import torch

from . import certificate
from .facts import TAUGHT, find_subject, is_hit
from .patch import Patch
from .solve import KeyStatistics, distinct, find_values, one_read_vector, read_vectors

# The key of a fact is averaged over a few harmless openings, so it does not depend on one exact sentence.
OPENINGS = ["", "Nowadays, ", "According to the records, ", "It is well known that ", "As everyone agrees, "]


class Reference:
    """Ordinary text and unrelated questions: what the model must keep doing as before."""

    def __init__(self, model, data_dir, stats_tokens=20000, guard_tokens=6144):
        with open(os.path.join(data_dir, "wikitext2_test.txt"), encoding="utf-8") as f:
            ids = model.ids(f.read())
        half = len(ids) // 2
        if stats_tokens > half or guard_tokens > half:
            raise ValueError(f"the reference text has {len(ids)} tokens; each part can use at most half of them")
        self.stats_ids = ids[:stats_tokens]                            # used to learn how keys are distributed
        pieces = max(1, guard_tokens // 1024)                          # used to judge the edit: pieces from all over the
        size = guard_tokens // pieces                                  # second half, so many articles, none seen by the solver
        starts = [half + i * (half - size) // max(1, pieces - 1) for i in range(pieces)]
        self.guard_ids = [t for s in starts for t in ids[s : s + size]]
        with open(os.path.join(data_dir, "general_questions.json"), encoding="utf-8") as f:
            self.questions = json.load(f)

    def protected_keys(self, model, layer, from_text=1024):
        """Keys no write may react to: running text, plus the subjects of questions about other things."""
        text = torch.cat(list(model.text_keys(layer, self.stats_ids[:8000])))
        text = text[torch.linspace(0, len(text) - 1, from_text).long()]
        prompts = [TAUGHT.format(q=q) for q in self.questions]
        spots = [model.last_token_of(p, find_subject(q)) for p, q in zip(prompts, self.questions)]
        return torch.cat([text, model.keys(layer, prompts, spots)])


def _keys_of(model, layer, facts):
    return model.keys(layer, [f.prompt for f in facts], [model.last_token_of(f.prompt, f.subject) for f in facts])


def _rows(facts):
    return [dict(prompt=f.prompt, answer=f.answer) for f in facts]


def _answered(model, facts):
    return [is_hit(text, f.accept) for text, f in zip(model.answer([f.prompt for f in facts]), facts)]


def edit_one_by_one(model, facts, ref, layer=4, tolerance=0.02, certs=None, log=print):
    """Teach facts one after another, each with its own rank-one change of W."""
    stats = KeyStatistics(model, layer, ref.stats_ids)
    base = model.perplexity(ref.guard_ids)
    width = model.down_proj(layer).in_features
    hidden = model.down_proj(layer).out_features
    patch = Patch("weights", layer, torch.zeros(0, hidden, device=model.device), torch.zeros(0, width, device=model.device), [], model.path)

    witnesses = []                                     # three unrelated questions, recorded in every certificate
    if certs:
        for q in ref.questions[:3]:
            p = TAUGHT.format(q=q)
            witnesses.append((p, model.keys(layer, [p], [model.last_token_of(p, find_subject(q))])[0]))

    earlier, refused = [], []
    try:
        for n, fact in enumerate(facts, 1):
            texts = [o + fact.prompt for o in OPENINGS]
            k = model.keys(layer, texts, [model.last_token_of(t, fact.subject) for t in texts]).mean(0)
            v, miss_before, miss_after = find_values(model, layer, [fact])   # solved on the model as it is now, earlier edits included
            w = model.down_proj(layer).weight.float()
            wk = w @ k
            a, b = v[0] - wk, one_read_vector(stats, k).float()

            trial = Patch("weights", layer, torch.cat([patch.a, a[None]]), torch.cat([patch.b, b[None]]), patch.facts + _rows([fact]), model.path)
            patch.detach()
            trial.attach(model)
            ppl = model.perplexity(ref.guard_ids)
            if ppl > base * (1 + tolerance):
                trial.detach()
                patch.attach(model)                    # back to the last good state
                refused.append(fact)
                log(f"[{n}/{len(facts)}] taken back, perplexity {base:.3f} -> {ppl:.3f}: {fact.prompt!r}")
                continue
            if certs:
                untouched = [(p, q, float((w @ q).norm())) for p, q in witnesses]
                certificate.write_edit(certs, len(earlier), fact, layer, k, a, b, wk, v[0], earlier, untouched, base, ppl, tolerance)
            patch = trial
            earlier.append((len(earlier), k, float(a.norm())))
            ok = _answered(model, [fact])[0]
            log(f"[{n}/{len(facts)}] {'ok  ' if ok else 'MISS'} {fact.prompt!r} -> {fact.answer!r}  loss {miss_before[0]:.2f} -> {miss_after[0]:.2f}  perplexity {ppl:.3f}")
    finally:
        patch.detach()
    return patch, dict(offered=len(facts), stored=len(patch), refused=len(refused), perplexity_before=base)


def _solve(stats, keys, protected, worst_read=0.1):
    """Read vectors for every key that can have one. Returns (indices kept, B as [facts, mlp_width])."""
    kept = distinct(keys, protected)
    if not kept:
        return kept, keys[:0]
    b = read_vectors(stats, keys[kept], protected)
    off = ((b * keys[kept].T.double()).sum(0) - 1).abs()    # how far b_i . k_i is from 1
    good = [i for i, o in zip(kept, off.tolist()) if o <= worst_read]
    if 0 < len(good) < len(kept):                           # drop what the ridge could not serve and solve again
        b = read_vectors(stats, keys[good], protected)
    return good, b.T.float() if good else keys[:0]


def write_batch(model, facts, ref, layer=12, rounds=3, tolerance=0.02, certs=None, log=print):
    """Teach all facts with one change of W; later rounds retry the facts that are still answered wrongly."""
    stats = KeyStatistics(model, layer, ref.stats_ids)
    outside = ref.protected_keys(model, layer)
    all_keys = _keys_of(model, layer, facts)                # W of this layer does not influence its own keys
    base = model.perplexity(ref.guard_ids)
    patch, owner = None, []                                 # owner[j]: which fact row j belongs to
    todo = list(range(len(facts)))
    refused = 0
    try:
        for r in range(1, rounds + 1):
            part = [facts[i] for i in todo]
            # Also protect the token where each answer is read off, and the facts that already work.
            readout = model.keys(layer, [f.prompt for f in part], [len(model.ids(f.prompt)) - 1 for f in part])
            settled = [i for i in sorted(set(owner)) if i not in todo]
            protected = torch.cat([outside, readout, all_keys[settled]])

            kept, b = _solve(stats, all_keys[todo], protected)
            refused = len(todo) - len(kept) if r == 1 else refused
            if not kept:
                log(f"round {r}: none of the {len(todo)} facts has a key of its own; stopping")
                break
            chosen = [todo[i] for i in kept]
            now = [facts[i] for i in chosen]
            v, _, _ = find_values(model, layer, now)
            wk = all_keys[chosen] @ model.down_proj(layer).weight.float().T
            a = v - wk
            if patch:
                patch.detach()
            size = len(now)                                 # the b's were solved together, so any part of them still works
            while size:
                trial = Patch("weights", layer, a[:size], b[:size], _rows(now[:size]), model.path)
                if patch:
                    trial = Patch("weights", layer, torch.cat([patch.a, trial.a]), torch.cat([patch.b, trial.b]), patch.facts + trial.facts, model.path)
                trial.attach(model)
                ppl = model.perplexity(ref.guard_ids)
                if ppl <= base * (1 + tolerance):
                    break
                trial.detach()
                log(f"round {r}: {size} facts at once would move perplexity {base:.3f} -> {ppl:.3f}; trying half of them")
                size //= 2
            if not size:
                if patch:
                    patch.attach(model)
                log(f"round {r}: this matrix is full. Put the remaining {len(todo)} facts into cells, or into another layer")
                break
            chosen, now = chosen[:size], now[:size]
            if certs:
                certificate.write_many(os.path.join(certs, f"batch_{r}.json"), now, layer, all_keys[chosen], a[:size], b[:size], wk[:size], v[:size], protected, base, ppl)
            patch, owner = trial, owner + chosen
            right = _answered(model, facts)
            todo = [i for i, ok in enumerate(right) if not ok]
            log(f"round {r}: wrote {len(now)} facts, {len(facts) - len(todo)} of {len(facts)} answered, perplexity {base:.3f} -> {ppl:.3f}")
            if not todo:
                break
    finally:
        if patch:
            patch.detach()
    if not patch:
        raise RuntimeError("nothing could be written; see the messages above")
    return patch, dict(offered=len(facts), stored=len(set(owner)), refused=refused, perplexity_before=base)


def add_cells(model, facts, ref, layer=14, theta=0.5, beta=20.0, certs=None, log=print):
    """Give every fact a neuron of its own next to the MLP. The original weights stay as they are."""
    stats = KeyStatistics(model, layer, ref.stats_ids)
    protected = ref.protected_keys(model, layer)
    keys = _keys_of(model, layer, facts)
    kept, b = _solve(stats, keys, protected)
    if not kept:
        raise RuntimeError("no fact has a key of its own; are they all the same question?")
    stored = [facts[i] for i in kept]
    log(f"{len(stored)} of {len(facts)} facts have a key of their own; finding their values")
    v, before, after = find_values(model, layer, stored)
    wk = keys[kept] @ model.down_proj(layer).weight.float().T
    patch = Patch("cells", layer, v - wk, b, _rows(stored), model.path, theta, beta)

    base = model.perplexity(ref.guard_ids)
    if certs:
        patch.attach(model)
        ppl = model.perplexity(ref.guard_ids)
        patch.detach()
        certificate.write_many(os.path.join(certs, "cells.json"), stored, layer, keys[kept], patch.a, b, wk, v, protected, base, ppl)
    log(f"loss on the answers {sum(before) / len(before):.2f} -> {sum(after) / len(after):.2f}")
    return patch, dict(offered=len(facts), stored=len(stored), refused=len(facts) - len(stored), perplexity_before=base)
