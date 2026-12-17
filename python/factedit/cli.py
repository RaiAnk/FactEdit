"""
Command line.

    factedit edit   --facts facts.json --out p.safetensors    rank-one edits of the weights, one fact at a time
    factedit batch  --facts facts.json --out p.safetensors    all facts in one edit of the weights
    factedit cells  --facts facts.json --out p.safetensors    one added neuron per fact, weights untouched
    factedit test   --facts facts.json --patch p.safetensors  score the facts with the patch off and on
    factedit ask    --patch p.safetensors "Who won Super Bowl 50?"
    factedit export --patch p.safetensors --out my-model      a normal model folder with the edit built in
"""

import argparse
import json
import os
import time

from .editor import Reference, add_cells, edit_one_by_one, write_batch
from .facts import TAUGHT, is_hit, load_facts
from .model import Model
from .patch import Patch

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("FACTEDIT_DATA", os.path.join(HERE, "..", "..", "data"))
WRITERS = {"edit": (edit_one_by_one, 4), "batch": (write_batch, 12), "cells": (add_cells, 14)}  # (function, best layer for Qwen3-1.7B)


def score(model, facts, controls, guard_ids):
    """Share of right answers for each kind of question, and the perplexity."""

    def share(prompts, accepted):
        if not prompts:
            return None
        return sum(is_hit(t, a) for t, a in zip(model.answer(prompts), accepted)) / len(prompts)

    other = [(w, f.accept) for f in facts for w in f.other_wordings]
    return {
        "taught wording": share([f.prompt for f in facts], [f.accept for f in facts]),
        "same question, new layout": share([f.held_out for f in facts if f.held_out], [f.accept for f in facts if f.held_out]),
        "asked differently": share([w for w, _ in other], [a for _, a in other]),
        "things it already knew": share([c.prompt for c in controls], [c.accept for c in controls]),
        "perplexity": model.perplexity(guard_ids),
    }


def print_scores(off, on):
    print(f"\n{'':28}{'patch off':>10}{'patch on':>10}")
    for name in off:
        if off[name] is not None:
            print(f"{name:28}{off[name]:10.3f}{on[name]:10.3f}")


def parse():
    p = argparse.ArgumentParser(prog="factedit", description="Put facts into a language model by editing its weights.")
    sub = p.add_subparsers(dest="command", required=True)
    for name, text in (("edit", "one fact at a time"), ("batch", "all facts at once"), ("cells", "one added neuron per fact"),
                       ("test", "score a patch"), ("ask", "ask a question"), ("export", "write an edited model folder")):
        s = sub.add_parser(name, help=text)
        s.add_argument("--model", default=os.environ.get("FACTEDIT_MODEL", "Qwen/Qwen3-1.7B"), help="Hugging Face id or local folder")
        s.add_argument("--device", help="cuda or cpu (default: cuda if there is one)")
        s.add_argument("--data", default=DATA, help="folder with the reference text and questions")
        s.add_argument("--stats-tokens", type=int, default=20000, help="text used to learn how keys are distributed")
        s.add_argument("--guard-tokens", type=int, default=6144, help="text used to measure perplexity")
        if name in WRITERS:
            s.add_argument("--facts", required=True)
            s.add_argument("--out", required=True, help="patch file to write (.safetensors)")
            s.add_argument("--layer", type=int, help=f"layer to write to (default {WRITERS[name][1]})")
            s.add_argument("--certs", help="also write certificates for the Lean checker into this folder")
        if name == "test":
            s.add_argument("--facts", required=True)
            s.add_argument("--json", help="also save the scores to this file")
        if name in WRITERS or name == "test":
            s.add_argument("-n", type=int, default=0, help="use only the first N facts")
        if name in ("test", "ask", "export"):
            s.add_argument("--patch", required=True)
        if name == "ask":
            s.add_argument("question")
            s.add_argument("--raw", action="store_true", help="send the text as it is, without the question layout")
        if name == "export":
            s.add_argument("--out", required=True, help="folder to create")
    return p.parse_args()


def main():
    args = parse()
    started = time.time()
    model = Model(args.model, args.device)

    if args.command == "ask":
        prompt = args.question if args.raw else TAUGHT.format(q=args.question)
        print("without the patch:", model.answer([prompt])[0].strip().split("\n")[0])
        Patch.load(args.patch).attach(model)
        print("with the patch:   ", model.answer([prompt])[0].strip().split("\n")[0])
        return

    if args.command == "export":
        patch = Patch.load(args.patch)
        if patch.kind != "weights":
            raise SystemExit("A 'cells' patch adds neurons, which a standard model file cannot hold. Use it as a patch, or write the facts with 'edit' or 'batch'.")
        patch.attach(model)                            # for this kind, attaching really changes the matrix
        model.net.save_pretrained(args.out)
        model.tok.save_pretrained(args.out)
        print(f"wrote {args.out}")
        return

    facts = load_facts(args.facts, args.n)
    ref = Reference(model, args.data, args.stats_tokens, args.guard_tokens)
    if args.command in WRITERS:
        write, best_layer = WRITERS[args.command]
        patch, report = write(model, facts, ref, layer=best_layer if args.layer is None else args.layer, certs=args.certs, log=lambda m: print(m, flush=True))
        patch.save(args.out)
        print(f"{report['stored']} of {report['offered']} facts written to {args.out} ({os.path.getsize(args.out) / 1e6:.1f} MB) in {time.time() - started:.0f} s")
    else:
        patch = Patch.load(args.patch)

    controls = load_facts(os.path.join(args.data, "control_questions.json"))
    off = score(model, facts, controls, ref.guard_ids)
    patch = Patch.load(args.out if args.command in WRITERS else args.patch).attach(model)  # always from the file: that is what you will use
    on = score(model, facts, controls, ref.guard_ids)
    patch.detach()
    print_scores(off, on)
    if getattr(args, "json", None):
        with open(args.json, "w") as f:
            json.dump(dict(patch_off=off, patch_on=on), f, indent=1)


if __name__ == "__main__":
    main()
