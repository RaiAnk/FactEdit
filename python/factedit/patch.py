"""
Patch: the edit itself, as a small file you can switch on, switch off, share and inspect.

What is in it
    For every fact two vectors: `b` (mlp_width numbers: recognises the fact's key) and
    `a` (hidden numbers: what to add when it is recognised). About 33 KB per fact for Qwen3-1.7B.

How it is used: two kinds
    "weights"   W becomes W + sum(a_j b_j^T). The layer's own matrix really changes.
    "cells"     W stays as it is. Next to it sit N extra neurons; neuron j reads c = b_j . k and adds
                a_j only if c is above a threshold, so a fact is silent unless its own key shows up.

The file is a plain .safetensors, and the Rust version reads and writes the same one.

Example
    patch = Patch.load("facts.safetensors")
    patch.attach(model); model.answer([...])   # knows the facts
    patch.detach();      model.answer([...])   # original model again, bit for bit
"""

import json
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

FORMAT = "factedit-1"


def gate(c, theta, beta):
    """1 at c = 1, practically 0 below theta. Smooth, so a near miss is faded instead of cut."""
    at_one = F.silu(torch.tensor(beta * (1 - theta))).item()
    return F.silu(beta * (c - theta)) * c / at_one


@dataclass
class Patch:
    kind: str                                          # "weights" or "cells"
    layer: int
    a: torch.Tensor                                    # [facts, hidden]
    b: torch.Tensor                                    # [facts, mlp_width]
    facts: list = field(default_factory=list)          # [{"prompt", "answer"}], one per row
    model: str = ""                                    # which model it was made for (a note, not enforced)
    theta: float = 0.5                                 # cells only: firing threshold
    beta: float = 20.0                                 # cells only: how sharp the threshold is

    def __post_init__(self):
        self._undo = None

    def __len__(self):
        return self.b.shape[0]

    def attach(self, model):
        """Switch the patch on."""
        self.detach()
        proj = model.down_proj(self.layer)
        hidden, width = proj.weight.shape
        if self.a.shape[1] != hidden or self.b.shape[1] != width:
            raise ValueError(f"patch is for a {self.a.shape[1]} x {self.b.shape[1]} layer, this model has {hidden} x {width}")
        a, b = self.a.to(model.device).float(), self.b.to(model.device).float()

        if self.kind == "weights":
            original = proj.weight.data.clone()
            proj.weight.data = (original.float() + a.T @ b).to(original.dtype)  # always from the original: rounding never piles up

            def undo():
                proj.weight.data = original
        else:
            def hook(_module, inputs, output):
                fired = gate(inputs[0].float() @ b.T, self.theta, self.beta)    # [batch, tokens, facts]
                return output + (fired @ a).to(output.dtype)

            undo = proj.register_forward_hook(hook).remove
        self._undo = undo
        return self

    def detach(self):
        """Switch it off and leave the model exactly as it was."""
        if self._undo:
            self._undo()
            self._undo = None

    def save(self, path):
        info = dict(kind=self.kind, layer=self.layer, theta=self.theta, beta=self.beta, model=self.model, facts=self.facts)
        tensors = {"a": self.a.detach().cpu().float().contiguous(), "b": self.b.detach().cpu().float().contiguous()}
        save_file(tensors, path, metadata={"format": FORMAT, "info": json.dumps(info)})

    @staticmethod
    def load(path):
        with safe_open(path, framework="pt") as f:
            meta = f.metadata() or {}
            if meta.get("format") != FORMAT:
                raise ValueError(f"{path} is not a factedit patch")
            return Patch(a=f.get_tensor("a"), b=f.get_tensor("b"), **json.loads(meta["info"]))
