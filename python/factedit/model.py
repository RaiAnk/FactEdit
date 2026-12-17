"""
The model side: load it, look inside one layer, ask it things, measure its perplexity.

Where a fact lives
    Every transformer layer ends in an MLP whose last step is one matrix, `down_proj` (W below):

        hidden state -> (gate, up) -> k  ->  W k  -> added back to the hidden state
                                      ^      ^
                                      key    value

    Think of W as a lookup table: the key k says what the text is about at this token, the value
    W k is what the layer adds because of it. Teaching a fact means changing what one key returns.

Example
    model = Model("Qwen/Qwen3-1.7B")
    model.answer(["Question: Who was the Super Bowl 50 MVP?\nAnswer:"])  -> [" The Super Bowl 50 MVP was Tom Brady"]  (wrong: it was Von Miller)
    model.keys(14, ["The Eiffel Tower is in"], [4])                 -> tensor [1, 6144], the key at token 4
"""

import math

import torch
import torch.nn.functional as F


class _Enough(Exception):
    """Raised from a hook once we have the key we came for, so the later layers never run."""


class Model:
    def __init__(self, path, device=None, dtype=None):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if dtype is None:
            dtype = torch.float32 if self.device == "cpu" else torch.bfloat16  # bf16 is slow on most CPUs
        self.path = path
        self.tok = AutoTokenizer.from_pretrained(path)
        self.net = AutoModelForCausalLM.from_pretrained(path, dtype=dtype).to(self.device).eval()
        self.net.requires_grad_(False)                 # we never train it; gradients only flow to our own vectors
        self.pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id

    # ---- small helpers ----

    def ids(self, text):
        return self.tok(text, add_special_tokens=False)["input_ids"]

    def down_proj(self, layer):
        return self.net.model.layers[layer].mlp.down_proj  # W: [hidden, mlp_width]

    def pad_right(self, rows):
        """Pad with the filler AFTER the text: a causal model never looks ahead, so results do not change."""
        width = max(len(r) for r in rows)
        ids = torch.tensor([r + [self.pad] * (width - len(r)) for r in rows], device=self.device)
        mask = torch.tensor([[1] * len(r) + [0] * (width - len(r)) for r in rows], device=self.device)
        return ids, mask

    def last_token_of(self, text, phrase):
        """Index of the token where `phrase` ends in `text`; the last token if the phrase is not there."""
        at = text.find(phrase) if phrase else -1
        upto = text if at < 0 else text[: at + len(phrase)]
        return len(self.ids(upto)) - 1

    # ---- keys ----

    @torch.no_grad()
    def _keys_of_batch(self, layer, ids, mask):
        caught = {}

        def grab(_module, inputs, _output):
            caught["k"] = inputs[0].detach()
            raise _Enough                              # layers above this one cannot change the key

        hook = self.down_proj(layer).register_forward_hook(grab)
        try:
            self.net.model(input_ids=ids, attention_mask=mask, use_cache=False)
        except _Enough:
            pass
        finally:
            hook.remove()
        return caught["k"].float()                     # [batch, tokens, mlp_width]

    def keys(self, layer, texts, positions, batch=32):
        """The key at one token of each text. Returns [len(texts), mlp_width]."""
        out = []
        for i in range(0, len(texts), batch):
            ids, mask = self.pad_right([self.ids(t) for t in texts[i : i + batch]])
            k = self._keys_of_batch(layer, ids, mask)
            at = torch.tensor(positions[i : i + batch], device=self.device)
            out.append(k[torch.arange(len(at), device=self.device), at])
        return torch.cat(out)

    def text_keys(self, layer, token_ids, chunk=512):
        """Keys of running text, one chunk at a time (a generator: all of them together would not fit)."""
        for i in range(0, len(token_ids), chunk):
            ids, mask = self.pad_right([token_ids[i : i + chunk]])
            yield self._keys_of_batch(layer, ids, mask)[0]

    # ---- asking and measuring ----

    @torch.no_grad()
    def answer(self, prompts, new_tokens=10, batch=32):
        """Greedy continuation of each prompt."""
        out = []
        side, self.tok.padding_side = self.tok.padding_side, "left"  # generation continues from the right edge
        for i in range(0, len(prompts), batch):
            enc = self.tok(prompts[i : i + batch], add_special_tokens=False, return_tensors="pt", padding=True).to(self.device)
            gen = self.net.generate(**enc, max_new_tokens=new_tokens, do_sample=False, pad_token_id=self.pad)
            out += self.tok.batch_decode(gen[:, enc["input_ids"].shape[1] :], skip_special_tokens=True)
        self.tok.padding_side = side
        return out

    @torch.no_grad()
    def perplexity(self, token_ids, chunk=1024):
        """How surprised the model is by ordinary text. If an edit hurts the language, this goes up."""
        loss, count = 0.0, 0
        for i in range(0, len(token_ids) - 1, chunk):
            x = torch.tensor([token_ids[i : i + chunk + 1]], device=self.device)
            logits = self.net(input_ids=x[:, :-1], use_cache=False).logits[0].float()
            loss += F.cross_entropy(logits, x[0, 1:], reduction="sum").item()
            count += x.shape[1] - 1
        return math.exp(loss / count)
