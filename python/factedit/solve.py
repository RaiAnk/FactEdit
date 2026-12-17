"""
The maths of a write. Three questions, three functions.

1. key_statistics   Which directions does ordinary text use?      C = average of k k^T over real text
2. find_values      What should the layer output for this fact?   v*, found by 20 steps of Adam
3. read_vectors     How do we recognise this key and no other?    b

One fact (the ROME update, Meng et al. 2022)
        b = C^-1 k / (k . C^-1 k)          a = v* - W k          W_new = W + a b^T
    Because b . k = 1:            W_new k  = W k + a  = v*       the fact is served
    For any other key q:          W_new q  = W q + (b . q) a     it moves only by the number b . q
    C^-1 is what keeps b . q small for ordinary text: directions that text uses a lot are avoided.

Many facts at once
    The b's are solved together so that b_i . k_j = 1 when i = j and 0 otherwise, and b . q = 0 for a
    list of protected keys (ordinary text, unrelated questions). One fact then cannot disturb another.

These identities are proved in ../lean/RankOne.lean.
"""

import torch
import torch.nn.functional as F


class KeyStatistics:
    """C = E[k k^T] plus a little damping, factorised once so that C^-1 x is cheap."""

    def __init__(self, model, layer, token_ids, damping=0.1):
        width = model.down_proj(layer).in_features
        c = torch.zeros(width, width, dtype=torch.float64, device=model.device)
        for k in model.text_keys(layer, token_ids):
            k = k.double()
            c += k.T @ k
        c /= len(token_ids)
        c.diagonal().add_(damping * c.diagonal().mean())  # makes it invertible; also caps how far we trust rare directions
        self.chol = torch.linalg.cholesky(c)

    def solve(self, x):
        """C^-1 x, x: [mlp_width, n]."""
        return torch.cholesky_solve(x, self.chol)


def one_read_vector(stats, key):
    """b for a single fact: b . key = 1, and as small as possible on ordinary text."""
    k = key.double().unsqueeze(1)
    u = stats.solve(k)
    return (u / (k.T @ u)).squeeze(1)


def read_vectors(stats, keys, protected, ridge=1e-3):
    """B [mlp_width, n] with B^T K = identity and B^T protected = 0. keys and protected are [n, mlp_width]."""
    q = torch.linalg.qr((protected / protected.norm(dim=1, keepdim=True)).T.double()).Q

    def off_protected(x):
        return x - q @ (q.T @ x)                       # remove everything that overlaps a protected key

    k = keys.T.double()
    pk = off_protected(k)
    gk = off_protected(stats.solve(pk))                # P C^-1 P K
    m = pk.T @ stats.solve(pk)                         # K^T P C^-1 P K: how much the facts overlap each other
    m.diagonal().add_(ridge * m.diagonal().mean())     # two near-identical keys would blow up the inverse
    return torch.linalg.solve(m, gk.T).T


def distinct(keys, protected, novelty=0.15):
    """
    Indices of the keys that can be stored. A key that is (almost) a mix of protected keys and earlier
    facts has no direction of its own left, so no b can recognise it alone. Example: the same question twice.
    """
    basis = torch.linalg.qr((protected / protected.norm(dim=1, keepdim=True)).T.double()).Q
    keep = []
    for i, k in enumerate(keys.double()):
        rest = k - basis @ (basis.T @ k)
        rest = rest - basis @ (basis.T @ rest)         # second pass: one is not accurate enough
        if rest.norm() / k.norm() >= novelty:
            keep.append(i)
            basis = torch.cat([basis, (rest / rest.norm()).unsqueeze(1)], dim=1)
    return keep


def find_values(model, layer, facts, batch=8, steps=20, lr=0.5, keep_subject=0.0625, size_penalty=0.5, max_size=4.0):
    """
    For each fact the value v* that makes the model say the answer.

    We add a vector `delta` to the layer's output at the subject's last token and adjust only that vector:
        loss = -log p(answer | prompt)                                  say the answer
             + keep_subject * KL("<subject> is a ..." before | after)   but do not forget what the subject is
             + size_penalty * (|delta| / |W k|)^2                       and do it with a small push
    Returns (values [n, hidden], loss on the answer before and after, per fact).
    """
    values, before, after = [], [], []
    for start in range(0, len(facts), batch):
        part = facts[start : start + batch]
        n = len(part)
        row = torch.arange(n, device=model.device)

        prompts = [model.ids(f.prompt) for f in part]
        answers = [model.ids(" " + f.answer.strip()) for f in part]
        ids, mask = model.pad_right([p + a[:-1] for p, a in zip(prompts, answers)])   # answer tokens are fed in, not guessed
        at = torch.tensor([model.last_token_of(f.prompt, f.subject) for f in part], device=model.device)

        # One flat list of (row, position, token to predict) over all facts of the batch.
        spots = [(i, len(p) - 1 + j, t) for i, (p, a) in enumerate(zip(prompts, answers)) for j, t in enumerate(a)]
        s_row, s_pos, s_tok = torch.tensor(spots, device=model.device).T

        anchors = [f"{f.subject} is a" if f.subject in f.prompt else f.prompt + " Note:" for f in part]
        a_ids, a_mask = model.pad_right([model.ids(t) for t in anchors])
        a_last = a_mask.sum(1) - 1
        a_at = torch.tensor([model.last_token_of(t, f.subject) for t, f in zip(anchors, part)], device=model.device)

        delta, where, seen = None, None, {}

        def push(_module, inputs, output):             # adds delta at one token of every row
            seen["k"] = inputs[0].detach()
            if delta is None:
                return output
            output = output.clone()
            output[row, where] = output[row, where] + delta.to(output.dtype)
            return output

        def log_probs(token_ids, token_mask, r, p):    # log-probabilities only where we need them
            h = model.net.model(input_ids=token_ids, attention_mask=token_mask, use_cache=False).last_hidden_state
            return torch.log_softmax(model.net.lm_head(h[r, p]).float(), dim=-1)

        proj = model.down_proj(layer)
        hook = proj.register_forward_hook(push)
        try:
            with torch.no_grad():
                log_probs(ids, mask, row, at)
                original = seen["k"][row, at].float() @ proj.weight.float().T         # W k: what the layer says now
                anchor_ref = log_probs(a_ids, a_mask, row, a_last)
            size = original.norm(dim=1)
            delta = torch.zeros_like(original, requires_grad=True)
            adam = torch.optim.Adam([delta], lr=lr)
            for step in range(steps):
                adam.zero_grad()
                where = at
                lp = log_probs(ids, mask, s_row, s_pos)[torch.arange(len(spots), device=model.device), s_tok]
                miss = torch.zeros(n, device=model.device).index_add(0, s_row, -lp)   # one number per fact
                where = a_at
                drift = F.kl_div(log_probs(a_ids, a_mask, row, a_last), anchor_ref, log_target=True, reduction="none").sum(-1)
                loss = miss + keep_subject * drift + size_penalty * (delta.norm(dim=1) / (size + 1e-6)) ** 2
                loss.sum().backward()                  # facts share no variable, so the sum trains each one separately
                adam.step()
                if step == 0:
                    first = miss.detach().clone()
                with torch.no_grad():                  # never push harder than max_size times the original output
                    delta *= (max_size * size / (delta.norm(dim=1) + 1e-9)).clamp(max=1.0).unsqueeze(1)
        finally:
            hook.remove()
        values.append(original + delta.detach())
        before += first.tolist()
        after += miss.detach().tolist()
    return torch.cat(values), before, after
