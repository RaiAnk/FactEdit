# Checking an edit without trusting us

`RankOne.lean` does two things.

**It proves the algebra**, for matrices of any size, over exact fractions:

| Theorem | In words |
|---|---|
| `on_target` | if `b . k = 1`, the edited matrix returns exactly the new value for the key `k` |
| `collateral` | any other key `q` moves by `(b . q) a` and by nothing else |
| `retention`, `exact_retention` | after more edits, an old fact has moved by the sum of those terms; if they are zero it has not moved |
| `batch_on_target` | the same for many facts written together |
| `novelty` | why a key that is a mix of protected keys cannot be stored |
| `block_silent`, `block_address` | a cell below its threshold adds nothing; at its own key it adds exactly its value |

**It checks certificates**: the JSON files the tool writes with `--certs`.

    factedit edit --facts data/corrections.json -n 20 --out c.safetensors --certs certs
    lean --run lean/RankOne.lean certs 50

The last number is how far an unrelated key may move, as a multiple of its own output. You need Lean 4
(tested with 4.36.0-rc2); no other library is used.

A certificate shows that the arithmetic of the edit is right. It cannot show that the recorded keys really came from
the model, or that the model now gives the right answer. `factedit test` measures the second.
