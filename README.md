# factedit

Ask Qwen3-1.7B who was the MVP of Super Bowl 50 and it says Tom Brady. It was Von Miller.

This repo writes the right answer into the model. No training run, no retrieval: you give it a JSON file of facts and get
back a small patch you can switch on and off. Python and Rust versions, same commands, same patch file.



<p align="center">
  <a href="https://youtu.be/EZQ_XWX-znM">
    <img src="https://img.youtube.com/vi/EZQ_XWX-znM/maxresdefault.jpg" alt="Watch the video" width="600">
  </a>
</p>




## Python

```
pip install -e python
factedit cells --facts data/superbowl50.json --out superbowl.safetensors
factedit ask   --patch superbowl.safetensors "Who was the Super Bowl 50 MVP?"
```

## Rust

Qwen3 only, no PyTorch needed. `--features cuda` needs the CUDA toolkit; on Windows build from the "x64 Native Tools" prompt.

```
hf download Qwen/Qwen3-1.7B --local-dir Qwen3-1.7B
cargo build --release --features cuda --manifest-path rust/Cargo.toml
rust/target/release/factedit edit --model Qwen3-1.7B --facts data/corrections.json -n 20 --out fix.safetensors
```

## Commands

| | |
|---|---|
| `edit` | one small weight change per fact; good for a handful |
| `batch` | many facts in one weight change; good for about 50 |
| `cells` | one added neuron per fact, weights untouched; use this for more |
| `test` | score a patch, off and on |
| `ask` | ask a question, without and with the patch |
| `export` | save a normal model folder (`edit` and `batch` patches only) |

## Your own facts

```json
[{"q": "Who won Super Bowl 50?", "a": "Denver Broncos"}]
```

## How it works

In each layer, one matrix `W` acts like a lookup table: key in, value out. We take the key `k` of the question, find the
value `v` that gives the right answer, and change `W` so that `k` returns `v`:

```
W_new = W + a bᵀ        a = v − W k        b = C⁻¹k / (k · C⁻¹k)
```

This is the ROME update (Meng et al. 2022). Many facts in one `W` push each other out, so `cells` gives each fact its own
neuron instead. The algebra is proved in [lean/](lean/README.md), and `--certs` saves files that Lean can check.

## Results

Qwen3-1.7B, perplexity on text the solver never saw:

| Facts | In `W`: answered | perplexity | Cells: answered | perplexity |
|---|---|---|---|---|
| 50 | 45 | +1 to +2 % | 47 | no change |
| 200 | 133 | +9 to +19 % | 190 | no change |
| 1,051 | 60 | +126 to +165 % | 1,002 | no change |

## Limits

- Ask for a fact in very different words and the model usually misses it.
- Some things it knew before get lost: with 1,051 cells, 29 of 38 control questions are still right, against about 36 with few.
- Only measured on Qwen3-1.7B.
- Not yet run on the real model: `cells`, `test`, `export` in Rust; `ask`, `export` in Python.

Citation
Rai, A. (2026). Writing Facts into a Frozen Language Model: Capacity, Side Effects and Checkable Edits. Zenodo. https://doi.org/10.5281/zenodo.25341208


