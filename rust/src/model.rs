//! Qwen3, forwards and backwards, small enough to read in one sitting.
//!
//! Where a fact lives: every layer ends in an MLP whose last step is one matrix W (`down_proj`).
//!
//!     hidden -> (gate, up) -> k  ->  W k  -> added back to the hidden state
//!                             key    value
//!
//! Why the backward pass is written by hand: to find a value we only need the gradient of ONE vector in one
//! layer. A general autograd would also compute and store a gradient for all the weights, several gigabytes of
//! numbers nobody reads. Here each layer keeps the few tensors it needs and sends the gradient down, nothing else.
//!
//! Everything works on one sequence at a time: hidden states are [tokens, hidden].

use crate::patch::{Kind, Patch};
use anyhow::{bail, Context, Result};
use candle_core::{safetensors::MmapedSafetensors, DType, Device, IndexOp, Tensor, D};
use serde_json::Value;
use std::path::{Path, PathBuf};
use tokenizers::Tokenizer;

struct Layer {
    norm_in: Tensor,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    o: Tensor,
    norm_q: Tensor,
    norm_k: Tensor,
    norm_mlp: Tensor,
    gate: Tensor,
    up: Tensor,
    down: Tensor,        // W: [hidden, mlp_width]
}

/// Positions and the "no looking ahead" mask. They depend only on the length, so all layers share them.
struct Frame {
    cos: Tensor,
    sin: Tensor,
    mask: Tensor,
}

/// What a layer must remember from the forward pass to run backwards.
pub struct Trace {
    x: Tensor,
    q0: Tensor,
    k0: Tensor,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    p: Tensor,
    h: Tensor,
    g: Tensor,
    u: Tensor,
}

/// A prompt, ready to have one token's MLP output pushed. See `Model::prepare`.
pub struct Pushed {
    layer: usize,
    at: usize,
    pub original: Tensor,    // W k at the pushed token: what the layer says now
    sum: Tensor,             // the layer's output without the push
    one: Tensor,             // 1 at the pushed token, 0 elsewhere
    frame: Frame,
}

pub struct Model {
    pub dir: PathBuf,
    pub device: Device,
    pub hidden: usize,
    pub width: usize,                    // of the MLP, the length of a key
    tok: Tokenizer,
    stop: Vec<u32>,                      // tokens that end an answer
    embed: Tensor,
    head: Tensor,
    norm: Tensor,
    layers: Vec<Layer>,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    eps: f64,
    theta: f64,
    cells: Option<Patch>,                // an attached "cells" patch
    original: Option<(usize, Tensor)>,   // the matrix a "weights" patch replaced
}

// ---- small pieces of maths ----

fn rms(x: &Tensor, w: &Tensor, eps: f64) -> Result<Tensor> {
    let size = (x.sqr()?.mean_keepdim(D::Minus1)? + eps)?.sqrt()?;
    Ok(x.broadcast_div(&size)?.broadcast_mul(w)?)
}

fn rms_back(x: &Tensor, w: &Tensor, eps: f64, g: &Tensor) -> Result<Tensor> {
    let size = (x.sqr()?.mean_keepdim(D::Minus1)? + eps)?.sqrt()?;
    let gw = g.broadcast_mul(w)?.broadcast_div(&size)?;                                 // straight through the scaling
    let along = (&gw * x)?.mean_keepdim(D::Minus1)?.broadcast_div(&size.sqr()?)?;       // minus the part that only changes the length
    Ok((gw - x.broadcast_mul(&along)?)?)
}

fn sigmoid(x: &Tensor) -> Result<Tensor> {
    Ok((x.neg()?.exp()? + 1.0)?.recip()?)
}

fn softmax(x: &Tensor) -> Result<Tensor> {
    let e = x.broadcast_sub(&x.max_keepdim(D::Minus1)?)?.exp()?;
    Ok(e.broadcast_div(&e.sum_keepdim(D::Minus1)?)?)
}

pub fn log_softmax(x: &Tensor) -> Result<Tensor> {
    let x = x.broadcast_sub(&x.max_keepdim(D::Minus1)?)?;
    Ok(x.broadcast_sub(&x.exp()?.sum_keepdim(D::Minus1)?.log()?)?)
}

fn read_json(path: &Path) -> Result<Value> {
    Ok(serde_json::from_str(&std::fs::read_to_string(path)?)?)
}

impl Model {
    /// `dir` is a downloaded Hugging Face folder (config.json, tokenizer.json, *.safetensors).
    pub fn load(dir: &str, device: Device, dtype: DType) -> Result<Self> {
        let path = Path::new(dir);
        let c = read_json(&path.join("config.json")).with_context(|| format!("no readable config.json in {dir}; download the model first, see the README"))?;
        let kind = c["model_type"].as_str().unwrap_or("?");
        if kind != "qwen3" {
            bail!("{dir} is a '{kind}' model; the Rust version runs Qwen3 only (the Python version takes others)");
        }
        let int = |name: &str| c[name].as_u64().map(|x| x as usize).with_context(|| format!("config.json: {name}"));
        let theta = c["rope_theta"].as_f64().or(c["rope_parameters"]["rope_theta"].as_f64()).context("config.json: rope_theta")?;   // newer files nest it
        let (hidden, heads) = (int("hidden_size")?, int("num_attention_heads")?);
        let generation = read_json(&path.join("generation_config.json")).unwrap_or_default();
        let ends = if generation["eos_token_id"].is_null() { &c["eos_token_id"] } else { &generation["eos_token_id"] };
        let stop = ends.as_array().cloned().unwrap_or(vec![ends.clone()]).iter().filter_map(|x| x.as_u64()).map(|x| x as u32).collect();

        let mut files: Vec<PathBuf> = std::fs::read_dir(path)?.filter_map(|f| Some(f.ok()?.path())).filter(|p| p.extension().is_some_and(|e| e == "safetensors")).collect();
        files.sort();
        // SAFETY: the files are only read, and nobody edits model weights while we run.
        let st = unsafe { MmapedSafetensors::multi(&files)? };
        let get = |name: &str| -> Result<Tensor> { Ok(st.load(name, &device).with_context(|| format!("weights: {name}"))?.to_dtype(dtype)?) };
        let small = |name: &str| -> Result<Tensor> { Ok(get(name)?.to_dtype(DType::F32)?) };       // norms in f32: tiny, and worth the precision
        let mut layers = vec![];
        for i in 0..int("num_hidden_layers")? {
            let n = |s: &str| format!("model.layers.{i}.{s}.weight");
            layers.push(Layer {
                norm_in: small(&n("input_layernorm"))?,
                q: get(&n("self_attn.q_proj"))?,
                k: get(&n("self_attn.k_proj"))?,
                v: get(&n("self_attn.v_proj"))?,
                o: get(&n("self_attn.o_proj"))?,
                norm_q: small(&n("self_attn.q_norm"))?,
                norm_k: small(&n("self_attn.k_norm"))?,
                norm_mlp: small(&n("post_attention_layernorm"))?,
                gate: get(&n("mlp.gate_proj"))?,
                up: get(&n("mlp.up_proj"))?,
                down: get(&n("mlp.down_proj"))?,
            });
        }
        let embed = get("model.embed_tokens.weight")?;
        let head = if c["tie_word_embeddings"].as_bool().unwrap_or(false) { embed.clone() } else { get("lm_head.weight")? };
        Ok(Self {
            tok: Tokenizer::from_file(path.join("tokenizer.json")).map_err(|e| anyhow::anyhow!("tokenizer.json: {e}"))?,
            stop,
            dir: path.to_path_buf(),
            hidden,
            width: int("intermediate_size")?,
            heads,
            kv_heads: int("num_key_value_heads")?,
            head_dim: int("head_dim").unwrap_or(hidden / heads),
            eps: c["rms_norm_eps"].as_f64().unwrap_or(1e-6),
            theta,
            norm: small("model.norm.weight")?,
            embed,
            head,
            layers,
            cells: None,
            original: None,
            device,
        })
    }

    pub fn depth(&self) -> usize {
        self.layers.len()
    }

    // ---- text ----

    pub fn ids(&self, text: &str) -> Result<Vec<u32>> {
        Ok(self.tok.encode(text, false).map_err(|e| anyhow::anyhow!("tokenizer: {e}"))?.get_ids().to_vec())
    }

    /// Index of the token where `phrase` ends in `text`; the last token if the phrase is not there.
    pub fn last_token_of(&self, text: &str, phrase: &str) -> Result<usize> {
        let upto = if phrase.is_empty() { text } else { text.find(phrase).map_or(text, |at| &text[..at + phrase.len()]) };
        Ok(self.ids(upto)?.len() - 1)
    }

    // ---- one layer, forwards ----

    /// x W^T in the model's number format, the result in f32.
    fn lin(&self, x: &Tensor, w: &Tensor) -> Result<Tensor> {
        Ok(x.to_dtype(w.dtype())?.matmul(&w.t()?)?.to_dtype(DType::F32)?)
    }

    /// g W: the gradient of `lin` with respect to x.
    fn lin_back(&self, g: &Tensor, w: &Tensor) -> Result<Tensor> {
        Ok(g.to_dtype(w.dtype())?.matmul(w)?.to_dtype(DType::F32)?)
    }

    fn split(&self, x: &Tensor, heads: usize) -> Result<Tensor> {
        Ok(x.reshape((x.dim(0)?, heads, self.head_dim))?.transpose(0, 1)?.contiguous()?)            // [heads, tokens, head_dim]
    }

    fn join(&self, x: &Tensor) -> Result<Tensor> {
        let (h, t, d) = x.dims3()?;
        Ok(x.transpose(0, 1)?.contiguous()?.reshape((t, h * d))?)
    }

    fn frame(&self, t: usize) -> Result<Frame> {
        let half = self.head_dim / 2;
        let turn = |p: usize, i: usize| (p as f64 / self.theta.powf(i as f64 / half as f64)) as f32;
        let angle: Vec<f32> = (0..t * half).map(|n| turn(n / half, n % half)).collect();
        let angle = Tensor::from_vec(angle, (1, t, half), &self.device)?;
        let mask: Vec<f32> = (0..t * t).map(|n| if n % t <= n / t { 0.0 } else { -1e9 }).collect();
        Ok(Frame { cos: angle.cos()?, sin: angle.sin()?, mask: Tensor::from_vec(mask, (1, t, t), &self.device)? })
    }

    /// Rotary positions. `sign` = -1 turns back, which is also the gradient.
    fn rotate(&self, x: &Tensor, f: &Frame, sign: f64) -> Result<Tensor> {
        let half = self.head_dim / 2;
        let (a, b) = (x.narrow(2, 0, half)?, x.narrow(2, half, half)?);
        let s = (&f.sin * sign)?;
        let left = (a.broadcast_mul(&f.cos)? - b.broadcast_mul(&s)?)?;
        let right = (b.broadcast_mul(&f.cos)? + a.broadcast_mul(&s)?)?;
        Ok(Tensor::cat(&[left, right], 2)?)
    }

    /// Several query heads share one key/value head: copy it for each of them.
    fn repeat(&self, x: &Tensor) -> Result<Tensor> {
        let (kv, t, d) = x.dims3()?;
        let n = self.heads / self.kv_heads;
        Ok(x.unsqueeze(1)?.expand((kv, n, t, d))?.contiguous()?.reshape((kv * n, t, d))?)
    }

    fn repeat_back(&self, g: &Tensor) -> Result<Tensor> {
        let (_, t, d) = g.dims3()?;
        Ok(g.contiguous()?.reshape((self.kv_heads, self.heads / self.kv_heads, t, d))?.sum(1)?)
    }

    /// Attention, and the two MLP inputs. The layer's output is `h + value(key)`.
    fn half_layer(&self, l: &Layer, x: &Tensor, f: &Frame) -> Result<Trace> {
        let a = rms(x, &l.norm_in, self.eps)?;
        let q0 = self.split(&self.lin(&a, &l.q)?, self.heads)?;
        let k0 = self.split(&self.lin(&a, &l.k)?, self.kv_heads)?;
        let q = self.rotate(&rms(&q0, &l.norm_q, self.eps)?, f, 1.0)?;
        let k = self.repeat(&self.rotate(&rms(&k0, &l.norm_k, self.eps)?, f, 1.0)?)?;
        let v = self.repeat(&self.split(&self.lin(&a, &l.v)?, self.kv_heads)?)?;
        let score = (q.matmul(&k.transpose(1, 2)?)? / (self.head_dim as f64).sqrt())?;
        let p = softmax(&score.broadcast_add(&f.mask)?)?;
        let h = (x + self.lin(&self.join(&p.matmul(&v)?)?, &l.o)?)?;
        let b = rms(&h, &l.norm_mlp, self.eps)?;
        let (g, u) = (self.lin(&b, &l.gate)?, self.lin(&b, &l.up)?);
        Ok(Trace { x: x.clone(), q0, k0, q, k, v, p, h, g, u })
    }

    fn key(t: &Trace) -> Result<Tensor> {
        Ok((t.g.silu()? * &t.u)?)
    }

    /// What the MLP of `layer` adds for these keys, cells included.
    fn value(&self, layer: usize, key: &Tensor) -> Result<Tensor> {
        let out = self.lin(key, &self.layers[layer].down)?;
        match &self.cells {
            Some(c) if c.layer == layer => Ok((out + c.cells_output(key)?)?),
            _ => Ok(out),
        }
    }

    // ---- one layer, backwards ----

    /// Gradient at the layer's output -> gradient at its input.
    fn layer_back(&self, l: &Layer, t: &Trace, f: &Frame, g_out: &Tensor) -> Result<Tensor> {
        // MLP: out = h + W (silu(g) * u)
        let gk = self.lin_back(g_out, &l.down)?;
        let s = sigmoid(&t.g)?;
        let slope = (&s * (((s.neg()? + 1.0)? * &t.g)? + 1.0)?)?;                        // derivative of silu
        let gg = ((&gk * &t.u)? * slope)?;
        let gu = (&gk * t.g.silu()?)?;
        let gb = (self.lin_back(&gg, &l.gate)? + self.lin_back(&gu, &l.up)?)?;
        let gh = (g_out + rms_back(&t.h, &l.norm_mlp, self.eps, &gb)?)?;

        // Attention: h = x + O (softmax(q k^T) v)
        let go = self.split(&self.lin_back(&gh, &l.o)?, self.heads)?;
        let gp = go.matmul(&t.v.transpose(1, 2)?)?;
        let gv = self.repeat_back(&t.p.transpose(1, 2)?.contiguous()?.matmul(&go)?)?;
        let mean = (&gp * &t.p)?.sum_keepdim(D::Minus1)?;
        let gs = ((&t.p * gp.broadcast_sub(&mean)?)? / (self.head_dim as f64).sqrt())?;
        let gq = rms_back(&t.q0, &l.norm_q, self.eps, &self.rotate(&gs.matmul(&t.k)?, f, -1.0)?)?;
        let gk = self.repeat_back(&gs.transpose(1, 2)?.contiguous()?.matmul(&t.q)?)?;
        let gk = rms_back(&t.k0, &l.norm_k, self.eps, &self.rotate(&gk, f, -1.0)?)?;
        let ga = (self.lin_back(&self.join(&gq)?, &l.q)? + self.lin_back(&self.join(&gk)?, &l.k)?)?;
        let ga = (ga + self.lin_back(&self.join(&gv)?, &l.v)?)?;
        Ok((gh + rms_back(&t.x, &l.norm_in, self.eps, &ga)?)?)
    }

    // ---- the whole model ----

    fn embed(&self, ids: &[u32]) -> Result<Tensor> {
        Ok(self.embed.index_select(&Tensor::new(ids, &self.device)?, 0)?.to_dtype(DType::F32)?)
    }

    /// Layers 0 .. `upto` (not included).
    fn run(&self, ids: &[u32], upto: usize, f: &Frame) -> Result<Tensor> {
        let mut x = self.embed(ids)?;
        for i in 0..upto {
            let t = self.half_layer(&self.layers[i], &x, f)?;
            x = (&t.h + self.value(i, &Self::key(&t)?)?)?;
        }
        Ok(x)
    }

    /// Logits of rows of the last layer's output.
    fn logits(&self, x: &Tensor) -> Result<Tensor> {
        self.lin(&rms(x, &self.norm, self.eps)?, &self.head)
    }

    /// Keys of every token at one layer. The later layers are never run. [tokens, mlp_width]
    pub fn keys_of(&self, layer: usize, ids: &[u32]) -> Result<Tensor> {
        let f = self.frame(ids.len())?;
        Self::key(&self.half_layer(&self.layers[layer], &self.run(ids, layer, &f)?, &f)?)
    }

    /// The key at one token of each text. [texts, mlp_width]
    pub fn keys(&self, layer: usize, spots: &[(String, usize)]) -> Result<Tensor> {
        let rows = spots.iter().map(|(text, at)| Ok(self.keys_of(layer, &self.ids(text)?)?.i(*at)?)).collect::<Result<Vec<_>>>()?;
        Ok(Tensor::stack(&rows, 0)?)
    }

    /// W k for keys [n, mlp_width], in f32.
    pub fn plain_value(&self, layer: usize, keys: &Tensor) -> Result<Tensor> {
        Ok(keys.matmul(&self.layers[layer].down.to_dtype(DType::F32)?.t()?)?)
    }

    /// Greedy continuation.
    pub fn answer(&self, prompt: &str, new_tokens: usize) -> Result<String> {
        let mut ids = self.ids(prompt)?;
        let start = ids.len();
        for _ in 0..new_tokens {
            let x = self.run(&ids, self.depth(), &self.frame(ids.len())?)?;
            let next = self.logits(&x.narrow(0, ids.len() - 1, 1)?)?.i(0)?.argmax(0)?.to_scalar::<u32>()?;
            if self.stop.contains(&next) {
                break;
            }
            ids.push(next);
        }
        self.tok.decode(&ids[start..], true).map_err(|e| anyhow::anyhow!("tokenizer: {e}"))
    }

    /// How surprised the model is by ordinary text. If an edit hurts the language, this goes up.
    pub fn perplexity(&self, ids: &[u32]) -> Result<f64> {
        let (mut loss, mut count) = (0f64, 0usize);
        for at in (0..ids.len() - 1).step_by(1024) {
            let piece = &ids[at..(at + 1025).min(ids.len())];
            let n = piece.len() - 1;
            let x = self.run(&piece[..n], self.depth(), &self.frame(n)?)?;
            for s in (0..n).step_by(128) {                                                       // the vocabulary is large: 128 rows at a time
                let rows = 128.min(n - s);
                let next = Tensor::new(&piece[s + 1..s + 1 + rows], &self.device)?.unsqueeze(1)?;
                loss -= log_softmax(&self.logits(&x.narrow(0, s, rows)?)?)?.gather(&next, 1)?.sum_all()?.to_scalar::<f32>()? as f64;
            }
            count += n;
        }
        Ok((loss / count as f64).exp())
    }

    // ---- finding a value: push one token's output and see what comes out ----

    /// Everything up to the pushed layer is the same in every step, so it is computed once.
    pub fn prepare(&self, layer: usize, ids: &[u32], at: usize) -> Result<Pushed> {
        let frame = self.frame(ids.len())?;
        let t = self.half_layer(&self.layers[layer], &self.run(ids, layer, &frame)?, &frame)?;
        let out = self.value(layer, &Self::key(&t)?)?;
        let mut one = vec![0f32; ids.len()];
        one[at] = 1.0;
        Ok(Pushed { layer, at, original: out.i(at)?, sum: (&t.h + &out)?, one: Tensor::from_vec(one, (ids.len(), 1), &self.device)?, frame })
    }

    /// Logits at `rows` when `delta` is added at the pushed token, and the hidden states they came from.
    /// `keep` collects what the way back needs.
    pub fn push(&self, p: &Pushed, delta: &Tensor, rows: &Tensor, keep: &mut Vec<Trace>) -> Result<(Tensor, Tensor)> {
        let mut x = (&p.sum + p.one.matmul(&delta.unsqueeze(0)?)?)?;
        for i in p.layer + 1..self.depth() {
            let t = self.half_layer(&self.layers[i], &x, &p.frame)?;
            x = (&t.h + self.value(i, &Self::key(&t)?)?)?;
            keep.push(t);
        }
        let last = x.index_select(rows, 0)?;
        Ok((self.logits(&last)?, last))
    }

    /// Gradient with respect to `delta`, given the gradient at the logits.
    pub fn push_back(&self, p: &Pushed, last: &Tensor, rows: &Tensor, g_logits: &Tensor, keep: &[Trace]) -> Result<Tensor> {
        let g = rms_back(last, &self.norm, self.eps, &self.lin_back(g_logits, &self.head)?)?;
        let mut g = p.sum.zeros_like()?.index_add(rows, &g, 0)?;
        for (i, t) in keep.iter().enumerate().rev() {
            g = self.layer_back(&self.layers[p.layer + 1 + i], t, &p.frame, &g)?;
        }
        Ok(g.i(p.at)?)
    }

    // ---- patches ----

    /// Switch a patch on. One at a time: attaching a second one replaces the first.
    pub fn attach(&mut self, patch: &Patch) -> Result<()> {
        self.detach();
        let (hidden, width) = (patch.a.dim(1)?, patch.b.dim(1)?);
        if patch.layer >= self.depth() || hidden != self.hidden || width != self.width {
            bail!("this patch is for layer {} of a {hidden} x {width} model; this one has {} layers of {} x {}", patch.layer, self.depth(), self.hidden, self.width);
        }
        match patch.kind {
            Kind::Cells => self.cells = Some(patch.clone()),
            Kind::Weights => {
                let w = &self.layers[patch.layer].down;
                let new = (w.to_dtype(DType::F32)? + patch.a.t()?.matmul(&patch.b)?)?.to_dtype(w.dtype())?;   // always from the original: rounding never piles up
                let old = std::mem::replace(&mut self.layers[patch.layer].down, new);
                self.original = Some((patch.layer, old));
            }
        }
        Ok(())
    }

    /// Switch it off and leave the model exactly as it was.
    pub fn detach(&mut self) {
        self.cells = None;
        if let Some((layer, w)) = self.original.take() {
            self.layers[layer].down = w;
        }
    }

    /// A copy of the model folder with the current W of `layer` in place of the original.
    pub fn export(&self, layer: usize, out: &str) -> Result<()> {
        let name = format!("model.layers.{layer}.mlp.down_proj.weight");
        std::fs::create_dir_all(out)?;
        if std::fs::canonicalize(out)? == std::fs::canonicalize(&self.dir)? {
            bail!("--out is the model's own folder; choose another one, the original must stay as it is");
        }
        let mut written = false;
        for f in std::fs::read_dir(&self.dir)? {
            let from = f?.path();
            let ext = from.extension().and_then(|e| e.to_str()).unwrap_or("");
            if from.is_file() && matches!(ext, "json" | "txt" | "safetensors" | "jinja" | "model") {
                let to = Path::new(out).join(from.file_name().unwrap());
                std::fs::copy(&from, &to).with_context(|| format!("copying {}", from.display()))?;
                if ext == "safetensors" {
                    written |= self.overwrite(&to, &name, layer)?;
                }
            }
        }
        if !written {
            bail!("{name} was not found in the model files");
        }
        Ok(())
    }

    /// Replaces one tensor's bytes inside a safetensors file, if it is there. Shape and number format stay the same.
    fn overwrite(&self, file: &Path, name: &str, layer: usize) -> Result<bool> {
        use std::io::{Read, Seek, SeekFrom, Write};
        let mut f = std::fs::OpenOptions::new().read(true).write(true).open(file)?;
        let mut len = [0u8; 8];                                           // the file starts with the length of its JSON header
        f.read_exact(&mut len)?;
        let mut head = vec![0u8; u64::from_le_bytes(len) as usize];
        f.read_exact(&mut head)?;
        let head: Value = serde_json::from_slice(&head)?;
        let Some(entry) = head.get(name) else { return Ok(false) };
        let w = self.layers[layer].down.to_device(&Device::Cpu)?.flatten_all()?;
        let bytes: Vec<u8> = match entry["dtype"].as_str() {
            Some("BF16") => w.to_dtype(DType::BF16)?.to_vec1::<half::bf16>()?.iter().flat_map(|x| x.to_le_bytes()).collect(),
            Some("F16") => w.to_dtype(DType::F16)?.to_vec1::<half::f16>()?.iter().flat_map(|x| x.to_le_bytes()).collect(),
            Some("F32") => w.to_dtype(DType::F32)?.to_vec1::<f32>()?.iter().flat_map(|x| x.to_le_bytes()).collect(),
            other => bail!("{}: cannot write number format {other:?}", file.display()),
        };
        let at = |i: usize| entry["data_offsets"][i].as_u64().context("safetensors header");
        if at(1)? - at(0)? != bytes.len() as u64 {
            bail!("{}: {name} has an unexpected size", file.display());
        }
        f.seek(SeekFrom::Start(8 + u64::from_le_bytes(len) + at(0)?))?;
        f.write_all(&bytes)?;
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A tiny random model: enough to check the hand-written gradient against finite differences.
    fn tiny() -> Model {
        let dev = Device::Cpu;
        let r = |a: usize, b: usize| Tensor::randn(0f32, 0.3, (a, b), &dev).unwrap();
        let ones = |n: usize| Tensor::ones(n, DType::F32, &dev).unwrap();
        let (d, w, hd) = (16, 32, 4);
        let layer = || Layer { norm_in: ones(d), q: r(16, d), k: r(8, d), v: r(8, d), o: r(d, 16), norm_q: ones(hd), norm_k: ones(hd), norm_mlp: ones(d), gate: r(w, d), up: r(w, d), down: r(d, w) };
        let embed = r(20, d);
        Model {
            dir: PathBuf::new(),
            device: Device::Cpu,
            hidden: d,
            width: w,
            tok: Tokenizer::new(tokenizers::models::bpe::BPE::default()),
            stop: vec![],
            head: embed.clone(),
            embed,
            norm: ones(d),
            layers: (0..3).map(|_| layer()).collect(),
            heads: 4,
            kv_heads: 2,
            head_dim: hd,
            eps: 1e-6,
            theta: 10000.0,
            cells: None,
            original: None,
        }
    }

    #[test]
    fn hand_written_gradient_matches_finite_differences() {
        let m = tiny();
        let p = m.prepare(0, &[3, 7, 11, 5, 2], 2).unwrap();
        let rows = Tensor::new(&[3u32, 4], &m.device).unwrap();
        let loss = |d: &[f32]| -> f64 {
            let d = Tensor::new(d, &m.device).unwrap();
            let (lg, _) = m.push(&p, &d, &rows, &mut vec![]).unwrap();
            -log_softmax(&lg).unwrap().narrow(1, 9, 1).unwrap().sum_all().unwrap().to_scalar::<f32>().unwrap() as f64
        };
        let d0: Vec<f32> = (0..16).map(|i| 0.1 * (i as f32).sin()).collect();
        let mut keep = vec![];
        let (lg, last) = m.push(&p, &Tensor::new(&d0[..], &m.device).unwrap(), &rows, &mut keep).unwrap();
        let mut right = vec![0f32; 40];        // token 9 is the wanted one in both rows
        right[9] = 1.0;
        right[29] = 1.0;
        let g_lg = (softmax(&lg).unwrap() - Tensor::from_vec(right, (2, 20), &m.device).unwrap()).unwrap();
        let g = m.push_back(&p, &last, &rows, &g_lg, &keep).unwrap().to_vec1::<f32>().unwrap();
        for i in 0..16 {
            let (mut a, mut b) = (d0.clone(), d0.clone());
            a[i] += 1e-2;
            b[i] -= 1e-2;
            let slope = (loss(&a) - loss(&b)) / 2e-2;
            assert!((slope - g[i] as f64).abs() < 2e-3 + 0.02 * slope.abs(), "entry {i}: {slope} vs {}", g[i]);
        }
    }

    #[test]
    fn a_patch_serves_its_key_and_comes_off_cleanly() {
        let mut m = tiny();
        let k = Tensor::randn(0f32, 1.0, (1, 32), &m.device).unwrap();
        let before = m.value(1, &k).unwrap();
        let a = Tensor::randn(0f32, 1.0, (1, 16), &m.device).unwrap();
        let length2 = k.sqr().unwrap().sum_all().unwrap().to_scalar::<f32>().unwrap() as f64;
        let b = (&k / length2).unwrap();       // so that b . k = 1
        for kind in [Kind::Weights, Kind::Cells] {
            m.attach(&Patch::new(kind, 1, a.clone(), b.clone(), vec![], "tiny")).unwrap();
            let off = ((m.value(1, &k).unwrap() - &before).unwrap() - &a).unwrap();
            assert!(off.abs().unwrap().max_all().unwrap().to_scalar::<f32>().unwrap() < 1e-4, "{kind:?}");
            m.detach();
            assert_eq!(m.value(1, &k).unwrap().to_vec2::<f32>().unwrap(), before.to_vec2::<f32>().unwrap());
        }
    }
}
