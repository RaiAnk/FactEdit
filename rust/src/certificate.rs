//! Certificates: a JSON record of the numbers behind a write, so that somebody else can check it.
//!
//! Same files as the Python version, both read by ../../lean/RankOne.lean, which re-does the arithmetic with
//! exact fractions:
//!
//!     edit_000.json   one fact written alone: k, a, b, W k, v*, and how it touches every earlier fact
//!     batch_1.json    many facts written together: K, B, R and samples of the pairs that must be zero
//!
//!     lean --run lean/RankOne.lean certs 50        -> "20 certificates, 0 failed"

use crate::facts::Fact;
use anyhow::{Context, Result};
use candle_core::Tensor;
use serde_json::{json, Value};

fn short(t: &Tensor, digits: i32) -> Result<Vec<f64>> {
    let scale = 10f64.powi(digits);
    Ok(t.to_vec1::<f32>()?.iter().map(|x| (*x as f64 * scale).round() / scale).collect())
}

fn rows(t: &Tensor, digits: i32) -> Result<Vec<Vec<f64>>> {
    (0..t.dim(0)?).map(|i| short(&t.get(i)?, digits)).collect()
}

pub fn norm(t: &Tensor) -> Result<f64> {
    Ok(t.sqr()?.sum_all()?.to_scalar::<f32>()?.sqrt() as f64)
}

pub fn dot(a: &Tensor, b: &Tensor) -> Result<f64> {
    Ok((a * b)?.sum_all()?.to_scalar::<f32>()? as f64)
}

fn save(folder: &str, name: &str, record: &Value) -> Result<()> {
    std::fs::create_dir_all(folder)?;
    let path = std::path::Path::new(folder).join(name);
    std::fs::write(&path, serde_json::to_string(record)?).with_context(|| format!("cannot write {}", path.display()))
}

/// The vectors of one write. One row per fact, or plain vectors for a single fact.
pub struct Numbers<'a> {
    pub k: &'a Tensor,
    pub a: &'a Tensor,
    pub b: &'a Tensor,
    pub wk: &'a Tensor,
    pub v: &'a Tensor,
}

/// Perplexity before and after.
pub type Guard = (f64, f64);

/// `earlier`: (key, |a|) of the edits already in place. `untouched`: (name, key, |W key|).
pub fn write_edit(folder: &str, fact: &Fact, layer: usize, x: &Numbers, earlier: &[(Tensor, f64)], untouched: &[(String, Tensor, f64)], guard: Guard, tolerance: f64) -> Result<()> {
    let index = earlier.len();
    let prior = earlier.iter().enumerate().map(|(i, (key, size))| Ok(json!({"index": i, "bk": dot(x.b, key)?, "a_norm": size}))).collect::<Result<Vec<_>>>()?;       // drift it causes on older facts
    let protected = untouched.iter().map(|(name, key, size)| Ok(json!({"prompt": name, "k": short(key, 5)?, "bk": dot(x.b, key)?, "Wk_norm": size}))).collect::<Result<Vec<_>>>()?;
    save(folder, &format!("edit_{index:03}.json"), &json!({
        "index": index, "layer": layer, "prompt": fact.prompt, "subject": fact.subject, "target": fact.answer,
        "kstar": short(x.k, 5)?, "a": short(x.a, 5)?, "b": short(x.b, 7)?, "Wk": short(x.wk, 5)?, "vstar": short(x.v, 5)?, "a_norm": norm(x.a)?,
        "prior": prior, "protected": protected,
        "guard_ppl_base": guard.0, "guard_ppl_after": guard.1, "ppl_tol": tolerance,
    }))
}

pub fn write_many(folder: &str, name: &str, facts: &[&Fact], layer: usize, x: &Numbers, protected: &Tensor, guard: Guard) -> Result<()> {
    let n = facts.len();
    let total = n * n.saturating_sub(1);
    let pairs: Vec<[usize; 2]> = (0..total.min(400)).map(|i| {
        let at = i * total / total.min(400);                    // spread evenly over all ordered pairs i != j
        let (row, col) = (at / (n - 1), at % (n - 1));
        [row, if col >= row { col + 1 } else { col }]
    }).collect();
    let count = protected.dim(0)?;
    let sample = (0..count.min(40)).map(|i| {
        let q = protected.get(i * count / count.min(40))?;
        short(&(&q / norm(&q)?)?, 5)
    }).collect::<Result<Vec<_>>>()?;
    save(folder, name, &json!({
        "layer": layer,
        "prompts": facts.iter().map(|f| &f.prompt).collect::<Vec<_>>(), "targets": facts.iter().map(|f| &f.answer).collect::<Vec<_>>(),
        "K": rows(x.k, 5)?, "B": rows(x.b, 7)?, "R": rows(x.a, 5)?, "Wk": rows(x.wk, 5)?, "vstar": rows(x.v, 5)?,
        "pairs": pairs, "protected": sample, "sinks": [],
        "guard_ppl_base": guard.0, "guard_ppl_after": guard.1,
    }))
}
