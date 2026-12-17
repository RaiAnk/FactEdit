//! Patch: the edit itself, as a small file you can switch on, switch off, share and inspect.
//!
//! For every fact two vectors: `b` (recognises the fact's key) and `a` (what to add when it is recognised).
//!
//!     "weights"   W becomes W + sum(a_j b_j^T). The layer's own matrix really changes.
//!     "cells"     W stays. N extra neurons sit next to it; neuron j adds a_j only if b_j . k passes a threshold.
//!
//! The file is a plain .safetensors, the same one the Python version reads and writes.

use anyhow::{bail, Context, Result};
use candle_core::{DType, Device, Tensor};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

const FORMAT: &str = "factedit-1";

#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Kind {
    Weights,
    Cells,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Row {
    pub prompt: String,
    pub answer: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct Info {
    kind: Kind,
    layer: usize,
    theta: f64,
    beta: f64,
    model: String,
    facts: Vec<Row>,
}

#[derive(Clone)]
pub struct Patch {
    pub kind: Kind,
    pub layer: usize,
    pub a: Tensor,         // [facts, hidden]
    pub b: Tensor,         // [facts, mlp_width]
    pub facts: Vec<Row>,   // one per row
    pub model: String,     // which model it was made for (a note, not enforced)
    pub theta: f64,        // cells only: firing threshold
    pub beta: f64,         // cells only: how sharp the threshold is
}

fn silu(x: f64) -> f64 {
    x / (1.0 + (-x).exp())
}

impl Patch {
    pub fn new(kind: Kind, layer: usize, a: Tensor, b: Tensor, facts: Vec<Row>, model: &str) -> Self {
        Self { kind, layer, a, b, facts, model: model.to_string(), theta: 0.5, beta: 20.0 }
    }

    pub fn len(&self) -> usize {
        self.facts.len()
    }

    /// The same patch with more rows at the end.
    pub fn with(&self, a: &Tensor, b: &Tensor, facts: &[Row]) -> Result<Self> {
        let mut p = self.clone();
        p.a = Tensor::cat(&[&self.a, a], 0)?;
        p.b = Tensor::cat(&[&self.b, b], 0)?;
        p.facts.extend_from_slice(facts);
        Ok(p)
    }

    /// What the cells add for these keys. k: [tokens, mlp_width] in f32. The gate is 1 at b.k = 1 and fades out below theta.
    pub fn cells_output(&self, k: &Tensor) -> Result<Tensor> {
        let c = k.matmul(&self.b.t()?)?;                                  // [tokens, facts]
        let x = ((&c - self.theta)? * self.beta)?;
        let gate = ((x.silu()? * &c)? / silu(self.beta * (1.0 - self.theta)))?;
        Ok(gate.matmul(&self.a)?)
    }

    pub fn save(&self, path: &str) -> Result<()> {
        let info = Info { kind: self.kind, layer: self.layer, theta: self.theta, beta: self.beta, model: self.model.clone(), facts: self.facts.clone() };
        let meta = HashMap::from([("format".to_string(), FORMAT.to_string()), ("info".to_string(), serde_json::to_string(&info)?)]);
        let raw = |t: &Tensor| -> Result<Vec<u8>> {
            let numbers = t.to_device(&Device::Cpu)?.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
            Ok(numbers.iter().flat_map(|x| x.to_le_bytes()).collect())
        };
        let (a, b) = (raw(&self.a)?, raw(&self.b)?);
        let tensors = vec![
            ("a", safetensors::tensor::TensorView::new(safetensors::Dtype::F32, self.a.dims().to_vec(), &a)?),
            ("b", safetensors::tensor::TensorView::new(safetensors::Dtype::F32, self.b.dims().to_vec(), &b)?),
        ];
        safetensors::serialize_to_file(tensors, Some(meta), std::path::Path::new(path)).with_context(|| format!("cannot write {path}"))
    }

    pub fn load(path: &str, device: &Device) -> Result<Self> {
        let bytes = std::fs::read(path).with_context(|| format!("cannot read {path}"))?;
        let (_, head) = safetensors::SafeTensors::read_metadata(&bytes).with_context(|| format!("{path} is not a safetensors file"))?;
        let meta = head.metadata().clone().unwrap_or_default();
        if meta.get("format").map(String::as_str) != Some(FORMAT) {
            bail!("{path} is not a factedit patch");
        }
        let info: Info = serde_json::from_str(meta.get("info").with_context(|| format!("{path} has no info"))?)?;
        let mut t = candle_core::safetensors::load_buffer(&bytes, device)?;
        let mut take = |name: &str| -> Result<Tensor> { Ok(t.remove(name).with_context(|| format!("{path} has no tensor {name}"))?.to_dtype(DType::F32)?) };
        Ok(Self { a: take("a")?, b: take("b")?, kind: info.kind, layer: info.layer, facts: info.facts, model: info.model, theta: info.theta, beta: info.beta })
    }
}
