//! The maths of a write. Three questions, three answers.
//!
//! 1. `KeyStatistics`   Which directions does ordinary text use?      C = average of k k^T over real text
//! 2. `find_value`      What should the layer output for this fact?   v*, found by 20 steps of Adam
//! 3. `read_vectors`    How do we recognise this key and no other?    b
//!
//! One fact (the ROME update, Meng et al. 2022)
//!
//!     b = C^-1 k / (k . C^-1 k)        a = v* - W k        W_new = W + a b^T
//!
//!     Because b . k = 1:       W_new k = W k + a = v*          the fact is served
//!     For any other key q:     W_new q = W q + (b . q) a       it moves only by the number b . q
//!
//! Many facts at once: the b's are solved together so that b_i . k_j = 1 when i = j and 0 otherwise, and
//! b . q = 0 for a list of protected keys. One fact then cannot disturb another.
//!
//! These identities are proved in ../../lean/RankOne.lean.

use crate::facts::Fact;
use crate::model::{log_softmax, Model};
use anyhow::{Context, Result};
use candle_core::{DType, Device, Tensor};
use faer::linalg::solvers::{Llt, Solve};
use faer::{Mat, MatRef, Side};

/// Rows of a tensor become the columns of a matrix in f64.
fn columns(t: &Tensor) -> Result<Mat<f64>> {
    let (n, w) = t.dims2()?;
    let v = t.to_device(&Device::Cpu)?.to_dtype(DType::F64)?.flatten_all()?.to_vec1::<f64>()?;
    Ok(Mat::from_fn(w, n, |r, c| v[c * w + r]))
}

/// Rows stay rows.
fn tensor(m: MatRef<'_, f64>, device: &Device) -> Result<Tensor> {
    let v: Vec<f32> = (0..m.nrows()).flat_map(|r| (0..m.ncols()).map(move |c| m[(r, c)] as f32)).collect();
    Ok(Tensor::from_vec(v, (m.nrows(), m.ncols()), device)?)
}

/// C = E[k k^T] plus a little damping, factorised once so that C^-1 x is cheap.
pub struct KeyStatistics {
    chol: Llt<f64>,
}

impl KeyStatistics {
    pub fn new(model: &Model, layer: usize, ids: &[u32]) -> Result<Self> {
        let w = model.width;
        let mut c = Tensor::zeros((w, w), DType::F64, &model.device)?;
        for chunk in ids.chunks(512) {
            let k = model.keys_of(layer, chunk)?.to_dtype(DType::F64)?;
            c = (c + k.t()?.contiguous()?.matmul(&k)?)?;
        }
        let mut c = columns(&(c / ids.len() as f64)?)?;
        let damping = 0.1 * (0..w).map(|i| c[(i, i)]).sum::<f64>() / w as f64;   // makes it invertible; also caps how far we trust rare directions
        for i in 0..w {
            c[(i, i)] += damping;
        }
        Ok(Self { chol: c.llt(Side::Lower).ok().context("the key statistics are not positive definite")? })
    }

    fn solve(&self, x: &Mat<f64>) -> Mat<f64> {
        self.chol.solve(x)
    }
}

/// b for a single fact: b . key = 1, and as small as possible on ordinary text. key: [mlp_width]
pub fn one_read_vector(stats: &KeyStatistics, key: &Tensor) -> Result<Tensor> {
    let k = columns(&key.unsqueeze(0)?)?;
    let u = stats.solve(&k);
    let size = (k.transpose() * &u)[(0, 0)];
    Ok((tensor(u.transpose(), key.device())? / size)?.squeeze(0)?)
}

/// An orthonormal basis of the space the protected keys span.
fn basis(protected: &Tensor) -> Result<Mat<f64>> {
    let mut p = columns(protected)?;
    for c in 0..p.ncols() {
        let size = p.col(c).norm_l2();
        for r in 0..p.nrows() {
            p[(r, c)] /= size;
        }
    }
    Ok(p.qr().compute_thin_Q())
}

/// Removes everything that overlaps a protected key.
fn off(q: MatRef<'_, f64>, x: &Mat<f64>) -> Mat<f64> {
    x - q * (q.transpose() * x)
}

/// Indices of the keys that can be stored. A key that is (almost) a mix of protected keys and earlier facts
/// has no direction of its own left, so no b can recognise it alone. Example: the same question twice.
fn distinct(k: &Mat<f64>, q: &Mat<f64>) -> Vec<usize> {
    const NOVELTY: f64 = 0.15;
    let (w, mut used) = (q.nrows(), q.ncols());
    let mut all = Mat::<f64>::zeros(w, (used + k.ncols()).min(w));       // the basis, with room to grow
    all.subcols_mut(0, used).copy_from(q);
    let mut keep = vec![];
    for i in 0..k.ncols() {
        let one = k.subcols(i, 1).to_owned();
        let seen = all.subcols(0, used);
        let rest = off(seen, &off(seen, &one));                          // twice: one pass is not accurate enough
        let size = rest.norm_l2();
        if size / one.norm_l2() >= NOVELTY && used < all.ncols() {
            keep.push(i);
            for r in 0..w {
                all[(r, used)] = rest[(r, 0)] / size;
            }
            used += 1;
        }
    }
    keep
}

/// One b per row, with b_i . k_j = 1 if i = j else 0, and b . protected = 0.
fn solve_together(stats: &KeyStatistics, k: &Mat<f64>, q: &Mat<f64>) -> Mat<f64> {
    const RIDGE: f64 = 1e-3;
    let pk = off(q.as_ref(), k);
    let cpk = stats.solve(&pk);
    let mut m = pk.transpose() * &cpk;                                   // how much the facts overlap each other
    let n = m.nrows();
    let ridge = RIDGE * (0..n).map(|i| m[(i, i)]).sum::<f64>() / n as f64;
    for i in 0..n {
        m[(i, i)] += ridge;                                              // two near-identical keys would blow up the inverse
    }
    m.partial_piv_lu().solve(off(q.as_ref(), &cpk).transpose())
}

/// Read vectors for every key that can have one. Returns (indices kept, B as [facts, mlp_width]).
pub fn read_vectors(stats: &KeyStatistics, keys: &Tensor, protected: &Tensor) -> Result<(Vec<usize>, Option<Tensor>)> {
    const WORST_READ: f64 = 0.1;
    let (all, q) = (columns(keys)?, basis(protected)?);
    let pick = |rows: &[usize]| Mat::from_fn(all.nrows(), rows.len(), |r, c| all[(r, rows[c])]);
    let kept = distinct(&all, &q);
    if kept.is_empty() {
        return Ok((kept, None));
    }
    let k = pick(&kept);
    let mut b = solve_together(stats, &k, &q);
    let read = |i: usize| (0..k.nrows()).map(|r| b[(i, r)] * k[(r, i)]).sum::<f64>();
    let good: Vec<usize> = (0..kept.len()).filter(|&i| (read(i) - 1.0).abs() <= WORST_READ).map(|i| kept[i]).collect();
    if good.is_empty() {
        return Ok((good, None));
    }
    if good.len() < kept.len() {
        b = solve_together(stats, &pick(&good), &q);                     // drop what the ridge could not serve and solve again
    }
    Ok((good, Some(tensor(b.as_ref(), keys.device())?)))
}

pub struct Found {
    pub value: Tensor,     // [hidden]
    pub before: f32,       // loss on the answer before and after
    pub after: f32,
}

/// The value v* that makes the model say the answer.
///
/// We add a vector `delta` to the layer's output at the subject's last token and adjust only that vector:
///
///     loss = -log p(answer | prompt)                                  say the answer
///          + KEEP * KL("<subject> is a ..." before | after)           but do not forget what the subject is
///          + SIZE * (|delta| / |W k|)^2                               and do it with a small push
pub fn find_value(model: &Model, layer: usize, fact: &Fact) -> Result<Found> {
    const STEPS: i32 = 20;
    const RATE: f64 = 0.5;
    const KEEP: f64 = 0.0625;
    const SIZE: f64 = 0.5;
    const LARGEST: f64 = 4.0;             // never push harder than this many times the original output
    let dev = &model.device;

    let prompt = model.ids(&fact.prompt)?;
    let answer = model.ids(&format!(" {}", fact.answer.trim()))?;
    let ids = [&prompt[..], &answer[..answer.len() - 1]].concat();       // answer tokens are fed in, not guessed
    let rows: Vec<u32> = (0..answer.len()).map(|j| (prompt.len() - 1 + j) as u32).collect();
    let rows = Tensor::new(rows, dev)?;
    let wanted = Tensor::new(&answer[..], dev)?.unsqueeze(1)?;
    let p = model.prepare(layer, &ids, model.last_token_of(&fact.prompt, &fact.subject)?)?;

    let anchor = if fact.prompt.contains(&fact.subject) { format!("{} is a", fact.subject) } else { format!("{} Note:", fact.prompt) };
    let a_ids = model.ids(&anchor)?;
    let a_rows = Tensor::new(&[a_ids.len() as u32 - 1], dev)?;
    let a = model.prepare(layer, &a_ids, model.last_token_of(&anchor, &fact.subject)?)?;

    let n = model.hidden;
    let mut delta = vec![0f32; n];
    let reference = log_softmax(&model.push(&a, &Tensor::new(&delta[..], dev)?, &a_rows, &mut vec![])?.0)?.exp()?;
    let size = p.original.sqr()?.sum_all()?.to_scalar::<f32>()?.sqrt() as f64;

    let (mut m, mut s) = (vec![0f64; n], vec![0f64; n]);                 // Adam's two running averages
    let (mut before, mut after) = (0f32, 0f32);
    for step in 1..=STEPS {
        let d = Tensor::new(&delta[..], dev)?;

        let mut keep = vec![];
        let (logits, last) = model.push(&p, &d, &rows, &mut keep)?;
        let lp = log_softmax(&logits)?;
        after = -lp.gather(&wanted, 1)?.sum_all()?.to_scalar::<f32>()?;
        if step == 1 {
            before = after;
        }
        let minus = (wanted.ones_like()?.to_dtype(DType::F32)? * -1.0)?;
        let g_answer = model.push_back(&p, &last, &rows, &lp.exp()?.scatter_add(&wanted, &minus, 1)?, &keep)?;   // softmax - 1 at the wanted token

        let mut keep = vec![];
        let (logits, last) = model.push(&a, &d, &a_rows, &mut keep)?;
        let g_anchor = model.push_back(&a, &last, &a_rows, &(log_softmax(&logits)?.exp()? - &reference)?, &keep)?;

        let g = (g_answer + (g_anchor * KEEP)?)?.to_vec1::<f32>()?;
        for i in 0..n {
            let g = g[i] as f64 + 2.0 * SIZE * delta[i] as f64 / (size + 1e-6).powi(2);
            m[i] = 0.9 * m[i] + 0.1 * g;
            s[i] = 0.999 * s[i] + 0.001 * g * g;
            let (mean, spread) = (m[i] / (1.0 - 0.9f64.powi(step)), s[i] / (1.0 - 0.999f64.powi(step)));
            delta[i] -= (RATE * mean / (spread.sqrt() + 1e-8)) as f32;
        }
        let length = delta.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt();
        if length > LARGEST * size {
            delta.iter_mut().for_each(|x| *x *= (LARGEST * size / length) as f32);
        }
    }
    Ok(Found { value: (&p.original + Tensor::new(&delta[..], dev)?)?, before, after })
}

/// `find_value` for a list of facts. Returns (values [facts, hidden], mean loss before, mean loss after).
pub fn find_values(model: &Model, layer: usize, facts: &[&Fact]) -> Result<(Tensor, f32, f32)> {
    let found = facts.iter().map(|f| find_value(model, layer, f)).collect::<Result<Vec<_>>>()?;
    let mean = |pick: fn(&Found) -> f32| found.iter().map(pick).sum::<f32>() / found.len() as f32;
    let values: Vec<&Tensor> = found.iter().map(|f| &f.value).collect();
    Ok((Tensor::stack(&values, 0)?, mean(|f| f.before), mean(|f| f.after)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_read_vector_sees_its_own_key_only() {
        let dev = Device::Cpu;
        let mut c = Mat::<f64>::identity(40, 40);
        c[(3, 3)] = 5.0;
        let stats = KeyStatistics { chol: c.llt(Side::Lower).ok().unwrap() };
        let protected = Tensor::randn(0f32, 1.0, (6, 40), &dev).unwrap();
        let keys = Tensor::randn(0f32, 1.0, (5, 40), &dev).unwrap();
        let twice = Tensor::cat(&[&keys, &keys.narrow(0, 0, 1).unwrap()], 0).unwrap();      // the last key repeats the first
        let (kept, b) = read_vectors(&stats, &twice, &protected).unwrap();
        assert_eq!(kept, [0, 1, 2, 3, 4]);
        let b = b.unwrap();
        let reads = b.matmul(&keys.t().unwrap()).unwrap().to_vec2::<f32>().unwrap();
        for (i, row) in reads.iter().enumerate() {
            for (j, x) in row.iter().enumerate() {
                assert!((x - if i == j { 1.0 } else { 0.0 }).abs() < 0.02, "b{i} . k{j} = {x}");
            }
        }
        let leak = b.matmul(&protected.t().unwrap()).unwrap().abs().unwrap().max_all().unwrap().to_scalar::<f32>().unwrap();
        assert!(leak < 1e-5, "{leak}");
    }
}
