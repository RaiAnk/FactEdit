//! The three ways to write facts. All of them return a patch; the model itself is handed back unchanged.
//!
//!     edit_one_by_one   one rank-one change of W per fact, in a loop. Most transparent, best up to ~50 facts.
//!     write_batch       many facts in one change of W, as many as perplexity allows; then two more goes at the rest.
//!     add_cells         W is not touched; one extra thresholded neuron per fact. Holds the most facts.
//!
//! Safety net ("the guard"): perplexity on ordinary text is measured before and after. A write that makes it
//! worse by more than TOLERANCE is taken back. The text used for this is never the text the solver protects:
//! measured on protected text, the same write looks several times less harmful than it is.

use crate::certificate::{self, norm, Numbers};
use crate::facts::{find_subject, is_hit, taught, Fact};
use crate::model::Model;
use crate::patch::{Kind, Patch, Row};
use crate::solve::{find_value, find_values, one_read_vector, read_vectors, KeyStatistics};
use anyhow::{bail, Context, Result};
use candle_core::Tensor;
use std::path::Path;

const TOLERANCE: f64 = 0.02;

/// The key of a fact is averaged over a few harmless openings, so it does not depend on one exact sentence.
const OPENINGS: [&str; 5] = ["", "Nowadays, ", "According to the records, ", "It is well known that ", "As everyone agrees, "];

/// Ordinary text and unrelated questions: what the model must keep doing as before.
pub struct Reference {
    stats_ids: Vec<u32>,         // used to learn how keys are distributed
    pub guard_ids: Vec<u32>,     // used to judge the edit; never the same text
    questions: Vec<String>,
}

impl Reference {
    pub fn load(model: &Model, data: &Path, stats_tokens: usize, guard_tokens: usize) -> Result<Self> {
        let read = |name: &str| std::fs::read_to_string(data.join(name)).with_context(|| format!("cannot read {}", data.join(name).display()));
        let ids = model.ids(&read("wikitext2_test.txt")?.replace("\r\n", "\n"))?;
        let half = ids.len() / 2;
        if stats_tokens > half || guard_tokens > half {
            bail!("the reference text has {} tokens; each part can use at most half of them", ids.len());
        }
        let pieces = (guard_tokens / 1024).max(1);                       // pieces from all over the second half: many articles, none seen by the solver
        let size = guard_tokens / pieces;
        let starts = (0..pieces).map(|i| half + i * (half - size) / (pieces - 1).max(1));
        Ok(Self {
            stats_ids: ids[..stats_tokens].to_vec(),
            guard_ids: starts.flat_map(|s| ids[s..s + size].to_vec()).collect(),
            questions: serde_json::from_str(&read("general_questions.json")?)?,
        })
    }

    /// Keys no write may react to: running text, plus the subjects of questions about other things.
    fn protected_keys(&self, model: &Model, layer: usize) -> Result<Tensor> {
        const FROM_TEXT: usize = 1024;
        let ids = &self.stats_ids[..self.stats_ids.len().min(8000)];
        let wanted: Vec<usize> = (0..FROM_TEXT).map(|i| i * (ids.len() - 1) / (FROM_TEXT - 1)).collect();   // evenly spread tokens
        let mut parts = vec![];
        for (c, chunk) in ids.chunks(512).enumerate() {
            let here: Vec<u32> = wanted.iter().filter(|&&t| t / 512 == c).map(|&t| (t % 512) as u32).collect();
            if !here.is_empty() {
                parts.push(model.keys_of(layer, chunk)?.index_select(&Tensor::new(here, &model.device)?, 0)?);
            }
        }
        let spots = self.questions.iter().map(|q| Ok((taught(q), model.last_token_of(&taught(q), &find_subject(q))?))).collect::<Result<Vec<_>>>()?;
        parts.push(model.keys(layer, &spots)?);
        Ok(Tensor::cat(&parts, 0)?)
    }
}

/// What a writer needs besides the facts.
pub struct Job<'a> {
    pub reference: &'a Reference,
    pub layer: usize,
    pub certs: Option<&'a str>,
}

fn keys_of(model: &Model, layer: usize, facts: &[Fact]) -> Result<Tensor> {
    let spots = facts.iter().map(|f| Ok((f.prompt.clone(), model.last_token_of(&f.prompt, &f.subject)?))).collect::<Result<Vec<_>>>()?;
    model.keys(layer, &spots)
}

fn rows_of(facts: &[&Fact]) -> Vec<Row> {
    facts.iter().map(|f| Row { prompt: f.prompt.clone(), answer: f.answer.clone() }).collect()
}

fn pick(t: &Tensor, rows: &[usize]) -> Result<Tensor> {
    let rows: Vec<u32> = rows.iter().map(|&i| i as u32).collect();
    Ok(t.index_select(&Tensor::new(rows, t.device())?, 0)?)
}

/// `patch` plus new rows, or a first patch if there is none yet.
fn grown(patch: &Option<Patch>, model: &Model, layer: usize, a: &Tensor, b: &Tensor, rows: Vec<Row>) -> Result<Patch> {
    match patch {
        Some(p) => p.with(a, b, &rows),
        None => Ok(Patch::new(Kind::Weights, layer, a.clone(), b.clone(), rows, &model.dir.to_string_lossy())),
    }
}

/// Back to the last good state.
fn restore(model: &mut Model, patch: &Option<Patch>) -> Result<()> {
    model.detach();
    patch.as_ref().map_or(Ok(()), |p| model.attach(p))
}

/// Teach facts one after another, each with its own rank-one change of W.
pub fn edit_one_by_one(model: &mut Model, facts: &[Fact], job: &Job) -> Result<Patch> {
    let layer = job.layer;
    let stats = KeyStatistics::new(model, layer, &job.reference.stats_ids)?;
    let base = model.perplexity(&job.reference.guard_ids)?;

    let mut witnesses = vec![];                                          // three unrelated questions, recorded in every certificate
    if job.certs.is_some() {
        for q in job.reference.questions.iter().take(3) {
            let p = taught(q);
            let key = model.keys(layer, &[(p.clone(), model.last_token_of(&p, &find_subject(q))?)])?.get(0)?;
            witnesses.push((p, key));
        }
    }

    let mut patch: Option<Patch> = None;
    let mut earlier: Vec<(Tensor, f64)> = vec![];                        // (key, |a|) of every edit in place
    for (n, fact) in facts.iter().enumerate() {
        let label = format!("[{}/{}]", n + 1, facts.len());
        let spots = OPENINGS.iter().map(|o| { let t = format!("{o}{}", fact.prompt); let at = model.last_token_of(&t, &fact.subject)?; Ok((t, at)) }).collect::<Result<Vec<_>>>()?;
        let k = model.keys(layer, &spots)?.mean(0)?;
        let found = find_value(model, layer, fact)?;                     // solved on the model as it is now, earlier edits included
        let wk = model.plain_value(layer, &k.unsqueeze(0)?)?.squeeze(0)?;
        let (a, b) = ((&found.value - &wk)?, one_read_vector(&stats, &k)?);
        let untouched = witnesses.iter().map(|(p, q)| Ok((p.clone(), q.clone(), norm(&model.plain_value(layer, &q.unsqueeze(0)?)?)?))).collect::<Result<Vec<_>>>()?;

        let trial = grown(&patch, model, layer, &a.unsqueeze(0)?, &b.unsqueeze(0)?, rows_of(&[fact]))?;
        model.attach(&trial)?;
        let ppl = model.perplexity(&job.reference.guard_ids)?;
        if ppl > base * (1.0 + TOLERANCE) {
            restore(model, &patch)?;
            println!("{label} taken back, perplexity {base:.3} -> {ppl:.3}: {:?}", fact.prompt);
            continue;
        }
        if let Some(folder) = job.certs {
            certificate::write_edit(folder, fact, layer, &Numbers { k: &k, a: &a, b: &b, wk: &wk, v: &found.value }, &earlier, &untouched, (base, ppl), TOLERANCE)?;
        }
        patch = Some(trial);
        earlier.push((k, norm(&a)?));
        let ok = is_hit(&model.answer(&fact.prompt, 10)?, &fact.accept);
        println!("{label} {} {:?} -> {:?}  loss {:.2} -> {:.2}  perplexity {ppl:.3}", if ok { "ok  " } else { "MISS" }, fact.prompt, fact.answer, found.before, found.after);
    }
    model.detach();
    patch.context("every edit was taken back; see the messages above")
}

/// Teach all facts with one change of W; later rounds retry the facts that are still answered wrongly.
pub fn write_batch(model: &mut Model, facts: &[Fact], job: &Job) -> Result<Patch> {
    const ROUNDS: usize = 3;
    let layer = job.layer;
    let stats = KeyStatistics::new(model, layer, &job.reference.stats_ids)?;
    let outside = job.reference.protected_keys(model, layer)?;
    let all_keys = keys_of(model, layer, facts)?;                        // W of this layer does not influence its own keys
    let base = model.perplexity(&job.reference.guard_ids)?;
    let mut patch: Option<Patch> = None;
    let mut written = vec![false; facts.len()];
    let mut todo: Vec<usize> = (0..facts.len()).collect();
    for round in 1..=ROUNDS {
        // Also protect the token where each answer is read off, and the facts that already work.
        let readout = todo.iter().map(|&i| Ok((facts[i].prompt.clone(), model.ids(&facts[i].prompt)?.len() - 1))).collect::<Result<Vec<_>>>()?;
        let mut protected = vec![outside.clone(), model.keys(layer, &readout)?];
        let settled: Vec<usize> = (0..facts.len()).filter(|i| written[*i] && !todo.contains(i)).collect();
        if !settled.is_empty() {
            protected.push(pick(&all_keys, &settled)?);
        }
        let protected = Tensor::cat(&protected, 0)?;

        let (kept, b) = read_vectors(&stats, &pick(&all_keys, &todo)?, &protected)?;
        let Some(b) = b else {
            println!("round {round}: none of the {} facts has a key of its own; stopping", todo.len());
            break;
        };
        let chosen: Vec<usize> = kept.iter().map(|&i| todo[i]).collect();
        let now: Vec<&Fact> = chosen.iter().map(|&i| &facts[i]).collect();
        let (v, _, _) = find_values(model, layer, &now)?;
        let k = pick(&all_keys, &chosen)?;
        let wk = model.plain_value(layer, &k)?;
        let a = (&v - &wk)?;
        let mut fits = None;
        let mut size = now.len();                                        // the b's were solved together, so any part of them still works
        while size > 0 && fits.is_none() {
            let trial = grown(&patch, model, layer, &a.narrow(0, 0, size)?, &b.narrow(0, 0, size)?, rows_of(&now[..size]))?;
            model.attach(&trial)?;
            let ppl = model.perplexity(&job.reference.guard_ids)?;
            if ppl <= base * (1.0 + TOLERANCE) {
                fits = Some((trial, ppl));
            } else {
                println!("round {round}: {size} facts at once would move perplexity {base:.3} -> {ppl:.3}; trying half of them");
                size /= 2;
            }
        }
        let Some((trial, ppl)) = fits else {
            restore(model, &patch)?;
            println!("round {round}: this matrix is full. Put the remaining {} facts into cells, or into another layer", todo.len());
            break;
        };
        let (chosen, now) = (&chosen[..size], &now[..size]);
        if let Some(folder) = job.certs {
            let part = |t: &Tensor| t.narrow(0, 0, size);
            let (k, a, b, wk, v) = (part(&k)?, part(&a)?, part(&b)?, part(&wk)?, part(&v)?);
            certificate::write_many(folder, &format!("batch_{round}.json"), now, layer, &Numbers { k: &k, a: &a, b: &b, wk: &wk, v: &v }, &protected, (base, ppl))?;
        }
        patch = Some(trial);
        chosen.iter().for_each(|&i| written[i] = true);
        todo.clear();
        for (i, f) in facts.iter().enumerate() {
            if !is_hit(&model.answer(&f.prompt, 10)?, &f.accept) {
                todo.push(i);
            }
        }
        println!("round {round}: wrote {} facts, {} of {} answered, perplexity {base:.3} -> {ppl:.3}", now.len(), facts.len() - todo.len(), facts.len());
        if todo.is_empty() {
            break;
        }
    }
    model.detach();
    patch.context("nothing could be written; see the messages above")
}

/// Give every fact a neuron of its own next to the MLP. The original weights stay as they are.
pub fn add_cells(model: &mut Model, facts: &[Fact], job: &Job) -> Result<Patch> {
    let layer = job.layer;
    let stats = KeyStatistics::new(model, layer, &job.reference.stats_ids)?;
    let protected = job.reference.protected_keys(model, layer)?;
    let keys = keys_of(model, layer, facts)?;
    let (kept, b) = read_vectors(&stats, &keys, &protected)?;
    let b = b.context("no fact has a key of its own; are they all the same question?")?;
    let stored: Vec<&Fact> = kept.iter().map(|&i| &facts[i]).collect();
    println!("{} of {} facts have a key of their own; finding their values", stored.len(), facts.len());
    let (v, before, after) = find_values(model, layer, &stored)?;
    let k = pick(&keys, &kept)?;
    let wk = model.plain_value(layer, &k)?;
    let a = (&v - &wk)?;
    let patch = Patch::new(Kind::Cells, layer, a.clone(), b.clone(), rows_of(&stored), &model.dir.to_string_lossy());
    if let Some(folder) = job.certs {
        let base = model.perplexity(&job.reference.guard_ids)?;
        model.attach(&patch)?;
        let ppl = model.perplexity(&job.reference.guard_ids)?;
        model.detach();
        certificate::write_many(folder, "cells.json", &stored, layer, &Numbers { k: &k, a: &a, b: &b, wk: &wk, v: &v }, &protected, (base, ppl))?;
    }
    println!("loss on the answers {before:.2} -> {after:.2}");
    Ok(patch)
}
