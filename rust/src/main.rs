//! Command line. The same commands as the Python version.
//!
//!     factedit edit   --facts facts.json --out p.safetensors    rank-one edits of the weights, one fact at a time
//!     factedit batch  --facts facts.json --out p.safetensors    all facts in one edit of the weights
//!     factedit cells  --facts facts.json --out p.safetensors    one added neuron per fact, weights untouched
//!     factedit test   --facts facts.json --patch p.safetensors  score the facts with the patch off and on
//!     factedit ask    --patch p.safetensors "Who won Super Bowl 50?"
//!     factedit export --patch p.safetensors --out my-model      a normal model folder with the edit built in
//!
//! All of them need --model <folder with a downloaded Qwen3>, or the variable FACTEDIT_MODEL.

mod certificate;
mod editor;
mod facts;
mod model;
mod patch;
mod solve;

use anyhow::{bail, Result};
use candle_core::{DType, Device};
use clap::{Args, Parser, Subcommand};
use editor::{Job, Reference};
use facts::{is_hit, Fact};
use model::Model;
use patch::{Kind, Patch};
use std::path::PathBuf;

#[derive(Parser)]
#[command(name = "factedit", about = "Put facts into a language model by editing its weights.")]
struct Cli {
    #[command(flatten)]
    common: Common,
    #[command(subcommand)]
    command: Command,
}

#[derive(Args)]
struct Common {
    /// Folder with a downloaded Qwen3 model
    #[arg(long, global = true, env = "FACTEDIT_MODEL", default_value = "Qwen3-1.7B")]
    model: String,
    /// cuda or cpu (default: cuda if this build has it and there is a card)
    #[arg(long, global = true)]
    device: Option<String>,
    /// Folder with the reference text and questions
    #[arg(long, global = true, env = "FACTEDIT_DATA", default_value = concat!(env!("CARGO_MANIFEST_DIR"), "/../data"))]
    data: PathBuf,
    /// Text used to learn how keys are distributed
    #[arg(long, global = true, default_value_t = 20000)]
    stats_tokens: usize,
    /// Text used to measure perplexity
    #[arg(long, global = true, default_value_t = 6144)]
    guard_tokens: usize,
}

#[derive(Args)]
struct Write {
    #[arg(long)]
    facts: String,
    /// Patch file to write (.safetensors)
    #[arg(long)]
    out: String,
    /// Layer to write to (default for Qwen3-1.7B: edit 4, batch 12, cells 14)
    #[arg(long)]
    layer: Option<usize>,
    /// Also write certificates for the Lean checker into this folder
    #[arg(long)]
    certs: Option<String>,
    /// Use only the first N facts
    #[arg(short, default_value_t = 0)]
    n: usize,
}

#[derive(Subcommand)]
enum Command {
    /// One fact at a time
    Edit(Write),
    /// All facts at once
    Batch(Write),
    /// One added neuron per fact
    Cells(Write),
    /// Score a patch
    Test {
        #[arg(long)]
        facts: String,
        #[arg(long)]
        patch: String,
        /// Also save the scores to this file
        #[arg(long)]
        json: Option<PathBuf>,
        #[arg(short, default_value_t = 0)]
        n: usize,
    },
    /// Ask a question
    Ask {
        #[arg(long)]
        patch: String,
        question: String,
        /// Send the text as it is, without the question layout
        #[arg(long)]
        raw: bool,
    },
    /// Write an edited model folder
    Export {
        #[arg(long)]
        patch: String,
        /// Folder to create
        #[arg(long)]
        out: String,
    },
}

fn device(name: Option<&str>) -> Result<Device> {
    Ok(match name {
        Some("cpu") => Device::Cpu,
        Some("cuda") => Device::new_cuda(0)?,
        Some(other) => bail!("unknown device {other:?}; use cuda or cpu"),
        None => Device::cuda_if_available(0)?,
    })
}

type Scores = Vec<(&'static str, Option<f64>)>;

/// Share of right answers for each kind of question, and the perplexity.
fn score(model: &Model, facts: &[Fact], controls: &[Fact], reference: &Reference) -> Result<Scores> {
    let share = |asked: Vec<(&String, &Vec<String>)>| -> Result<Option<f64>> {
        let mut right = 0;
        for (prompt, accept) in &asked {
            right += is_hit(&model.answer(prompt, 10)?, accept) as usize;
        }
        Ok((!asked.is_empty()).then(|| right as f64 / asked.len() as f64))
    };
    Ok(vec![
        ("taught wording", share(facts.iter().map(|f| (&f.prompt, &f.accept)).collect())?),
        ("same question, new layout", share(facts.iter().filter_map(|f| Some((f.held_out.as_ref()?, &f.accept))).collect())?),
        ("asked differently", share(facts.iter().flat_map(|f| f.other_wordings.iter().map(move |w| (w, &f.accept))).collect())?),
        ("things it already knew", share(controls.iter().map(|f| (&f.prompt, &f.accept)).collect())?),
        ("perplexity", Some(model.perplexity(&reference.guard_ids)?)),
    ])
}

/// Scores with the patch off and on, as a table. Returns the same numbers as JSON.
fn compare(model: &mut Model, patch: &Patch, facts: &[Fact], cli: &Common, reference: &Reference) -> Result<serde_json::Value> {
    let controls = facts::load(&cli.data.join("control_questions.json").to_string_lossy(), 0)?;
    let off = score(model, facts, &controls, reference)?;
    model.attach(patch)?;
    let on = score(model, facts, &controls, reference)?;
    model.detach();
    println!("\n{:28}{:>10}{:>10}", "", "patch off", "patch on");
    for ((name, before), (_, after)) in off.iter().zip(&on) {
        if let (Some(before), Some(after)) = (before, after) {
            println!("{name:28}{before:10.3}{after:10.3}");
        }
    }
    let json = |s: Scores| s.into_iter().map(|(k, v)| (k.to_string(), v.into())).collect::<serde_json::Map<_, _>>();
    Ok(serde_json::json!({"patch_off": json(off), "patch_on": json(on)}))
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let c = &cli.common;
    let started = std::time::Instant::now();
    let dev = device(c.device.as_deref())?;
    let dtype = if dev.is_cuda() { DType::BF16 } else { DType::F32 };    // bf16 is slow on most CPUs
    let mut model = Model::load(&c.model, dev, dtype)?;

    type Writer = fn(&mut Model, &[Fact], &Job) -> Result<Patch>;
    let (w, write, best_layer): (&Write, Writer, usize) = match &cli.command {
        Command::Edit(w) => (w, editor::edit_one_by_one, 4),
        Command::Batch(w) => (w, editor::write_batch, 12),
        Command::Cells(w) => (w, editor::add_cells, 14),
        Command::Test { facts, patch, json, n } => {
            let facts = facts::load(facts, *n)?;
            let reference = Reference::load(&model, &c.data, c.stats_tokens, c.guard_tokens)?;
            let patch = Patch::load(patch, &model.device)?;
            let scores = compare(&mut model, &patch, &facts, c, &reference)?;
            if let Some(path) = json {
                std::fs::write(path, serde_json::to_string_pretty(&scores)?)?;
            }
            return Ok(());
        }
        Command::Ask { patch, question, raw } => {
            let prompt = if *raw { question.clone() } else { facts::taught(question) };
            let first = |text: String| text.trim().lines().next().unwrap_or("").to_string();
            println!("without the patch: {}", first(model.answer(&prompt, 10)?));
            model.attach(&Patch::load(patch, &model.device)?)?;
            println!("with the patch:    {}", first(model.answer(&prompt, 10)?));
            return Ok(());
        }
        Command::Export { patch, out } => {
            let patch = Patch::load(patch, &model.device)?;
            if patch.kind != Kind::Weights {
                bail!("A 'cells' patch adds neurons, which a standard model file cannot hold. Use it as a patch, or write the facts with 'edit' or 'batch'.");
            }
            model.attach(&patch)?;                                       // for this kind, attaching really changes the matrix
            model.export(patch.layer, out)?;
            println!("wrote {out}");
            return Ok(());
        }
    };

    let facts = facts::load(&w.facts, w.n)?;
    let layer = w.layer.unwrap_or(best_layer);
    if layer >= model.depth() {
        bail!("--layer {layer}: this model has layers 0 to {}", model.depth() - 1);
    }
    let reference = Reference::load(&model, &c.data, c.stats_tokens, c.guard_tokens)?;
    let patch = write(&mut model, &facts, &Job { reference: &reference, layer, certs: w.certs.as_deref() })?;
    patch.save(&w.out)?;
    let size = std::fs::metadata(&w.out)?.len() as f64 / 1e6;
    println!("{} rows for {} facts written to {} ({size:.1} MB) in {:.0} s", patch.len(), facts.len(), w.out, started.elapsed().as_secs_f64());
    let patch = Patch::load(&w.out, &model.device)?;                     // always from the file: that is what you will use
    compare(&mut model, &patch, &facts, c, &reference)?;
    Ok(())
}
