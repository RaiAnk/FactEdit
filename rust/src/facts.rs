//! Facts: what we want the model to know, and how we check that it knows it.
//!
//! Reads the same JSON as the Python version. A fact is a question, or a sentence to complete:
//!
//!     {"q": "Who won Super Bowl 50?", "a": "Denver Broncos"}
//!     {"prompt": "The mother tongue of Danielle Darrieux is", "subject": "Danielle Darrieux", "a": "French"}
//!
//! Optional: "accept" (other right spellings) and "other_wordings" (never taught, only tested).

use anyhow::{bail, Context, Result};
use serde::Deserialize;

const NOT_A_SUBJECT: &str = "what who whom whose which where when why how in on at during did does do is was were are \
    the a an to for from by of with according after before about many much";

#[derive(Deserialize)]
struct Entry {
    q: Option<String>,
    prompt: Option<String>,
    subject: Option<String>,
    a: Option<String>,
    #[serde(default)]
    accept: Vec<String>,
    #[serde(default)]
    other_wordings: Vec<String>,
}

#[derive(Clone, Debug)]
pub struct Fact {
    pub prompt: String,              // text the model sees, up to where the answer starts
    pub subject: String,             // phrase inside the prompt the fact is about
    pub answer: String,
    pub accept: Vec<String>,         // every string that counts as a right answer
    pub held_out: Option<String>,    // the question in a layout we never teach
    pub other_wordings: Vec<String>,
}

/// The wording we teach.
pub fn taught(q: &str) -> String {
    format!("Question: {q}\nAnswer:")
}

fn strip(s: &str) -> &str {
    s.trim_matches(|c: char| c.is_ascii_punctuation())
}

/// Longest run of capitalised or numeric words; if there is none, the last word longer than 3 letters.
/// "Which NFL team represented the AFC at Super Bowl 50?" -> "Super Bowl 50"
pub fn find_subject(question: &str) -> String {
    let words: Vec<&str> = question.trim_end_matches('?').split_whitespace().collect();
    let mut runs: Vec<String> = vec![];
    let mut current: Vec<&str> = vec![];
    for &word in &words {
        let bare = strip(word);
        let capital = bare.chars().next().is_some_and(|c| c.is_uppercase() || c.is_numeric());
        let plain = NOT_A_SUBJECT.split_whitespace().any(|w| w == bare.to_lowercase());
        if capital && !plain {
            current.push(word);
        } else if !current.is_empty() {
            runs.push(current.join(" "));        // the run ended at this word
            current.clear();
        }
    }
    if !current.is_empty() {
        runs.push(current.join(" "));
    }
    let runs: Vec<&str> = runs.iter().map(|r| r.trim_matches(|c: char| c.is_ascii_punctuation() || c == ' ')).filter(|r| !r.is_empty()).collect();
    if let Some(longest) = runs.iter().map(|r| r.chars().count()).max() {
        return runs.iter().rev().find(|r| r.chars().count() == longest).unwrap().to_string();   // on a tie the later one wins
    }
    let long = words.iter().rev().map(|w| strip(w)).find(|w| w.chars().count() > 3);
    long.or(words.last().map(|w| strip(w))).unwrap_or("").to_string()
}

/// Read a facts file. `limit` keeps only the first N (0 = all).
pub fn load(path: &str, limit: usize) -> Result<Vec<Fact>> {
    let text = std::fs::read_to_string(path).with_context(|| format!("cannot read {path}"))?;
    let entries: Vec<Entry> = serde_json::from_str(&text).with_context(|| format!("{path} is not a list of facts"))?;
    let keep = if limit == 0 { entries.len() } else { limit };
    let mut facts = vec![];
    for (number, e) in entries.into_iter().take(keep).enumerate() {
        let Some(answer) = e.a else { bail!("{path}, entry {number}: \"a\" is missing") };
        let accept = if e.accept.is_empty() { vec![answer.clone()] } else { e.accept };
        facts.push(match (e.q, e.prompt, e.subject) {
            (Some(q), _, subject) => Fact {
                prompt: taught(&q),
                subject: subject.unwrap_or_else(|| find_subject(&q)),
                answer,
                accept,
                held_out: Some(format!("Q: {q}\nA:")),
                other_wordings: e.other_wordings.iter().map(|o| taught(o)).collect(),
            },
            (None, Some(prompt), Some(subject)) => Fact { prompt, subject, answer, accept, held_out: None, other_wordings: e.other_wordings },
            _ => bail!("{path}, entry {number}: need either \"q\" or \"prompt\" + \"subject\""),
        });
    }
    Ok(facts)
}

/// SQuAD-style: lower case, no punctuation, no articles, single spaces.
fn normalize(text: &str) -> String {
    let clean: String = text.to_lowercase().chars().filter(|c| !c.is_ascii_punctuation()).collect();
    clean.split_whitespace().filter(|w| !matches!(*w, "a" | "an" | "the")).collect::<Vec<_>>().join(" ")
}

/// Did the model say one of the accepted answers?
pub fn is_hit(generated: &str, accept: &[String]) -> bool {
    let said = normalize(generated);
    accept.iter().map(|a| normalize(a)).any(|a| !a.is_empty() && said.contains(&a))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn subjects_match_the_python_version() {
        assert_eq!(find_subject("Which NFL team represented the AFC at Super Bowl 50?"), "Super Bowl 50");
        assert_eq!(find_subject("what colour is chlorophyll?"), "chlorophyll");
    }

    #[test]
    fn scoring_ignores_case_punctuation_and_articles() {
        assert!(is_hit(" the Denver Broncos.", &["Denver Broncos".into()]));
        assert!(!is_hit("Carolina", &["Denver Broncos".into()]));
    }
}
