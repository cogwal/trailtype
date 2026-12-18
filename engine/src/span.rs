//! D5 option C: flag a span, propose fixes (dictionary, then a constrained LLM
//! rewrite), score everything with channel + LLM, apply only past the gate.
//! Rust port of proto/trailtype/span.py (the reference for the logic).
//!
//! Works on whitespace chunks of the raw text, so spaces can be repaired
//! ("tot ype" -> "to type", "gof or" -> "go for", "ingrootte" -> "in grootte").
//!
//! Per finished chunk (lag 1, the chunk before the one just finished):
//! 1. Flag (no LLM): letters no dictionary knows, a rare short dictionary
//!    entry ("ype", "nd"), or punctuation between letters ("Let;a").
//!    Mid-sentence capitals no dictionary knows are names: never flagged.
//! 2. Suggest: for the window [i-1, i+1], word candidates (noisy channel,
//!    Hunspell, split into two words) for every suspicious chunk, combined,
//!    plus merged neighbours and moved spaces. Scored by
//!    ln P_channel(typed | H) + ln P_llm(H | left) + oov penalties; the gate decides.
//! 3. Rewrite (only if 2 did not pass the gate): the LLM continues the left
//!    context, token by token, constrained to stay a plausible typo of what
//!    was typed (a Levenshtein walk over the vocabulary trie). All beam items
//!    of a step are decoded in one batch. Its proposals join 2's hypotheses;
//!    same scoring and gate.

use std::cell::{Cell, RefCell};
use std::collections::{BTreeSet, HashMap, HashSet};
use std::rc::Rc;
use std::time::Instant;

use trailtype_core::{Channel, ContextScorer, Model, WordCheck};

use crate::bench::Bench;
use crate::tree::{Bound, Stop};
use crate::{Dicts, LlamaScorer, BEAM_BANK};

const LN10: f64 = std::f64::consts::LN_10;

#[derive(Clone, Debug)]
pub struct SpanConfig {
    /// Prepare a flagged chunk's left context while waiting for lookahead.
    pub prepare: bool,
    /// Two stages for slow CPUs: a decision may stop early (time budget, or a
    /// rewrite is needed) and be finished later, see `Stage` and tree.rs.
    /// Needs a scorer from `LlamaWeights::staged_scorer`.
    pub staged: bool,
    /// Optional CPU budget in distinct suffix histories per initial batch.
    pub score_tokens: Option<usize>,
    pub tau: f64,
    /// Relative weight of the LLM term when comparing final proposals.
    pub lm_weight: f64,
    /// Optional experimental cap on rewrite steps, excluding initial scoring.
    pub rewrite_steps: Option<usize>,
    /// Isolated typos rarely need a clause-length beam.
    pub adaptive_beam: bool,
    /// Combined split/transposition proposals, conservative literal
    /// guards and a shorter rewrite focused on the flagged chunk.
    pub focused: bool,
    /// Collect raw decision text only for explicit local tracing.
    pub trace_text: bool,
    /// Gate when the flagged word is Capitalised and unknown (maybe a name).
    pub tau_name: f64,
    pub left_words: usize,
    pub oov_penalty: f64,
    /// Whole-line check (llmfix): hypotheses per LLM call. Smaller lets a
    /// key stop the check sooner on a slow CPU.
    pub check_batch: usize,
    pub always_trusted_zipf: f64,
    /// Rewrites bring in dictionary words only (TT_KNOWN_REWRITES=0: off).
    pub known_rewrites: bool,
    /// Rank dictionary neighbours with the staged next-token row. Default on
    /// with Metal; TT_LLM_CANDS=1/0 forces it on/off.
    pub llm_cands: bool,
    /// A word no dictionary knows is certainly wrong: fix it with the best
    /// dictionary word once that has this share (TT_NONWORD_GATE; 1.0: off)
    /// and keeping the word has at most `nonword_keep`.
    pub nonword_gate: f64,
    pub nonword_keep: f64,
    pub rare_zipf: f64,
    pub suggest: bool,
    pub space_moves: bool,
    pub rewrite: bool,
    pub beam: usize,
    pub per_bucket: usize,
    pub budget_per_char: f64,
    pub budget_min: f64,
    pub max_cands: usize,
    pub slack: f64,
    pub slack_per_char: f64,
    pub progress_bonus: f64,
    /// Rewrite: tokens the LLM gives less than this log-probability are never tried.
    pub lm_floor: f64,
    /// Flag short real words that are usually slips ("ar", "lik", a lone "s").
    pub short_words: bool,
    /// ... when a word one keystroke away is this much more common (zipf).
    pub short_gap: f64,
    /// Flag words whose LLM log-probability in context is below this.
    pub surprise: Option<f64>,
    /// Detect the language of the text around a word and check it against
    /// that language's dictionary (union of all three when unsure).
    pub lang: bool,
    /// Posterior needed to trust the detected language.
    pub lang_conf: f64,
    /// In a confidently detected language, words up to this many letters that
    /// its dictionary doesn't know count as unknown when scoring ("ar", "lik"
    /// in English). 0 turns it off.
    pub lang_oov_len: usize,
    /// Weight of each older word in the language guess (nearest word 1.0,
    /// then this, this^2, ...), so a switch inside a sentence is followed.
    /// 1.0 weighs all words the same.
    pub lang_decay: f64,
    /// Never change only accents of a word at least this common (oke -> oké).
    pub accent_keep_zipf: f64,
}

impl Default for SpanConfig {
    fn default() -> Self {
        SpanConfig {
            prepare: false,
            staged: false,
            score_tokens: None,
            tau: 0.995,
            lm_weight: 1.0,
            rewrite_steps: None,
            adaptive_beam: std::env::var("TT_ADAPTIVE_BEAM").as_deref() != Ok("0"),
            focused: std::env::var("TT_FOCUSED").as_deref() != Ok("0"),
            trace_text: false,
            tau_name: 0.9995,
            left_words: 40,
            oov_penalty: 0.02f64.ln(),
            check_batch: 8,
            always_trusted_zipf: 5.0,
            llm_cands: match std::env::var("TT_LLM_CANDS").as_deref() {
                Ok("1") => true,
                Ok("0") => false,
                // Windows CPU: +16 ms on the worst Return for one more fix
                // in 41 (chat dev, 90 ms/key); not worth it there yet.
                _ => cfg!(feature = "metal"),
            },
            known_rewrites: std::env::var("TT_KNOWN_REWRITES").as_deref() != Ok("0"),
            nonword_gate: std::env::var("TT_NONWORD_GATE")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(0.9),
            nonword_keep: std::env::var("TT_NONWORD_KEEP")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(0.01),
            rare_zipf: 2.5,
            suggest: true,
            space_moves: true,
            rewrite: true,
            beam: 10,
            per_bucket: 2,
            budget_per_char: 3.0,
            budget_min: 12.0,
            max_cands: 24,
            slack: 6.0,
            slack_per_char: 2.0,
            progress_bonus: 2.0,
            lm_floor: -14.0,
            short_words: true,
            short_gap: 2.0,
            surprise: None,
            lang: true,
            lang_conf: 0.9,
            lang_oov_len: 3,
            lang_decay: 0.6,
            accent_keep_zipf: 3.0,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct SpanFix {
    pub start: usize,
    pub end: usize, // chunks [start, end) were replaced
    pub typed: String,
    pub fixed: String,
    pub posterior: f64,
    pub stage: &'static str,
}

/// Lower case without accents: "Oké" -> "oke".
fn fold(s: &str) -> String {
    s.to_lowercase()
        .chars()
        .map(|c| match c {
            'ä' | 'á' | 'à' | 'â' => 'a',
            'ö' | 'ó' | 'ô' => 'o',
            'ü' | 'ú' | 'û' => 'u',
            'é' | 'è' | 'ë' | 'ê' => 'e',
            'ï' | 'î' => 'i',
            'ç' => 'c',
            c => c,
        })
        .collect()
}

fn is_letter(c: char) -> bool {
    c.is_ascii_alphabetic() || "äöüÄÖÜßéèëïáóúàâêîôûç".contains(c)
}

const TOKEN_CHARS: &str = "abcdefghijklmnopqrstuvwxyz0123456789 .,;:!?'’\"-()äöüßéèëïáóúàâêîôûç";

/// (leading punctuation, core from first to last letter, trailing punctuation)
pub fn split_core(chunk: &str) -> (&str, &str, &str) {
    let first = chunk
        .char_indices()
        .find(|&(_, c)| is_letter(c))
        .map(|(i, _)| i);
    let Some(a) = first else {
        return (chunk, "", "");
    };
    let (b, c) = chunk
        .char_indices()
        .rev()
        .find(|&(_, c)| is_letter(c))
        .unwrap();
    let e = b + c.len_utf8();
    (&chunk[..a], &chunk[a..e], &chunk[e..])
}

fn first_upper(s: &str) -> bool {
    s.chars().next().is_some_and(char::is_uppercase)
}

fn first_lower(s: &str) -> bool {
    s.chars().next().is_some_and(char::is_lowercase)
}

fn capitalize(w: &str) -> String {
    let mut c = w.chars();
    match c.next() {
        Some(f) => f.to_uppercase().chain(c).collect(),
        None => String::new(),
    }
}

/// Punctuation that a fix must keep exactly (apostrophes and ';' excepted:
/// "Let;a" -> "Let's" is a slip on neighbouring keys).
fn punct(h: &str) -> String {
    h.chars()
        .filter(|c| !c.is_alphanumeric() && !c.is_whitespace() && !"'’;".contains(*c))
        .collect()
}

/// Copy the user's capitals onto the fix, word by word, where a typed word
/// and its fix start with the same letter (so a moved space doesn't carry
/// case to the wrong word): ALL CAPS stays all caps, Capital stays capital,
/// lower stays lower. The LLM must never change capitals by itself.
pub fn restore_case(typed: &str, fixed: &str) -> String {
    let tw: Vec<&str> = typed.split_whitespace().collect();
    let fw: Vec<&str> = fixed.split_whitespace().collect();
    // When a single chunk splits in the middle of the window, restore
    // case on its first piece too (e.g. "he wenthome" → "he went home").
    let n = if tw.len() == fw.len() {
        fw.len()
    } else {
        1 + tw.iter().zip(&fw).take_while(|(a, b)| a == b).count()
    }
    .min(tw.len());
    let mut out: Vec<String> = Vec::new();
    for (k, f) in fw.iter().enumerate() {
        let mut w = f.to_string();
        if k < n {
            let (_, tc, _) = split_core(tw[k]);
            let (fp, fc, fs) = split_core(f);
            let same_first = tc.chars().next().map(|c| c.to_lowercase().to_string())
                == fc.chars().next().map(|c| c.to_lowercase().to_string());
            // The first key itself may be wrong. If a replacement keeps
            // the rest of the word, that is still the same case position.
            let initial_slip = !tc.is_empty()
                && tc.chars().count() > 2
                && tc.chars().skip(1).eq(fc.chars().skip(1));
            let initial_swap = !same_first && {
                let mut letters = tc.to_lowercase().chars().collect::<Vec<_>>();
                if letters.len() >= 3 {
                    letters.swap(0, 1);
                    letters.into_iter().eq(fc.to_lowercase().chars())
                } else {
                    false
                }
            };
            if (same_first || initial_slip || initial_swap) && !fc.is_empty() {
                let letters: Vec<char> = tc.chars().filter(|c| c.is_alphabetic()).collect();
                let core = if letters.len() > 1 && letters.iter().all(|c| c.is_uppercase()) {
                    fc.to_uppercase()
                } else if first_upper(tc) {
                    capitalize(fc)
                } else {
                    let mut c = fc.chars();
                    c.next()
                        .map(|x| x.to_lowercase().chain(c).collect())
                        .unwrap_or_default()
                };
                w = format!("{fp}{core}{fs}");
            }
        }
        out.push(w);
    }
    out.join(" ")
}

/// A word with a capital after its first letter ("ParteienEinkommen").
fn inner_capital(h: &str) -> bool {
    h.split_whitespace()
        .any(|w| split_core(w).1.chars().skip(1).any(char::is_uppercase))
}

fn norm(h: &str) -> String {
    h.to_lowercase().replace('’', "'")
}

/// Protect machine-readable strings and explicit quotations, including
/// leading '#' and '@' that split_core would otherwise discard.
fn literal(chunk: &str) -> bool {
    let (pre, core, post) = split_core(chunk);
    chunk
        .chars()
        .any(|c| c.is_numeric() || "_/@#=\\:~‘“”`{}[]<>".contains(c))
        || core.contains(['.', '-', '+'])
        || pre.contains(['\'', '"'])
        || post.starts_with(['\'', '"', '’'])
}

/// A shifted space can look like camel case ("dieE lbe"). It is safe
/// to move just the space when every original letter and case survives.
pub(crate) fn safe_change(typed: &str, fixed: &str) -> bool {
    // Avoid splitting a name into two names or silently stripping a
    // prefix/suffix off a long unknown word to make a common one.
    if !typed.contains(' ') {
        let core = split_core(typed).1;
        if first_upper(core)
            && !inner_capital(typed)
            && fixed
                .split_whitespace()
                .skip(1)
                .any(|s| first_upper(split_core(s).1))
        {
            return false;
        }
        if !fixed.contains(' ') {
            let target = split_core(fixed).1;
            // Don't shorten initials or strip an inflection from a name.
            if first_upper(core)
                && (core.strip_suffix('s') == Some(target)
                    || (target.chars().count() == 1 && core.starts_with(target) && core != target))
            {
                return false;
            }
            // An explicitly typed accent is evidence even on a rare word.
            if !core.is_ascii() && target.is_ascii() && fold(core) == fold(target) {
                return false;
            }
            if core.chars().count() >= target.chars().count() + 2
                && target.chars().count() >= 3
                && (core.starts_with(target) || core.ends_with(target))
            {
                return false;
            }
        }
    }
    !typed.split_whitespace().any(literal)
        && (!inner_capital(typed)
            || typed
                .chars()
                .filter(|&c| c != ' ')
                .eq(fixed.chars().filter(|&c| c != ' ')))
}

// Keep the span pending until we can distinguish "X is a typo" from
// ordinary prose. A line rewrite can also see these incomplete prefixes.
pub(crate) fn pending_mention(chunks: &[String], i: usize) -> bool {
    match &chunks[i + 1..] {
        [is] => is.eq_ignore_ascii_case("is"),
        [is, a] => is.eq_ignore_ascii_case("is") && a.eq_ignore_ascii_case("a"),
        _ => false,
    }
}

// Keep a spelling when the surrounding words refer to it literally.
// Quotes are already covered by literal(). A correction verb alone is
// ambiguous: "replace X with Y" names X, "replace teh battery" doesn't.
pub(crate) fn mentioned(chunks: &[String], i: usize) -> bool {
    let next = chunks.get(i + 1).map(String::as_str);
    if pending_mention(chunks, i)
        || matches!(&chunks[i + 1..], [is, a, noun, ..]
            if is.eq_ignore_ascii_case("is") && a.eq_ignore_ascii_case("a")
            && split_core(noun).1.eq_ignore_ascii_case("typo"))
    {
        return true;
    }
    if i == 0 || crate::llmfix::ends_sentence(&chunks[i - 1]) {
        return false;
    }
    let prev = split_core(&chunks[i - 1]).1.to_lowercase();
    match prev.as_str() {
        "word" => i >= 2 && chunks[i - 2].eq_ignore_ascii_case("the"),
        "type" | "spell" | "spelled" | "spelling" => true,
        "fix" | "correct" | "replace" => {
            // Don't release a guess scored on "correct X" alone. Score
            // again with the object or preposition in view.
            next.is_none_or(|w| w.eq_ignore_ascii_case("to") || w.eq_ignore_ascii_case("with"))
        }
        "letter" | "typo" | "abbreviation" | "afkorting" | "buchstabe" => {
            split_core(&chunks[i]).1.chars().count() <= 5
        }
        _ => false,
    }
}

// A missing space plus swapped keys either side of it is a common two-hand
// slip. Only consider two nontrivial dictionary words.
fn transposed_splits(word: &[char], known: impl Fn(&str) -> bool) -> Vec<String> {
    let mut out = Vec::new();
    if word.len() < 6 || !word.iter().copied().all(is_letter) {
        return out;
    }
    let mut chars = word.to_vec();
    for cut in 2..=word.len() - 2 {
        if chars[cut - 1] == chars[cut] {
            continue;
        }
        chars.swap(cut - 1, cut);
        let l: String = chars[..cut].iter().collect();
        let r: String = chars[cut..].iter().collect();
        if known(&l) && known(&r) {
            out.push(format!("{l} {r}"));
        }
        chars.swap(cut - 1, cut);
    }
    out
}

// ---------- channel with spaces ----------

const P_SPACE_OMIT: f64 = 0.006;
const P_SPACE_INSERT: f64 = 0.003;
const P_SPACE_SUB: f64 = 0.004;

fn space_neighbour(c: char) -> bool {
    "cvbnm".contains(c)
}

/// The word channel plus space slips (run-together words, split words,
/// thumb on b/n/m instead of space).
pub struct SpanChannel {
    pub ch: Channel,
}

/// Alignment of generated (intended) text against the typed text, one row
/// per intended character: row[j] = best ln P(typed[..j] | intended so far).
#[derive(Clone, Debug)]
pub struct Align {
    prev2: Option<Rc<Vec<f64>>>,
    pub row: Rc<Vec<f64>>,
    c1: Option<char>,
}

impl Align {
    pub fn best(&self) -> f64 {
        self.row.iter().copied().fold(f64::NEG_INFINITY, f64::max)
    }
    pub fn full(&self) -> f64 {
        *self.row.last().unwrap()
    }
}

impl SpanChannel {
    fn sub(&self, w: char, t: char) -> f64 {
        if w == ' ' || t == ' ' {
            let other = if w == ' ' { t } else { w };
            return if space_neighbour(other) {
                P_SPACE_SUB.ln()
            } else {
                1e-5f64.ln()
            };
        }
        self.ch.sub(w, t)
    }
    fn ins(&self, t: char, prev: Option<char>, nxt: Option<char>) -> f64 {
        if t == ' ' {
            return P_SPACE_INSERT.ln();
        }
        self.ch.ins(t, prev, nxt)
    }
    fn omit(&self, w: char, prev: Option<char>) -> f64 {
        if w == ' ' {
            return P_SPACE_OMIT.ln();
        }
        self.ch.omit(w, prev)
    }

    /// ln P(typed | intended) over whole strings, spaces included.
    pub fn logp(&self, typed: &str, intended: &str) -> f64 {
        let t: Vec<char> = typed.to_lowercase().chars().collect();
        let w: Vec<char> = intended.to_lowercase().chars().collect();
        let (n, m) = (w.len(), t.len());
        const NEG: f64 = -1e9;
        let mut d = vec![vec![NEG; m + 1]; n + 1];
        d[0][0] = 0.0;
        for i in 0..=n {
            for j in 0..=m {
                if i == 0 && j == 0 {
                    continue;
                }
                let mut best = NEG;
                if i > 0 && j > 0 {
                    let step = if w[i - 1] == t[j - 1] {
                        self.ch.l_ok()
                    } else {
                        self.sub(w[i - 1], t[j - 1])
                    };
                    best = best.max(d[i - 1][j - 1] + step);
                }
                if i > 0 {
                    let prev = if i > 1 { Some(w[i - 2]) } else { None };
                    best = best.max(d[i - 1][j] + self.omit(w[i - 1], prev));
                }
                if j > 0 {
                    let prev = if i > 0 { Some(w[i - 1]) } else { None };
                    let nxt = if i < n { Some(w[i]) } else { None };
                    best = best.max(d[i][j - 1] + self.ins(t[j - 1], prev, nxt));
                }
                if i > 1
                    && j > 1
                    && w[i - 1] == t[j - 2]
                    && w[i - 2] == t[j - 1]
                    && w[i - 1] != w[i - 2]
                {
                    best = best.max(d[i - 2][j - 2] + self.ch.transpose(w[i - 2], w[i - 1]));
                }
                d[i][j] = best;
            }
        }
        d[n][m]
    }

    pub fn start(&self, typed: &[char]) -> Align {
        let mut row = vec![0.0];
        for j in 1..=typed.len() {
            let v = row[j - 1] + self.ins(typed[j - 1], None, None);
            row.push(v);
        }
        Align {
            prev2: None,
            row: Rc::new(row),
            c1: None,
        }
    }

    pub fn extend(&self, typed: &[char], st: &Align, ch: char) -> Align {
        let w = ch.to_lowercase().next().unwrap_or(ch);
        let prev = &st.row;
        let m = typed.len();
        let mut row = Vec::with_capacity(m + 1);
        row.push(prev[0] + self.omit(w, st.c1));
        for j in 1..=m {
            let step = if w == typed[j - 1] {
                self.ch.l_ok()
            } else {
                self.sub(w, typed[j - 1])
            };
            let mut best = prev[j - 1] + step;
            best = best.max(prev[j] + self.omit(w, st.c1));
            best = best.max(row[j - 1] + self.ins(typed[j - 1], Some(w), None));
            if let (Some(p2), Some(c1)) = (&st.prev2, st.c1) {
                if j > 1 && w == typed[j - 2] && c1 == typed[j - 1] && w != c1 {
                    best = best.max(p2[j - 2] + self.ch.transpose(c1, w));
                }
            }
            row.push(best);
        }
        Align {
            prev2: Some(st.row.clone()),
            row: Rc::new(row),
            c1: Some(w),
        }
    }
}

// ---------- vocabulary trie ----------

#[derive(Default)]
struct Node {
    kids: Vec<(char, u32)>,
    ids: Vec<i32>,
    parent: u32,
}

pub struct Trie {
    nodes: Vec<Node>,
    pub text: HashMap<i32, String>,
    leaf: Vec<(i32, u32)>, // (token, its node)
}

impl Trie {
    /// Follow the four-letter stem once, then consider only tokens in
    /// that subtree. The trie is lowercased, the token text preserves case.
    fn completions(&self, prefix: &str) -> Vec<i32> {
        let mut node = 0;
        for c in prefix.chars() {
            let Some(&(_, child)) = self.nodes[node].kids.iter().find(|(k, _)| *k == c) else {
                return Vec::new();
            };
            node = child as usize;
        }
        let mut stack = vec![node];
        let mut matches = Vec::new();
        while let Some(n) = stack.pop() {
            matches.extend(&self.nodes[n].ids);
            stack.extend(self.nodes[n].kids.iter().map(|&(_, i)| i as usize));
        }
        matches
    }

    pub fn build(llm: &LlamaScorer) -> Trie {
        let mut t = Trie {
            nodes: vec![Node::default()],
            text: HashMap::new(),
            leaf: Vec::new(),
        };
        for (id, bytes) in llm.pieces() {
            let Ok(piece) = String::from_utf8(bytes) else {
                continue;
            };
            let low = piece.to_lowercase();
            if piece.is_empty()
                || piece.chars().count() > 16
                || !low.chars().all(|c| TOKEN_CHARS.contains(c))
            {
                continue;
            }
            let mut n = 0usize;
            for c in low.chars() {
                n = match t.nodes[n].kids.iter().find(|(k, _)| *k == c) {
                    Some(&(_, x)) => x as usize,
                    None => {
                        t.nodes.push(Node {
                            parent: n as u32,
                            ..Node::default()
                        });
                        let x = t.nodes.len() - 1;
                        t.nodes[n].kids.push((c, x as u32));
                        x
                    }
                };
            }
            t.nodes[n].ids.push(id);
            t.leaf.push((id, n as u32));
            t.text.insert(id, piece);
        }
        t
    }
}

// ---------- the corrector ----------

pub struct SpanCorrector<'a, 'm> {
    pub model: &'a Model,
    pub chan: SpanChannel,
    pub dicts: &'a Dicts,
    pub llm: &'a LlamaScorer<'m>,
    pub trie: &'a Trie,
    pub cfg: SpanConfig,
    pub bench: RefCell<Bench>,
    pub counts: RefCell<HashMap<&'static str, u64>>,
    pub debug: bool,
    /// One JSON line per flagged span (the local decision log), drained by the caller.
    pub trace: RefCell<Vec<String>>,
    /// Languages of the text around the word being decided, as a bit mask
    /// (1 en, 2 de, 4 nl): one bit when clear, two right after a switch,
    /// None when unsure of all three.
    pub cur_lang: Cell<Option<u8>>,
    pub stage: Stage,
}

/// Channel alignment and dictionary checks are expensive. Compute them
/// once per unique candidate, keeping lexical order as a stable tiebreaker.
fn ranked(words: BTreeSet<String>, key: impl Fn(&String) -> f64, limit: usize) -> Vec<String> {
    let mut scores: Vec<_> = words.into_iter().map(|w| (key(&w), w)).collect();
    scores.sort_by(|a, b| b.0.total_cmp(&a.0));
    scores.into_iter().take(limit).map(|(_, w)| w).collect()
}

/// How far a staged decision may go, and whether it got there.
#[derive(Default)]
pub struct Stage {
    /// Allow the rewrite. Without it a word that needs one is unfinished.
    pub rewrite: Cell<bool>,
    /// The right neighbour is still being typed: prepare for any.
    pub ahead: Cell<bool>,
    /// The last decision was about a suspicious word.
    pub flagged: Cell<bool>,
    /// Set when the last decision stopped early. It decided nothing.
    pub stopped: Cell<Option<Stop>>,
    /// Set when the last decision needs the rewrite to finish.
    pub needs_rewrite: Cell<bool>,
    /// Avoid starting an uninterruptible dictionary scan at a timed Return.
    pub limited_flush: Cell<bool>,
    /// Score through the line ending with the line pass's neutral prefix.
    pub line_end: Cell<bool>,
    /// Finished rewrites: (left context, typed) -> proposals.
    rewrites: RefCell<HashMap<(String, String), Vec<String>>>,
    paused: RefCell<Option<PausedBeam>>,
}

impl Stage {
    pub fn unfinished(&self) -> bool {
        self.stopped.get().is_some() || self.needs_rewrite.get()
    }
}

/// What a staged decision needs to know about its candidates.
struct Question<'q> {
    /// Scores from an earlier round.
    scores: &'q HashMap<String, f64>,
    /// Index of the word in question.
    k: usize,
    tau: f64,
    /// "No fix passes the gate" is an answer too. It is not while a rewrite
    /// may still add candidates, because it leaves bounds instead of scores.
    or_none: bool,
}

impl Question<'_> {
    /// True if the missing scores cannot change which fix passes the gate.
    fn settled(&self, typed: &str, hyps: &[String], bounds: &[Bound]) -> bool {
        #[derive(Default)]
        struct Mass {
            known: f64,
            open: f64,
            best_known: f64,
            best_open: f64,
        }
        let words = typed.split_whitespace().count();
        let earlier = self.scores.iter().map(|(h, &v)| (h, v, true));
        let all: Vec<_> = hyps
            .iter()
            .zip(bounds)
            .map(|(h, b)| (h, b.value, b.exact))
            .chain(earlier)
            .collect();
        let top = all.iter().map(|x| x.1).fold(f64::NEG_INFINITY, f64::max);
        let mut groups: HashMap<String, Mass> = HashMap::new();
        for (h, v, exact) in all {
            let p = (v - top).exp();
            let g = groups
                .entry(SpanCorrector::group_key(h, words, self.k))
                .or_default();
            if exact {
                g.known += p;
                g.best_known = g.best_known.max(p);
            } else {
                g.open += p;
                g.best_open = g.best_open.max(p);
            }
        }
        let known: f64 = groups.values().map(|g| g.known).sum();
        let open: f64 = groups.values().map(|g| g.open).sum();
        // Certain to pass. Its own best reading must be known as well: that
        // decides whether the neighbours change too.
        let passes = |g: &Mass| {
            g.known >= self.tau * (known + open - g.open) && g.best_open < 1e-4 * g.best_known
        };
        let original = SpanCorrector::group_key(typed, words, self.k);
        let fails = |key: &String, g: &Mass| {
            let most = g.known + g.open;
            *key == original || most < self.tau * (most + known - g.known)
        };
        groups.values().any(passes) || (self.or_none && groups.iter().all(|(k, g)| fails(k, g)))
    }
}

// One interrupted rewrite. Keep the CPU search results for each step.
// The parent index refers to the previous beam. KV node ids would be
// unsafe here because the tree can recycle them between keystrokes.
struct PausedBeam {
    key: (String, String),
    steps: Vec<Vec<(usize, Item)>>,
}

#[derive(Clone)]
struct Item {
    ids: Vec<i32>,
    text: String,
    lp: f64,
    st: Align,
}

impl<'a, 'm> SpanCorrector<'a, 'm> {
    fn count(&self, k: &'static str) {
        *self.counts.borrow_mut().entry(k).or_default() += 1;
    }
    fn rec(&self, k: &'static str, t: Instant) {
        self.bench
            .borrow_mut()
            .record(k, t.elapsed().as_micros() as u64);
    }

    /// The words before chunk `a` that the LLM reads. Staged decisions move
    /// the start in steps of half the window. Sliding it at every word would
    /// throw the cached context of a long text away each time.
    fn left_text(&self, chunks: &[String], a: usize) -> String {
        let n = self.cfg.left_words;
        let start = if self.cfg.staged {
            let step = (n / 2).max(1);
            a.saturating_sub(n) / step * step
        } else {
            a.saturating_sub(n)
        };
        chunks[start..a].join(" ")
    }

    fn zipf(&self, w: &str) -> f64 {
        self.model.max_zipf(w)
    }

    /// Not suspicious: a dictionary word that is not very rare, or a very
    /// frequent web word. Rare short dictionary entries ("ype", "nd") are far
    /// more often slips than meant.
    pub fn word_ok(&self, core: &str) -> bool {
        if core.is_empty() {
            return true;
        }
        let core = core.replace('’', "'");
        let z = self.zipf(&core);
        if z >= self.cfg.always_trusted_zipf {
            return true;
        }
        if !self.dicts.valid(&core) {
            return false;
        }
        let n = core.chars().count();
        if n <= 2
            && z < 4.0
            && !["a", "i", "o", "u", "y", "ä", "ö", "ü", "é"]
                .contains(&core.to_lowercase().as_str())
        {
            return false;
        }
        z >= self.cfg.rare_zipf || n > 4
    }

    /// Language of the words before chunk `i`: this sentence first, topped up
    /// from the one before, at most 12 words, recent words weighing most.
    /// A bit mask of languages: the best one if it is clear, the best two if
    /// together they are (right after a switch), else None: then any of the
    /// three dictionaries counts.
    pub fn lang_of(&self, chunks: &[String], i: usize, sent_start: usize) -> Option<u8> {
        if !self.cfg.lang {
            return None;
        }
        let mut words: Vec<String> = Vec::new();
        let mut k = i;
        while k > 0 && words.len() < 12 {
            k -= 1;
            if k < sent_start && words.len() >= 4 {
                break; // enough from this sentence: don't let the previous one outvote it
            }
            let (_, core, _) = split_core(&chunks[k]);
            if !core.is_empty() {
                words.push(core.to_lowercase());
            }
        }
        if words.len() < 2 {
            return None;
        }
        let mut lp = [0.0f64; 3];
        // words[0] is the nearest word: it counts most
        let mut wt = 1.0;
        for w in &words {
            for (l, v) in lp.iter_mut().enumerate() {
                let z = self.model.zipf_in(w, l);
                *v += wt
                    * if z > 0.0 {
                        (z - 9.0) * LN10
                    } else {
                        -8.0 * LN10
                    };
            }
            wt *= self.cfg.lang_decay;
        }
        let m = lp.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let zs: f64 = lp.iter().map(|v| (v - m).exp()).sum();
        let mut ps: Vec<(usize, f64)> = lp
            .iter()
            .enumerate()
            .map(|(l, v)| (l, (v - m).exp() / zs))
            .collect();
        ps.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        if ps[0].1 >= self.cfg.lang_conf {
            Some(1 << ps[0].0)
        } else if ps[0].1 + ps[1].1 >= self.cfg.lang_conf {
            Some((1 << ps[0].0) | (1 << ps[1].0))
        } else {
            None
        }
    }

    /// word_ok_in for any language in the mask.
    fn word_ok_mask(&self, core: &str, mask: u8) -> bool {
        (0..3).any(|l| mask & (1 << l) != 0 && self.word_ok_in(core, l))
    }

    /// Like word_ok, but in one language: a word only Dutch knows is
    /// suspicious in an English sentence ("ar", "lik").
    fn word_ok_in(&self, core: &str, l: usize) -> bool {
        let core = core.replace('’', "'");
        let z = self.model.zipf_in(&core, l);
        if z >= self.cfg.always_trusted_zipf {
            return true;
        }
        if !self.dicts.valid_in(&core, l) {
            return false;
        }
        let n = core.chars().count();
        if n <= 2
            && z < 4.0
            && !["a", "i", "o", "u", "y", "ä", "ö", "ü", "é"]
                .contains(&core.to_lowercase().as_str())
        {
            return false;
        }
        z >= self.cfg.rare_zipf || n > 4
    }

    pub fn flagged(&self, chunks: &[String], i: usize, sent_start: bool) -> bool {
        if self.cfg.focused && (literal(&chunks[i]) || mentioned(chunks, i)) {
            return false;
        }
        let (_, core, _) = split_core(&chunks[i]);
        if core.is_empty()
            || core.chars().any(|c| c.is_ascii_digit())
            || core.contains(['@', '/', '-'])
        {
            return false;
        }
        // punctuation between letters ("Let;a"), apostrophes and hyphens excepted
        let cs: Vec<char> = core.chars().collect();
        let mut k = 0;
        while k < cs.len() {
            if !is_letter(cs[k]) {
                let s = k;
                while k < cs.len() && !is_letter(cs[k]) {
                    k += 1;
                }
                if s > 0 && k < cs.len() && cs[s..k].iter().any(|c| !"'’-".contains(*c)) {
                    return true;
                }
            }
            k += 1;
        }
        if first_upper(core) && !sent_start && !self.dicts.valid(core) {
            return false; // a name
        }
        if core.chars().skip(1).any(char::is_uppercase) {
            return false; // ACRONYM, camelCase
        }
        if let Some(l) = self.cur_lang.get() {
            if !self.word_ok_mask(core, l) {
                return true;
            }
        }
        !self.word_ok(core) || self.short_suspicious(core, sent_start)
    }

    /// A short real word that is far more often a slip: a lone letter other
    /// than a/i/o/u/y ("word s"), or a word of 2-3 letters with a much more
    /// common word one keystroke away ("ar" -> are, "lik" -> like).
    pub fn short_suspicious(&self, core: &str, sent_start: bool) -> bool {
        let n = core.chars().count();
        if !self.cfg.short_words || n > 3 || core.contains(['\'', '’']) {
            return false;
        }
        if first_upper(core) && !sent_start {
            return false; // "Yen", "Ed" mid-sentence: names, not slips ("Ar you" at a sentence start is checked)
        }
        let low = core.to_lowercase();
        if n == 1 {
            return !["a", "i", "o", "u", "y", "e", "ä", "ö", "ü", "é", "à"]
                .contains(&low.as_str());
        }
        let z = self.zipf(&low);
        self.model
            .candidates(&low, 1)
            .iter()
            .any(|c| *c != low && self.dicts.valid(c) && self.zipf(c) >= z + self.cfg.short_gap)
    }

    /// A lone letter that is not a word on its own ("word s with").
    fn lone_letter(&self, core: &str) -> bool {
        self.cfg.short_words
            && core.chars().count() == 1
            && !first_upper(core)
            && !["a", "i", "o", "u", "y", "e", "ä", "ö", "ü", "é", "à"]
                .contains(&core.to_lowercase().as_str())
    }

    /// The LLM finds this word very unlikely here (a real-word slip:
    /// "have" in a German sentence, "there" for "like").
    fn surprised(&self, chunks: &[String], i: usize, sent_start: bool) -> bool {
        let Some(t) = self.cfg.surprise else {
            return false;
        };
        let (_, core, _) = split_core(&chunks[i]);
        if core.is_empty()
            || core.chars().any(|c| c.is_ascii_digit())
            || core.contains(['@', '/'])
            || core.chars().skip(1).any(char::is_uppercase)
            || (first_upper(core) && !sent_start && !self.dicts.valid(core))
        {
            return false;
        }
        let ts = Instant::now();
        let words: Vec<&str> = chunks[..i]
            .iter()
            .flat_map(|c| c.split_whitespace())
            .collect();
        let left = words[words.len().saturating_sub(self.cfg.left_words)..].join(" ");
        let lead = if left.is_empty() { "" } else { " " };
        let lp = self
            .llm
            .suffix_logp(&left, &[format!("{lead}{}", chunks[i])])
            .map_or(0.0, |v| v[0]);
        self.rec("span: llm surprise check (every word)", ts);
        lp < t
    }

    pub(crate) fn oov_count(&self, text: &str) -> usize {
        text.split_whitespace()
            .enumerate()
            .filter(|(i, ch)| {
                let (_, core, _) = split_core(ch);
                if core.is_empty() || (first_upper(core) && *i > 0) {
                    return false;
                }
                if !self.word_ok(core) || self.lone_letter(core) {
                    return true;
                }
                // a short word the detected language doesn't know ("ar" in English)
                match self.cur_lang.get() {
                    Some(l) => {
                        core.chars().count() <= self.cfg.lang_oov_len && !self.word_ok_mask(core, l)
                    }
                    None => false,
                }
            })
            .count()
    }

    /// Restrict the alternative score to plausible English misspellings.
    /// The normal flag, name, quotation and code guards still apply.
    pub(crate) fn check_line_end(&self, chunks: &[String], i: usize, start: usize) -> bool {
        let word = &chunks[i];
        if word.len() > 64 {
            return false;
        }
        let core = split_core(word).1;
        core.len() >= 3
            && core.bytes().all(|c| c.is_ascii_lowercase())
            && !self.word_ok_in(core, 0)
            && self.lang_of(chunks, i, start).is_none_or(|mask| mask == 1)
    }

    pub(crate) fn word_cands(&self, core: &str, limit: usize) -> Option<Vec<String>> {
        self.shortlist(core, limit, false)
    }

    fn shortlist(&self, core: &str, limit: usize, fast: bool) -> Option<Vec<String>> {
        let t = core.to_lowercase();
        let tc: Vec<char> = t.chars().collect();
        let base: String = t
            .chars()
            .map(|c| if is_letter(c) { c } else { '\'' })
            .collect();
        let mut out = BTreeSet::new();
        let mut srcs = vec![t.clone()];
        if base != t {
            srcs.push(base);
        }
        let tb = Instant::now();
        for src in &srcs {
            for c in self.model.candidates(src, 2) {
                if c != t && (self.zipf(&c) >= 4.0 || self.dicts.valid(&c)) {
                    out.insert(c);
                }
            }
        }
        let key = |c: &String| {
            let cc: Vec<char> = c.chars().collect();
            self.chan.ch.logp(&tc, &cc) + self.zipf(c) * LN10
        };
        let mut out = ranked(out, key, limit);
        if self.cfg.space_moves && self.cfg.focused && !self.word_ok(core) {
            let splits = transposed_splits(&tc, |s| self.zipf(s) >= 3.5 && self.dicts.valid(s));
            out.splice(..0, splits);
        }
        self.rec("span: word candidates (channel)", tb);
        if self.cfg.space_moves && (out.len() < limit || self.cfg.focused) {
            let mut first = Vec::new();
            for cut in 1..tc.len() {
                let l: String = tc[..cut].iter().collect();
                let r: String = tc[cut..].iter().collect();
                let ok = |w: &str| {
                    self.dicts.valid(w)
                        && (w.chars().count() > 1 || ["a", "i", "o", "u", "y"].contains(&w))
                };
                if ok(&l) && ok(&r) {
                    if self.cfg.focused && self.zipf(&l) >= 3.5 && self.zipf(&r) >= 3.5 {
                        first.push(format!("{l} {r}"));
                    } else {
                        out.push(format!("{l} {r}"));
                    }
                }
            }
            out.splice(..0, first);
        }
        // Suggestions are appended after dictionary candidates. Don't run
        // three Hunspell searches when the caller would discard every result.
        // The line-end check has a fixed candidate source (the local
        // lexicon and splits). Never wait for a cold Hunspell scan at F.
        if self.cfg.suggest
            && !self.stage.line_end.get()
            && tc.len() >= 2
            && out.len() < limit
            && !fast
        {
            // A cold n-gram scan can take hundreds of ms. Defer the
            // entire decision rather than score an incomplete shortlist.
            if self.cfg.staged && !self.dicts.sugg.borrow().contains_key(core) {
                let stop = if self.stage.limited_flush.get() {
                    Some(Stop::Budget)
                } else {
                    self.llm.control.check(0).err()
                };
                if stop.is_some() {
                    self.stage.stopped.set(stop);
                    return None;
                }
            }
            let ts = Instant::now();
            for s in self.dicts.suggest(core, 4).into_iter().take(8) {
                if s.to_lowercase() != t && !out.contains(&s) {
                    out.push(s);
                }
            }
            self.rec("span: hunspell suggest", ts);
        }
        Some(out)
    }

    fn case(src: &str, w: &str) -> String {
        if first_upper(src) && first_lower(w) {
            capitalize(w)
        } else {
            w.to_string()
        }
    }

    /// Search whole words in the model vocabulary. The deletion index
    /// does not contain every two-edit neighbour. These words need no
    /// continuation decode to rank, even if the typed word spans tokens.
    fn context_words(
        &self,
        core: &str,
        left: &str,
        before: &str,
        typed: &str,
        spelling: Vec<String>,
    ) -> Option<Vec<String>> {
        if self.stage.limited_flush.get() {
            self.llm.candidate_batch();
        }
        let prefix = Instant::now();
        let row = self
            .llm
            .tree_word_row(left, before, typed, self.stage.ahead.get())
            .map_err(|why| {
                self.stage.stopped.set(Some(why));
            })
            .ok()?;
        self.rec("span: context prefix (llm)", prefix);
        let start = Instant::now();
        let mut pool = BTreeSet::new();
        for &(id, _) in &self.trie.leaf {
            if row.lp(id) < self.cfg.lm_floor {
                continue;
            }
            let Some(w) = self.trie.text[&id].strip_prefix(' ') else {
                continue;
            };
            if w.len().abs_diff(core.len()) > 1
                || w == core
                || !w.bytes().all(|c| c.is_ascii_lowercase())
                || crate::llmfix::edit_distance(core, w) > 2
                || !self.dicts.valid_in(w, 0)
            {
                continue;
            }
            pool.insert(w.to_owned());
        }
        // The channel and next-token log probability share the same
        // units. Discount unfinished words for their unscored suffix.
        // This estimate is used only to select proposals, never to vote.
        let has_choice = !pool.is_empty();
        let rank = |w: &String| {
            let ids = self.llm.tok(&format!(" {w}"));
            let lp = ids.first().map_or(f64::NEG_INFINITY, |id| row.lp(id.0));
            self.chan.logp(core, w) + self.cfg.lm_weight * lp
                - 3.0 * ids.len().saturating_sub(1) as f64
        };
        let mut words = spelling;
        // At Return bound the number of paths to extend, including
        // punctuation. At a space preserve the full spelling shortlist.
        if self.stage.limited_flush.get() && has_choice {
            pool.extend(
                words
                    .iter()
                    .filter(|w| w.contains(' ') || self.dicts.valid_in(w, 0))
                    .cloned(),
            );
            words = ranked(pool, rank, 3);
        } else {
            for w in ranked(pool, rank, 3) {
                if !words.contains(&w) {
                    self.count("context additions");
                    words.push(w);
                }
            }
        }
        self.rec("span: context candidates (cpu)", start);
        if !has_choice
            && self.stage.limited_flush.get()
            && words.len() < 8
            && !self.dicts.sugg.borrow().contains_key(core)
        {
            self.stage.stopped.set(Some(Stop::Budget));
            return None;
        }
        Some(words)
    }

    fn suggest_hyps(
        &self,
        chunks: &[String],
        a: usize,
        i: usize,
        b: usize,
        left: &str,
        widen: bool,
    ) -> Option<BTreeSet<String>> {
        let win: Vec<String> = chunks[a..b].to_vec();
        let k = i - a;
        let mut hyps = BTreeSet::new();
        let mut options: Vec<Vec<String>> = Vec::new();
        for (x, chunk) in win.iter().enumerate() {
            let (pre, core, post) = split_core(chunk);
            if x == k || (!core.is_empty() && self.flagged(&win, x, false)) {
                let n = if x == k { 8 } else { 3 };
                let mut opt = vec![chunk.clone()];
                let contextual = widen && x == k;
                let fast = contextual
                    && self.stage.limited_flush.get()
                    && !self.dicts.sugg.borrow().contains_key(core);
                let mut words = self.shortlist(core, n, fast)?;
                words.truncate(n);
                if contextual {
                    let lead = if left.is_empty() { "" } else { " " };
                    let before = if k == 0 {
                        String::new()
                    } else {
                        format!("{lead}{}", win[0])
                    };
                    words = self.context_words(
                        core,
                        left,
                        &before,
                        &format!("{lead}{}", win.join(" ")),
                        words,
                    )?;
                }
                for c in words {
                    opt.push(format!("{pre}{}{post}", Self::case(core, &c)));
                }
                options.push(opt);
            } else {
                options.push(vec![chunk.clone()]);
            }
        }
        let mut combos: Vec<Vec<String>> = vec![vec![]];
        for opt in &options {
            combos = combos
                .iter()
                .flat_map(|c| {
                    opt.iter()
                        .map(move |o| [c.clone(), vec![o.clone()]].concat())
                })
                .collect();
        }
        for c in combos.into_iter().take(64) {
            hyps.insert(c.join(" "));
        }
        if self.cfg.space_moves {
            for x in [k as isize - 1, k as isize] {
                if x < 0 || x as usize + 1 >= win.len() {
                    continue;
                }
                let x = x as usize;
                let (l, r) = (&win[x], &win[x + 1]);
                let joined = format!("{l}{r}");
                let mut cands = vec![joined.clone()];
                let mut more: Vec<String> = self
                    .model
                    .candidates(&joined.to_lowercase(), 1)
                    .into_iter()
                    .filter(|c| self.dicts.valid(c))
                    .collect();
                more.sort();
                cands.extend(more.into_iter().take(4));
                for jc in cands {
                    if self.word_ok(split_core(&jc).1) {
                        let mut new = win[..x].to_vec();
                        new.push(Self::case(l, &jc));
                        new.extend_from_slice(&win[x + 2..]);
                        hyps.insert(new.join(" "));
                    }
                }
                let jl: Vec<char> = joined.chars().collect();
                let ll = l.chars().count() as isize;
                for s in [-2isize, -1, 1, 2] {
                    let cut = ll + s;
                    if cut >= 1 && (cut as usize) < jl.len() {
                        let nl: String = jl[..cut as usize].iter().collect();
                        let nr: String = jl[cut as usize..].iter().collect();
                        if self.word_ok(split_core(&nl).1) && self.word_ok(split_core(&nr).1) {
                            let mut new = win[..x].to_vec();
                            new.push(nl);
                            new.push(nr);
                            new.extend_from_slice(&win[x + 2..]);
                            hyps.insert(new.join(" "));
                        }
                    }
                }
            }
        }
        hyps.remove(&win.join(" "));
        Some(hyps)
    }

    // ---------- constrained rewrite ----------
    /// Trie nodes on the path of at least one token the LLM gives >= floor.
    fn lm_allowed(&self, row: &[f32], floor: f32) -> Vec<bool> {
        let mut ok = vec![false; self.trie.nodes.len()];
        for &(id, mut n) in &self.trie.leaf {
            if row[id as usize] < floor {
                continue;
            }
            while !ok[n as usize] {
                ok[n as usize] = true;
                if n == 0 {
                    break;
                }
                n = self.trie.nodes[n as usize].parent;
            }
        }
        ok
    }

    fn matching_tokens(
        &self,
        typed: &[char],
        st: &Align,
        first: bool,
        lm_ok: &dyn Fn(usize) -> bool,
    ) -> Vec<(i32, Align)> {
        let base = st.best() - self.cfg.slack;
        let mut out = Vec::new();
        let mut stack: Vec<(usize, Align, usize)> = vec![(0, st.clone(), 0)];
        while let Some((n, s, depth)) = stack.pop() {
            if out.len() >= 3000 {
                break;
            }
            let node = &self.trie.nodes[n];
            if depth > 0 {
                for &id in &node.ids {
                    out.push((id, s.clone()));
                }
            }
            for &(c, kid) in &node.kids {
                if (first && depth == 0 && c != ' ') || !lm_ok(kid as usize) {
                    continue;
                }
                let s2 = self.chan.extend(typed, &s, c);
                if s2.best() >= base - self.cfg.slack_per_char * depth as f64 {
                    stack.push((kid as usize, s2, depth + 1));
                }
            }
        }
        out
    }

    /// None: stopped, try again later.
    fn rewrite(&self, left: &str, typed: &str) -> Option<Vec<String>> {
        let staged = self.cfg.staged;
        let key = staged.then(|| (left.to_string(), typed.to_string()));
        if let Some(done) = key
            .as_ref()
            .and_then(|k| self.stage.rewrites.borrow().get(k).cloned())
        {
            return Some(done);
        }
        if staged && !self.stage.rewrite.get() {
            self.stage.needs_rewrite.set(true);
            return None;
        }
        let stop = |why: Stop| self.stage.stopped.set(Some(why));
        let lead = if left.is_empty() { "" } else { " " };
        let target = format!("{lead}{typed}");
        let tchars: Vec<char> = target.to_lowercase().chars().collect();
        let nletters = typed.chars().filter(|c| *c != ' ').count();
        let budget = -(self
            .cfg
            .budget_min
            .max(self.cfg.budget_per_char * nletters as f64));
        let gamma = self.cfg.progress_bonus;
        let t0 = Instant::now();
        let mut nodes = Vec::new(); // staged: the beam's nodes in the tree
        let first_row = if staged {
            let root = self.llm.tree_beam(left).map_err(stop).ok()?;
            nodes.push(root);
            self.llm.tree_row(root).to_vec()
        } else {
            match self.llm.beam_start(left) {
                Some(row) => row,
                None => return Some(vec![]),
            }
        };
        self.rec("rewrite: prefix (llm)", t0);
        let mut beam = vec![Item {
            ids: vec![],
            text: String::new(),
            lp: 0.0,
            st: self.chan.start(&tchars),
        }];
        // The beam prunes plausible continuations when the typed ending
        // is several edits away. Try a few unconstrained one-token endings
        // with a shared stem, still subject to the same full-window score.
        let mut endings = Vec::new();
        if self.cfg.focused && typed.len() >= 6 && typed.chars().all(is_letter) {
            let low = typed.to_lowercase();
            let stem: String = low.chars().take(4).collect();
            for id in self.trie.completions(&format!("{lead}{stem}")) {
                let Some(w) = self.trie.text[&id].strip_prefix(lead) else {
                    continue;
                };
                if w.starts_with(&stem)
                    && w.len().abs_diff(low.len()) <= 2
                    && w != low
                    && w.chars().all(is_letter)
                    && self.word_ok(w)
                {
                    endings.push((first_row[id as usize], w.to_string()));
                }
            }
            endings.sort_by(|x, y| y.0.total_cmp(&x.0).then(x.1.cmp(&y.1)));
            endings.truncate(4);
            if self.debug {
                eprintln!("      endings {typed:?}: {endings:?}");
            }
        }
        let mut rows: Vec<Vec<f32>> = vec![first_row];
        let mut found: HashMap<String, f64> = HashMap::new();
        let max_steps = self.llm.n_tokens(&target) + 3;
        let max_steps = match self.cfg.rewrite_steps {
            Some(n) => max_steps.min(n),
            // A short, isolated word usually needs at most three tokens.
            // Longer inflected words and compounds can need more pieces.
            // Keep the original depth for interacting errors.
            None if self.cfg.adaptive_beam && !typed.contains(' ') => {
                max_steps.min(3.max(1 + nletters.div_ceil(3)))
            }
            None => max_steps,
        };
        let rank = |it: &Item| {
            it.lp
                + it.st
                    .row
                    .iter()
                    .enumerate()
                    .map(|(j, v)| v + gamma * j as f64)
                    .fold(f64::NEG_INFINITY, f64::max)
        };
        let advance = |beam: &[Item], rows: &[Vec<f32>]| {
            let tw = Instant::now();
            let mut cands: Vec<(usize, Item)> = Vec::new();
            let mut softmax_us = 0u64;
            for (p, (it, row)) in beam.iter().zip(rows).enumerate() {
                let tsm = Instant::now();
                let lse = if staged {
                    0.0 // already normalized
                } else {
                    let m = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    m + row.iter().map(|&x| (x - m).exp()).sum::<f32>().ln()
                };
                let allowed = self.lm_allowed(row, lse + self.cfg.lm_floor as f32);
                softmax_us += tsm.elapsed().as_micros() as u64;
                let lm_ok = |n: usize| allowed[n];
                for (tok, s2) in self.matching_tokens(
                    &tchars,
                    &it.st,
                    it.text.is_empty() && !lead.is_empty(),
                    &lm_ok,
                ) {
                    if s2.best() < budget || (row[tok as usize] - lse) < self.cfg.lm_floor as f32 {
                        continue;
                    }
                    let piece = &self.trie.text[&tok];
                    let mut ids = it.ids.clone();
                    ids.push(tok);
                    cands.push((
                        p,
                        Item {
                            ids,
                            text: format!("{}{}", it.text, piece),
                            lp: it.lp + (row[tok as usize] - lse) as f64,
                            st: s2,
                        },
                    ));
                }
            }
            self.bench
                .borrow_mut()
                .record("rewrite: softmax + lm pruning (cpu)", softmax_us);
            self.bench.borrow_mut().record(
                "rewrite: trie walk (cpu, per step)",
                tw.elapsed().as_micros() as u64 - softmax_us,
            );
            if cands.is_empty() {
                return Vec::new();
            }
            cands.sort_by(|a, b| rank(&b.1).partial_cmp(&rank(&a.1)).unwrap());
            let mut per: HashMap<usize, usize> = HashMap::new();
            let mut next: Vec<(usize, Item)> = Vec::new();
            for c in cands {
                let row = &c.1.st.row;
                let j = (0..row.len())
                    .max_by(|&x, &y| {
                        (row[x] + gamma * x as f64)
                            .partial_cmp(&(row[y] + gamma * y as f64))
                            .unwrap()
                    })
                    .unwrap();
                let e = per.entry(j).or_default();
                if *e < self.cfg.per_bucket {
                    *e += 1;
                    next.push(c);
                }
                if next.len() >= self.cfg.beam.min(BEAM_BANK) {
                    break;
                }
            }
            next
        };
        let mut steps = self
            .stage
            .paused
            .take()
            .filter(|p| Some(&p.key) == key.as_ref())
            .map(|p| p.steps)
            .unwrap_or_default();
        for step in 0..max_steps {
            if self.stage.limited_flush.get() {
                self.llm.control.check(0).map_err(stop).ok()?;
            }
            let next = if let Some(done) = steps.get(step) {
                self.count("resumed rewrite steps");
                done.clone()
            } else {
                let next = advance(&beam, &rows);
                if next.is_empty() {
                    break;
                }
                if staged {
                    steps.push(next.clone());
                }
                next
            };
            for (_, it) in &next {
                let full = it.st.full();
                if full >= budget && full >= it.st.best() - 1e-9 {
                    let h = it.text[lead.len()..].trim_start();
                    if !h.trim().is_empty() && !h.ends_with(' ') && norm(h) != norm(typed) {
                        let v = it.lp + full;
                        let e = found.entry(h.to_string()).or_insert(f64::NEG_INFINITY);
                        *e = e.max(v);
                    }
                }
            }
            if step + 1 == max_steps {
                break;
            }
            let td = Instant::now();
            if staged {
                let children: Vec<(usize, i32)> = next
                    .iter()
                    .map(|(p, it)| (nodes[*p], *it.ids.last().unwrap()))
                    .collect();
                // Walk the tree again, decoding only missing paths. We
                // need logits only for the first step still to search.
                nodes = match self.llm.tree_expand(&children) {
                    Ok(nodes) => nodes,
                    Err(why) => {
                        if why == Stop::Interrupted {
                            *self.stage.paused.borrow_mut() = Some(PausedBeam {
                                key: key.unwrap(),
                                steps,
                            });
                        }
                        stop(why);
                        return None;
                    }
                };
                if step + 1 == steps.len() {
                    rows = nodes
                        .iter()
                        .map(|&n| self.llm.tree_row(n).to_vec())
                        .collect();
                }
                self.rec("rewrite: beam step decode (llm)", td);
                self.count("rewrite beam steps");
                beam = next.into_iter().map(|(_, it)| it).collect();
                continue;
            }
            let children: Vec<(Option<usize>, i32, usize)> = next
                .iter()
                .map(|(p, it)| {
                    (
                        if step == 0 { None } else { Some(*p) },
                        *it.ids.last().unwrap(),
                        it.ids.len() - 1,
                    )
                })
                .collect();
            let Some(r) = self.llm.beam_step(&children) else {
                break;
            };
            self.rec("rewrite: beam step decode (llm)", td);
            self.count("rewrite beam steps");
            rows = r;
            beam = next.into_iter().map(|(_, it)| it).collect();
        }
        let mut f: Vec<(String, f64)> = found.into_iter().collect();
        f.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap().then(a.0.cmp(&b.0)));
        let mut results: Vec<_> = f.into_iter().take(6).map(|x| x.0).collect();
        for (_, w) in endings {
            if !results.contains(&w) {
                results.push(w);
            }
        }
        if let Some(key) = key {
            let mut memo = self.stage.rewrites.borrow_mut();
            if memo.len() >= 64 {
                memo.clear();
            }
            memo.insert(key, results.clone());
        }
        Some(results)
    }

    // ---------- scoring ----------
    /// The parts of a score that need no LLM: keys and unknown words.
    fn priors(&self, typed: &str, h: &str) -> (f64, f64) {
        let ch = if h == typed {
            self.chan.ch.logp_exact(typed.chars().count())
        } else {
            self.chan.logp(typed, h)
        };
        (ch, self.cfg.oov_penalty * self.oov_count(h) as f64)
    }

    /// `staged`: what a staged decision knows already and asks for. Its
    /// scores of candidates that cannot matter any more are upper bounds.
    fn score(
        &self,
        left: &str,
        typed: &str,
        hyps: &[String],
        staged: &Question,
    ) -> Option<HashMap<String, f64>> {
        let lead = if left.is_empty() { "" } else { " " };
        let t0 = Instant::now();
        if self.cfg.staged {
            // Include the probability of stopping here. Only the LLM sees
            // these delimiters, never the channel, grouping or output.
            let chat;
            let (left, end) = if self.stage.line_end.get() {
                chat = format!("{}{left}", crate::llmfix::NEUTRAL_LEFT);
                (chat.as_str(), "\n")
            } else {
                (left, "")
            };
            let sufs: Vec<String> = hyps.iter().map(|h| format!("{lead}{h}{end}")).collect();
            let priors: Vec<f64> = hyps
                .iter()
                .map(|h| self.priors(typed, h))
                .map(|(ch, unknown)| ch + unknown)
                .collect();
            let weight = self.cfg.lm_weight;
            let ahead = self.stage.ahead.get();
            let floor = staged
                .scores
                .values()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max);
            let scored = self
                .llm
                .tree_score(left, &sufs, &priors, weight, floor, ahead, &|b| {
                    !ahead && staged.settled(typed, hyps, b)
                });
            self.rec("span: llm score hypotheses", t0);
            return match scored {
                Ok(b) => Some(
                    hyps.iter()
                        .cloned()
                        .zip(b.iter().map(|b| b.value))
                        .collect(),
                ),
                Err(why) => {
                    self.stage.stopped.set(Some(why));
                    None
                }
            };
        }
        let mut out = HashMap::new();
        // Include "as typed" with all 24 proposals. A fixed limit of 24
        // paid for a second decode just to score the last candidate.
        for chunk in hyps.chunks(crate::MAX_SEQ - 1) {
            let sufs: Vec<String> = chunk.iter().map(|h| format!("{lead}{h}")).collect();
            // A missing batch (especially the one containing the original)
            // must never turn another batch into a certain correction.
            let lps = self.llm.suffix_logp(left, &sufs)?;
            if lps.len() != sufs.len() || !lps.iter().all(|v| v.is_finite()) {
                return None;
            }
            for (h, lp) in chunk.iter().zip(lps) {
                let (ch, unknown) = self.priors(typed, h);
                out.insert(h.clone(), ch + self.cfg.lm_weight * lp + unknown);
            }
        }
        self.rec("span: llm score hypotheses", t0);
        Some(out)
    }

    /// Hypotheses with the same key say the same about the target word `k`.
    fn group_key(h: &str, typed_words: usize, k: usize) -> String {
        let hw: Vec<&str> = h.split_whitespace().collect();
        if hw.len() == typed_words && k < typed_words {
            format!("w:{}", norm(hw[k]))
        } else {
            format!("h:{}", norm(h))
        }
    }

    /// The fix to apply and its posterior. Hypotheses that keep the number
    /// of words are grouped by what they do to the target word only (index
    /// `k` of the window): "I dont know" and "I don't know" both say kno ->
    /// know, so their probability adds up, and only the target word changes
    /// (its neighbours get their own decision). Hypotheses that move spaces
    /// count as a whole. Spellings that differ only in case or apostrophe
    /// style count as one; the user's capitals and apostrophe style win.
    /// Returns (target-only fix, its marginal posterior, the group's best whole
    /// hypothesis, that hypothesis' own posterior).
    fn post(
        scores: &HashMap<String, f64>,
        typed: &str,
        left: &str,
        k: usize,
    ) -> (String, f64, String, f64) {
        let m = scores.values().copied().fold(f64::NEG_INFINITY, f64::max);
        let z: f64 = scores.values().map(|v| (v - m).exp()).sum();
        let tw: Vec<&str> = typed.split_whitespace().collect();
        let curly = left.contains('’') || typed.contains('’');
        let style = |h: &str| usize::from(!h.contains(['\'', '’']) || h.contains('’') == curly);
        // key -> (mass, best (rank, applied text))
        let mut groups: HashMap<String, Group> = HashMap::new();
        for (h, &v) in scores {
            let hw: Vec<&str> = h.split_whitespace().collect();
            let key = Self::group_key(h, tw.len(), k);
            let (applied, case_ok) = if hw.len() == tw.len() && k < tw.len() {
                let mut out = tw.clone();
                out[k] = hw[k];
                (
                    out.join(" "),
                    usize::from(first_upper(hw[k]) == first_upper(tw[k])),
                )
            } else {
                let cm = hw
                    .iter()
                    .zip(&tw)
                    .filter(|(a, b)| first_upper(a) == first_upper(b))
                    .count();
                (h.clone(), cm)
            };
            let rank = (case_ok, style(&applied), v);
            let e = groups.entry(key).or_default();
            e.mass += (v - m).exp();
            if e.text.is_empty() || rank.partial_cmp(&e.rank) == Some(std::cmp::Ordering::Greater) {
                e.rank = rank;
                e.text = applied;
            }
            if e.whole.is_empty() || v > e.whole_score {
                e.whole_score = v;
                e.whole = h.clone();
            }
        }
        let best = groups
            .into_values()
            .max_by(|a, b| {
                a.mass
                    .partial_cmp(&b.mass)
                    .unwrap()
                    .then(a.text.cmp(&b.text))
            })
            .unwrap();
        // the whole hypothesis' own mass, case/apostrophe variants included
        let wm: f64 = scores
            .iter()
            .filter(|(h, _)| norm(h) == norm(&best.whole))
            .map(|(_, v)| (v - m).exp())
            .sum();
        (best.text, best.mass / z, best.whole, wm / z)
    }

    /// A read-only seed or a previous sentence can be in another language.
    /// Two common words in the same other language are poor reasons to
    /// rewrite the first one just to fit the preceding text.
    fn likely_switch(&self, chunks: &[String], i: usize) -> bool {
        let (Some(mask), Some(next)) = (self.cur_lang.get(), chunks.get(i + 1)) else {
            return false;
        };
        let core = split_core(&chunks[i]).1;
        let right = split_core(next).1;
        (0..3).any(|l| {
            mask & (1 << l) == 0
                && self.model.zipf_in(core, l) >= self.cfg.always_trusted_zipf
                && self.model.zipf_in(right, l) >= self.cfg.always_trusted_zipf
                && self.dicts.valid_in(core, l)
        })
    }

    /// Recheck with the right neighbour, including for a line proposal
    /// made before that neighbour existed. Two common words that are both
    /// at least ten times as frequent in German or Dutch as in English
    /// can start a switch even halfway through an English sentence.
    pub(crate) fn protected(&self, chunks: &[String], i: usize) -> bool {
        if mentioned(chunks, i) {
            return true;
        }
        let Some(next) = chunks.get(i + 1) else {
            return false;
        };
        let core = split_core(&chunks[i]).1;
        let right = split_core(next).1;
        (1..=2).any(|l| {
            [core, right].iter().all(|w| {
                let z = self.model.zipf_in(w, l);
                z >= self.cfg.always_trusted_zipf && z >= self.model.zipf_in(w, 0) + 1.0
            }) && self.dicts.valid_in(core, l)
        })
    }

    /// Apply the same lexical vetoes to the winning span and line edits.
    /// Keep moved spaces and contractions out of the single-word rules.
    pub(crate) fn safe_replacement(&self, typed: &str, fixed: &str) -> bool {
        if !safe_change(typed, fixed) {
            return false;
        }
        if typed.contains(' ') {
            return true;
        }
        if fixed.contains(' ') {
            // Two uncommon components alone are weak evidence against a compound.
            return fixed.replace(' ', "") != typed
                || fixed
                    .split_whitespace()
                    .any(|w| self.zipf(split_core(w).1) >= self.cfg.always_trusted_zipf);
        }
        let src = split_core(typed).1;
        let dst = split_core(fixed).1;
        if src == dst || !src.chars().chain(dst.chars()).all(char::is_alphabetic) {
            return true;
        }
        let n = src.chars().count();
        let z = self.zipf(src);
        // A short form with independent usage needn't be a misspelling of
        // another uncommon word several edits away. A swap counts as one.
        if n <= 5
            && z > 0.0
            && self.zipf(dst) < 4.0
            && crate::llmfix::edit_distance(&src.to_lowercase(), &dst.to_lowercase()) > 1
        {
            return false;
        }
        if first_upper(src)
            && self.dicts.valid(src)
            && self.dicts.valid(dst)
            && !(0..3).any(|l| self.dicts.valid_in(src, l) && self.dicts.valid_in(dst, l))
        {
            return false; // a capitalised word crossing dictionary languages
        }
        // A grammatical preference between common inflections isn't a typo.
        let ending = n >= 4
            && n == dst.chars().count()
            && src.chars().take(n - 1).eq(dst.chars().take(n - 1));
        !(ending
            && z >= 4.0
            && (0..3).any(|l| {
                self.model.zipf_in(src, l) >= 4.0
                    && self.model.zipf_in(dst, l) >= 4.0
                    && self.dicts.valid_in(src, l)
                    && self.dicts.valid_in(dst, l)
            }))
    }

    fn plausible_compound(&self, word: &str) -> bool {
        if word.chars().count() < 8 {
            return false;
        }
        word.char_indices().skip(3).any(|(i, _)| {
            let (left, right) = word.split_at(i);
            right.chars().count() >= 4
                && (1..=2).any(|l| self.dicts.valid_in(left, l) && self.dicts.valid_in(right, l))
        })
    }

    /// No decision or proposal is retained. The next decision recomputes
    /// the language, window and token IDs, including after a withdrawal.
    /// Staged: read the text before chunk `a` while there is nothing else to
    /// do, in batches of eight tokens or more.
    pub(crate) fn warm(&self, chunks: &[String], a: usize) -> Option<Stop> {
        let t = Instant::now();
        let stop = self.llm.tree_warm(&self.left_text(chunks, a), 8).err();
        self.rec("ahead: read context", t);
        stop
    }

    /// The line-end check reads the same text after the neutral chat
    /// lead-in, a separate branch of the tree. Read it ahead too, so a
    /// check after the ordinary decision at Return finds it ready.
    pub(crate) fn warm_line_end(&self, chunks: &[String], a: usize) -> Option<Stop> {
        let t = Instant::now();
        let left = format!(
            "{}{}",
            crate::llmfix::NEUTRAL_LEFT,
            self.left_text(chunks, a)
        );
        let stop = self.llm.tree_warm(&left, 1).err();
        self.rec("ahead: read line-end context", t);
        stop
    }

    pub(crate) fn prepare(&self, chunks: &[String], i: usize, frozen: usize, sent_start: usize) {
        let a = frozen.max(i.saturating_sub(1));
        if chunks[a..=i].iter().any(|w| w.len() > 64) {
            return;
        }
        self.cur_lang.set(self.lang_of(chunks, i, sent_start));
        if !self.flagged(chunks, i, i == sent_start) {
            return;
        }
        let t = Instant::now();
        let left = self.left_text(chunks, a);
        self.llm.prepare(&left);
        // This populates the dictionary's own bounded suggestion cache
        // only if suggestions can actually enter the shortlist.
        let _ = self.word_cands(split_core(&chunks[i]).1, 8);
        self.rec("span: prepare flagged", t);
    }

    pub fn decide(
        &self,
        chunks: &[String],
        i: usize,
        frozen: usize,
        sent_start: usize,
    ) -> Option<SpanFix> {
        self.stage.stopped.set(None);
        self.stage.needs_rewrite.set(false);
        self.stage.flagged.set(false);
        // An oversized neighbour would also enter merge generation and
        // dynamic programming even if the target itself is short.
        if chunks[i.saturating_sub(1)..chunks.len().min(i + 2)]
            .iter()
            .any(|w| w.len() > 64)
        {
            return None;
        }
        let tf = Instant::now();
        self.cur_lang.set(self.lang_of(chunks, i, sent_start));
        if self.cfg.focused && (i == sent_start || i == frozen) && self.likely_switch(chunks, i) {
            self.count("possible language switch");
            return None;
        }
        let mut fl = self.flagged(chunks, i, i == sent_start);
        self.rec("span: flag check", tf);
        if !fl && self.surprised(chunks, i, i == sent_start) {
            fl = true;
            self.count("flagged by llm surprise");
        }
        if !fl {
            return None;
        }
        self.count("flagged");
        self.stage.flagged.set(true);
        let t0 = Instant::now();
        let a = frozen.max(i.saturating_sub(1));
        let b = chunks.len().min(i + 2);
        let typed = chunks[a..b].join(" ");
        // Each chunk is already one whitespace-delimited word. Don't
        // rescan the entire document to retain just the last 40 words.
        let left = self.left_text(chunks, a);
        let ts = Instant::now();
        let p0 = punct(&typed);
        let caps_ok = inner_capital(&typed);
        let shape_ok = |h: &String| punct(h) == p0 && (caps_ok || !inner_capital(h));
        let (pre, core, _) = split_core(&chunks[i]);
        let widen = self.cfg.llm_cands
            && self.cfg.staged
            && i > 0
            && pre.is_empty()
            && (3..=14).contains(&core.len())
            && core.bytes().all(|c| c.is_ascii_lowercase())
            && !self.word_ok(core)
            && self.cur_lang.get().is_none_or(|m| m & 1 != 0);
        let mut candidates = self.suggest_hyps(chunks, a, i, b, &left, widen)?;
        // Missing initial letter at a sentence boundary: score the capital
        // form alongside lowercase. Do not recase unrelated words.
        if self.cfg.focused && i == sent_start && i > 0 && first_lower(&chunks[i]) {
            let mut win = chunks[a..b].to_vec();
            for w in self.model.candidates(&chunks[i], 1) {
                if w.chars().skip(1).eq(chunks[i].chars()) && self.word_ok(&w) {
                    win[i - a] = capitalize(&w);
                    candidates.insert(win.join(" "));
                }
            }
        }
        let hyps: BTreeSet<String> = candidates.into_iter().filter(|h| shape_ok(h)).collect();
        // keep the most plausible typos of what was typed
        let key = |h: &String| {
            self.chan.logp(&typed, h) + self.cfg.oov_penalty * self.oov_count(h) as f64
        };
        let hyps = ranked(hyps, key, self.cfg.max_cands);
        self.rec("span: build hypotheses", ts);
        let mut all = vec![typed.clone()];
        all.extend(hyps);
        if let Some(limit) = self.cfg.score_tokens {
            let keep = self.llm.fitting_candidates(&left, &all, limit);
            if keep < all.len() {
                self.count("bounded shortlist");
                if keep < 2 {
                    self.count("insufficient alternatives");
                    self.rec("span: decide (flagged, total)", t0);
                    return None;
                }
                all.truncate(keep);
            }
        }
        let k = i - a;
        let focused = self.cfg.focused;
        let core = split_core(&chunks[i]).1;
        // A capitalised word no dictionary knows is often a name, even at the
        // start of a sentence: it needs a much clearer case.
        let (_, tcore, _) = split_core(&chunks[i]);
        let tau = if first_upper(tcore) && !self.dicts.valid(tcore) {
            self.cfg.tau_name.max(self.cfg.tau)
        } else {
            self.cfg.tau
        };
        let foreign = self
            .cur_lang
            .get()
            .is_some_and(|lang| !self.word_ok_mask(core, lang));
        let uncertain_neighbour = (a..b).any(|j| {
            j != i && {
                let other = split_core(&chunks[j]).1;
                !other.is_empty() && !self.word_ok(other) && !literal(&chunks[j])
            }
        });
        // Use the entire span for interacting errors. Spending a long beam
        // search on a single short abbreviation rarely helps.
        let try_rewrite = !focused
            || (core.chars().count() >= 3
                && (!self.word_ok(core) || foreign || uncertain_neighbour));
        let may_rewrite = self.cfg.rewrite && try_rewrite;
        // A lone error only rewrites its own word, for any right neighbour.
        let (prefix, part) = if focused && !uncertain_neighbour {
            (self.left_text(chunks, i), chunks[i].clone())
        } else {
            (left.clone(), typed.clone())
        };
        // Stage one only asks whether a rewrite is needed if it has none.
        let rewrite_now = may_rewrite && {
            !self.cfg.staged
                || self.stage.rewrite.get()
                || self
                    .stage
                    .rewrites
                    .borrow()
                    .contains_key(&(prefix.clone(), part.clone()))
        };
        // A staged decision that stops here or in the rewrite returns early
        // without a decision. Its caller repeats it (see `Stage`).
        let mut scores = self.score(
            &left,
            &typed,
            &all,
            &Question {
                scores: &HashMap::new(),
                k,
                tau,
                // Failing tau alone does not settle a non-word. Unfinished
                // competitors still carry upper bounds at that point.
                or_none: !rewrite_now && !widen,
            },
        )?;
        let (mut best, mut post, mut whole, mut whole_post) = Self::post(&scores, &typed, &left, k);
        let mut stage = "suggest";
        let unresolved = norm(&best) == norm(&typed) || post < self.cfg.tau;
        if unresolved && may_rewrite {
            self.count("rewrites");
            let tr = Instant::now();
            let proposals = if focused && !uncertain_neighbour {
                // Generate only the uncertain word. Score its continuation
                // together with the original right neighbour, as before.
                self.rewrite(&prefix, &part)?
                    .into_iter()
                    .map(|candidate| {
                        let mut win = chunks[a..b].to_vec();
                        win[k] = candidate;
                        win.join(" ")
                    })
                    .collect()
            } else {
                self.rewrite(&prefix, &part)?
            };
            // The LLM knows common misspellings ("grammer"): a rewrite may
            // only bring in words the dictionaries know, or it splits the
            // vote with the real word.
            let typed_words: HashSet<&str> = typed.split_whitespace().collect();
            let new: Vec<String> = proposals
                .into_iter()
                .filter(|h| !scores.contains_key(h) && shape_ok(h))
                .filter(|h| {
                    !self.cfg.known_rewrites
                        || h.split_whitespace()
                            .all(|w| typed_words.contains(w) || self.word_ok(split_core(w).1))
                })
                .collect();
            if !new.is_empty() {
                let more = self.score(
                    &left,
                    &typed,
                    &new,
                    &Question {
                        scores: &scores,
                        k,
                        tau,
                        or_none: true,
                    },
                )?;
                scores.extend(more);
            }
            self.rec("rewrite: total", tr);
            (best, post, whole, whole_post) = Self::post(&scores, &typed, &left, k);
            if new.contains(&best) {
                stage = "rewrite";
            }
        }
        self.rec("span: decide (flagged, total)", t0);
        if self.debug {
            let mut top: Vec<(&String, &f64)> = scores.iter().collect();
            top.sort_by(|x, y| y.1.partial_cmp(x.1).unwrap());
            let s: Vec<String> = top
                .iter()
                .take(4)
                .map(|(h, v)| format!("{h:?}:{v:.1}"))
                .collect();
            eprintln!("      [{stage}] {typed:?} post={post:.3} {}", s.join("  "));
        }
        // Accents only, on a common word: that is spelling style, not a slip.
        let accent_only = {
            let bw: Vec<&str> = best.split_whitespace().collect();
            let tw: Vec<&str> = typed.split_whitespace().collect();
            bw.len() == tw.len()
                && k < tw.len()
                && bw[k] != tw[k]
                && fold(bw[k]) == fold(tw[k])
                && self.zipf(&tw[k].to_lowercase()) >= self.cfg.accent_keep_zipf
        };
        // Don't project half of a joint correction onto a tiny fragment
        // when the best reading depends on changing its neighbour too.
        let partial = focused
            && tcore.chars().count() <= 2
            && whole_post < tau
            && norm(&whole) != norm(&best);
        // "thr", "grmmer": no reader wants them kept. When keeping them is
        // (nearly) ruled out, the best dictionary word wins if it is the
        // majority reading, even when another one is close ("that"/"this").
        let nonword_ok = || {
            let bw: Vec<&str> = best.split_whitespace().collect();
            let tw: Vec<&str> = typed.split_whitespace().collect();
            let m = scores.values().copied().fold(f64::NEG_INFINITY, f64::max);
            let z: f64 = scores.values().map(|v| (v - m).exp()).sum();
            let keep: f64 = scores
                .iter()
                .filter(|(h, _)| norm(h) == norm(&typed))
                .map(|(_, v)| (v - m).exp())
                .sum::<f64>()
                / z;
            post >= self.cfg.nonword_gate
                && keep <= self.cfg.nonword_keep
                && !first_upper(tcore)
                && tcore.chars().count() >= 2
                && !self.dicts.valid(tcore)
                && self.zipf(&tcore.to_lowercase()) < self.cfg.rare_zipf
                && bw.len() == tw.len()
                && k < bw.len()
                && self.word_ok(split_core(bw[k]).1)
                // A slip rarely loses or gains two letters: "frotog" is not "frog".
                && split_core(bw[k]).1.chars().count().abs_diff(tcore.chars().count()) <= 1
        };
        let reject = if norm(&best) == norm(&typed) {
            Some("kept-as-typed")
        } else if accent_only {
            Some("accent-only")
        } else if partial {
            Some("ambiguous-neighbours")
        } else if post < tau && !nonword_ok() {
            Some("under-gate")
        } else {
            None
        };
        if post < tau && reject.is_none() {
            self.count("fixes by the non-word gate");
        }
        let record = |reason: &str, choice: &str, probability: f64| {
            if !self.cfg.trace_text {
                return;
            }
            use crate::bench::json_str;
            self.trace.borrow_mut().push(format!(
                r#"{{"typed":{},"best":{},"posterior":{:.6},"reason":"{reason}","stage":"{stage}","hypotheses":{},"total_us":{}}}"#,
                json_str(&typed), json_str(choice), probability, scores.len(), t0.elapsed().as_micros()
            ));
        };
        if let Some(reason) = reject {
            record(reason, &best, post);
            return None;
        }
        // Change the neighbours too (moved spaces, two slips in a row) only if
        // that exact whole hypothesis passes the gate on its own.
        if whole_post >= tau && norm(&whole) != norm(&typed) {
            best = whole;
            post = whole_post;
        }
        let mut fixed = restore_case(&typed, &best);
        if focused {
            // If the initial letter went missing, the typed case on the
            // second letter says nothing about the initial's case.
            let mut words: Vec<_> = fixed.split_whitespace().map(str::to_owned).collect();
            if i == sent_start
                && i > 0
                && words.len() == b - a
                && first_lower(tcore)
                && first_lower(&words[k])
                && words[k].chars().skip(1).eq(chunks[i].chars())
            {
                words[k] = capitalize(&words[k]);
                fixed = words.join(" ");
            }
        }
        if fixed == typed {
            record("kept-as-typed", &fixed, post);
            return None;
        }
        // Only the chunks that change: fewer keys, less to go wrong, and the
        // neighbours stay open for their own decision.
        let (mut start, mut end) = (a, b);
        let mut t: Vec<&str> = typed.split_whitespace().collect();
        let mut w: Vec<&str> = fixed.split_whitespace().collect();
        while t.len() > 1 && w.len() > 1 && t[0] == w[0] {
            t.remove(0);
            w.remove(0);
            start += 1;
        }
        while t.len() > 1 && w.len() > 1 && t[t.len() - 1] == w[w.len() - 1] {
            t.pop();
            w.pop();
            end -= 1;
        }
        let changed = t.join(" ");
        let mut replacement = w.join(" ");
        if focused {
            if !self.safe_replacement(&changed, &replacement)
                || (start..end).any(|j| self.protected(chunks, j))
            {
                record("protected", &fixed, post);
                return None;
            }
            if !changed.contains(['\'', '’']) && replacement.contains(['\'', '’']) {
                // Use the nearest actual contraction, leaving unchanged
                // neighbours and any original punctuation byte-for-byte intact.
                if let Some(style) = chunks[..start]
                    .iter()
                    .rev()
                    .take(self.cfg.left_words)
                    .find_map(|s| {
                        split_core(s)
                            .1
                            .chars()
                            .rev()
                            .find(|&c| c == '\'' || c == '’')
                    })
                {
                    replacement = replacement.replace(['\'', '’'], &style.to_string());
                }
            }
            // Without the Hunspell alternatives, require the actual spelling
            // in the English dictionary. A proper name that only matches
            // after capitalisation is not a lowercase replacement.
            if self.stage.line_end.get()
                && w.iter()
                    .any(|word| !self.dicts.d[0].check(split_core(word).1))
            {
                record("unverified-line-ending", &fixed, post);
                return None;
            }
            // Avoid fabricating rare alternatives to a technical term, or
            // rewriting a plausible Dutch/German compound as another rarity.
            for word in &w {
                let target = split_core(word).1;
                if !t.contains(word)
                    && !target.is_empty()
                    && !self.word_ok(target)
                    && self.zipf(target) < 3.0
                {
                    record("unverified-replacement", &fixed, post);
                    return None;
                }
            }
            if t.len() == 1 && w.len() == 1 {
                let original = split_core(t[0]).1;
                let target = split_core(w[0]).1;
                if self.zipf(target) < 3.0 && self.plausible_compound(original) {
                    record("possible-compound", &fixed, post);
                    return None;
                }
            }
        }
        self.count(if stage == "rewrite" {
            "fixes by rewrite"
        } else {
            "fixes by suggest"
        });
        if self.cfg.trace_text {
            let mut final_words = chunks[a..start].to_vec();
            final_words.push(replacement.clone());
            final_words.extend_from_slice(&chunks[end..b]);
            record("fixed", &final_words.join(" "), post);
        }
        Some(SpanFix {
            start,
            end,
            typed: changed,
            fixed: replacement,
            posterior: post,
            stage,
        })
    }

    /// Simulate typing `text` chunk by chunk; returns the text after fixes.
    pub fn run(&self, text: &str) -> (String, Vec<SpanFix>) {
        let src: Vec<&str> = text.split_whitespace().collect();
        let mut out: Vec<String> = Vec::new();
        let mut fixes = Vec::new();
        let mut frozen = 0usize;
        let mut sent_start = 0usize;
        for k in 0..=src.len() {
            let done = k == src.len();
            if !done {
                out.push(src[k].to_string());
            }
            let n = out.len() as isize;
            let targets: Vec<isize> = if done {
                vec![n - 2, n - 1]
            } else {
                vec![n - 2]
            };
            for i in targets {
                if i < 0 || (i as usize) < frozen {
                    continue;
                }
                let i = i as usize;
                if i >= out.len() {
                    continue;
                }
                if let Some(f) = self.decide(&out, i, frozen, sent_start) {
                    let new: Vec<String> = f.fixed.split_whitespace().map(String::from).collect();
                    out.splice(f.start..f.end, new.iter().cloned());
                    frozen = f.start + new.len();
                    fixes.push(f);
                }
            }
            if !done && src[k].ends_with(['.', '!', '?']) {
                sent_start = out.len();
            }
        }
        (out.join(" "), fixes)
    }
}

// ---------- evaluation ----------

/// Word-level diff opcodes like Python's difflib: (tag, a1, a2, b1, b2).
pub fn opcodes(a: &[&str], b: &[&str]) -> Vec<(char, usize, usize, usize, usize)> {
    let (n, m) = (a.len(), b.len());
    let mut l = vec![vec![0usize; m + 1]; n + 1];
    for i in (0..n).rev() {
        for j in (0..m).rev() {
            l[i][j] = if a[i] == b[j] {
                l[i + 1][j + 1] + 1
            } else {
                l[i + 1][j].max(l[i][j + 1])
            };
        }
    }
    let mut ops = Vec::new();
    let (mut i, mut j) = (0, 0);
    let (mut si, mut sj) = (0, 0);
    let flush = |ops: &mut Vec<_>, si: usize, i: usize, sj: usize, j: usize| {
        if si < i || sj < j {
            let tag = if si < i && sj < j {
                'r'
            } else if si < i {
                'd'
            } else {
                'i'
            };
            ops.push((tag, si, i, sj, j));
        }
    };
    while i < n || j < m {
        if i < n && j < m && a[i] == b[j] {
            flush(&mut ops, si, i, sj, j);
            ops.push(('e', i, i + 1, j, j + 1));
            i += 1;
            j += 1;
            si = i;
            sj = j;
        } else if j < m && (i == n || l[i][j + 1] >= l[i + 1][j]) {
            j += 1;
        } else {
            i += 1;
        }
    }
    flush(&mut ops, si, i, sj, j);
    ops
}

#[derive(Default)]
struct Group {
    mass: f64,
    rank: (usize, usize, f64),
    text: String,
    whole: String,
    whole_score: f64,
}

/// (typed word range, gold word range, is an error)
type Unit = ((usize, usize), (usize, usize), bool);

#[derive(Default)]
pub struct SpanStats {
    pub errors: usize,
    pub clean: usize,
    pub right: usize,
    pub edits: usize,
    pub edits_right: usize,
    pub edits_false: usize,
    pub edits_wrong: usize,
    pub examples: Vec<(&'static str, String, String, String)>,
}

impl SpanStats {
    pub fn add_line(&mut self, typed: &str, gold: &str, out: &str) {
        let t: Vec<&str> = typed.split_whitespace().collect();
        let g: Vec<&str> = gold.split_whitespace().collect();
        let o: Vec<&str> = out.split_whitespace().collect();
        // units: (typed range, gold range, is error)
        let mut units: Vec<Unit> = Vec::new();
        for (op, a1, a2, b1, b2) in opcodes(&t, &g) {
            if op == 'e' {
                units.push(((a1, a2), (b1, b2), false));
            } else if op == 'r' && a2 - a1 == b2 - b1 {
                for x in 0..a2 - a1 {
                    units.push((
                        (a1 + x, a1 + x + 1),
                        (b1 + x, b1 + x + 1),
                        t[a1 + x] != g[b1 + x],
                    ));
                }
            } else {
                units.push(((a1, a2), (b1, b2), true));
            }
        }
        self.errors += units.iter().filter(|u| u.2).count();
        self.clean += units.iter().filter(|u| !u.2).count();
        for (op, a1, a2, c1, c2) in opcodes(&t, &o) {
            if op == 'e' {
                continue;
            }
            let cover: Vec<_> = units
                .iter()
                .filter(|u| {
                    (u.0 .0 < a2.max(a1 + 1) && u.0 .1 > a1) || (u.0 .0 == u.0 .1 && u.0 .0 == a1)
                })
                .collect();
            if cover.is_empty() {
                continue;
            }
            let ta = cover.iter().map(|u| u.0 .0).min().unwrap();
            let tb = cover.iter().map(|u| u.0 .1).max().unwrap();
            let ga = cover.iter().map(|u| u.1 .0).min().unwrap();
            let gb = cover.iter().map(|u| u.1 .1).max().unwrap();
            let oa = c1 as isize - (a1 as isize - ta as isize);
            let ob = c2 + (tb - a2.min(tb));
            let any_err = cover.iter().any(|u| u.2);
            self.edits += 1;
            let oseg = if oa >= 0 && ob <= o.len() && (oa as usize) <= ob {
                o[oa as usize..ob].join(" ")
            } else {
                String::from("?")
            };
            let gseg = g[ga..gb].join(" ");
            let kind = if any_err && oseg == gseg {
                self.edits_right += 1;
                self.right += cover.iter().filter(|u| u.2).count();
                "RIGHT"
            } else if !any_err {
                self.edits_false += 1;
                "FALSE"
            } else {
                self.edits_wrong += 1;
                "WRONG"
            };
            self.examples.push((kind, t[ta..tb].join(" "), oseg, gseg));
        }
    }

    pub fn row(&self, name: &str) -> String {
        let pct = |n: usize, total: usize| {
            if total == 0 {
                "n/a".to_string()
            } else {
                format!("{:.1}%", 100.0 * n as f64 / total as f64)
            }
        };
        let p = pct(self.edits_right, self.edits);
        let r = pct(self.right, self.errors);
        let fpk = if self.clean == 0 {
            "n/a".to_string()
        } else {
            format!(
                "{:.2}",
                1000.0 * self.edits_false as f64 / self.clean as f64
            )
        };
        format!(
            "{name:<10} errors={:>4} clean={:>5} precision={p:>6} recall={r:>6} false/1k={fpk:>5} edits={} right={} wrong={} false={}",
            self.errors,
            self.clean,
            self.edits,
            self.edits_right,
            self.edits_wrong,
            self.edits_false
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn core_split() {
        assert_eq!(split_core("(Let;a,"), ("(", "Let;a", ","));
        assert_eq!(split_core("..."), ("...", "", ""));
        assert_eq!(split_core("don’t?"), ("", "don’t", "?"));
    }

    #[test]
    fn case_restore() {
        assert_eq!(restore_case("badkgroune,", "Background,"), "background,");
        assert_eq!(restore_case("POS ameks", "Pos makes"), "POS makes");
        assert_eq!(restore_case("Serh zi", "sehr Zi"), "Sehr zi");
        assert_eq!(restore_case("dieE lbe.", "die Elbe."), "die Elbe.");
        assert_eq!(restore_case("En hety", "en het"), "En het");
        assert_eq!(punct("The proble-,"), "-,");
        assert_eq!(punct("Let;a go."), punct("Let's go."));
    }

    #[test]
    fn focused_guards() {
        for w in [
            "Q2",
            "@jenny",
            "https://example.test",
            "main.rs",
            "sys_var",
            "“ar”",
        ] {
            assert!(literal(w), "{w}");
        }
        assert!(!safe_change("iOS", "ios"));
        assert!(!safe_change("JSON", "John"));
        assert!(!safe_change("Maryanne", "Mary Anne"));
        assert!(!safe_change("planning", "plan"));
        assert!(!safe_change("Dynamos", "Dynamo"));
        assert!(!safe_change("Ax", "A"));
        assert!(!safe_change("café,", "cafe,"));
        assert!(safe_change("cafe", "café"));
        assert!(safe_change("Togehter", "Together"));
        assert!(safe_change("Goodmorning", "Good morning"));
        assert_eq!(restore_case("if oyu", "if You"), "if you");
        assert_eq!(restore_case("Oyu,", "you,"), "You,");
        assert!(!safe_change("@bob", "@rob"));
        assert!(safe_change("dieE lbe.", "die Elbe."));
        for w in ["wrold,", "don’t", "Let;a", "für", "maagroed"] {
            assert!(!literal(w), "{w}");
        }
        let words = ["Please", "spell", "lik", "again"].map(String::from);
        assert!(mentioned(&words, 2));
        assert!(!mentioned(&words, 3));
        assert_eq!(restore_case("he wenthome", "he Went home"), "he went home");
        assert_eq!(restore_case("a", "a b"), "a b");
        assert_eq!(
            restore_case("sounsd lretty", "Sounds Pretty"),
            "sounds pretty"
        );
        assert_eq!(restore_case("th eState,", "the State,"), "the State,");
    }

    #[test]
    fn mentions_in_running_text() {
        for (text, i, protected) in [
            ("Please type teh again", 2, true),
            ("Spell ziggurat slowly", 1, true),
            ("Look up the word flipe", 4, true),
            ("Replace teh", 1, true),
            ("Replace teh with the", 1, true),
            ("Correct amke to make", 1, true),
            ("Thsi is", 0, true),
            ("Thsi is a", 0, true),
            ("Perhaps thsi is a typo.", 1, true),
            ("Thsi is a red balloon", 0, false),
            ("Thsi is fine", 0, false),
            ("Can you correct thr sum?", 3, false),
            ("Fix thr latch", 1, false),
            ("Replace thr bulb", 1, false),
            ("What a spell! Thsi worked", 3, false),
        ] {
            let chunks: Vec<_> = text.split_whitespace().map(String::from).collect();
            assert_eq!(mentioned(&chunks, i), protected, "{text}");
        }
        for word in ["'teh'", "“teh”", "\"teh\""] {
            assert!(literal(word));
        }
    }

    #[test]
    fn missing_spaces_with_transpositions() {
        let known = |s: &str| ["maar", "goed", "take", "care"].contains(&s);
        assert_eq!(
            transposed_splits(&"maagroed".chars().collect::<Vec<_>>(), known),
            ["maar goed"]
        );
        assert_eq!(
            transposed_splits(&"takceare".chars().collect::<Vec<_>>(), known),
            ["take care"]
        );
        assert!(transposed_splits(&['a', 'b'], known).is_empty());
    }

    #[test]
    fn undefined_rates_are_not_perfect_scores() {
        let mut stats = SpanStats::default();
        assert_eq!(stats.row("empty").matches("n/a").count(), 3);
        stats.add_line("clean words", "clean words", "clean words");
        let row = stats.row("clean");
        assert_eq!(row.matches("n/a").count(), 2);
        assert!(row.contains("false/1k= 0.00"));
        stats.add_line("wrld", "world", "world");
        assert_eq!(stats.row("one").matches("100.0%").count(), 2);
    }

    #[test]
    fn diff_units() {
        let mut s = SpanStats::default();
        s.add_line(
            "I need tot ype it",
            "I need to type it",
            "I need to type it",
        );
        assert_eq!(
            (s.errors, s.right, s.edits_right, s.edits_false),
            (2, 2, 1, 0)
        );
        let mut s = SpanStats::default();
        s.add_line("go home now", "go home now", "go hime now");
        assert_eq!((s.edits_false, s.clean), (1, 3));
    }
}
