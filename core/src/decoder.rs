//! The Trailtype decoder (port of `proto/trailtype/decoder.py`).
//!
//! ```text
//! best = argmax_w  P(typed | w) * P(w | left) * P(right | w)
//! ```
//!
//! Applied conservatively: the word under the cursor is never touched, word
//! level fixes wait `lag` words, real-word fixes only at sentence end, nothing
//! below `tau`, undone fixes are never repeated.

use std::cell::RefCell;
use std::collections::HashSet;
use std::time::Instant;

/// What one decision did and how long it took (for benchmarks and the
/// local decision log). Contains the word and its best candidate, never more.
#[derive(Clone, Debug, Default)]
pub struct Decision {
    pub typed: String,
    pub best: String,
    pub posterior: f64,
    /// fixed | under-gate | kept-as-typed | name-rule | ineligible |
    /// real-word-waits | dictionary-word | llm-unavailable
    pub reason: &'static str,
    pub real: bool,
    pub candidates: usize,
    pub hyps_us: u64,
    pub rescore_us: u64,
    pub total_us: u64,
}

/// Spelling dictionaries (Hunspell EN/DE/NL in the helper). Optional: without
/// one the decoder behaves exactly like the Python reference without `--dicts`.
pub trait WordCheck {
    /// True if `word` (any case) is a real word in one of the dictionaries.
    fn valid(&self, word: &str) -> bool;
}

/// A context model (small LLM) that scores candidate continuations.
pub trait ContextScorer {
    /// ln P(suffix | prefix) for each suffix, or None if unavailable (then the
    /// decoder falls back to its n-gram scores).
    fn suffix_logp(&self, prefix: &str, suffixes: &[String]) -> Option<Vec<f64>>;
}

use crate::channel::Channel;
use crate::model::{is_word, lower, LangPost, Model, NLANGS};

#[derive(Clone, Debug)]
pub struct Config {
    pub lag: usize,
    pub tau_word: f64,
    pub tau_real: f64,
    pub min_len: usize,
    pub trusted_zipf: f64,
    pub oov_mass: f64,
    pub oov_name_boost: f64,
    pub rare_discount: f64,
    pub suspicious_gap: f64,
    pub real_word_pass: bool,
    pub lang_stickiness: f64,
    /// Word-list entries that no spelling dictionary knows ("teh").
    pub nondict_discount: f64,
    /// This frequent: real even if no dictionary has it ("okay", "google").
    pub always_trusted_zipf: f64,
    /// LLM rescoring: candidates per decision, context words left/right.
    pub llm_top_k: usize,
    pub llm_left_words: usize,
    pub llm_right_words: usize,
    /// Right context of the sentence-level pass; bounds its time per word.
    pub llm_right_words_real: usize,
}

impl Default for Config {
    fn default() -> Self {
        Config {
            lag: 1,
            tau_word: 0.99,
            tau_real: 0.995,
            min_len: 3,
            trusted_zipf: 3.5,
            oov_mass: 0.02,
            oov_name_boost: 200.0,
            rare_discount: 0.5,
            suspicious_gap: 2.0,
            real_word_pass: false,
            lang_stickiness: 0.85,
            nondict_discount: 0.05,
            always_trusted_zipf: 4.5,
            llm_top_k: 8,
            llm_left_words: 40,
            llm_right_words: 2,
            llm_right_words_real: 12,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum FixKind {
    Word,
    Real,
}

#[derive(Clone, Debug)]
pub struct Fix {
    pub index: usize,
    pub typed: String,
    pub fixed: String,
    pub posterior: f64,
    pub kind: FixKind,
}

const INFLECTIONS: [&str; 13] = [
    "e", "n", "en", "s", "es", "er", "em", "t", "d", "de", "te", "st", "'s",
];
const SENT_END: [&str; 3] = [".", "!", "?"];
const LANG_DE: usize = 1;

fn inflection_pair(a: &str, b: &str) -> bool {
    let (a, b) = if a.chars().count() > b.chars().count() {
        (b, a)
    } else {
        (a, b)
    };
    a.chars().count() >= 5 && b.starts_with(a) && INFLECTIONS.contains(&&b[a.len()..])
}

fn first_upper(s: &str) -> bool {
    s.chars().next().is_some_and(char::is_uppercase)
}

fn match_case(src: &str, w: &str) -> String {
    if first_upper(src) {
        let mut cs = w.chars();
        match cs.next() {
            Some(f) => f.to_uppercase().chain(cs).collect(),
            None => String::new(),
        }
    } else {
        w.to_string()
    }
}

pub struct Decoder<'m> {
    pub model: &'m Model,
    pub channel: Channel,
    pub cfg: Config,
    pub personal: HashSet<String>,
    pub blocked: HashSet<(String, String)>,
    pub dict: Option<Box<dyn WordCheck + 'm>>,
    pub scorer: Option<Box<dyn ContextScorer + 'm>>,
    /// When set, every decision on a word is recorded here.
    pub trace: Option<RefCell<Vec<Decision>>>,
}

const NO_SPACE_BEFORE: &str = ".,;:!?)]}%'\"";

/// Tokens back to text, the way the Python reference does it.
pub fn detok(tokens: &[String]) -> String {
    let mut out = String::new();
    for t in tokens {
        let glue = t.chars().count() == 1 && NO_SPACE_BEFORE.contains(t.as_str())
            || t.starts_with('\'')
            || out.ends_with(['(', '[', '{']);
        if !out.is_empty() && !glue {
            out.push(' ');
        }
        out.push_str(t);
    }
    out
}

impl<'m> Decoder<'m> {
    pub fn new(model: &'m Model, channel: Channel, cfg: Config) -> Self {
        Decoder {
            model,
            channel,
            cfg,
            personal: HashSet::new(),
            blocked: HashSet::new(),
            dict: None,
            scorer: None,
            trace: None,
        }
    }

    fn known(&self, t: &str) -> bool {
        self.model.in_vocab(t) && self.dict.as_ref().is_none_or(|d| d.valid(t))
    }

    fn candidate_ok(&self, c: &str) -> bool {
        // Junk in the web word list ("teh") must never be a fix target.
        self.dict.as_ref().is_none_or(|d| d.valid(c)) || self.model.max_zipf(c) >= 4.0
    }

    fn eligible(&self, tok: &str) -> bool {
        if tok.chars().count() < self.cfg.min_len || !is_word(tok) {
            return false;
        }
        if tok.chars().skip(1).any(char::is_uppercase) {
            return false; // ACRONYM, camelCase
        }
        !self.personal.contains(&lower(tok))
    }

    fn lang_update(&self, post: &LangPost, prev: &str, w: &str) -> LangPost {
        let s = self.cfg.lang_stickiness;
        let mut new = [0.0; NLANGS];
        for l in 0..NLANGS {
            new[l] = post[l] * self.model.p(w, prev, l);
        }
        let mut z: f64 = new.iter().sum();
        if z == 0.0 {
            z = 1.0;
        }
        let mut out = [0.0; NLANGS];
        for l in 0..NLANGS {
            out[l] = s * new[l] / z + (1.0 - s) / NLANGS as f64;
        }
        out
    }

    /// (best word, its posterior) for a typed token in context (n-gram only).
    pub fn posterior(
        &self,
        typed: &str,
        prev: &str,
        nxt: Option<&str>,
        lang: &LangPost,
        real_word: bool,
    ) -> (String, f64) {
        normalize(&self.hyps(typed, prev, nxt, lang, real_word))
    }

    /// Rescore the n-gram hypotheses with the context scorer (port of
    /// `proto/trailtype/llm.py`): score = channel + ln P_llm(c + right | left).
    fn rescore(
        &self,
        hyps: &[(String, f64, f64)],
        toks: &[String],
        i: usize,
        real_word: bool,
    ) -> Option<(String, f64)> {
        let sc = self.scorer.as_ref()?;
        if hyps.len() < 2 {
            return None;
        }
        let typed = toks[i].as_str();
        let t = lower(typed);
        let mut others: Vec<&(String, f64, f64)> = hyps.iter().filter(|h| h.0 != t).collect();
        others.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap().then(a.0.cmp(&b.0)));
        others.truncate(self.cfg.llm_top_k);
        let me = hyps.iter().find(|h| h.0 == t)?;
        others.push(me);
        let left = &toks[i.saturating_sub(self.cfg.llm_left_words)..i];
        let right_end = if real_word {
            (i + 1 + self.cfg.llm_right_words_real).min(toks.len())
        } else {
            (i + 1 + self.cfg.llm_right_words).min(toks.len())
        };
        let right = &toks[i + 1..right_end];
        let prefix = detok(left);
        let suffixes: Vec<String> = others
            .iter()
            .map(|h| {
                let mut v: Vec<String> = left.to_vec();
                v.push(match_case(typed, &h.0));
                v.extend_from_slice(right);
                detok(&v)[prefix.len()..].to_string()
            })
            .collect();
        let lps = sc.suffix_logp(&prefix, &suffixes)?;
        let tc = t.chars().count();
        let scored: Vec<(String, f64, f64)> = others
            .iter()
            .zip(lps)
            .map(|(h, lp)| {
                let ch = if h.0 == t { self.channel.logp_exact(tc) } else { h.2 };
                (h.0.clone(), ch + lp, ch)
            })
            .collect();
        Some(normalize(&scored))
    }

    /// Unnormalised n-gram hypotheses: (word, ln score, channel ln p).
    fn hyps(
        &self,
        typed: &str,
        prev: &str,
        nxt: Option<&str>,
        lang: &LangPost,
        real_word: bool,
    ) -> Vec<(String, f64, f64)> {
        let m = self.model;
        let t = lower(typed);
        let tc: Vec<char> = t.chars().collect();
        let in_vocab = m.in_vocab(&t);
        let mid_sentence_cap = first_upper(typed) && !matches!(prev, "<s>" | "." | "!" | "?" | ":");
        let max_edits = if real_word { 1 } else { 2 };

        // (word, score, channel ln p)
        let mut hyps: Vec<(String, f64, f64)> = Vec::new();
        let mut cands: Vec<String> = m.candidates(&t, max_edits).into_iter().collect();
        cands.sort(); // deterministic tie-breaking
        for c in cands {
            if c == t
                || self.blocked.contains(&(t.clone(), c.clone()))
                || inflection_pair(&t, &c)
                || !self.candidate_ok(&c)
            {
                continue;
            }
            let cc: Vec<char> = c.chars().collect();
            let ch = self.channel.logp(&tc, &cc);
            if ch < -25.0 {
                continue;
            }
            let s = m.p_mix(&c, prev, lang).max(1e-30).ln() + ch;
            hyps.push((c, s, ch));
        }
        // Hypothesis: the user meant exactly what they typed.
        let mut l_oov = self.cfg.oov_mass.ln() + m.logp_oov(&t, lang);
        if mid_sentence_cap {
            l_oov += self.cfg.oov_name_boost.ln();
        }
        let l_der = m.derived_logp(&t, lang);
        if let Some(d) = l_der {
            l_oov = l_oov.max(d);
        }
        let l_self = if in_vocab {
            let mut l_lex = m.p_mix(&t, prev, lang).max(1e-30).ln();
            if !self.known(&t) {
                l_lex += self.cfg.nondict_discount.ln();
            }
            if !real_word && l_der.is_none() {
                // Rare lexicon entries are often typos themselves ("teh").
                let z_self = m.max_zipf(&t);
                let z_near = hyps
                    .iter()
                    .filter(|h| h.2 > -7.0)
                    .map(|h| m.max_zipf(&h.0))
                    .fold(0.0, f64::max);
                let gap = z_near - z_self;
                l_lex += self.cfg.rare_discount.ln();
                if gap > self.cfg.suspicious_gap {
                    l_lex -= (gap - self.cfg.suspicious_gap) * 10f64.ln();
                }
            }
            l_lex.max(l_oov)
        } else {
            l_oov
        };
        hyps.push((t.clone(), l_self + self.channel.logp_exact(tc.len()), 0.0));

        if let Some(nx) = nxt.filter(|n| is_word(n)) {
            for h in hyps.iter_mut() {
                let ctx = if m.in_vocab(&h.0) {
                    h.0.as_str()
                } else {
                    "<unk>"
                };
                h.1 += m.p_mix(nx, ctx, lang).max(1e-30).ln();
            }
        }
        hyps
    }

    /// Decide on token `i` given the finished tokens `toks`.
    pub fn decide(
        &self,
        toks: &[String],
        i: usize,
        lang: &LangPost,
        sentence_end: bool,
    ) -> Option<Fix> {
        let Some(trace) = &self.trace else {
            return self.decide_inner(toks, i, lang, sentence_end, &mut Decision::default());
        };
        let t0 = Instant::now();
        let mut d = Decision { typed: toks[i].clone(), ..Decision::default() };
        let fix = self.decide_inner(toks, i, lang, sentence_end, &mut d);
        d.total_us = t0.elapsed().as_micros() as u64;
        if is_word(&d.typed) {
            trace.borrow_mut().push(d);
        }
        fix
    }

    fn decide_inner(
        &self,
        toks: &[String],
        i: usize,
        lang: &LangPost,
        sentence_end: bool,
        d: &mut Decision,
    ) -> Option<Fix> {
        let tok = toks[i].as_str();
        if !self.eligible(tok) {
            d.reason = "ineligible";
            return None;
        }
        let prev = if i > 0 { toks[i - 1].as_str() } else { "<s>" };
        if first_upper(tok)
            && !matches!(prev, "<s>" | "." | "!" | "?" | ":" | "\"")
            && lang[LANG_DE] < 0.5
        {
            d.reason = "name-rule";
            return None; // mid-sentence Capital outside German: almost always a name
        }
        let valid = self.dict.as_ref().map(|d| d.valid(tok));
        let z = self.model.max_zipf(tok);
        let trusted = z >= self.cfg.always_trusted_zipf
            || (z >= self.cfg.trusted_zipf && valid != Some(false));
        let sentence_pass = sentence_end && self.cfg.real_word_pass;
        d.real = trusted;
        if trusted && !sentence_pass {
            d.reason = "real-word-waits";
            return None;
        }
        if valid == Some(true) && !trusted && !sentence_pass {
            d.reason = "dictionary-word";
            return None; // a real (often compound) word: only the sentence-level pass may touch it
        }
        let nxt = toks.get(i + 1).map(String::as_str);
        let t = Instant::now();
        let hyps = self.hyps(tok, prev, nxt, lang, trusted);
        d.hyps_us = t.elapsed().as_micros() as u64;
        d.candidates = hyps.len();
        let t = Instant::now();
        let scored = self.rescore(&hyps, toks, i, trusted);
        d.rescore_us = t.elapsed().as_micros() as u64;
        let (best, post) = match scored {
            Some(r) => r,
            // The LLM could not score this. The word-pair model alone is not
            // safe enough to change a real word, so leave it.
            None if trusted && self.scorer.is_some() => {
                d.reason = "llm-unavailable";
                return None;
            }
            None => normalize(&hyps),
        };
        d.best = best.clone();
        d.posterior = post;
        let tau = if trusted {
            self.cfg.tau_real
        } else {
            self.cfg.tau_word
        };
        if best == lower(tok) {
            d.reason = "kept-as-typed";
            return None;
        }
        if post < tau {
            d.reason = "under-gate";
            return None;
        }
        d.reason = "fixed";
        Some(Fix {
            index: i,
            typed: tok.to_string(),
            fixed: match_case(tok, &best),
            posterior: post,
            kind: if trusted {
                FixKind::Real
            } else {
                FixKind::Word
            },
        })
    }

    pub fn undo(&mut self, fix: &Fix) {
        self.blocked.insert((lower(&fix.typed), lower(&fix.fixed)));
        self.personal.insert(lower(&fix.typed));
    }

    /// Offline simulation over a whole token stream (as the Python `run`).
    pub fn run(&self, tokens: &[String]) -> (Vec<String>, Vec<Fix>) {
        let mut s = Session::new();
        let mut fixes = Vec::new();
        for t in tokens {
            fixes.extend(s.push(self, t));
        }
        fixes.extend(s.finish(self));
        (s.out, fixes)
    }
}

fn normalize(hyps: &[(String, f64, f64)]) -> (String, f64) {
    let mx = hyps.iter().map(|h| h.1).fold(f64::NEG_INFINITY, f64::max);
    let z: f64 = hyps.iter().map(|h| (h.1 - mx).exp()).sum();
    let best = hyps
        .iter()
        .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap())
        .unwrap();
    (best.0.clone(), (best.1 - mx).exp() / z)
}

/// Streaming state for one text field: feed finished tokens, get fixes.
pub struct Session {
    pub out: Vec<String>,
    lang: LangPost,
    sent_start: usize,
    decided: HashSet<usize>,
    fixed_idx: HashSet<usize>,
    real_checked: HashSet<usize>,
}

impl Default for Session {
    fn default() -> Self {
        Self::new()
    }
}

impl Session {
    pub fn new() -> Session {
        Session {
            out: Vec::new(),
            lang: [1.0 / NLANGS as f64; NLANGS],
            sent_start: 0,
            decided: HashSet::new(),
            fixed_idx: HashSet::new(),
            real_checked: HashSet::new(),
        }
    }

    /// The caret moved or the field changed: forget everything.
    pub fn reset(&mut self) {
        *self = Session::new();
    }

    /// A token was finished (the next one started). Returns fixes to apply now.
    pub fn push(&mut self, dec: &Decoder, token: &str) -> Vec<Fix> {
        let mut fixes = Vec::new();
        self.out.push(token.to_string());
        let k = self.out.len() - 1;
        if k >= dec.cfg.lag {
            let i = k - dec.cfg.lag;
            if i >= self.sent_start && !self.decided.contains(&i) {
                let f = dec.decide(&self.out[..=k], i, &self.lang, false);
                self.decided.insert(i);
                if let Some(f) = f {
                    self.out[i] = f.fixed.clone();
                    self.fixed_idx.insert(i);
                    fixes.push(f);
                }
                if is_word(&self.out[i]) {
                    let prev = if i > 0 {
                        self.out[i - 1].clone()
                    } else {
                        "<s>".to_string()
                    };
                    let w = lower(&self.out[i]);
                    self.lang = dec.lang_update(&self.lang, &prev, &w);
                }
            }
        }
        if SENT_END.contains(&token) {
            fixes.extend(self.flush(dec, k));
        }
        fixes
    }

    /// End of input: offline runs, and live typing when the line ends (Return)
    /// before the last words got their right context.
    pub fn finish(&mut self, dec: &Decoder) -> Vec<Fix> {
        if self.out.is_empty() || self.sent_start >= self.out.len() {
            return Vec::new();
        }
        let k = self.out.len() - 1;
        self.flush(dec, k)
    }

    /// First half of `finish`: only the words that were never decided (at most
    /// the last few). Fast, so a caller can apply these before the slower
    /// sentence-level pass that `finish` then runs.
    pub fn finish_words(&mut self, dec: &Decoder) -> Vec<Fix> {
        if self.out.is_empty() || self.sent_start >= self.out.len() {
            return Vec::new();
        }
        let k = self.out.len() - 1;
        self.decide_rest(dec, k)
    }

    /// Sentence-level check of one word while the user pauses (rule 3), so
    /// little is left for Return. Checks the oldest word of the current
    /// sentence that is already word-decided and has `min_right` tokens after
    /// it. Returns None when there is nothing left to check; call again while
    /// the user stays idle.
    pub fn check_real_step(&mut self, dec: &Decoder, min_right: usize) -> Option<Vec<Fix>> {
        if !dec.cfg.real_word_pass || self.out.is_empty() {
            return None;
        }
        let k = self.out.len() - 1;
        let j = (self.sent_start..=k).find(|j| {
            self.decided.contains(j)
                && !self.fixed_idx.contains(j)
                && !self.real_checked.contains(j)
                && k - j >= min_right
        })?;
        self.real_checked.insert(j);
        let mut fixes = Vec::new();
        if let Some(f) = dec.decide(&self.out[..=k], j, &self.lang, true) {
            if f.kind == FixKind::Real {
                self.out[j] = f.fixed.clone();
                self.fixed_idx.insert(j);
                fixes.push(f);
            }
        }
        Some(fixes)
    }

    fn decide_rest(&mut self, dec: &Decoder, k: usize) -> Vec<Fix> {
        let mut fixes = Vec::new();
        for j in self.sent_start..=k {
            if !self.decided.contains(&j) {
                let f = dec.decide(&self.out[..=k], j, &self.lang, false);
                self.decided.insert(j);
                if let Some(f) = f {
                    self.out[j] = f.fixed.clone();
                    self.fixed_idx.insert(j);
                    fixes.push(f);
                }
            }
        }
        fixes
    }

    fn flush(&mut self, dec: &Decoder, k: usize) -> Vec<Fix> {
        let mut fixes = self.decide_rest(dec, k);
        if dec.cfg.real_word_pass {
            for j in self.sent_start..=k {
                if self.fixed_idx.contains(&j) || self.real_checked.contains(&j) {
                    continue;
                }
                if let Some(f) = dec.decide(&self.out[..=k], j, &self.lang, true) {
                    if f.kind == FixKind::Real {
                        self.out[j] = f.fixed.clone();
                        self.fixed_idx.insert(j);
                        fixes.push(f);
                    }
                }
            }
        }
        self.sent_start = k + 1;
        fixes
    }
}
