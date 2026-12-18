//! Whole-line proposals: the LLM rewrites the line ("fix the typos"), and
//! the engine checks every change it made before one is applied.
//!
//! The word-by-word engine only looks at words it flags and decides after one
//! more word. It misses real-word slips ("ar", "lite") and short lines. A free
//! rewrite catches those but also changes what the user meant (adds periods,
//! "centre" -> "center", drops words). So a change from the rewrite is only
//! used when it is typo-sized, keeps punctuation and capitals, and the
//! channel model plus the LLM's score of the whole line agree it is a typo.
//!
//! Generation copies most of the line, so it drafts tokens from the typed
//! line and checks several per decode ("prompt lookup" decoding).

use std::cell::{Cell, RefCell};
use std::num::NonZeroU32;
use std::time::Instant;

use llama_cpp_2::context::params::LlamaContextParams;
use llama_cpp_2::context::LlamaContext;
use llama_cpp_2::llama_batch::LlamaBatch;
use llama_cpp_2::model::{LlamaChatMessage, LlamaModel};
use llama_cpp_2::token::LlamaToken;
use trailtype_core::ContextScorer;

use crate::span::SpanCorrector;
use crate::LlamaWeights;

pub const SYSTEM: &str = "You correct typing mistakes. The user gives one line of text they typed quickly (English, German or Dutch). Reply with the same line with only typos and misspellings fixed (wrong, missing, extra or swapped letters, missing or extra spaces). Keep everything else exactly: words, word order, punctuation, capitalization, slang and tone. If there is no typo, reply with the line unchanged. Reply with the line only.";

/// Worked examples before the user's line (cached with the system prompt).
/// They show real-word slips being fixed ("hav", "wer", "thier") and chat
/// style being kept (lower case, no final period, "lol", "gonna", "thx").
/// None of these lines are in the evaluation files.
pub const EXAMPLES: [(&str, &str); 7] = [
    ("i wil be hom around six", "i will be home around six"),
    ("Wer are you guys right now", "Where are you guys right now"),
    (
        "lol ok thx, gonna be a bit late",
        "lol ok thx, gonna be a bit late",
    ),
    (
        "did they get thier tickets yet",
        "did they get their tickets yet",
    ),
    ("kan je het morgn sturen?", "kan je het morgen sturen?"),
    ("ich hab heute kein zeit", "ich hab heute keine zeit"),
    (
        "thats fine, i can wait a bit longr",
        "thats fine, i can wait a bit longer",
    ),
];

/// Lead-in for scoring a line with no text before it.
pub const NEUTRAL_LEFT: &str = "Chat:\n";

/// Tokens drafted from the typed line per decode.
const DRAFT: usize = 8;
/// Prompt tokens per decode in live use: a key can stop the rewrite between
/// two of them (one big prompt decode took 100s of ms on a laptop CPU).
pub const LIVE_PROMPT_CHUNK: usize = 16;

#[derive(Clone, Debug, Default)]
pub struct RewriteStat {
    pub prompt_tokens: usize,
    pub prompt_new: usize,
    pub decodes: usize,
    pub out_tokens: usize,
    pub us: u64,
}

pub struct Rewriter<'m> {
    model: &'m LlamaModel,
    state: RefCell<(LlamaContext<'m>, Vec<LlamaToken>)>,
    head: String,
    tail: String,
    pub stats: RefCell<Vec<RewriteStat>>,
    /// Most prompt tokens per decode.
    pub prompt_chunk: Cell<usize>,
    /// Tokens drafted from the typed line per decode.
    pub draft: Cell<usize>,
    /// The token that ends an answer (Qwen: `<|im_end|>`), drafted after
    /// the copy so the end is verified in the same decode.
    end_token: Option<LlamaToken>,
    /// Text before the copy of the line in the answer.
    lead: &'static str,
}

impl LlamaWeights {
    pub fn rewriter(&self, threads: Option<i32>) -> Result<Rewriter<'_>, String> {
        let mut cp = LlamaContextParams::default()
            .with_n_ctx(NonZeroU32::new(1024))
            .with_n_batch(512)
            .with_n_ubatch(512);
        if let Some(t) = threads {
            cp = cp.with_n_threads(t).with_n_threads_batch(t);
        }
        let cp = crate::with_abort(cp, &crate::LINE_ABORT);
        let ctx = self
            .model
            .new_context(self.backend, cp)
            .map_err(|e| e.to_string())?;
        let tmpl = self.model.chat_template(None).map_err(|e| e.to_string())?;
        const MARK: &str = "\u{1}LINE\u{1}";
        // Opt-in: on the tuning sets the examples cost more fixes than they won.
        let shots = std::env::var_os("TT_LLMFIX_EXAMPLES").is_some();
        let mut chat =
            vec![LlamaChatMessage::new("system".into(), SYSTEM.into()).map_err(|e| e.to_string())?];
        for (q, a) in EXAMPLES.iter().filter(|_| shots) {
            chat.push(
                LlamaChatMessage::new("user".into(), q.to_string()).map_err(|e| e.to_string())?,
            );
            chat.push(
                LlamaChatMessage::new("assistant".into(), a.to_string())
                    .map_err(|e| e.to_string())?,
            );
        }
        chat.push(LlamaChatMessage::new("user".into(), MARK.into()).map_err(|e| e.to_string())?);
        let full = self
            .model
            .apply_chat_template(&tmpl, &chat, true)
            .map_err(|e| e.to_string())?;
        let (head, tail) = full
            .split_once(MARK)
            .ok_or("chat template dropped the line")?;
        let (mut head, mut tail) = (head.to_string(), tail.to_string());
        // Qwen3: answer without thinking.
        let no_think = if full.contains("<|im_start|>")
            && self.model.vocab().tokenize(b"<think>", false, true).len() == 1
        {
            "<think>\n\n</think>\n\n"
        } else {
            ""
        };
        tail.push_str(no_think);
        // The line goes into the answer itself ("Typed: <line>\nFixed:").
        // Everything after the line is then three tokens instead of the
        // template's end of turn, which each pass must decode again after
        // the line grew: on the PC a pass took 166 ms instead of 252, with
        // fewer bad changes on clean text. TT_LLMFIX_FORMAT=chat: the line
        // as the user message instead.
        let mut lead = "";
        if std::env::var("TT_LLMFIX_FORMAT").as_deref() != Ok("chat") {
            let ask = "Fix the typos in the line after \"Typed:\" and write it after \"Fixed:\".";
            let chat = vec![
                LlamaChatMessage::new("system".into(), SYSTEM.into()).map_err(|e| e.to_string())?,
                LlamaChatMessage::new("user".into(), ask.into()).map_err(|e| e.to_string())?,
            ];
            let full = self
                .model
                .apply_chat_template(&tmpl, &chat, true)
                .map_err(|e| e.to_string())?;
            head = format!("{full}{no_think}Typed: ");
            tail = "\nFixed:".into();
            lead = " ";
        }
        let end_token = match self.model.vocab().tokenize(b"<|im_end|>", false, true)[..] {
            [t] if self.model.vocab().is_eog(t) => Some(t),
            _ => None,
        };
        Ok(Rewriter {
            end_token,
            lead,
            model: &self.model,
            state: RefCell::new((ctx, Vec::new())),
            head,
            tail,
            stats: RefCell::new(Vec::new()),
            prompt_chunk: Cell::new(usize::MAX),
            draft: Cell::new(
                std::env::var("TT_LLMFIX_DRAFT")
                    .ok()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(DRAFT),
            ),
        })
    }
}

fn argmax(row: &[f32]) -> LlamaToken {
    let mut best = 0;
    for (i, v) in row.iter().enumerate() {
        if *v > row[best] {
            best = i;
        }
    }
    LlamaToken(best as i32)
}

impl Rewriter<'_> {
    fn piece(&self, t: LlamaToken) -> Vec<u8> {
        self.model.vocab().token_to_piece(t, false, None)
    }

    /// Where the typed line continues after the output so far: the draft
    /// position after the longest recent match, else the next word start.
    fn draft_pos(&self, draft: &[LlamaToken], out: &[LlamaToken], hint: usize) -> usize {
        for n in [3usize, 2, 1] {
            if out.len() < n {
                continue;
            }
            let tail = &out[out.len() - n..];
            let mut best: Option<usize> = None;
            for p in n..=draft.len() {
                if &draft[p - n..p] == tail {
                    let d = (p as i64 - hint as i64).abs();
                    if best.is_none_or(|b| d < (b as i64 - hint as i64).abs()) {
                        best = Some(p);
                    }
                }
            }
            if let Some(p) = best {
                return p;
            }
        }
        // The model changed the current word: continue at the next word.
        (hint + 1..draft.len())
            .find(|&p| self.piece(draft[p]).first() == Some(&b' '))
            .unwrap_or(draft.len())
    }

    /// Greedy "fix the typos" answer for one line.
    pub fn rewrite(&self, line: &str) -> Option<String> {
        match self.rewrite_until(line, &|| false)? {
            Rewrite::Done(text) => Some(text),
            Rewrite::Stopped => None,
        }
    }

    /// As `rewrite`, but give up between two decodes when `stop` says so
    /// (live: a key arrived). The cache stays usable for the next call.
    pub fn rewrite_until(&self, line: &str, stop: &dyn Fn() -> bool) -> Option<Rewrite> {
        let st = &mut *self.state.borrow_mut();
        let r = self.run(line, stop, &mut st.0, &mut st.1);
        if r.is_none() {
            // A failed decode: the cache no longer matches the token list.
            st.1.clear();
            st.0.clear_kv_cache();
        }
        r
    }

    fn run(
        &self,
        line: &str,
        stop: &dyn Fn() -> bool,
        ctx: &mut LlamaContext<'_>,
        cached: &mut Vec<LlamaToken>,
    ) -> Option<Rewrite> {
        let t0 = Instant::now();
        let vocab = self.model.vocab();
        let prompt = vocab.tokenize(
            format!("{}{line}{}", self.head, self.tail).as_bytes(),
            true,
            true,
        );
        let mut draft = vocab.tokenize(format!("{}{line}", self.lead).as_bytes(), false, false);
        draft.extend(self.end_token);
        let mut stat = RewriteStat {
            prompt_tokens: prompt.len(),
            ..Default::default()
        };
        let limit = draft.len() * 2 + 8;
        let n_draft = self.draft.get();
        if prompt.len() + limit + n_draft + 2 > ctx.n_ctx() as usize {
            return Some(Rewrite::Done(line.to_string()));
        }
        // Reuse the cached system prompt; keep at least one token to decode.
        let mut common = cached
            .iter()
            .zip(&prompt)
            .take_while(|(a, b)| a == b)
            .count();
        common = common.min(prompt.len() - 1);
        ctx.clear_kv_cache_seq(Some(0), Some(common as u32), None)
            .ok()?;
        cached.truncate(common);
        let n_batch = (ctx.n_batch() as usize).min(self.prompt_chunk.get()).max(1);
        let mut pos = common;
        let mut last = 0i32;
        // Speculative: the answer is usually the line as typed. Decode that
        // copy (and the end token) with the last prompt chunk: on a CPU each
        // decode costs about the same whatever its few tokens, so an
        // unchanged line takes one decode instead of three or four.
        let chunks: Vec<&[LlamaToken]> = prompt[common..].chunks(n_batch).collect();
        let mut spec: &[LlamaToken] = &[];
        for (ci, chunk) in chunks.iter().enumerate() {
            if stop() {
                return Some(Rewrite::Stopped);
            }
            let extra: &[LlamaToken] = if ci + 1 == chunks.len() { &draft } else { &[] };
            let mut b = LlamaBatch::new(chunk.len() + extra.len(), 1);
            for (k, &t) in chunk.iter().enumerate() {
                b.add(t, (pos + k) as i32, &[0], pos + k + 1 == prompt.len())
                    .ok()?;
            }
            for (k, &t) in extra.iter().enumerate() {
                b.add(t, (pos + chunk.len() + k) as i32, &[0], true).ok()?;
            }
            if ctx.decode(&mut b).is_err() {
                // Aborted by input: llama.cpp rolled the batch back and
                // `cached` was not extended yet, so the cache stays usable.
                return crate::LINE_ABORT.fired().then_some(Rewrite::Stopped);
            }
            stat.decodes += 1;
            cached.extend_from_slice(chunk);
            pos += chunk.len();
            last = chunk.len() as i32 - 1;
            spec = extra;
        }
        stat.prompt_new = prompt.len() - common;
        let end = |t: LlamaToken, out: &[LlamaToken]| {
            vocab.is_eog(t) || out.len() >= limit || self.piece(t).contains(&b'\n')
        };
        let mut next = argmax(ctx.get_logits_ith(last));
        let mut out: Vec<LlamaToken> = Vec::new();
        // Keep the drafted tokens the model agrees with.
        let mut acc = 0usize;
        while acc < spec.len() && next == spec[acc] && !end(next, &out) {
            out.push(next);
            cached.push(next);
            pos += 1;
            next = argmax(ctx.get_logits_ith(last + 1 + acc as i32));
            acc += 1;
        }
        if !spec.is_empty() {
            ctx.clear_kv_cache_seq(Some(0), Some(pos as u32), None)
                .ok()?;
        }
        let mut hint = acc;
        // Once the copy reached the end of the typed line, anything more is
        // the model continuing the sentence ("i think its" -> "... its
        // correct"): changes() would reject the added words anyway.
        let line_end = draft.len() - usize::from(self.end_token.is_some());
        let mut copied = self.end_token.is_some() && acc > 0 && acc == line_end;
        loop {
            if end(next, &out) || copied {
                break;
            }
            // Here the cache holds exactly `cached`: safe to stop.
            if stop() {
                return Some(Rewrite::Stopped);
            }
            out.push(next);
            let p = self.draft_pos(&draft, &out, hint);
            let d: Vec<LlamaToken> = draft[p..(p + n_draft).min(draft.len())].to_vec();
            let mut b = LlamaBatch::new(d.len() + 1, 1);
            b.add(next, pos as i32, &[0], true).ok()?;
            for (k, &t) in d.iter().enumerate() {
                b.add(t, (pos + 1 + k) as i32, &[0], true).ok()?;
            }
            if ctx.decode(&mut b).is_err() {
                // Aborted by input: llama.cpp rolled the batch back and
                // `cached` was not extended yet, so the cache stays usable.
                return crate::LINE_ABORT.fired().then_some(Rewrite::Stopped);
            }
            stat.decodes += 1;
            cached.push(next);
            pos += 1;
            let mut acc = 0;
            next = argmax(ctx.get_logits_ith(0));
            while acc < d.len() && next == d[acc] && !end(next, &out) {
                out.push(next);
                cached.push(next);
                pos += 1;
                acc += 1;
                next = argmax(ctx.get_logits_ith(acc as i32));
            }
            hint = p + acc;
            copied = self.end_token.is_some() && acc > 0 && hint == line_end;
            // Drop the rejected draft tokens from the cache.
            ctx.clear_kv_cache_seq(Some(0), Some(pos as u32), None)
                .ok()?;
        }
        if std::env::var_os("TT_LLMFIX_TOKENS").is_some() {
            let pieces: Vec<String> = out
                .iter()
                .chain(std::iter::once(&next))
                .map(|&t| {
                    format!(
                        "{}{:?}",
                        t.0,
                        String::from_utf8_lossy(&vocab.token_to_piece(t, true, None))
                    )
                })
                .collect();
            eprintln!("[llmfix] tokens {} (end {:?})", pieces.join(" "), next);
        }
        // An empty answer is no proposal (and llama-cpp-2's detokenize
        // panics with "capacity overflow" on an empty slice).
        if out.is_empty() {
            stat.us = t0.elapsed().as_micros() as u64;
            self.stats.borrow_mut().push(stat);
            return Some(Rewrite::Done(line.to_string()));
        }
        let text = String::from_utf8_lossy(&vocab.detokenize(&out, true, false))
            .trim()
            .to_string();
        stat.out_tokens = out.len();
        stat.us = t0.elapsed().as_micros() as u64;
        self.stats.borrow_mut().push(stat);
        Some(Rewrite::Done(text))
    }
}

/// The result of `rewrite_until`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Rewrite {
    Done(String),
    /// Stopped for new input before it finished. Try again later.
    Stopped,
}

/// Word-level diff: (typed start, typed end, rewrite start, rewrite end) of
/// every span that differs.
pub fn diff_words(a: &[&str], b: &[&str]) -> Vec<(usize, usize, usize, usize)> {
    let (n, m) = (a.len(), b.len());
    let mut l = vec![vec![0u32; m + 1]; n + 1];
    for i in (0..n).rev() {
        for j in (0..m).rev() {
            l[i][j] = if a[i] == b[j] {
                l[i + 1][j + 1] + 1
            } else {
                l[i + 1][j].max(l[i][j + 1])
            };
        }
    }
    let (mut i, mut j) = (0, 0);
    let mut out = Vec::new();
    let mut open: Option<(usize, usize)> = None;
    while i < n || j < m {
        if i < n && j < m && a[i] == b[j] {
            if let Some((si, sj)) = open.take() {
                out.push((si, i, sj, j));
            }
            i += 1;
            j += 1;
            continue;
        }
        open.get_or_insert((i, j));
        if j < m && (i == n || l[i][j + 1] >= l[i + 1][j]) {
            j += 1;
        } else {
            i += 1;
        }
    }
    if let Some((si, sj)) = open {
        out.push((si, n, sj, m));
    }
    out
}

fn letters(s: &str) -> String {
    s.chars()
        .filter(|c| c.is_alphanumeric())
        .flat_map(char::to_lowercase)
        .collect()
}

fn marks(s: &str) -> String {
    s.chars()
        .filter(|c| !c.is_alphanumeric() && !c.is_whitespace() && !matches!(c, '\'' | '’'))
        .collect()
}

/// British and American spellings of the same word ("centre" / "center",
/// "colour" / "color", "recognise" / "recognize"): the user's choice.
fn spelling_variant(a: &str, b: &str) -> bool {
    let pairs = [
        ("re", "er"),
        ("our", "or"),
        ("ise", "ize"),
        ("ised", "ized"),
        ("ising", "izing"),
        ("isation", "ization"),
        ("yse", "yze"),
        ("ogue", "og"),
        ("lled", "led"),
        ("lling", "ling"),
    ];
    pairs.iter().any(|(x, y)| {
        [(x, y), (y, x)].iter().any(|(p, q)| {
            a.ends_with(*p) && b.ends_with(*q) && a[..a.len() - p.len()] == b[..b.len() - q.len()]
        }) || {
            // inside a word: "colours", "centres", "organised"
            a.contains(*x) && b.contains(*y) && a.replacen(*x, y, 1) == *b
                || a.contains(*y) && b.contains(*x) && a.replacen(*y, x, 1) == *b
        }
    })
}

pub fn edit_distance(a: &str, b: &str) -> usize {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    let mut d = vec![vec![0usize; b.len() + 1]; a.len() + 1];
    for (i, row) in d.iter_mut().enumerate() {
        row[0] = i;
    }
    for (j, v) in d[0].iter_mut().enumerate() {
        *v = j;
    }
    for i in 1..=a.len() {
        for j in 1..=b.len() {
            let mut v = (d[i - 1][j] + 1)
                .min(d[i][j - 1] + 1)
                .min(d[i - 1][j - 1] + usize::from(a[i - 1] != b[j - 1]));
            if i > 1 && j > 1 && a[i - 1] == b[j - 2] && a[i - 2] == b[j - 1] {
                v = v.min(d[i - 2][j - 2] + 1);
            }
            d[i][j] = v;
        }
    }
    d[a.len()][b.len()]
}

/// The user's capitals win: "how" stays lower case even when the rewrite
/// starts the line with "How".
fn keep_case(typed: &str, fixed: &str) -> String {
    let t = typed.chars().find(|c| c.is_alphabetic());
    let mut cs = fixed.chars();
    match (t, fixed.chars().find(|c| c.is_alphabetic())) {
        (Some(t), Some(f))
            if t.is_lowercase()
                && f.is_uppercase()
                && fixed.chars().skip(1).all(|c| !c.is_uppercase()) =>
        {
            let mut out = String::new();
            let mut done = false;
            for c in cs.by_ref() {
                if !done && c.is_alphabetic() {
                    out.extend(c.to_lowercase());
                    done = true;
                } else {
                    out.push(c);
                }
            }
            out
        }
        _ => fixed.to_string(),
    }
}

#[derive(Clone, Debug)]
pub struct Change {
    /// Typed word span.
    pub start: usize,
    pub end: usize,
    pub typed: String,
    pub fixed: String,
    /// Why it was dropped before scoring, if it was.
    pub reject: Option<&'static str>,
    pub dist: usize,
    pub typed_oov: bool,
    pub chan: f64,
    pub lm_gain: f64,
    pub post: f64,
    /// The engine's own candidate beat the rewrite's word.
    pub from_engine: bool,
    /// The text around the word is English or too short to tell, and the
    /// word is not a word of another language present there.
    pub english: bool,
}

/// Whether a word ends a sentence. "Mr." and "e.g." don't: the word after
/// "Mr." is a name, not the start of a sentence.
pub fn ends_sentence(w: &str) -> bool {
    if !w.ends_with(['.', '!', '?']) {
        return false;
    }
    if !w.ends_with('.') {
        return true;
    }
    let core = w.trim_start_matches(|c: char| !c.is_alphanumeric());
    let body = core.trim_end_matches('.');
    // A lone "." or an ellipsis ("wait...") ends it.
    if body.is_empty() || core.len() - body.len() > 1 {
        return true;
    }
    const TITLES: [&str; 12] = [
        "mr", "mrs", "ms", "dr", "st", "prof", "sr", "jr", "mt", "vs", "eg", "ie",
    ];
    let low = body.to_lowercase().replace('.', "");
    !(TITLES.contains(&low.as_str())
        || body.contains('.')
        || (body.chars().count() == 1 && body.chars().all(char::is_uppercase)))
}

/// Words to rewrite in live order: the current sentence, at most
/// `max_words` back from the end (the cost grows with the rewritten text).
pub fn window(words: &[String], max_words: usize) -> usize {
    let sent = (0..words.len().saturating_sub(1))
        .rev()
        .find(|&k| ends_sentence(&words[k]))
        .map_or(0, |k| k + 1);
    sent.max(words.len().saturating_sub(max_words))
}

/// Changes from a rewrite of `typed`, whose first word is word `offset` of the line.
pub fn changes_at(typed: &str, rewrite: &str, offset: usize) -> Vec<Change> {
    let mut ch = changes(typed, rewrite);
    for c in &mut ch {
        c.start += offset;
        c.end += offset;
    }
    ch
}

/// Changes from a rewrite, with the typo-size filter applied.
pub fn changes(typed: &str, rewrite: &str) -> Vec<Change> {
    let a: Vec<&str> = typed.split_whitespace().collect();
    let b: Vec<&str> = rewrite.split_whitespace().collect();
    let mut spans = Vec::new();
    for (i0, i1, j0, j1) in diff_words(&a, &b) {
        // "centre off" -> "center of" is two decisions, not one. But
        // "tot ype" -> "to type" only moves a space: one edit, rejected below
        // (the engine repairs it in one piece).
        let moved = letters(&a[i0..i1].join(" ")) == letters(&b[j0..j1].join(" "));
        if i1 - i0 == j1 - j0 && i1 - i0 > 1 && !moved {
            spans.extend(
                (0..i1 - i0)
                    .filter(|k| a[i0 + k] != b[j0 + k])
                    .map(|k| (i0 + k, i0 + k + 1, j0 + k, j0 + k + 1)),
            );
        } else {
            spans.push((i0, i1, j0, j1));
        }
    }
    spans
        .into_iter()
        .map(|(i0, i1, j0, j1)| {
            let t = a[i0..i1].join(" ");
            let mut f = keep_case(&t, &b[j0..j1].join(" "));
            // The user's apostrophe style wins.
            if typed.contains('’') {
                f = f.replace('\'', "’");
            } else if typed.contains('\'') {
                f = f.replace('’', "'");
            }
            let dist = edit_distance(&letters(&t), &letters(&f));
            let short = letters(&t).chars().count() <= 3;
            let reject = if i0 == i1 || j0 == j1 {
                Some("adds or drops words")
            } else if (i1 - i0).abs_diff(j1 - j0) > 1 || i1 - i0 > 2 || j1 - j0 > 2 {
                Some("too many words")
            } else if i1 - i0 > 1 && letters(&t) == letters(&f) {
                Some("moves a space")
            } else if letters(&t) == letters(&f) {
                // Includes "dont" -> "don't": the user's apostrophe style wins.
                Some("only case, apostrophes or punctuation")
            } else if marks(&t) != marks(&f) {
                Some("changes punctuation")
            } else if dist > if short { 1 } else { 2 } {
                Some("not typo-sized")
            } else if spelling_variant(&letters(&t), &letters(&f)) {
                Some("spelling variant")
            } else {
                None
            };
            Change {
                start: i0,
                end: i1,
                typed: t,
                fixed: f,
                reject,
                dist,
                typed_oov: false,
                chan: 0.0,
                lm_gain: 0.0,
                post: 0.0,
                from_engine: false,
                english: false,
            }
        })
        .collect()
}

impl SpanCorrector<'_, '_> {
    /// Score each typo-sized change in the whole line, with the other
    /// changes applied. A one-word change competes with keeping the word and
    /// with the engine's own candidates for it (the rewrite may pick the
    /// wrong real word: "Studne" -> "Studie" for "Stunde"); the best one wins
    /// and `post` is its share. Fills chan, lm_gain, post and from_engine.
    ///
    /// Each hypothesis is scored as a suffix after the words before the
    /// change: same comparison as scoring whole lines, smaller batches.
    /// `stop` is asked between changes (live: a key arrived); None then, or
    /// when the LLM fails.
    pub fn check_changes(
        &self,
        left: &str,
        typed: &str,
        ch: &mut [Change],
        stop: &dyn Fn() -> bool,
    ) -> Option<()> {
        let words: Vec<&str> = typed.split_whitespace().collect();
        let ok: Vec<usize> = (0..ch.len()).filter(|&i| ch[i].reject.is_none()).collect();
        if ok.is_empty() {
            return Some(());
        }
        // The words before and after change `at`, the other changes applied.
        let around = |at: usize| around(&words, ch, &ok, at);
        // With no text before the line the LLM barely knows what to expect
        // ("Ar you working?" scored almost like "Are you working?"). Score the
        // line as a chat message.
        let neutral = std::env::var("TT_LLMFIX_LEFT")
            .map_or_else(|_| NEUTRAL_LEFT.to_string(), |v| v.replace("\\n", "\n"));
        let left = if left.is_empty() {
            neutral.as_str()
        } else {
            left
        };
        let sep = |l: &str| {
            if l.is_empty() || l.ends_with('\n') {
                ""
            } else {
                " "
            }
        };
        let debug = std::env::var_os("TT_LLMFIX_DEBUG").is_some();
        let mut results = Vec::new();
        let mut names = Vec::new();
        let chunks: Vec<String> = words.iter().map(|w| w.to_string()).collect();
        for &i in &ok {
            if stop() {
                return None;
            }
            // The engine's own guards: code, numbers, quotations, words being
            // discussed ("spell mrogen"), shifted capitals.
            if (ch[i].start..ch[i].end).any(|k| self.protected(&chunks, k))
                || (ch[i].fixed != ch[i].typed
                    && !crate::span::safe_change(&ch[i].typed, &ch[i].fixed))
                || !crate::span::safe_change(&ch[i].typed, &ch[i].typed)
            {
                names.push((i, "protected"));
                continue;
            }
            // A capitalised unknown word inside a sentence is a name: leave it.
            let (_, core, _) = crate::span::split_core(&ch[i].typed);
            let sent_start = ch[i].start == 0 || ends_sentence(words[ch[i].start - 1]);
            if ch[i].end - ch[i].start == 1
                && !sent_start
                && core.chars().next().is_some_and(char::is_uppercase)
                && !self.word_ok(core)
            {
                names.push((i, "a name"));
                continue;
            }
            // Hypotheses for this change: keep, the rewrite's word (if it
            // proposed one), the engine's candidates.
            let mut hyps = vec![ch[i].typed.clone()];
            let llm_idx = (ch[i].fixed != ch[i].typed).then(|| {
                hyps.push(ch[i].fixed.clone());
                1
            });
            if ch[i].end - ch[i].start == 1 {
                let (pre, core, post) = crate::span::split_core(&ch[i].typed);
                let upper = core.chars().next().is_some_and(char::is_uppercase);
                for c in self.word_cands(core, 6).unwrap_or_default() {
                    let c = if upper {
                        let mut cs = c.chars();
                        cs.next()
                            .map(|f| f.to_uppercase().chain(cs).collect())
                            .unwrap_or_default()
                    } else {
                        c
                    };
                    let h = format!("{pre}{c}{post}");
                    let t = &ch[i].typed;
                    // Same limits as for the rewrite: no case, apostrophe or
                    // punctuation-only changes ("dont" -> "don't").
                    if letters(&h) == letters(t) || marks(&h) != marks(t) {
                        continue;
                    }
                    if !hyps.iter().any(|x| x.to_lowercase() == h.to_lowercase()) {
                        hyps.push(h);
                    }
                }
            }
            if hyps.len() == 1 {
                continue;
            }
            // The dictionary suggestions above can take tens of ms on a
            // slow CPU and can't be aborted: look for a key again.
            if stop() {
                return None;
            }
            let (before, after) = around(i);
            let prefix = format!(
                "{left}{}{before}",
                if before.is_empty() { "" } else { sep(left) }
            );
            let sufs: Vec<String> = hyps
                .iter()
                .map(|h| {
                    let rest = if after.is_empty() {
                        String::new()
                    } else {
                        format!(" {after}")
                    };
                    format!("{}{h}{rest}", sep(&prefix))
                })
                .collect();
            if debug {
                eprintln!("[llmfix] prefix {prefix:?}");
            }
            let mut lps = Vec::new();
            for c in sufs.chunks(self.cfg.check_batch.max(1)) {
                if stop() {
                    return None;
                }
                lps.extend(self.llm.suffix_logp(&prefix, c)?);
            }
            let keep_ch = self.chan.ch.logp_exact(ch[i].typed.chars().count());
            let scores: Vec<f64> = hyps
                .iter()
                .zip(&lps)
                .enumerate()
                .map(|(k, (h, lp))| {
                    let chan = if k == 0 {
                        0.0
                    } else {
                        self.chan.logp(&ch[i].typed, h) - keep_ch
                    };
                    // Same evidence as the engine: words no dictionary knows
                    // are unlikely to be what the user meant.
                    chan + lp + self.cfg.oov_penalty * self.oov_count(h) as f64
                })
                .collect();
            if debug {
                for (h, (s, lp)) in hyps.iter().zip(scores.iter().zip(&lps)) {
                    eprintln!("[llmfix] {s:9.3} lm={lp:9.3}  {:?} -> {h:?}", ch[i].typed);
                }
            }
            let m = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let z: f64 = scores.iter().map(|v| (v - m).exp()).sum();
            let best = (1..hyps.len())
                .max_by(|&a, &b| scores[a].partial_cmp(&scores[b]).unwrap())
                .unwrap();
            let sent = (0..ch[i].start)
                .rev()
                .find(|&k| ends_sentence(words[k]))
                .map_or(0, |k| k + 1);
            // Short chat lines are often too short to tell: then the normal
            // gate. Text that is not English, or a word that belongs to German
            // or Dutch text around it ("ik" in a Dutch-English line), gets the
            // strict one.
            let typed_core = crate::span::split_core(&ch[i].typed).1.to_string();
            let english = match self.lang_of(&chunks, ch[i].start, sent) {
                None => true,
                Some(l) => {
                    l & 1 != 0
                        && !(l & 2 != 0 && self.dicts.valid_in(&typed_core, 1))
                        && !(l & 4 != 0 && self.dicts.valid_in(&typed_core, 2))
                }
            };
            let fixed = hyps[best].clone();
            if !self.safe_replacement(&ch[i].typed, &fixed) {
                names.push((i, "protected"));
                continue;
            }
            results.push((
                english,
                i,
                self.oov_count(&ch[i].typed) > 0,
                self.chan.logp(&ch[i].typed, &fixed) - keep_ch,
                fixed,
                Some(best) != llm_idx,
                lps[best] - lps[0],
                (scores[best] - m).exp() / z,
            ));
        }
        for (i, why) in names {
            ch[i].reject = Some(why);
        }
        for (english, i, oov, chan, fixed, from_engine, lm_gain, post) in results {
            let c = &mut ch[i];
            c.english = english;
            c.typed_oov = oov;
            c.chan = chan;
            c.fixed = fixed;
            c.from_engine = from_engine;
            c.lm_gain = lm_gain;
            c.post = post;
        }
        Some(())
    }
}

impl SpanCorrector<'_, '_> {
    /// Words the engine flags (unknown, or a short word that is usually a
    /// slip, "ar") get the whole-line check too, also when the rewrite left
    /// them alone: a greedy rewrite sometimes just copies a line.
    /// Only words from index `from` on are flagged (live: the newest words,
    /// so a word is not scored again on every later word).
    pub fn flag_words(&self, line: &str, from: usize, ch: &mut Vec<Change>) {
        let chunks: Vec<String> = line.split_whitespace().map(String::from).collect();
        let mut sent_start = 0;
        for i in 0..chunks.len() {
            let covered = ch
                .iter()
                .any(|c| c.reject.is_none() && c.start <= i && i < c.end);
            if !covered && i >= from {
                self.cur_lang.set(self.lang_of(&chunks, i, sent_start));
                if self.flagged(&chunks, i, i == sent_start) {
                    ch.push(Change {
                        start: i,
                        end: i + 1,
                        typed: chunks[i].clone(),
                        fixed: chunks[i].clone(),
                        reject: None,
                        dist: 0,
                        typed_oov: false,
                        chan: 0.0,
                        lm_gain: 0.0,
                        post: 0.0,
                        from_engine: true,
                        english: false,
                    });
                }
            }
            if ends_sentence(&chunks[i]) {
                sent_start = i + 1;
            }
        }
        ch.sort_by_key(|c| (c.start, c.reject.is_none()));
    }
}

/// Confidence a change needs, by where it came from. The rewrite's fixes of
/// words no dictionary knows were nearly always right in the tuning sets, but
/// the LLM "reads through" a misspelling, so its whole-line gain is small
/// ("tomorow" -> "tomorrow": 2.5). Engine-only picks were the noisiest.
#[derive(Clone, Copy, Debug)]
pub struct Gates {
    pub unknown: f64,
    pub real: f64,
    /// Real words in text that is clearly not English: the 1.7B model "fixes"
    /// German and Dutch grammar ("gehe" -> "geht", "vom" -> "von").
    pub real_other: f64,
    pub engine: f64,
}

impl Default for Gates {
    fn default() -> Self {
        Gates {
            unknown: 0.7,
            real: 0.9,
            real_other: 0.999,
            engine: std::env::var("TT_LINE_ENGINE_GATE")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(0.999),
        }
    }
}

impl Gates {
    pub fn tau(&self, c: &Change) -> f64 {
        if c.from_engine && !c.typed_oov {
            // Changing a real word needs the rewrite to propose it too: the
            // engine alone was right and wrong with the same confidence
            // ("mussen" -> "müssen", but "solle" -> "sollte", "tl" -> "to").
            f64::INFINITY
        } else if c.from_engine {
            self.engine
        } else if c.typed_oov {
            self.unknown
        } else if c.english {
            self.real
        } else {
            self.real_other
        }
    }
}

/// The words before and after change `at` (of the changes `ok`, sorted by
/// position), with the other changes applied.
fn around(words: &[&str], ch: &[Change], ok: &[usize], at: usize) -> (String, String) {
    let (mut before, mut after): (Vec<String>, Vec<String>) = (Vec::new(), Vec::new());
    let mut w = 0;
    for &i in ok {
        let side = if ch[i].start <= ch[at].start {
            &mut before
        } else {
            &mut after
        };
        side.extend(words[w..ch[i].start].iter().map(|s| s.to_string()));
        if i != at {
            side.push(ch[i].fixed.clone());
        }
        w = ch[i].end;
    }
    after.extend(words[w..].iter().map(|s| s.to_string()));
    (before.join(" "), after.join(" "))
}

pub fn apply(typed: &str, ch: &[Change], gates: Gates) -> (String, usize) {
    let words: Vec<&str> = typed.split_whitespace().collect();
    let mut out: Vec<String> = Vec::new();
    let mut w = 0;
    let mut n = 0;
    for c in ch
        .iter()
        .filter(|c| c.reject.is_none() && c.fixed != c.typed && c.post >= gates.tau(c))
    {
        out.extend(words[w..c.start].iter().map(|s| s.to_string()));
        out.push(c.fixed.clone());
        w = c.end;
        n += 1;
    }
    out.extend(words[w..].iter().map(|s| s.to_string()));
    (out.join(" "), n)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sentence_ends() {
        for w in ["done.", "now?", "yes!", ".", "...", "wait...", "no."] {
            assert!(ends_sentence(w), "{w}");
        }
        for w in [
            "Mr.", "dr.", "e.g.", "U.S.", "J.", "word", "(Mrs.", "\"", "",
        ] {
            assert!(!ends_sentence(w), "{w}");
        }
    }

    #[test]
    fn words_around_a_change() {
        let typed = "Ar you wokring on it nwo";
        let words: Vec<&str> = typed.split_whitespace().collect();
        let ch = changes(typed, "Are you working on it now");
        let ok: Vec<usize> = (0..ch.len()).filter(|&i| ch[i].reject.is_none()).collect();
        assert_eq!(ok.len(), 3);
        let at = ok[1];
        assert_eq!(ch[at].typed, "wokring");
        assert_eq!(
            around(&words, &ch, &ok, at),
            ("Are you".to_string(), "on it now".to_string())
        );
        assert_eq!(
            around(&words, &ch, &ok, ok[0]),
            (String::new(), "you working on it now".to_string())
        );
    }

    #[test]
    fn diff_and_filter() {
        // Split per word; the capital the rewrite added is not applied.
        let ch = changes("how abot now?", "How about now?");
        let ok: Vec<_> = ch.iter().filter(|c| c.reject.is_none()).collect();
        assert_eq!(ok.len(), 1);
        assert_eq!(
            (ok[0].typed.as_str(), ok[0].fixed.as_str()),
            ("abot", "about")
        );
        assert_eq!(
            changes("dont do it", "Don't do it")[0].reject,
            Some("only case, apostrophes or punctuation")
        );
        assert_eq!(changes("it’s dnt", "it’s don't")[0].fixed, "don’t");
        let ch = changes(
            "Of course, that was the bottom",
            "Of course, that was the bottom.",
        );
        assert!(ch[0].reject.is_some());
        let ch = changes("deal-a-daywebsites like", "daily websites like");
        assert!(ch[0].reject.is_some());
        let ch = changes("Your honors, ir I maqy", "Your honors, I may");
        assert!(ch.iter().all(|c| c.reject.is_some() || c.typed != "ir"));
        let ch = changes("I still need tot ype quite", "I still need to type quite");
        assert_eq!(ch.len(), 1);
        assert_eq!(ch[0].reject, Some("moves a space"));
        assert_eq!(edit_distance("lite", "little"), 2);
        assert!(spelling_variant("centre", "center"));
        assert!(spelling_variant("colours", "colors"));
        assert!(spelling_variant("recognises", "recognizes"));
        assert!(!spelling_variant("form", "from"));
        assert!(!spelling_variant("tak", "talk"));
        assert_eq!(
            changes("centre off", "center of")
                .iter()
                .filter(|c| c.reject.is_none())
                .count(),
            1
        );
        assert_eq!(keep_case("how", "How"), "how");
        assert_eq!(keep_case("i", "I"), "i");
    }
}
