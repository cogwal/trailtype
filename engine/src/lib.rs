//! Trailtype engine: the Rust core plus the two heavy parts it can use.
//!
//! * [`Dicts`]: Hunspell EN/DE/NL (LibreOffice) through `spellbook`, a pure-Rust
//!   Hunspell reader. Implements the core's `WordCheck`.
//! * [`LlamaScorer`]: a small local LLM (GGUF, llama.cpp) that scores candidate
//!   continuations. Implements the core's `ContextScorer`. All candidates of one
//!   decision are scored in a single batch that shares the left context.
//!
//! Nothing here opens a network connection; models and dictionaries are files.

pub mod bench;
pub mod brain;
pub mod llmfix;
pub mod span;
pub mod span_brain;
pub mod tree;

use std::cell::RefCell;
use std::num::NonZeroU32;
use std::path::Path;

use foldhash::fast::FixedState;
use llama_cpp_2::context::params::LlamaContextParams;
use llama_cpp_2::context::LlamaContext;
use llama_cpp_2::llama_backend::LlamaBackend;
use llama_cpp_2::llama_batch::LlamaBatch;
use llama_cpp_2::model::params::LlamaModelParams;
use llama_cpp_2::model::LlamaModel;
use llama_cpp_2::token::LlamaToken;
use trailtype_core::{ContextScorer, WordCheck};

pub const DICT_FILES: [&str; 3] = ["en_US", "de_DE_frami", "nl_NL"];

/// Hunspell dictionaries; a word is valid if any dictionary accepts it as
/// typed, lower-case or Capitalised (same rule as proto/trailtype/dicts.py).
pub struct Dicts {
    d: Vec<spellbook::Dictionary<FixedState>>,
    cache: RefCell<std::collections::HashMap<String, bool>>,
    /// Microseconds per lookup that missed the cache (drained by the caller).
    pub lookups: RefCell<Vec<u64>>,
    ngram_suggestions: bool,
    sugg: RefCell<std::collections::HashMap<String, Vec<Vec<String>>>>,
}

impl Dicts {
    pub fn load(folder: &Path) -> Result<Dicts, String> {
        let mut d = Vec::new();
        for f in DICT_FILES {
            let aff = std::fs::read(folder.join(format!("{f}.aff")))
                .map_err(|e| format!("{f}.aff: {e}"))?;
            let dic = std::fs::read(folder.join(format!("{f}.dic")))
                .map_err(|e| format!("{f}.dic: {e}"))?;
            let latin1 = aff
                .split(|&b| b == b'\n')
                .any(|l| l.starts_with(b"SET ISO8859-1") || l.starts_with(b"SET ISO-8859-1"));
            let text = |b: Vec<u8>| -> Result<String, String> {
                if latin1 {
                    Ok(b.iter().map(|&c| c as char).collect()) // ISO 8859-1 bytes are code points
                } else {
                    String::from_utf8(b).map_err(|e| format!("{f}: {e}"))
                }
            };
            let (aff, dic) = (text(aff)?, text(dic)?);
            // Spellbook keeps 100 equally similar words in the order of its hash
            // table. Its default hasher is seeded per process, so the same typo
            // could get other suggestions, and another fix, after a restart.
            let hasher = FixedState::default();
            d.push(
                spellbook::Dictionary::new_with_hasher(&aff, &dic, hasher)
                    .map_err(|e| format!("{f}: {e}"))?,
            );
        }
        Ok(Dicts {
            d,
            cache: RefCell::new(Default::default()),
            lookups: RefCell::new(Vec::new()),
            // TT_HUNSPELL_NGRAM=0 skips Spellbook's full-wordlist fallback.
            // Keep normal edit-based suggestions in both modes.
            ngram_suggestions: std::env::var("TT_HUNSPELL_NGRAM").as_deref() != Ok("0"),
            sugg: RefCell::new(Default::default()),
        })
    }

    /// Valid in dictionary `l` (0 en, 1 de, 2 nl: the core model's language order).
    pub fn valid_in(&self, word: &str, l: usize) -> bool {
        let Some(d) = self.d.get(l) else { return false };
        let low = word.to_lowercase();
        let mut cap: String = low.chars().take(1).flat_map(char::to_uppercase).collect();
        cap.extend(low.chars().skip(1));
        [word, low.as_str(), cap.as_str()]
            .iter()
            .any(|f| d.check(f))
    }

    /// Hunspell suggestions, `per_dict` from each dictionary, interleaved
    /// (best of each first). Cached. Same as proto/trailtype/dicts.py suggest.
    pub fn suggest(&self, word: &str, per_dict: usize) -> Vec<String> {
        if per_dict == 0 {
            return Vec::new();
        }
        // Cache each dictionary's complete result, so the first call's
        // limit never changes a later caller's answer.
        if let Some(lists) = self.sugg.borrow().get(word) {
            return Self::interleave(lists, per_dict);
        }
        let ngrams = self.ngram_suggestions;
        // one thread per dictionary: the slowest (German) sets the time, not the sum
        let lists: Vec<Vec<String>> = std::thread::scope(|sc| {
            let hs: Vec<_> = self
                .d
                .iter()
                .map(|d| {
                    sc.spawn(move || {
                        let mut out = Vec::new();
                        d.suggester()
                            .with_ngram_suggestions(ngrams)
                            .suggest(word, &mut out);
                        out
                    })
                })
                .collect();
            hs.into_iter()
                .map(|h| h.join().unwrap_or_default())
                .collect()
        });
        let merged = Self::interleave(&lists, per_dict);
        let mut cache = self.sugg.borrow_mut();
        if cache.len() >= 1024 {
            cache.clear();
        }
        cache.insert(word.to_string(), lists);
        merged
    }

    fn interleave(lists: &[Vec<String>], per_dict: usize) -> Vec<String> {
        let mut merged: Vec<String> = Vec::new();
        let longest = lists.iter().map(Vec::len).max().unwrap_or(0);
        for k in 0..per_dict.min(longest) {
            for l in lists {
                if let Some(w) = l.get(k) {
                    if !merged.contains(w) {
                        merged.push(w.clone());
                    }
                }
            }
        }
        merged
    }
}

impl WordCheck for &Dicts {
    fn valid(&self, word: &str) -> bool {
        (**self).valid(word)
    }
}

impl ContextScorer for &LlamaScorer<'_> {
    fn suffix_logp(&self, prefix: &str, suffixes: &[String]) -> Option<Vec<f64>> {
        (**self).suffix_logp(prefix, suffixes)
    }
}

impl WordCheck for Dicts {
    fn valid(&self, word: &str) -> bool {
        if let Some(v) = self.cache.borrow().get(word) {
            return *v;
        }
        let t0 = std::time::Instant::now();
        let low = word.to_lowercase();
        let mut cap: String = low.chars().take(1).flat_map(char::to_uppercase).collect();
        cap.extend(low.chars().skip(1));
        let v = [word, low.as_str(), cap.as_str()]
            .iter()
            .any(|f| self.d.iter().any(|d| d.check(f)));
        let mut cache = self.cache.borrow_mut();
        if cache.len() >= 32768 {
            cache.clear();
        }
        cache.insert(word.to_string(), v);
        self.lookups
            .borrow_mut()
            .push(t0.elapsed().as_micros() as u64);
        v
    }
}

/// Stops a running llama.cpp decode within one graph step: raised from
/// another thread (the helper's input reader) or at a deadline (replays).
/// llama.cpp then rolls the batch back and `decode` fails with status 2.
/// Only the CPU backend checks it.
pub struct Abort {
    raised: std::sync::atomic::AtomicBool,
    deadline: std::sync::Mutex<Option<std::time::Instant>>,
}

impl Abort {
    pub const fn new() -> Self {
        Abort {
            raised: std::sync::atomic::AtomicBool::new(false),
            deadline: std::sync::Mutex::new(None),
        }
    }
    pub fn raise(&self) {
        self.raised
            .store(true, std::sync::atomic::Ordering::Relaxed);
    }
    pub fn clear(&self) {
        self.raised
            .store(false, std::sync::atomic::Ordering::Relaxed);
    }
    pub fn set_deadline(&self, at: Option<std::time::Instant>) {
        if let Ok(mut d) = self.deadline.lock() {
            *d = at;
        }
    }
    pub fn fired(&self) -> bool {
        self.raised.load(std::sync::atomic::Ordering::Relaxed)
            || self
                .deadline
                .lock()
                .ok()
                .and_then(|d| *d)
                .is_some_and(|at| std::time::Instant::now() >= at)
    }
}

impl Default for Abort {
    fn default() -> Self {
        Self::new()
    }
}

/// The whole-line pass (llmfix): its rewriter and its scorer stop on this.
pub static LINE_ABORT: Abort = Abort::new();

unsafe extern "C" fn abort_callback(data: *mut std::ffi::c_void) -> bool {
    // SAFETY: `data` is the `&'static Abort` given in `with_abort`.
    unsafe { &*(data as *const Abort) }.fired()
}

/// llama-cpp-2 keeps the raw parameters private and has no setter for the
/// abort callback. LlamaContextParams is a struct with that one field.
pub(crate) fn with_abort(mut cp: LlamaContextParams, abort: &'static Abort) -> LlamaContextParams {
    const _: () = assert!(
        std::mem::size_of::<LlamaContextParams>()
            == std::mem::size_of::<llama_cpp_sys_2::llama_context_params>()
            && std::mem::align_of::<LlamaContextParams>()
                == std::mem::align_of::<llama_cpp_sys_2::llama_context_params>()
    );
    let raw = &mut cp as *mut LlamaContextParams as *mut llama_cpp_sys_2::llama_context_params;
    // SAFETY: same size and alignment, and the only field (checked above).
    unsafe {
        (*raw).abort_callback = Some(abort_callback);
        (*raw).abort_callback_data = abort as *const Abort as *mut std::ffi::c_void;
    }
    cp
}

/// KV sequences: 0 holds the shared prefix; 1.. hold candidates, or the two
/// banks of beam items of the constrained rewrite (BEAM_BANK each).
pub const MAX_SEQ: usize = 33;
pub const BEAM_BANK: usize = 16;
/// Left-context cap in tokens; TT_MAX_PREFIX overrides (raise it with
/// --left-words and TT_N_CTX).
fn max_prefix_tokens() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("TT_MAX_PREFIX")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(200)
    })
}
/// Tokens per decode call. llama.cpp aborts the process above this, so it is checked.
const N_BATCH: usize = 512;

struct State<'m> {
    ctx: LlamaContext<'m>,
    cached: Vec<LlamaToken>, // tokens of sequence 0 (the prefix) in the KV cache
    last_logits: Vec<f32>,   // logits after the last cached prefix token
    bank: usize,             // beam bank the last beam step wrote to
    n0: usize,               // prefix length of the running beam search
    tree: tree::Tree,        // cached tokens of the staged mode, else empty
}

/// Timing of one scoring call (one decision), in microseconds.
#[derive(Clone, Debug, Default)]
pub struct LlmCall {
    pub candidates: usize,
    pub tokenize_us: u64,
    pub prefix_tokens: usize,
    pub reused_tokens: usize,
    pub prefix_us: u64,
    pub batch_tokens: usize,
    pub batch_us: u64,
    pub softmax_us: u64,
    pub total_us: u64,
}

/// The weights must outlive the context, then release their Metal buffers
/// before ggml's global device teardown. Keep ownership in the caller.
pub struct LlamaWeights {
    backend: &'static LlamaBackend,
    model: LlamaModel,
}

pub struct LlamaScorer<'m> {
    model: &'m LlamaModel,
    state: RefCell<State<'m>>,
    pub stats: RefCell<(u64, u64, f64)>, // calls, tokens decoded, seconds
    pub calls: RefCell<Vec<LlmCall>>,    // per call, drained by the caller
    /// Staged mode: (tokens, microseconds) per decode, drained by the caller.
    pub decodes: RefCell<Vec<(usize, u64)>>,
    /// Staged mode: budget and interruption of the running computation.
    pub control: tree::Control,
}

impl LlamaWeights {
    /// Loads a GGUF model. `gpu_layers`: 0 = CPU only, 99 = everything on Metal.
    pub fn load(path: &Path, gpu_layers: u32) -> Result<Self, String> {
        // llama.cpp is process-global. Multiple scorers (including the Metal
        // integration tests) must share initialization and the logging callback.
        static BACKEND: std::sync::OnceLock<Result<LlamaBackend, String>> =
            std::sync::OnceLock::new();
        let backend = BACKEND
            .get_or_init(|| {
                let mut backend = LlamaBackend::init().map_err(|e| e.to_string())?;
                if std::env::var_os("TT_BACKEND_LOG").is_none() {
                    backend.void_logs();
                }
                Ok(backend)
            })
            .as_ref()
            .map_err(Clone::clone)?;
        let params = LlamaModelParams::default().with_n_gpu_layers(gpu_layers);
        let model =
            LlamaModel::load_from_file(backend, path, &params).map_err(|e| e.to_string())?;
        Ok(Self { backend, model })
    }

    pub fn scorer(&self, threads: Option<i32>) -> Result<LlamaScorer<'_>, String> {
        self.scorer_with_batch(threads, threads)
    }

    /// A scorer whose decodes stop when `abort` fires (then `None`).
    pub fn abortable_scorer(
        &self,
        threads: Option<i32>,
        abort: &'static Abort,
    ) -> Result<LlamaScorer<'_>, String> {
        self.context_with(threads, threads, MAX_SEQ, N_BATCH, Some(abort))
    }

    pub fn scorer_with_batch(
        &self,
        threads: Option<i32>,
        batch: Option<i32>,
    ) -> Result<LlamaScorer<'_>, String> {
        self.context(threads, batch, MAX_SEQ, N_BATCH)
    }

    /// A context for `SpanConfig::staged`: many short branches, small batches.
    /// Use it only through a staged corrector, not for `suffix_logp`.
    pub fn staged_scorer(&self, threads: Option<i32>) -> Result<LlamaScorer<'_>, String> {
        self.context(threads, threads, tree::TREE_SEQS, 64)
    }

    fn context(
        &self,
        threads: Option<i32>,
        batch: Option<i32>,
        seqs: usize,
        ubatch: usize,
    ) -> Result<LlamaScorer<'_>, String> {
        self.context_with(threads, batch, seqs, ubatch, None)
    }

    fn context_with(
        &self,
        threads: Option<i32>,
        batch: Option<i32>,
        seqs: usize,
        ubatch: usize,
        abort: Option<&'static Abort>,
    ) -> Result<LlamaScorer<'_>, String> {
        let model = &self.model;
        let mut cp = LlamaContextParams::default()
            .with_n_ctx(NonZeroU32::new(
                // TT_N_CTX: KV cache size in tokens, shared by the prefix and all
                // hypotheses; raise it with a longer left context (--left-words)
                std::env::var("TT_N_CTX")
                    .ok()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(1024),
            ))
            .with_n_batch(N_BATCH as u32)
            .with_n_ubatch(
                std::env::var("TT_UBATCH")
                    .ok()
                    .and_then(|v| v.parse().ok())
                    .filter(|&n| (1..=N_BATCH as u32).contains(&n))
                    .unwrap_or(ubatch as u32),
            )
            .with_n_seq_max(seqs as u32)
            .with_kv_unified(true);
        if threads.is_some_and(|t| t <= 0) || batch.is_some_and(|t| t <= 0) {
            return Err("thread counts must be positive".into());
        }
        if let Some(t) = threads {
            cp = cp.with_n_threads(t);
        }
        if let Some(t) = batch.or(threads) {
            cp = cp.with_n_threads_batch(t);
        }
        if let Some(a) = abort {
            cp = with_abort(cp, a);
        }
        let ctx = model
            .new_context(self.backend, cp)
            .map_err(|e| e.to_string())?;
        Ok(LlamaScorer {
            model,
            state: RefCell::new(State {
                ctx,
                cached: Vec::new(),
                last_logits: Vec::new(),
                bank: 0,
                n0: 0,
                tree: tree::Tree::default(),
            }),
            stats: RefCell::new((0, 0, 0.0)),
            calls: RefCell::new(Vec::new()),
            decodes: RefCell::new(Vec::new()),
            control: tree::Control::default(),
        })
    }
}

impl LlamaScorer<'_> {
    fn tok(&self, s: &str) -> Vec<LlamaToken> {
        self.model.vocab().tokenize(s.as_bytes(), false, false)
    }

    /// Number of tokens `s` takes.
    pub fn n_tokens(&self, s: &str) -> usize {
        self.tok(s).len()
    }

    /// Keep a prefix of the channel ranking. The cost of the next candidate
    /// is the number of new histories it adds, independent of vocabulary size.
    pub(crate) fn fitting_candidates(&self, left: &str, ranked: &[String], limit: usize) -> usize {
        let lead = if left.is_empty() { "" } else { " " };
        let mut edges = std::collections::HashMap::new();
        for (i, text) in ranked.iter().enumerate() {
            let ids = self.tok(&format!("{lead}{text}"));
            let mut parent = None;
            for &id in ids.iter().take(ids.len().saturating_sub(1)) {
                let next = edges.len();
                parent = Some(*edges.entry((parent, id)).or_insert(next));
                if edges.len() > limit {
                    return i;
                }
            }
        }
        ranked.len()
    }

    /// Every vocabulary entry as (token id, bytes).
    pub fn pieces(&self) -> Vec<(i32, Vec<u8>)> {
        self.model.tokens(false).map(|(t, b)| (t.0, b)).collect()
    }

    fn prefix_tokens(&self, prefix: &str) -> Vec<LlamaToken> {
        let mut pre = Vec::new();
        let bos = self.model.vocab().bos();
        if bos.0 >= 0 {
            pre.push(bos);
        }
        pre.extend(self.tok(prefix));
        if pre.len() > max_prefix_tokens() {
            pre.drain(..pre.len() - max_prefix_tokens());
        }
        pre
    }

    /// Put `pre` in sequence 0 (keeping the cached common part), clear every
    /// other sequence, and leave the last prefix token's logits in last_logits.
    /// Returns (tokens reused, tokens decoded).
    fn eval_prefix(st: &mut State, pre: &[LlamaToken]) -> Option<(usize, usize)> {
        if pre.is_empty() || pre.len() > st.ctx.n_ctx() as usize {
            return None;
        }
        let common = reusable_prefix(&st.cached, pre, !st.last_logits.is_empty());
        if pre.len() - common > st.ctx.n_batch() as usize {
            return None;
        }
        for s in 0..MAX_SEQ as i32 {
            let from = if s == 0 { Some(common as u32) } else { None };
            st.ctx.kv_cache_seq_rm(s, from, None).ok()?;
        }
        st.cached.truncate(common);
        if common < pre.len() {
            st.last_logits.clear(); // a failed decode must invalidate the old row too
            let rest = &pre[common..];
            let mut b = LlamaBatch::new(rest.len().max(1), 1);
            for (k, &t) in rest.iter().enumerate() {
                b.add(t, (common + k) as i32, &[0], k + 1 == rest.len())
                    .ok()?;
            }
            st.ctx.decode(&mut b).ok()?;
            st.last_logits = st.ctx.get_logits_ith(rest.len() as i32 - 1).to_vec();
            st.cached.extend_from_slice(rest);
        }
        Some((common, pre.len() - common))
    }

    /// Best effort only. eval_prefix checks the actual token history again
    /// at scoring time and invalidates boundary logits on decode failure.
    pub(crate) fn prepare(&self, prefix: &str) {
        let pre = self.prefix_tokens(prefix);
        Self::eval_prefix(&mut self.state.borrow_mut(), &pre);
    }

    /// Start a constrained beam search after `prefix`: returns the logits of
    /// the next token.
    pub fn beam_start(&self, prefix: &str) -> Option<Vec<f32>> {
        let pre = self.prefix_tokens(prefix);
        let st = &mut *self.state.borrow_mut();
        Self::eval_prefix(st, &pre)?;
        st.n0 = pre.len();
        st.bank = 1; // so the first step writes bank 0
        Some(st.last_logits.clone())
    }

    /// One beam step. Each child is (parent, token, depth): parent is the
    /// index of the item in the previous step's list (None on the first
    /// step: the prefix), depth the number of tokens the item had before
    /// this one. All children are decoded in one batch, each in its own KV
    /// sequence (a copy of its parent's); returns each child's next-token logits.
    pub fn beam_step(&self, children: &[(Option<usize>, i32, usize)]) -> Option<Vec<Vec<f32>>> {
        if children.is_empty() || children.len() > BEAM_BANK {
            return None;
        }
        let st = &mut *self.state.borrow_mut();
        let (from_bank, to_bank) = (st.bank, 1 - st.bank);
        let seq = |bank: usize, k: usize| (1 + bank * BEAM_BANK + k) as i32;
        let mut b = LlamaBatch::new(children.len(), MAX_SEQ as i32);
        for (c, &(parent, tok, depth)) in children.iter().enumerate() {
            let dst = seq(to_bank, c);
            st.ctx.kv_cache_seq_rm(dst, None, None).ok()?;
            let src = parent.map_or(0, |p| seq(from_bank, p));
            st.ctx.kv_cache_seq_cp(src, dst, None, None).ok()?;
            b.add(LlamaToken(tok), (st.n0 + depth) as i32, &[dst], true)
                .ok()?;
        }
        st.ctx.decode(&mut b).ok()?;
        st.ctx.synchronize();
        st.bank = to_bank;
        Some(
            (0..children.len())
                .map(|c| st.ctx.get_logits_ith(c as i32).to_vec())
                .collect(),
        )
    }
}

/// The cached logits predict the token *after* the entire old prefix.
/// When backspacing to an exact prefix of it, replay the last kept token.
fn reusable_prefix(cached: &[LlamaToken], pre: &[LlamaToken], has_logits: bool) -> usize {
    if has_logits && cached == pre {
        return pre.len();
    }
    cached
        .iter()
        .zip(pre)
        .take_while(|(a, b)| a == b)
        .count()
        .min(pre.len().saturating_sub(1))
}

/// A token shared by every suffix with the same history through this depth.
/// Sequence IDs are one-based (sequence 0 is the cached left context).
struct SuffixRow {
    token: LlamaToken,
    depth: usize,
    seqs: Vec<i32>,
}

/// Each row predicts the *next* token, so no suffix needs to decode its
/// final token. Build a trie in parent-before-child order. Matching tokens
/// after a divergence must stay separate because their histories differ.
fn suffix_rows(sufs: &[Vec<LlamaToken>]) -> Option<Vec<SuffixRow>> {
    let mut edges = std::collections::HashMap::new();
    let mut rows: Vec<SuffixRow> = Vec::new();
    for (i, ids) in sufs.iter().enumerate() {
        let mut parent = None;
        for (depth, &token) in ids.iter().take(ids.len().saturating_sub(1)).enumerate() {
            let index = *edges.entry((parent, token)).or_insert_with(|| {
                rows.push(SuffixRow {
                    token,
                    depth,
                    seqs: Vec::new(),
                });
                rows.len() - 1
            });
            if index >= N_BATCH {
                return None;
            }
            rows[index].seqs.push(i as i32 + 1);
            parent = Some(index);
        }
    }
    Some(rows)
}

/// Normalize the full vocabulary once per distinct row, even when many
/// candidates want different next tokens (especially the prefix row).
fn log_probs(row: &[f32]) -> impl Fn(LlamaToken) -> f64 + '_ {
    let m = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let z: f32 = row.iter().map(|&x| (x - m).exp()).sum();
    let log_z = (z as f64).ln();
    move |tok| (row[tok.0 as usize] - m) as f64 - log_z
}

impl ContextScorer for LlamaScorer<'_> {
    fn suffix_logp(&self, prefix: &str, suffixes: &[String]) -> Option<Vec<f64>> {
        if suffixes.is_empty() || suffixes.len() >= MAX_SEQ {
            return None;
        }
        let t0 = std::time::Instant::now();
        let pre = self.prefix_tokens(prefix);
        let sufs: Vec<Vec<LlamaToken>> = suffixes.iter().map(|s| self.tok(s)).collect();
        let mut call = LlmCall {
            candidates: suffixes.len(),
            tokenize_us: t0.elapsed().as_micros() as u64,
            prefix_tokens: pre.len(),
            ..LlmCall::default()
        };
        let rows = suffix_rows(&sufs)?;
        let total = rows.len();
        let st = &mut *self.state.borrow_mut();
        if total > st.ctx.n_batch() as usize || pre.len() + total > st.ctx.n_ctx() as usize {
            return None;
        }
        let mut decoded = 0u64;

        // 1. Prefix in sequence 0, reusing what is already cached.
        let tp = std::time::Instant::now();
        let (common, new) = Self::eval_prefix(st, &pre)?;
        call.reused_tokens = common;
        decoded += new as u64;
        call.prefix_us = tp.elapsed().as_micros() as u64;
        let n0 = pre.len();
        let tb = std::time::Instant::now();

        // 2. All suffixes share the prefix. Single-token suffixes need
        // only its logits and no extra sequence in the KV cache.
        if total > 0 {
            let mut b = LlamaBatch::new(total, MAX_SEQ as i32);
            for (j, ids) in sufs.iter().enumerate() {
                if ids.len() > 1 {
                    st.ctx.kv_cache_seq_cp(0, j as i32 + 1, None, None).ok()?;
                }
            }
            for row in &rows {
                b.add(row.token, (n0 + row.depth) as i32, &row.seqs, true)
                    .ok()?;
            }
            st.ctx.decode(&mut b).ok()?;
            // On Metal `decode` only submits the work. Wait here, or the GPU time
            // is counted as log-softmax (the first read of the logits waits).
            st.ctx.synchronize();
            decoded += total as u64;
        }
        call.batch_tokens = total;
        call.batch_us = tb.elapsed().as_micros() as u64;
        let ts = std::time::Instant::now();
        let first = log_probs(&st.last_logits);
        let mut out: Vec<f64> = sufs
            .iter()
            .map(|ids| ids.first().copied().map_or(0.0, &first))
            .collect();
        for (index, row) in rows.iter().enumerate() {
            let next = log_probs(st.ctx.get_logits_ith(index as i32));
            for &seq in &row.seqs {
                let j = seq as usize - 1;
                out[j] += next(sufs[j][row.depth + 1]);
            }
        }
        if !out.iter().all(|v| v.is_finite()) {
            return None;
        }
        call.softmax_us = ts.elapsed().as_micros() as u64;
        call.total_us = t0.elapsed().as_micros() as u64;
        self.calls.borrow_mut().push(call);
        let mut s = self.stats.borrow_mut();
        s.0 += 1;
        s.1 += decoded;
        s.2 += t0.elapsed().as_secs_f64();
        Some(out)
    }
}

#[cfg(test)]
mod scorer_tests {
    use super::*;

    /// Needs the dictionaries: set TT_DICTS.
    #[test]
    fn suggestions_do_not_depend_on_the_process() {
        let Ok(folder) = std::env::var("TT_DICTS") else {
            eprintln!("skipping: TT_DICTS not set");
            return;
        };
        // Every load of the default hasher has another seed, like a restart.
        let load = || Dicts::load(Path::new(&folder)).unwrap();
        let first = load();
        for _ in 0..3 {
            let again = load();
            for w in ["vegrdenirg", "ssicihn", "sceluhe", "interenitg", "alenjirk"] {
                assert_eq!(first.suggest(w, 8), again.suggest(w, 8), "{w}");
            }
        }
    }

    #[test]
    fn interleave_respects_each_dictionary_limit_and_removes_duplicates() {
        let lists = vec![
            vec!["a".into(), "b".into(), "d".into()],
            vec!["b".into(), "c".into()],
            vec!["a".into()],
        ];
        assert_eq!(Dicts::interleave(&lists, 1), ["a", "b"]);
        assert_eq!(Dicts::interleave(&lists, 2), ["a", "b", "c"]);
        assert_eq!(Dicts::interleave(&lists, usize::MAX), ["a", "b", "c", "d"]);
        assert!(Dicts::interleave(&lists, 0).is_empty());
    }

    #[test]
    fn only_reuse_logits_for_the_same_context() {
        let abc = [1, 2, 3].map(LlamaToken);
        assert_eq!(reusable_prefix(&abc, &abc, true), 3);
        assert_eq!(reusable_prefix(&abc, &abc, false), 2);
        assert_eq!(reusable_prefix(&abc[..2], &abc, true), 2);
        assert_eq!(reusable_prefix(&abc, &abc[..2], true), 1);
        assert_eq!(reusable_prefix(&abc, &abc[..1], true), 0);
        assert_eq!(reusable_prefix(&abc, &[1, 8, 3].map(LlamaToken), true), 1);
        assert_eq!(reusable_prefix(&[], &[], false), 0);
    }

    #[test]
    fn share_only_identical_histories_and_omit_final_tokens() {
        let sufs = [
            vec![1, 2, 3, 4],
            vec![1, 9, 3, 4],
            vec![1, 2, 3, 5],
            vec![1, 2],
            vec![],
            vec![9],
            vec![1, 2, 3, 4],
        ]
        .map(|ids| ids.into_iter().map(LlamaToken).collect());
        let rows = suffix_rows(&sufs).unwrap();
        assert_eq!(rows.len(), 5);
        assert_eq!(rows[0].seqs, [1, 2, 3, 4, 7]);
        assert_eq!(rows[2].seqs, [1, 3, 7]);
        assert_eq!(rows[4].seqs, [2]);
        for (i, ids) in sufs.iter().enumerate() {
            let path: Vec<_> = rows
                .iter()
                .filter(|r| r.seqs.contains(&(i as i32 + 1)))
                .map(|r| (r.depth, r.token))
                .collect();
            let want: Vec<_> = ids
                .iter()
                .copied()
                .take(ids.len().saturating_sub(1))
                .enumerate()
                .collect();
            assert_eq!(path, want);
        }
    }

    #[test]
    fn suffix_budget_counts_only_tokens_to_decode() {
        let long = vec![LlamaToken(42); N_BATCH + 1];
        assert_eq!(
            suffix_rows(&[long.clone(), long.clone()]).unwrap().len(),
            N_BATCH
        );
        assert!(suffix_rows(&[long, vec![LlamaToken(1); 2]]).is_none());
        assert!(suffix_rows(&[vec![LlamaToken(2)], vec![]])
            .unwrap()
            .is_empty());
    }

    #[test]
    #[ignore = "needs TT_LLM, runs the model on CPU"]
    fn compare_with_serial() {
        check_with_serial(0);
    }

    #[cfg(feature = "metal")]
    #[test]
    #[ignore = "needs TT_LLM and an Apple GPU"]
    fn compare_with_serial_metal() {
        check_with_serial(99);
    }

    fn check_with_serial(gpu_layers: u32) {
        let path = std::env::var("TT_LLM").unwrap();
        let weights = LlamaWeights::load(Path::new(&path), gpu_layers).unwrap();
        let llm = weights.scorer(Some(3)).unwrap();
        let prefix = "A sentence";
        let suffixes = [
            " to test",
            " to try",
            " to test it",
            " to test it now",
            " to try it now",
            " was here",
            " here",
            " to test",
        ]
        .map(String::from);
        let fresh = llm.suffix_logp(prefix, &suffixes).unwrap();
        let original: usize = suffixes.iter().map(|s| llm.n_tokens(s)).sum();
        let decoded = llm.calls.borrow()[0].batch_tokens;
        let ranked = suffixes.each_ref().map(|s| s.trim_start().to_owned());
        assert_eq!(
            llm.fitting_candidates(prefix, &ranked, decoded),
            ranked.len()
        );
        assert!(llm.fitting_candidates(prefix, &ranked, decoded - 1) < ranked.len());
        eprintln!("suffix tokens: {original}, decoded: {decoded}");
        assert!(decoded <= original - suffixes.len());
        let mut reference = Vec::new();
        for (i, suffix) in suffixes.iter().enumerate() {
            // Teacher force one candidate, one token at a time.
            let mut row = llm.beam_start(prefix).unwrap();
            let ids = llm.tok(suffix);
            let mut serial = 0.0;
            for (depth, &id) in ids.iter().enumerate() {
                serial += log_probs(&row)(id);
                if depth + 1 < ids.len() {
                    let parent = (depth != 0).then_some(0);
                    row = llm
                        .beam_step(&[(parent, id.0, depth)])
                        .unwrap()
                        .pop()
                        .unwrap();
                }
            }
            reference.push(serial);
            eprintln!("{suffix:?} serial={serial} batch={}", fresh[i]);
            // Quantized CPU kernels can vary slightly with batch size.
            assert!((serial - fresh[i]).abs() < 0.02);
        }
        llm.prepare("A sentence about plants and flowers");
        llm.prepare(prefix);
        let after_edit = llm.suffix_logp(prefix, &suffixes).unwrap();
        let calls = llm.calls.borrow();
        let call = calls.last().unwrap();
        assert_eq!(call.prefix_tokens, call.reused_tokens);
        for (i, &serial) in reference.iter().enumerate() {
            eprintln!("{:?} after_edit={}", suffixes[i], after_edit[i]);
            assert!((serial - after_edit[i]).abs() < 0.02);
        }
    }
}
