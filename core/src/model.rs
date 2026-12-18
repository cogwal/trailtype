//! Language model, lexicon and candidate index (port of `proto/trailtype/lm.py`).
//!
//! Loaded from the binary "TTLM" file written by `python -m trailtype.export`.
//! Reading that file is the only I/O in the core.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::Path;

pub const NLANGS: usize = 3; // en, de, nl (order fixed by the export)
pub type LangPost = [f64; NLANGS];
const FLOOR: f64 = 1e-9;

pub fn lower(s: &str) -> String {
    s.to_lowercase()
}

fn in_word_set(c: char) -> bool {
    c.is_ascii_lowercase() || "äöüßéèëïáóúàâêîôûç".contains(c)
}

/// `^[a-zäöüßéèëïáóúàâêîôûç]+(?:'[a-z]+)?$` on the lowercased token.
pub fn is_word(tok: &str) -> bool {
    let l = lower(tok);
    let mut parts = l.splitn(2, '\'');
    let head = parts.next().unwrap_or("");
    if head.is_empty() || !head.chars().all(in_word_set) {
        return false;
    }
    match parts.next() {
        None => true,
        Some(tail) => !tail.is_empty() && tail.chars().all(|c| c.is_ascii_lowercase()),
    }
}

fn is_w(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

/// Python: `re.findall(r"[\wäöüÄÖÜß]+(?:'[\w]+)?|[^\w\s]", text)`.
pub fn tokenize(text: &str) -> Vec<String> {
    let cs: Vec<char> = text.chars().collect();
    let mut out = Vec::new();
    let mut i = 0;
    while i < cs.len() {
        let c = cs[i];
        if is_w(c) {
            let start = i;
            while i < cs.len() && is_w(cs[i]) {
                i += 1;
            }
            if i + 1 < cs.len() && cs[i] == '\'' && is_w(cs[i + 1]) {
                i += 1;
                while i < cs.len() && is_w(cs[i]) {
                    i += 1;
                }
            }
            out.push(cs[start..i].iter().collect());
        } else if c.is_whitespace() {
            i += 1;
        } else {
            out.push(c.to_string());
            i += 1;
        }
    }
    out
}

struct Ctx {
    total: u32,
    types: u32,
    next: HashMap<u32, u32>,
}

struct CharModel {
    alphabet: usize,
    tri: HashMap<String, u32>,
    bi: HashMap<String, u32>,
}

impl CharModel {
    fn logp(&self, word: &str) -> f64 {
        let w: Vec<char> = format!("^^{}$", lower(word)).chars().collect();
        let v = if self.alphabet == 0 {
            30.0
        } else {
            self.alphabet as f64
        };
        let mut lp = 0.0;
        for i in 2..w.len() {
            let tri: String = w[i - 2..=i].iter().collect();
            let bi: String = w[i - 2..i].iter().collect();
            let t = *self.tri.get(&tri).unwrap_or(&0) as f64;
            let b = *self.bi.get(&bi).unwrap_or(&0) as f64;
            lp += ((t + 0.1) / (b + 0.1 * v)).ln();
        }
        lp
    }
}

pub struct Model {
    pub langs: Vec<String>,
    tokens: Vec<String>,
    ids: HashMap<String, u32>,
    in_lex: Vec<bool>,
    uni: Vec<Vec<f64>>, // [lang][token id], 0 = absent
    bi: Vec<HashMap<u32, Ctx>>,
    chars: Vec<CharModel>,
    index: Vec<(u64, u32)>, // (fnv(delete-key), word id), sorted
}

struct Reader<'a> {
    b: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        if self.at + n > self.b.len() {
            return Err("model file truncated".into());
        }
        let s = &self.b[self.at..self.at + n];
        self.at += n;
        Ok(s)
    }
    fn u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }
    fn u16(&mut self) -> Result<u16, String> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }
    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn f64(&mut self) -> Result<f64, String> {
        Ok(f64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn str16(&mut self) -> Result<String, String> {
        let n = self.u16()? as usize;
        String::from_utf8(self.take(n)?.to_vec()).map_err(|e| e.to_string())
    }
}

fn fnv(s: &str) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for b in s.as_bytes() {
        h ^= *b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

fn deletes(s: &[char]) -> Vec<String> {
    (0..s.len())
        .map(|i| s[..i].iter().chain(s[i + 1..].iter()).collect())
        .collect()
}

impl Model {
    pub fn load(path: &Path) -> Result<Model, String> {
        let bytes = fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        Model::from_bytes(&bytes)
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Model, String> {
        let mut r = Reader { b: bytes, at: 0 };
        if r.take(4)? != b"TTLM" {
            return Err("not a TTLM model file".into());
        }
        if r.u32()? != 1 {
            return Err("unsupported model version".into());
        }
        let nl = r.u32()? as usize;
        if nl != NLANGS {
            return Err(format!("model has {nl} languages, expected {NLANGS}"));
        }
        let mut langs = Vec::new();
        for _ in 0..nl {
            let n = r.u8()? as usize;
            langs.push(String::from_utf8(r.take(n)?.to_vec()).map_err(|e| e.to_string())?);
        }
        let nt = r.u32()? as usize;
        let mut tokens = Vec::with_capacity(nt);
        let mut in_lex = Vec::with_capacity(nt);
        let mut ids = HashMap::with_capacity(nt);
        for i in 0..nt {
            let t = r.str16()?;
            in_lex.push(r.u8()? & 1 == 1);
            ids.insert(t.clone(), i as u32);
            tokens.push(t);
        }
        let mut uni = vec![vec![0.0; nt]; nl];
        for u in uni.iter_mut() {
            for _ in 0..r.u32()? {
                let id = r.u32()? as usize;
                u[id] = r.f64()?;
            }
        }
        let mut bi = Vec::new();
        for _ in 0..nl {
            let nctx = r.u32()? as usize;
            let mut m = HashMap::with_capacity(nctx);
            for _ in 0..nctx {
                let (ctx, total, types, n) = (r.u32()?, r.u32()?, r.u32()?, r.u32()? as usize);
                let mut next = HashMap::with_capacity(n);
                for _ in 0..n {
                    next.insert(r.u32()?, r.u32()?);
                }
                m.insert(ctx, Ctx { total, types, next });
            }
            bi.push(m);
        }
        let mut chars = Vec::new();
        for _ in 0..nl {
            let alphabet = r.u32()? as usize;
            let mut tables = Vec::new();
            for _ in 0..2 {
                let n = r.u32()? as usize;
                let mut t = HashMap::with_capacity(n);
                for _ in 0..n {
                    let k = r.str16()?;
                    t.insert(k, r.u32()?);
                }
                tables.push(t);
            }
            let bi_t = tables.pop().unwrap();
            let tri_t = tables.pop().unwrap();
            chars.push(CharModel {
                alphabet,
                tri: tri_t,
                bi: bi_t,
            });
        }
        let mut model = Model {
            langs,
            tokens,
            ids,
            in_lex,
            uni,
            bi,
            chars,
            index: Vec::new(),
        };
        model.build_index();
        Ok(model)
    }

    fn build_index(&mut self) {
        let mut idx = Vec::new();
        for (id, w) in self.tokens.iter().enumerate() {
            if !self.in_lex[id] {
                continue;
            }
            let cs: Vec<char> = w.chars().collect();
            idx.push((fnv(w), id as u32));
            for d in deletes(&cs) {
                idx.push((fnv(&d), id as u32));
            }
        }
        idx.sort_unstable();
        idx.dedup();
        self.index = idx;
    }

    pub fn in_vocab(&self, w: &str) -> bool {
        self.ids.get(w).is_some_and(|&i| self.in_lex[i as usize])
    }

    fn uni_of(&self, w: &str, l: usize) -> f64 {
        self.ids.get(w).map_or(0.0, |&i| self.uni[l][i as usize])
    }

    /// Witten-Bell interpolated bigram, backing off to the unigram.
    pub fn p(&self, w: &str, prev: &str, l: usize) -> f64 {
        let w = lower(w);
        let prev_n = if is_word(prev) {
            lower(prev)
        } else if matches!(prev, "<s>" | "." | "!" | "?") {
            "<s>".to_string()
        } else {
            "<p>".to_string()
        };
        let pu = self.uni_of(&w, l).max(FLOOR);
        let ctx = match self.ids.get(&prev_n).and_then(|id| self.bi[l].get(id)) {
            Some(c) if c.total > 0 => c,
            _ => return pu,
        };
        let total = ctx.total as f64;
        let lam = total / (total + ctx.types as f64);
        let count = self
            .ids
            .get(&w)
            .and_then(|id| ctx.next.get(id))
            .copied()
            .unwrap_or(0) as f64;
        lam * count / total + (1.0 - lam) * pu
    }

    pub fn p_mix(&self, w: &str, prev: &str, lang: &LangPost) -> f64 {
        let mut s = 0.0;
        for (l, pl) in lang.iter().enumerate() {
            s += pl * self.p(w, prev, l);
        }
        s
    }

    pub fn logp_oov(&self, w: &str, lang: &LangPost) -> f64 {
        let mut s = 0.0;
        for (l, pl) in lang.iter().enumerate() {
            s += pl * self.chars[l].logp(w).exp();
        }
        (s + 1e-300).ln()
    }

    /// Zipf frequency of `w` in one language (0 if unknown there).
    pub fn zipf_in(&self, w: &str, l: usize) -> f64 {
        let f = self.uni_of(&lower(w), l);
        if f > 0.0 {
            (f * 1e9).log10()
        } else {
            0.0
        }
    }

    pub fn max_zipf(&self, w: &str) -> f64 {
        let lw = lower(w);
        let f = (0..NLANGS).map(|l| self.uni_of(&lw, l)).fold(0.0, f64::max);
        if f > 0.0 {
            (f * 1e9).log10()
        } else {
            0.0
        }
    }

    /// Log prior for an unknown word built from known parts (inflection or
    /// German/Dutch compound). None if it can't be derived.
    pub fn derived_logp(&self, w: &str, lang: &LangPost) -> Option<f64> {
        const KNOWN: f64 = 1e-6;
        const DERIVED_CAP: f64 = 3e-7;
        const COMPOUND_P: f64 = 1e-7;
        const LINKERS: [&str; 6] = ["", "s", "e", "en", "n", "es"];
        let suffixes: [&[&str]; NLANGS] = [
            &["s", "es", "ed", "ing", "'s", "er", "est", "ly"],
            &[
                "e", "en", "er", "es", "em", "n", "s", "st", "te", "ten", "ern",
            ],
            &["e", "en", "s", "'s", "er", "de", "te", "den", "ten", "st"],
        ];
        let w = lower(w);
        let cs: Vec<char> = w.chars().collect();
        let n = cs.len();
        let mut p: f64 = 0.0;
        for (l, &pl) in lang.iter().enumerate() {
            for suf in suffixes[l] {
                let sl = suf.chars().count();
                if n > sl + 3 && w.ends_with(suf) {
                    let base = &w[..w.len() - suf.len()];
                    let ub = self.uni_of(base, l);
                    if ub >= KNOWN {
                        p = p.max(pl * (0.01 * ub).min(DERIVED_CAP));
                    }
                }
            }
            let code = self.langs[l].as_str();
            if (code == "de" || code == "nl") && n >= 9 {
                for i in 4..n - 3 {
                    let head: String = cs[i..].iter().collect();
                    let ok_head = self.uni_of(&head, l) >= KNOWN
                        || ["e", "en", "n", "s", "es"].iter().any(|s| {
                            head.ends_with(s)
                                && self.uni_of(&head[..head.len() - s.len()], l) >= KNOWN
                        });
                    if !ok_head {
                        continue;
                    }
                    let modi: String = cs[..i].iter().collect();
                    let mlen = i;
                    let ok_mod = LINKERS.iter().any(|lk| {
                        modi.ends_with(lk)
                            && mlen - lk.chars().count() >= 4
                            && self.uni_of(&modi[..modi.len() - lk.len()], l) >= KNOWN
                    });
                    if ok_mod {
                        p = p.max(pl * COMPOUND_P);
                        break;
                    }
                }
            }
        }
        if p > 0.0 {
            Some(p.ln())
        } else {
            None
        }
    }

    /// Lexicon words within 1 edit (2 for words of 5+ chars, approximately),
    /// via symmetric deletes.
    pub fn candidates(&self, typed: &str, max_edits: usize) -> HashSet<String> {
        let t: Vec<char> = lower(typed).chars().collect();
        let mut keys: HashSet<String> = HashSet::new();
        keys.insert(t.iter().collect());
        for d in deletes(&t) {
            keys.insert(d);
        }
        if max_edits >= 2 && t.len() >= 5 {
            let first: Vec<String> = keys.iter().cloned().collect();
            for k in first {
                let kc: Vec<char> = k.chars().collect();
                for d in deletes(&kc) {
                    keys.insert(d);
                }
            }
        }
        let mut out = HashSet::new();
        for k in keys {
            let h = fnv(&k);
            let start = self.index.partition_point(|&(x, _)| x < h);
            for &(x, id) in &self.index[start..] {
                if x != h {
                    break;
                }
                out.insert(self.tokens[id as usize].clone());
            }
        }
        out
    }
}
