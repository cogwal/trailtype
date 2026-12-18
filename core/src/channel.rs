//! Noisy-channel error model: ln P(typed | intended)
//! (port of `proto/trailtype/channel.py`; keep the two in lock-step).

use crate::keyboard::{dead_key_slip, diacritic_base, is_diacritic_base_value, Keyboard};

#[derive(Clone, Debug)]
pub struct ChannelParams {
    pub p_correct: f64,
    pub p_sub_adjacent: f64,
    pub p_sub_far: f64,
    pub p_sub_diacritic: f64,
    pub p_omit: f64,
    pub p_omit_double: f64,
    pub p_insert_adjacent: f64,
    pub p_insert_double: f64,
    pub p_insert_far: f64,
    pub p_transpose: f64,
    pub p_transpose_cross_hand: f64,
    pub p_dead_key: f64,
}

impl Default for ChannelParams {
    fn default() -> Self {
        ChannelParams {
            p_correct: 0.985,
            p_sub_adjacent: 0.010,
            p_sub_far: 0.0003,
            p_sub_diacritic: 0.020,
            p_omit: 0.004,
            p_omit_double: 0.012,
            p_insert_adjacent: 0.006,
            p_insert_double: 0.006,
            p_insert_far: 0.0003,
            p_transpose: 0.010,
            p_transpose_cross_hand: 0.020,
            p_dead_key: 0.010,
        }
    }
}

pub struct Channel {
    pub kb: Keyboard,
    pub p: ChannelParams,
    l_ok: f64,
}

const SPECIAL_KEY_P: f64 = 1e-6;

impl Channel {
    pub fn new(kb: Keyboard, p: ChannelParams) -> Channel {
        let l_ok = p.p_correct.ln();
        Channel { kb, p, l_ok }
    }

    pub fn sub(&self, intended: char, typed: char) -> f64 {
        if diacritic_base(intended) == Some(typed) {
            return self.p.p_sub_diacritic.ln();
        }
        if self.kb.dead_keys && dead_key_slip(typed) == Some(intended) {
            return self.p.p_dead_key.ln();
        }
        if !self.kb.has_key(typed) {
            return SPECIAL_KEY_P.ln(); // a special key (ß, ü on US) typed on purpose
        }
        if self.kb.adjacent(intended, typed) {
            return self.p.p_sub_adjacent.ln();
        }
        self.p.p_sub_far.ln()
    }

    pub fn ins(&self, typed: char, prev: Option<char>, nxt: Option<char>) -> f64 {
        if !self.kb.has_key(typed) && !is_diacritic_base_value(typed) {
            return SPECIAL_KEY_P.ln();
        }
        if Some(typed) == prev {
            return self.p.p_insert_double.ln();
        }
        if prev.is_some_and(|p| self.kb.adjacent(typed, p))
            || nxt.is_some_and(|n| self.kb.adjacent(typed, n))
        {
            return self.p.p_insert_adjacent.ln();
        }
        self.p.p_insert_far.ln()
    }

    pub fn omit(&self, intended: char, prev: Option<char>) -> f64 {
        if Some(intended) == prev {
            self.p.p_omit_double.ln()
        } else {
            self.p.p_omit.ln()
        }
    }

    pub fn transpose(&self, a: char, b: char) -> f64 {
        if self.kb.same_hand(a, b) {
            self.p.p_transpose.ln()
        } else {
            self.p.p_transpose_cross_hand.ln()
        }
    }

    /// Best-alignment ln-probability of `typed` given `intended` (both lowercase).
    pub fn logp(&self, typed: &[char], intended: &[char]) -> f64 {
        let (t, w) = (typed, intended);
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
                        self.l_ok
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
                    best = best.max(d[i - 2][j - 2] + self.transpose(w[i - 2], w[i - 1]));
                }
                d[i][j] = best;
            }
        }
        d[n][m]
    }

    /// ln P(a character typed exactly as meant).
    pub fn l_ok(&self) -> f64 {
        self.l_ok
    }

    pub fn logp_exact(&self, len_chars: usize) -> f64 {
        self.l_ok * len_chars as f64
    }
}
