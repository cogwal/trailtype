//! Per-stage timing: collects microsecond samples per stage and reports
//! count, median, p95, max and total. Also writes the optional local
//! decision log (JSON lines: the word, its best candidate, the reason, timings).

use std::collections::BTreeMap;
use std::io::Write;

use trailtype_core::Decision;

use crate::{Dicts, LlamaScorer};

#[derive(Default)]
pub struct Bench {
    stages: BTreeMap<&'static str, Vec<u64>>,
    reasons: BTreeMap<&'static str, u64>,
}

pub fn json_str(s: &str) -> String {
    let mut o = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            c if (c as u32) < 0x20 => o.push_str(&format!("\\u{:04x}", c as u32)),
            c => o.push(c),
        }
    }
    o.push('"');
    o
}

impl Bench {
    pub fn samples(&self, stage: &str) -> &[u64] {
        self.stages.get(stage).map_or(&[], Vec::as_slice)
    }

    pub fn record(&mut self, stage: &'static str, us: u64) {
        self.stages.entry(stage).or_default().push(us);
    }

    /// Move everything the decoder, dictionaries and LLM recorded since the
    /// last call into the stats (and the decision log, if any).
    pub fn drain(
        &mut self,
        trace: Option<&std::cell::RefCell<Vec<Decision>>>,
        dicts: Option<&Dicts>,
        llm: Option<&LlamaScorer>,
        cmd: &str,
        log: Option<&mut dyn Write>,
    ) {
        let decisions: Vec<Decision> = trace
            .map(|t| t.borrow_mut().drain(..).collect())
            .unwrap_or_default();
        let mut log = log;
        for d in &decisions {
            *self.reasons.entry(d.reason).or_default() += 1;
            if d.candidates > 0 {
                self.record(
                    if d.real {
                        "decide real word (total)"
                    } else {
                        "decide word (total)"
                    },
                    d.total_us,
                );
                self.record("candidates + n-gram", d.hyps_us);
            }
            if let Some(l) = log.as_mut() {
                let _ = writeln!(
                    l,
                    "{{\"cmd\":\"{cmd}\",\"typed\":{},\"best\":{},\"posterior\":{:.4},\"reason\":\"{}\",\"real\":{},\"candidates\":{},\"hyps_us\":{},\"llm_us\":{},\"total_us\":{}}}",
                    json_str(&d.typed), json_str(&d.best), d.posterior, d.reason, d.real, d.candidates, d.hyps_us, d.rescore_us, d.total_us
                );
            }
        }
        if let Some(dc) = dicts {
            for us in dc.lookups.borrow_mut().drain(..) {
                self.record("dictionary lookup", us);
            }
        }
        if let Some(l) = llm {
            for c in l.calls.borrow_mut().drain(..) {
                self.record("llm tokenize", c.tokenize_us);
                self.record("llm prefix (new tokens only)", c.prefix_us);
                self.record("llm candidates batch", c.batch_us);
                self.record("llm log-softmax", c.softmax_us);
                self.record("llm call (total)", c.total_us);
                self.record("llm prefix tokens (count)", c.prefix_tokens as u64);
                self.record("llm prefix tokens reused (count)", c.reused_tokens as u64);
                self.record("llm batch tokens (count)", c.batch_tokens as u64);
                self.record("llm candidates (count)", c.candidates as u64);
            }
        }
    }

    pub fn report(&self) -> String {
        let mut o = format!(
            "{:<34} {:>7} {:>10} {:>10} {:>10} {:>12}\n",
            "stage (us unless count)", "n", "median", "p95", "max", "total ms"
        );
        for (k, v) in &self.stages {
            let mut s = v.clone();
            s.sort_unstable();
            let q = |p: f64| s[((s.len() as f64 - 1.0) * p).round() as usize];
            let total: u64 = s.iter().sum();
            o += &format!(
                "{:<34} {:>7} {:>10} {:>10} {:>10} {:>12.1}\n",
                k,
                s.len(),
                q(0.5),
                q(0.95),
                s[s.len() - 1],
                total as f64 / 1000.0
            );
        }
        o += "decisions by reason:";
        for (k, v) in &self.reasons {
            o += &format!(" {k}={v}");
        }
        o + "\n"
    }
}
