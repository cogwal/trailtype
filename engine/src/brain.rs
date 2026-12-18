//! The helper's line protocol (stdin → stdout, tab-separated, one message per line).
//!
//! App → brain
//!   `R <gen>`                  new context (caret moved, focus changed); later lines carry <gen>
//!   `P <gen> <id> <token>`     a finished token; <id> is the app's own index for it
//!   `F <gen>`                  line ended (Return): decide what is left, then answer `D <gen>`
//!   `U <typed> <fixed>`        the user undid this fix: never again
//!   `Q`                        ping, answered with `Q`
//! Brain → app
//!   `X <gen> <id> <typed> <fixed> <posterior>`   apply this fix to token <id>
//!   `D <gen>`                  done with `F`
//!
//! Text only lives in memory; nothing here writes it anywhere but the pipe.

use std::io::Write;

use trailtype_core::{Decoder, Fix, FixKind, Session};

pub struct Brain<'m> {
    pub dec: Decoder<'m>,
    sess: Session,
    gen: u64,
    ids: Vec<u64>,
}

impl<'m> Brain<'m> {
    pub fn new(dec: Decoder<'m>) -> Self {
        Brain {
            dec,
            sess: Session::new(),
            gen: 0,
            ids: Vec::new(),
        }
    }

    fn reset(&mut self, gen: u64) {
        self.sess.reset();
        self.ids.clear();
        self.gen = gen;
    }

    fn emit(&self, fixes: Vec<Fix>, out: &mut impl Write) -> std::io::Result<()> {
        for f in fixes {
            if let Some(id) = self.ids.get(f.index) {
                writeln!(
                    out,
                    "X\t{}\t{}\t{}\t{}\t{:.6}",
                    self.gen, id, f.typed, f.fixed, f.posterior
                )?;
            }
        }
        Ok(())
    }

    /// The user is pausing: run one sentence-level check (at least 2 words
    /// of right context). Returns false when there is nothing left to check.
    pub fn idle_step(&mut self, out: &mut impl Write) -> std::io::Result<bool> {
        match self.sess.check_real_step(&self.dec, 2) {
            Some(fixes) => {
                self.emit(fixes, out)?;
                out.flush()?;
                Ok(true)
            }
            None => Ok(false),
        }
    }

    /// Handle one line. Malformed or stale lines are ignored.
    pub fn handle(&mut self, line: &str, out: &mut impl Write) -> std::io::Result<()> {
        let f: Vec<&str> = line.split('\t').collect();
        let gen = |i: usize| f.get(i).and_then(|g| g.parse::<u64>().ok());
        match f[0] {
            "R" => {
                if let Some(g) = gen(1) {
                    self.reset(g);
                }
            }
            "P" if f.len() == 4 => {
                let (Some(g), Ok(id)) = (gen(1), f[2].parse::<u64>()) else {
                    return Ok(());
                };
                if g != self.gen {
                    return Ok(()); // the app has moved on
                }
                self.ids.push(id);
                let fixes = self.sess.push(&self.dec, f[3]);
                self.emit(fixes, out)?;
            }
            "F" => {
                if gen(1) == Some(self.gen) {
                    // The last words first: the app may stop waiting (and let the
                    // Return through) before the sentence-level pass is done.
                    let words = self.sess.finish_words(&self.dec);
                    self.emit(words, out)?;
                    out.flush()?;
                    let fixes = self.sess.finish(&self.dec);
                    self.emit(fixes, out)?;
                }
                writeln!(out, "D\t{}", f.get(1).unwrap_or(&""))?;
            }
            "U" if f.len() == 3 => {
                let fix = Fix {
                    index: 0,
                    typed: f[1].into(),
                    fixed: f[2].into(),
                    posterior: 1.0,
                    kind: FixKind::Word,
                };
                self.dec.undo(&fix);
            }
            "Q" => writeln!(out, "Q")?,
            _ => {}
        }
        out.flush()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn protocol_roundtrip() {
        let mp = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../core/data/model.ttlm");
        if !mp.exists() {
            eprintln!("skipping: no model");
            return;
        }
        let model = trailtype_core::Model::load(&mp).unwrap();
        let dec = Decoder::new(
            &model,
            trailtype_core::Channel::new(
                trailtype_core::Keyboard::new(trailtype_core::Layout::UsIntl),
                trailtype_core::ChannelParams::default(),
            ),
            trailtype_core::Config::default(),
        );
        let mut b = Brain::new(dec);
        let mut out = Vec::new();
        b.handle("R\t1", &mut out).unwrap();
        for (i, t) in ["I", "saw", "teh", "cat", "today"].iter().enumerate() {
            b.handle(&format!("P\t1\t{}\t{t}", i + 10), &mut out)
                .unwrap();
        }
        b.handle("P\t0\t99\tstale", &mut out).unwrap(); // old generation: ignored
        b.handle("F\t1", &mut out).unwrap();
        let s = String::from_utf8(out).unwrap();
        assert!(s.contains("X\t1\t12\tteh\tthe\t"), "{s}");
        assert!(s.ends_with("D\t1\n"), "{s}");
        // after an undo the same slip is left alone
        b.handle("U\tteh\tthe", &mut Vec::new()).unwrap();
        let mut out = Vec::new();
        b.handle("R\t2", &mut out).unwrap();
        for (i, t) in ["I", "saw", "teh", "cat", "today"].iter().enumerate() {
            b.handle(&format!("P\t2\t{i}\t{t}"), &mut out).unwrap();
        }
        b.handle("F\t2", &mut out).unwrap();
        assert_eq!(String::from_utf8(out).unwrap(), "D\t2\n");
    }
}
