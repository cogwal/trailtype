//! The helper's protocol in span mode (`trailtype-brain --span`): option C,
//! the span corrector, instead of the word-by-word decoder.
//!
//! App → brain
//!   `R <gen>`               new context (caret moved, focus changed)
//!   `P <gen> <id> <token>`  a finished token; <id> is the app's stable id for it.
//!                           Tokens without whitespace between them form one chunk.
//!   `B <gen>`               whitespace typed: the current chunk is finished
//!   `K <gen> <id>`          backspace: token <id> and everything after it are
//!                           gone (the app is retyping that word)
//!   `C <gen> <text>`        context read from the screen before the caret
//!                           (after a click or app switch): never edited,
//!                           only read as left context. If it doesn't end in
//!                           whitespace, the next token joins its last chunk.
//!   `O <gen>`               backspace removed whitespace: the caret touches the
//!                           last chunk again, so the next token joins it
//!   `F <gen> [key_qpc]`     Return: finish before D. Windows Live includes
//!                           the key-down performance counter for its budget.
//!   `U <typed> <fixed>`     the user undid this fix: never again
//!   `Q`                     ping, answered with `Q`
//! Brain → app
//!   `S <gen> <first id> <last id> <typed> <fixed> <posterior>`
//!                           replace the text from token <first id> to token
//!                           <last id> (it reads <typed>, single spaces) with <fixed>
//!   `D <gen>`               done with `F`
//!
//! Staged mode (`SpanConfig::staged`, for slow CPUs): `B` and `F` answer from
//! what fits in a short time budget. A word that needs more is finished by
//! `background` while the user types on, and its `S` line can then arrive at
//! any later moment, also after the `Q` that followed the `B`. The app must
//! check it like any other: same generation, known ids, unchanged text.
//!
//! The sentence-level real-word check of the word decoder is not run in this
//! mode yet. Text only lives in memory.

use std::collections::HashSet;
use std::io::Write;
use std::rc::Rc;
use std::time::{Duration, Instant};

use crate::llmfix::{Gates, Rewrite, Rewriter};
use crate::span::{SpanCorrector, SpanFix};
use crate::tree::Stop;
use trailtype_core::WordCheck;

/// Most characters between a late fix and the last finished word. The app
/// refuses to move the caret over more than 60. Leave room for the word the
/// user is typing meanwhile.
const REACH: usize = 40;
/// Tokens per decode in the background: new input waits for one at most.
const BACKGROUND_BATCH: usize = 6;

/// Work for the newest word while its right neighbour is being typed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Ahead {
    Score,
    Rewrite,
    Done,
}

/// Staged mode only.
pub struct Staged {
    /// Time for the decisions of one `B`.
    pub first: Duration,
    /// Time for the decisions of one `F`. None: as long as it takes.
    pub flush: Option<Duration>,
    /// Is there unread input? Background work stops for it.
    pub waiting: Rc<dyn Fn() -> bool>,
    /// Is the current text already outdated? Stops any work.
    pub outdated: Rc<dyn Fn() -> bool>,
    /// A Return for this generation is queued. Yield the space, keep its work.
    pub returning: Rc<dyn Fn(u64) -> bool>,
    /// The second stage may change text. Off: measure the first one alone.
    pub late_fixes: bool,
    /// The last command answered for a suspicious word.
    pub answered: bool,
    /// Unfinished chunk indices, sorted and unique. Rebased by apply().
    late: Vec<usize>,
    ahead: Ahead,
}

impl Default for Staged {
    fn default() -> Self {
        Staged {
            first: Duration::from_millis(350),
            flush: None,
            waiting: Rc::new(|| false),
            outdated: Rc::new(|| false),
            returning: Rc::new(|_| false),
            late_fixes: true,
            answered: false,
            late: Vec::new(),
            ahead: Ahead::Done,
        }
    }
}

/// Whole-line proposals (staged mode): when the helper has nothing else to
/// do and a word was finished, the LLM rewrites the current sentence and a
/// second corrector checks each changed word in the whole line. Stops as soon
/// as input arrives and starts again at the next idle moment.
pub struct LineFix<'a, 'm> {
    pub rw: &'a Rewriter<'m>,
    /// Its own non-staged scorer: suffix scoring needs whole answers.
    pub check: SpanCorrector<'a, 'm>,
    pub gates: Gates,
    /// Most words rewritten per pass.
    pub window: usize,
    /// The batched final-word check, on Metal only (TT_RETURN_WORD=0: off).
    pub return_word: bool,
    /// Finished chunks already looked at.
    done: usize,
    /// The last rewrite: a check stopped by a key doesn't redo it.
    last: Option<(String, String)>,
    /// Checked fixes of the newest word, waiting for its right neighbour
    /// (see `release_held`).
    held: Vec<SpanFix>,
}

impl<'a, 'm> LineFix<'a, 'm> {
    /// Live settings: a key stops the rewrite within one short decode.
    pub fn new(rw: &'a Rewriter<'m>, check: SpanCorrector<'a, 'm>) -> Self {
        rw.prompt_chunk.set(crate::llmfix::LIVE_PROMPT_CHUNK);
        LineFix {
            rw,
            check,
            gates: Gates::default(),
            window: 12,
            return_word: cfg!(feature = "metal")
                && std::env::var("TT_RETURN_WORD").as_deref() != Ok("0"),
            done: 0,
            last: None,
            held: Vec::new(),
        }
    }
}

pub struct SpanBrain<'a, 'm> {
    pub sc: SpanCorrector<'a, 'm>,
    gen: u64,
    chunks: Vec<String>,
    /// Per chunk, the app's token ids and their byte lengths (empty for
    /// chunks we replaced: the app gave them new ids we don't know).
    ids: Vec<Vec<(u64, usize)>>,
    /// Per chunk: text that must not change (screen context or a fix).
    fixed: Vec<bool>,
    open: bool,
    next: usize,
    frozen: usize,
    blocked: HashSet<(String, String)>,
    pub staged: Staged,
    pub line_fix: Option<LineFix<'a, 'm>>,
    /// What the last `background` call did (replay diagnostics).
    pub last_work: &'static str,
}

fn norm(s: &str) -> String {
    s.to_lowercase().replace('’', "'")
}

/// The line-end check after an ordinary decision without a fix. A finished
/// check answers; a stopped one leaves the ordinary answer as it was.
fn after_line_end(
    ordinary: Option<Option<SpanFix>>,
    line: Option<Option<SpanFix>>,
) -> Option<Option<SpanFix>> {
    line.or(ordinary)
}

impl<'a, 'm> SpanBrain<'a, 'm> {
    pub fn new(sc: SpanCorrector<'a, 'm>) -> Self {
        SpanBrain {
            sc,
            gen: 0,
            chunks: Vec::new(),
            ids: Vec::new(),
            fixed: Vec::new(),
            open: false,
            next: 0,
            frozen: 0,
            blocked: HashSet::new(),
            staged: Staged::default(),
            line_fix: None,
            last_work: "",
        }
    }

    /// Chunks the line pass has seen may have changed from `n` on.
    fn line_seen(&mut self, n: usize) {
        if let Some(lf) = self.line_fix.as_mut() {
            lf.done = lf.done.min(n);
            lf.held.retain(|h| h.end <= n);
        }
    }

    fn reset(&mut self, gen: u64) {
        self.gen = gen;
        self.chunks.clear();
        self.ids.clear();
        self.fixed.clear();
        self.staged.late.clear();
        self.staged.ahead = Ahead::Done;
        self.open = false;
        self.next = 0;
        self.frozen = 0;
        self.line_seen(0);
    }

    // lang_of reads at most twelve preceding words. Anything older
    // than that has no influence on the language or sentence-initial case.
    fn sentence_start(&self, i: usize) -> usize {
        (i.saturating_sub(12)..i)
            .rev()
            .find(|&j| self.chunks[j].ends_with(['.', '!', '?']))
            .map_or(0, |j| j + 1)
    }

    /// Backspace into token `id`: drop it and everything after it.
    /// Returns false if the token is unknown (then the context is cleared).
    fn withdraw(&mut self, id: u64) -> bool {
        let found = self
            .ids
            .iter()
            .enumerate()
            .rev()
            .find_map(|(c, v)| v.iter().position(|t| t.0 == id).map(|p| (c, p)));
        let Some((c, p)) = found else {
            let g = self.gen;
            self.reset(g);
            self.sc
                .counts
                .borrow_mut()
                .entry("backspace into unknown token: context cleared")
                .and_modify(|v| *v += 1)
                .or_insert(1);
            return false;
        };
        // from the end: a chunk we fixed has text without ids in front
        let off = self.chunks[c].len() - self.ids[c][p..].iter().map(|t| t.1).sum::<usize>();
        self.chunks.truncate(c + 1);
        self.ids.truncate(c + 1);
        self.fixed.truncate(c + 1);
        self.chunks[c].truncate(off);
        self.ids[c].truncate(p);
        if self.chunks[c].is_empty() {
            self.chunks.pop();
            self.ids.pop();
            self.fixed.pop();
        }
        self.open = false;
        let n = self.chunks.len();
        self.next = self.next.min(n);
        self.frozen = self.frozen.min(n);
        self.line_seen(n.saturating_sub(1));
        self.window_changed(n.saturating_sub(1));
        true
    }

    /// Backspace over whitespace: the last chunk is being typed again.
    fn reopen(&mut self) {
        if self.chunks.is_empty() || self.open {
            return;
        }
        self.open = true;
        let last = self.chunks.len() - 1;
        self.next = self.next.min(last);
        self.line_seen(last);
        self.window_changed(last);
    }

    /// Chunk `from` and everything after it changed. An unfinished decision
    /// that looked at it starts again at the next boundary.
    fn window_changed(&mut self, from: usize) {
        let next = &mut self.next;
        self.staged.late.retain(|&i| {
            let keep = i + 1 < from;
            if !keep {
                *next = (*next).min(i);
            }
            keep
        });
        self.staged.ahead = Ahead::Done;
        self.next = self.next.min(self.chunks.len());
    }

    /// Keep one chunk of lookahead while typing and none on Return.
    /// A split or merge changes the final index, so recheck it after each edit.
    fn decide_pending(&mut self, lag: usize, out: &mut impl Write) -> std::io::Result<()> {
        while self.next < self.chunks.len().saturating_sub(lag) {
            let i = self.next;
            if lag > 0 && crate::span::pending_mention(&self.chunks, i) {
                break;
            }
            self.next += 1;
            if i < self.frozen {
                continue;
            }
            let fix = self
                .sc
                .decide(&self.chunks, i, self.frozen, self.sentence_start(i));
            self.staged.answered |= self.sc.stage.flagged.get();
            let Some(f) = fix else {
                continue;
            };
            if self.blocked.contains(&(norm(&f.typed), norm(&f.fixed))) {
                continue;
            }
            self.apply(f, out)?;
        }
        Ok(())
    }

    // ---------- staged mode ----------

    /// First chunk that the decision about chunk `i` may change.
    fn editable_from(&self, i: usize) -> usize {
        if i > 0 && self.fixed[i - 1] {
            i
        } else {
            0
        }
    }

    /// Decide chunk `i`. None: stopped before there was a decision.
    fn attempt(&mut self, i: usize, rewrite: bool, ahead: bool) -> Option<Option<SpanFix>> {
        let stage = &self.sc.stage;
        stage.rewrite.set(rewrite);
        stage.ahead.set(ahead);
        let (from, start) = (self.editable_from(i), self.sentence_start(i));
        let batch = self.sc.llm.control.max_batch.get();
        let fix = self.sc.decide(&self.chunks, i, from, start);
        self.sc.llm.control.max_batch.set(batch);
        (!self.sc.stage.unfinished()).then_some(fix)
    }

    fn limit(&self, stop: &Rc<dyn Fn() -> bool>, time: Option<Duration>, batch: usize) {
        let c = &self.sc.llm.control;
        *c.interrupt.borrow_mut() = Some(stop.clone());
        c.deadline.set(time.map(|t| Instant::now() + t));
        c.max_batch.set(batch);
    }

    // A decision may change any chunk in its three-word window, including
    // a shared neighbor two targets apart. Fixed left context is read-only.
    fn overlaps(&self, earlier: usize, later: usize) -> bool {
        earlier + 1 >= self.editable_from(later).max(later.saturating_sub(1))
    }

    /// Prefer the newest independent work, but start at the left edge of
    /// its chain. Recompute after each edit because splits can break a chain
    /// and merges can join two chains.
    fn next_slot(&self) -> Option<usize> {
        let late = &self.staged.late;
        let mut slot = late.len().checked_sub(1)?;
        while slot > 0 && self.overlaps(late[slot - 1], late[slot]) {
            slot -= 1;
        }
        Some(slot)
    }

    fn first_answer(&mut self, i: usize, at_return: bool) -> Option<Option<SpanFix>> {
        let t = Instant::now();
        let (calls, before, _) = *self.sc.llm.stats.borrow();
        let rewrite = self.sc.cfg.rewrite;
        if at_return {
            self.sc.cfg.rewrite = false;
        }
        // P and F arrive together. The ordinary decision goes first, with
        // the whole budget. Only if it fixed nothing, score the word as a
        // complete chat line in what is left: a finished check may add an
        // answer, a stopped one never takes the ordinary one away. Its
        // prefix was read ahead (warm_line_end), so start if a small decode
        // fits; each decode checks the deadline again.
        const LINE_BATCH: usize = 16;
        const LINE_START: usize = 4;
        let mut answer = self.attempt(i, false, false);
        let line_end = at_return
            && !matches!(answer, Some(Some(_)))
            && i + 1 == self.chunks.len()
            && self.line_fix.as_ref().is_some_and(|lf| lf.return_word)
            && self.sc.llm.control.check(LINE_START).is_ok()
            && self
                .sc
                .check_line_end(&self.chunks, i, self.sentence_start(i));
        let mut line_us = 0;
        if at_return && !line_end && !matches!(answer, Some(Some(_))) {
            self.count_if_line_end(i, "Return: line-end check, no time");
        }
        if line_end {
            let tl = Instant::now();
            let batch = self.sc.llm.control.max_batch.get();
            self.sc.llm.control.max_batch.set(LINE_BATCH);
            self.sc.stage.line_end.set(true);
            let line = self.attempt(i, false, false);
            self.sc.stage.line_end.set(false);
            self.sc.llm.control.max_batch.set(batch);
            answer = after_line_end(answer, line);
            line_us = tl.elapsed().as_micros() as u64;
            *self
                .sc
                .counts
                .borrow_mut()
                .entry("Return: line-end check")
                .or_default() += 1;
        }
        self.sc.cfg.rewrite = rewrite;
        if self.sc.stage.flagged.get() {
            let us = t.elapsed().as_micros() as u64;
            let tokens = self.sc.llm.stats.borrow().1 - before;
            let mut bench = self.sc.bench.borrow_mut();
            if line_end {
                bench.record("Return: whole-line score", line_us);
            }
            bench.record("stage one: answer", us);
            bench.record(
                if at_return {
                    "stage one: answer at Return"
                } else {
                    "stage one: answer at a space"
                },
                us,
            );
            bench.record("stage one: tokens decoded (count)", tokens);
            bench.record(
                "stage one: decodes (count)",
                self.sc.llm.stats.borrow().0 - calls,
            );
            self.staged.answered = true;
        }
        answer
    }

    /// The text before chunk `a` may be the left context of a line-end
    /// check: the check is on and the context reads as English.
    fn line_end_possible(&self, a: usize) -> bool {
        self.line_fix.as_ref().is_some_and(|lf| lf.return_word)
            && self
                .sc
                .lang_of(&self.chunks, a, self.sentence_start(a))
                .is_none_or(|mask| mask == 1)
    }

    fn count_if_line_end(&self, i: usize, what: &'static str) {
        if i + 1 == self.chunks.len()
            && self.line_fix.as_ref().is_some_and(|lf| lf.return_word)
            && self
                .sc
                .check_line_end(&self.chunks, i, self.sentence_start(i))
        {
            *self.sc.counts.borrow_mut().entry(what).or_default() += 1;
        }
    }

    /// A space can populate the tree while its predecessor is unfinished,
    /// but neither a proposed edit nor a negative score is final in that case.
    fn decide_first(&mut self, out: &mut impl Write) -> std::io::Result<()> {
        let (reset, returning, gen) = (
            self.staged.outdated.clone(),
            self.staged.returning.clone(),
            self.gen,
        );
        let stop: Rc<dyn Fn() -> bool> = Rc::new(move || reset() || returning(gen));
        self.limit(&stop, Some(self.staged.first), self.batch());
        while self.next < self.chunks.len().saturating_sub(1) {
            let i = self.next;
            if crate::span::pending_mention(&self.chunks, i) {
                break;
            }
            self.next += 1;
            if self.fixed[i] {
                continue;
            }
            let dependent = self
                .staged
                .late
                .last()
                .is_some_and(|&j| self.overlaps(j, i));
            // Consult the cache, but save new decodes for the decision
            // that can unblock this word. An edit can invalidate its scores.
            let deadline = self.sc.llm.control.deadline.get();
            if dependent {
                self.sc.llm.control.deadline.set(Some(Instant::now()));
            }
            let answer = self.first_answer(i, false);
            self.sc.llm.control.deadline.set(deadline);
            let reason = match answer {
                _ if dependent && self.sc.stage.flagged.get() => "left for stage two: overlap",
                Some(Some(f)) => {
                    self.emit(i, f, out)?;
                    continue;
                }
                Some(None) => continue,
                None if self.sc.stage.stopped.get().is_some() => "left for stage two: time",
                None => "left for stage two: rewrite",
            };
            *self.sc.counts.borrow_mut().entry(reason).or_default() += 1;
            self.staged.late.push(i);
        }
        Ok(())
    }

    /// A previously unflagged neighbor need not block independent windows.
    /// If this edit changes its input, check it again on the corrected text.
    /// Queue the original positions before apply() rebases or removes them.
    fn emit(&mut self, i: usize, f: SpanFix, out: &mut impl Write) -> std::io::Result<()> {
        if self.blocked.contains(&(norm(&f.typed), norm(&f.fixed)))
            || self.fixed[f.start..f.end].contains(&true)
        {
            return Ok(());
        }
        for j in i + 1..self.next.min(i + 3) {
            if !self.fixed[j] && self.overlaps(i, j) {
                if let Err(slot) = self.staged.late.binary_search(&j) {
                    self.staged.late.insert(slot, j);
                }
            }
        }
        self.apply(f, out)
    }

    fn batch(&self) -> usize {
        // Live can be interrupted only between llama.cpp decodes.
        if self.staged.flush.is_some() {
            4
        } else {
            64
        }
    }

    fn expired(&self) -> bool {
        (self.staged.outdated)()
            || self
                .sc
                .llm
                .control
                .deadline
                .get()
                .is_some_and(|end| Instant::now() >= end)
    }

    /// One deadline from key-down. Merge the final window into the work
    /// list so its dependencies come first. The next cursor is the boundary
    /// between deferred spaces (full scoring) and fresh Return decisions
    /// (no new rewrite). apply() rebases both the list and the cursor.
    fn finish(&mut self, age: Duration, out: &mut impl Write) -> std::io::Result<()> {
        let left = self.staged.flush.map(|d| d.saturating_sub(age));
        self.limit(
            &self.staged.outdated,
            left,
            if left.is_some() { 2 } else { 64 },
        );
        self.staged.ahead = Ahead::Done;
        if let Some(mut lf) = self.line_fix.take() {
            if !self.expired() {
                self.release_held(&mut lf, true, out)?;
            }
            lf.held.clear();
            self.line_fix = Some(lf);
        }
        self.sc.stage.limited_flush.set(left.is_some());
        self.staged
            .late
            .extend((self.next..self.chunks.len()).filter(|&i| !self.fixed[i]));
        while let Some(slot) = self.next_slot() {
            if self.expired() {
                break;
            }
            let i = self.staged.late.remove(slot);
            let fresh = i >= self.next;
            let answer = if fresh {
                self.first_answer(i, true)
            } else if !self.staged.late_fixes || (left.is_some() && !self.reachable(i)) {
                None
            } else {
                self.attempt(i, true, false)
            };
            match answer {
                Some(Some(f)) => self.emit(i, f, out)?,
                Some(None) => {}
                None => {
                    // The rest of this chain cannot safely commit. An
                    // independent earlier chain may still have a cached fix.
                    self.staged.late.truncate(slot);
                    *self
                        .sc
                        .counts
                        .borrow_mut()
                        .entry("Return: unfinished")
                        .or_default() += 1;
                }
            }
        }
        self.next = self.chunks.len();
        self.sc.stage.limited_flush.set(false);
        // D closes this line, including when a deadline cut scoring short.
        if let Some(lf) = self.line_fix.as_mut() {
            lf.done = self.chunks.len();
        }
        self.staged.late.clear();
        Ok(())
    }

    fn reachable(&self, i: usize) -> bool {
        let after = self.chunks[i + 1..].iter().map(|c| c.chars().count() + 1);
        after.sum::<usize>() <= REACH
    }

    /// One piece of work for a moment without input. Stage two of earlier
    /// words, and stage one of the next decision in advance. Returns false
    /// when there is nothing left to do.
    pub fn background(&mut self, out: &mut impl Write) -> std::io::Result<bool> {
        if !self.sc.cfg.staged {
            return Ok(false);
        }
        self.limit(
            &self.staged.waiting,
            None,
            BACKGROUND_BATCH.min(self.batch()),
        );
        let last = self.chunks.len().wrapping_sub(1);
        if self.chunks.is_empty() || (self.open && self.staged.ahead == Ahead::Rewrite) {
            self.staged.ahead = Ahead::Done;
        }
        // When an earlier decision is blocking another one, finish the
        // chain before speculating about a word still missing its lookahead.
        let slot = self.next_slot();
        let blocked = slot.is_some_and(|s| {
            s + 1 < self.staged.late.len() || self.overlaps(self.staged.late[s], last)
        });
        if self.staged.ahead == Ahead::Score && !blocked {
            let mut then = Ahead::Done;
            let mut stopped = None;
            if !self.fixed[last] && !self.open {
                self.last_work = "ahead: score";
                self.attempt(last, false, true);
                stopped = self.sc.stage.stopped.get();
                if self.sc.stage.needs_rewrite.get() {
                    then = Ahead::Rewrite;
                }
            }
            if stopped.is_none() {
                stopped = self.sc.warm(&self.chunks, last);
            }
            if stopped.is_none() && self.line_end_possible(last) {
                stopped = self.sc.warm_line_end(&self.chunks, last);
            }
            if stopped != Some(Stop::Interrupted) {
                self.staged.ahead = then;
            }
            return Ok(true);
        }
        if let Some(slot) = slot {
            // Allow one full rewrite beam per decode in Preview. Live
            // keeps its four-token cap for prompt Return interruption.
            if blocked {
                self.sc.llm.control.max_batch.set(self.batch().min(10));
            }
            // With no edit the following positions and cached scores
            // are still valid. Release those followers in this same call.
            while let Some(&i) = self.staged.late.get(slot) {
                self.last_work = "stage two";
                let answer = if self.staged.flush.is_some() && !self.reachable(i) {
                    Some(None)
                } else {
                    self.attempt(i, true, false)
                };
                if answer.is_none() && self.sc.stage.stopped.get() == Some(Stop::Interrupted) {
                    break;
                }
                self.staged.late.remove(slot);
                match answer {
                    Some(Some(f)) if self.staged.late_fixes => {
                        self.emit(i, f, out)?;
                        out.flush()?;
                        self.staged.ahead = Ahead::Score;
                        break; // an edit can rebase or split the chain
                    }
                    None => self.staged.late.truncate(slot),
                    _ if (self.staged.waiting)() => break,
                    _ => {}
                }
            }
            return Ok(true);
        }
        if self.staged.ahead == Ahead::Rewrite {
            self.last_work = "ahead: rewrite";
            self.attempt(last, true, true);
            if self.sc.stage.stopped.get() != Some(Stop::Interrupted) {
                self.staged.ahead = Ahead::Done;
            }
            return Ok(true);
        }
        self.last_work = "line pass";
        self.line_pass(out)
    }

    /// One whole-line pass over the finished words, if one is new.
    /// Returns false when there is nothing to do.
    fn line_pass(&mut self, out: &mut impl Write) -> std::io::Result<bool> {
        let Some(mut lf) = self.line_fix.take() else {
            return Ok(false);
        };
        let r = self.line_pass_with(&mut lf, out);
        self.line_fix = Some(lf);
        r
    }

    /// Send held fixes once the word after them is finished and is a known
    /// word of three letters or more, not the rest of a split word.
    /// Return after whitespace also closes the line without a neighbour.
    fn release_held(
        &mut self,
        lf: &mut LineFix<'a, 'm>,
        at_return: bool,
        out: &mut impl Write,
    ) -> std::io::Result<()> {
        let Some(at) = lf.held.first().map(|h| h.end) else {
            return Ok(());
        };
        let k = self.chunks.len() - usize::from(self.open);
        if k < at || (k == at && !at_return) {
            return Ok(());
        }
        let held = std::mem::take(&mut lf.held);
        // "ype" of "tot ype" isn't a word: the engine repairs the pair.
        if self.chunks.get(at).is_some_and(|word| {
            let (_, core, _) = crate::span::split_core(word);
            core.chars().filter(|c| c.is_alphabetic()).count() < 3 || !self.sc.dicts.valid(core)
        }) {
            *self
                .sc
                .counts
                .borrow_mut()
                .entry("line pass: held fix dropped")
                .or_default() += 1;
            return Ok(());
        }
        // Highest start first, as in line_pass_with.
        for f in held {
            let fresh = f.end <= self.chunks.len()
                && !self.fixed[f.start..f.end].contains(&true)
                && self.chunks[f.start..f.end].join(" ") == f.typed
                && !self.ids[f.start].is_empty()
                && !self.ids[f.end - 1].is_empty()
                && self.reachable(f.end - 1)
                && !self.blocked.contains(&(norm(&f.typed), norm(&f.fixed)));
            if fresh && !(f.start..f.end).any(|i| self.sc.protected(&self.chunks[..k], i)) {
                *self
                    .sc
                    .counts
                    .borrow_mut()
                    .entry("line pass: fix")
                    .or_default() += 1;
                self.emit(f.start, f, out)?;
            }
        }
        out.flush()
    }

    fn line_pass_with(
        &mut self,
        lf: &mut LineFix<'a, 'm>,
        out: &mut impl Write,
    ) -> std::io::Result<bool> {
        self.release_held(lf, false, out)?;
        let k = self.chunks.len() - usize::from(self.open);
        if k <= lf.done {
            return Ok(false);
        }
        if self.fixed[..k].iter().all(|&f| f) {
            lf.done = k;
            return Ok(false);
        }
        // Input from here on stops a running decode; earlier input is in
        // the queue that `stop` reads.
        crate::LINE_ABORT.clear();
        let (waiting, outdated) = (self.staged.waiting.clone(), self.staged.outdated.clone());
        let (urgent_outdated, returning, gen) =
            (outdated.clone(), self.staged.returning.clone(), self.gen);
        let stop = move || waiting() || outdated();
        // The check is short and its work would be lost: only Return or a
        // new context stops it (mid-decode, through LINE_ABORT).
        let urgent = move || crate::LINE_ABORT.fired() || urgent_outdated() || returning(gen);
        let count = |sc: &SpanCorrector, what: &'static str| {
            *sc.counts.borrow_mut().entry(what).or_default() += 1;
        };
        let t = Instant::now();
        let from = crate::llmfix::window(&self.chunks[..k], lf.window);
        let part = self.chunks[from..k].join(" ");
        let cached = lf
            .last
            .as_ref()
            .filter(|(typed, _)| *typed == part)
            .map(|(_, p)| p.clone());
        let proposal = match cached
            .map(Rewrite::Done)
            .or_else(|| lf.rw.rewrite_until(&part, &stop))
        {
            Some(Rewrite::Done(p)) => {
                lf.last = Some((part.clone(), p.clone()));
                p
            }
            Some(Rewrite::Stopped) => {
                count(&self.sc, "line pass: rewrite interrupted");
                return Ok(true);
            }
            None => {
                count(&self.sc, "line pass: rewrite failed");
                lf.done = k;
                return Ok(true);
            }
        };
        let t_rewrite = t.elapsed().as_micros() as u64;
        let prefix = self.chunks[..k].join(" ");
        let mut ch = crate::llmfix::changes_at(&part, &proposal, from);
        let t_flag = Instant::now();
        lf.check.flag_words(&prefix, k.saturating_sub(2), &mut ch);
        self.sc
            .bench
            .borrow_mut()
            .record("line pass: flag words", t_flag.elapsed().as_micros() as u64);
        let t_check = Instant::now();
        if lf
            .check
            .check_changes("", &prefix, &mut ch, &urgent)
            .is_none()
        {
            if urgent() {
                self.sc.bench.borrow_mut().record(
                    "line pass: check until stopped",
                    t_check.elapsed().as_micros() as u64,
                );
                count(&self.sc, "line pass: check interrupted");
            } else {
                count(&self.sc, "line pass: check failed");
                lf.done = k;
            }
            return Ok(true);
        }
        {
            let mut bench = self.sc.bench.borrow_mut();
            bench.record("line pass: rewrite", t_rewrite);
            bench.record(
                "line pass: rewrite and check",
                t.elapsed().as_micros() as u64,
            );
        }
        let mut ok: Vec<_> = ch
            .into_iter()
            .filter(|c| c.reject.is_none() && c.fixed != c.typed && c.post >= lf.gates.tau(c))
            .filter(|c| c.end <= k && !self.fixed[c.start..c.end].contains(&true))
            .filter(|c| self.reachable(c.end - 1))
            .filter(|c| !self.blocked.contains(&(norm(&c.typed), norm(&c.fixed))))
            .collect();
        ok.sort_by_key(|c| std::cmp::Reverse(c.start));
        // The newest word may be the first half of a split word ("sam" of
        // "sam e"): hold its fix until the next word shows it isn't, unless
        // the word ends a sentence.
        let hold = !crate::llmfix::ends_sentence(&self.chunks[k - 1]);
        lf.held.clear();
        let mut seen = k;
        for c in ok {
            let n = c.fixed.split_whitespace().count();
            let f = SpanFix {
                start: c.start,
                end: c.end,
                typed: self.chunks[c.start..c.end].join(" "),
                fixed: c.fixed,
                posterior: c.post,
                stage: "line",
            };
            if self.ids[c.start].is_empty() || self.ids[c.end - 1].is_empty() {
                continue;
            }
            if hold && c.end == k {
                count(&self.sc, "line pass: held for the next word");
                lf.held.push(f);
                continue;
            }
            count(&self.sc, "line pass: fix");
            self.emit(c.start, f, out)?;
            seen = (seen as isize + n as isize - (c.end - c.start) as isize) as usize;
        }
        lf.done = seen;
        out.flush()?;
        Ok(true)
    }

    fn apply(&mut self, f: SpanFix, out: &mut impl Write) -> std::io::Result<()> {
        let (Some(first), Some(last)) = (
            self.ids[f.start].first().map(|t| t.0),
            self.ids.get(f.end - 1).and_then(|v| v.last().map(|t| t.0)),
        ) else {
            return Ok(()); // text we can't address (an earlier fix): leave it
        };
        writeln!(
            out,
            "S\t{}\t{}\t{}\t{}\t{}\t{:.6}",
            self.gen, first, last, f.typed, f.fixed, f.posterior
        )?;
        let new: Vec<String> = f.fixed.split_whitespace().map(String::from).collect();
        let n = new.len();
        let old = f.end - f.start;
        self.chunks.splice(f.start..f.end, new);
        self.ids.splice(f.start..f.end, vec![Vec::new(); n]);
        self.fixed.splice(f.start..f.end, vec![true; n]);
        self.staged.late.retain(|&i| i < f.start || i >= f.end);
        for i in &mut self.staged.late {
            if *i >= f.end {
                *i = *i + n - old;
            }
        }
        self.frozen = f.start + n;
        self.next =
            (self.next as isize + n as isize - old as isize).max(self.frozen as isize) as usize;
        Ok(())
    }

    /// Handle one line. Malformed or stale lines are ignored.
    pub fn handle(&mut self, line: &str, out: &mut impl Write) -> std::io::Result<()> {
        self.handle_with_age(line, Duration::ZERO, out)
    }

    /// Include queue and transport time in the staged Return deadline.
    pub fn handle_with_age(
        &mut self,
        line: &str,
        age: Duration,
        out: &mut impl Write,
    ) -> std::io::Result<()> {
        let f: Vec<&str> = line.split('\t').collect();
        self.staged.answered = false;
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
                    return Ok(());
                }
                if self.open && !self.chunks.is_empty() {
                    self.chunks.last_mut().unwrap().push_str(f[3]);
                    self.ids.last_mut().unwrap().push((id, f[3].len()));
                } else {
                    self.chunks.push(f[3].to_string());
                    self.ids.push(vec![(id, f[3].len())]);
                    self.fixed.push(false);
                    self.open = true;
                }
            }
            "K" if f.len() == 3 => {
                if let (Some(g), Ok(id)) = (gen(1), f[2].parse::<u64>()) {
                    if g == self.gen {
                        self.withdraw(id);
                    }
                }
            }
            "C" if f.len() == 3 && gen(1) == Some(self.gen) && self.chunks.is_empty() => {
                let t = f[2];
                for w in t.split_whitespace() {
                    self.chunks.push(w.to_string());
                    self.ids.push(Vec::new());
                    self.fixed.push(true);
                }
                self.staged.ahead = Ahead::Score;
                let n = self.chunks.len();
                self.open = n > 0 && !t.ends_with(char::is_whitespace);
                self.frozen = n;
                self.next = n;
                if let Some(lf) = self.line_fix.as_mut() {
                    lf.done = n;
                }
            }
            "O" if gen(1) == Some(self.gen) => {
                self.reopen();
            }
            "B" if gen(1) == Some(self.gen) && self.open => {
                self.open = false;
                if self.sc.cfg.staged {
                    self.decide_first(out)?;
                    self.staged.ahead = Ahead::Score;
                    return out.flush();
                }
                self.decide_pending(1, out)?;
                if self.sc.cfg.prepare && self.next < self.chunks.len() && self.next >= self.frozen
                {
                    // Send any completed fix before starting speculative work.
                    out.flush()?;
                    self.sc.prepare(
                        &self.chunks,
                        self.next,
                        self.frozen,
                        self.sentence_start(self.next),
                    );
                }
            }
            "F" => {
                if gen(1) == Some(self.gen) {
                    self.open = false;
                    if self.sc.cfg.staged {
                        self.finish(age, out)?;
                    } else {
                        // The original Mac path uses only the quick stages.
                        let rewrite = self.sc.cfg.rewrite;
                        self.sc.cfg.rewrite = false;
                        let r = self.decide_pending(0, out);
                        self.sc.cfg.rewrite = rewrite;
                        r?;
                    }
                }
                writeln!(out, "D\t{}", f.get(1).unwrap_or(&""))?;
            }
            "U" if f.len() == 3 => {
                self.blocked.insert((norm(f[1]), norm(f[2])));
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
    use crate::span::{SpanChannel, SpanConfig, Trie};
    use std::cell::RefCell;

    fn corrector<'a, 'm>(
        model: &'a trailtype_core::Model,
        dicts: &'a crate::Dicts,
        llm: &'a crate::LlamaScorer<'m>,
        trie: &'a Trie,
        cfg: SpanConfig,
    ) -> SpanCorrector<'a, 'm> {
        SpanCorrector {
            model,
            chan: SpanChannel {
                ch: trailtype_core::Channel::new(
                    trailtype_core::Keyboard::new(trailtype_core::Layout::UsIntl),
                    trailtype_core::ChannelParams::default(),
                ),
            },
            dicts,
            llm,
            trie,
            cfg,
            bench: RefCell::new(Default::default()),
            counts: RefCell::new(Default::default()),
            debug: false,
            trace: RefCell::new(Vec::new()),
            cur_lang: Default::default(),
            stage: Default::default(),
        }
    }

    /// Same requirements. A first stage without time leaves everything to the
    /// second one, which must find the same fixes and respect every change of
    /// the text in between.
    #[test]
    fn staged_protocol() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
        let (Ok(d), Ok(l)) = (std::env::var("TT_DICTS"), std::env::var("TT_LLM")) else {
            eprintln!("skipping: TT_DICTS / TT_LLM not set");
            return;
        };
        let model = trailtype_core::Model::load(&root.join("core/data/model.ttlm")).unwrap();
        let dicts = crate::Dicts::load(std::path::Path::new(&d)).unwrap();
        let weights = crate::LlamaWeights::load(std::path::Path::new(&l), 0).unwrap();
        let llm = weights.staged_scorer(Some(4)).unwrap();
        let trie = Trie::build(&llm);
        let cfg = SpanConfig {
            // Scheduling of joint (two-word) edits: keep the plain shortlist,
            // with which these cases are joint edits (TT_LLM_CANDS decides them
            // one word at a time, with the same text).
            llm_cands: false,
            staged: true,
            ..SpanConfig::default()
        };
        let mut b = SpanBrain::new(corrector(&model, &dicts, &llm, &trie, cfg));
        fn send(b: &mut SpanBrain, lines: &[&str]) -> String {
            let mut out = Vec::new();
            for line in lines {
                b.handle(line, &mut out).unwrap();
            }
            String::from_utf8(out).unwrap()
        }
        fn idle(b: &mut SpanBrain) -> String {
            let mut out = Vec::new();
            while b.background(&mut out).unwrap() {}
            String::from_utf8(out).unwrap()
        }
        let typed = |gen: usize, words: &[&str]| -> Vec<String> {
            let mut lines = vec![format!("R\t{gen}")];
            for (i, w) in words.iter().enumerate() {
                lines.push(format!("P\t{gen}\t{}\t{w}", 10 + i));
                lines.push(format!("B\t{gen}"));
            }
            lines
        };
        fn all(b: &mut SpanBrain, lines: &[String]) -> String {
            send(b, &lines.iter().map(String::as_str).collect::<Vec<_>>())
        }
        let fix = |gen: usize| format!("S\t{gen}\t13\t14\ttot ype\tto type\t");
        let text = ["I", "still", "need", "tot", "ype", "quite"];

        // No time at all: the spaces stay silent, the idle time answers.
        let first = std::mem::replace(&mut b.staged.first, Duration::ZERO);
        assert_eq!(all(&mut b, &typed(1, &text)), "");
        let late = idle(&mut b);
        assert!(late.starts_with(&fix(1)), "{late}");
        assert_eq!(late.lines().count(), 1);
        // The same decision is not repeated, and the fix is final.
        assert_eq!(
            send(&mut b, &["P\t1\t16\tnicely", "B\t1", "F\t1"]),
            "D\t1\n"
        );
        assert_eq!(idle(&mut b), "");

        // New input stops the second stage between decodes. Nothing is lost.
        // (Cached tokens would let the first stage answer even without time.)
        let forget = || {
            let st = &mut *llm.state.borrow_mut();
            st.tree = Default::default();
            st.ctx.clear_kv_cache();
        };
        for flush in [None, Some(Duration::from_millis(95))] {
            forget();
            b.staged.flush = flush;
            let mut input = typed(2, &text);
            if flush.is_some() {
                // A cold screen context forces repeated interruptions even
                // when the edit itself takes only two batches.
                input.insert(1, format!("C\t2\t{} ", "This is a test. ".repeat(8)));
            }
            assert_eq!(all(&mut b, &input), "");
            let calls = Rc::new(std::cell::Cell::new(0));
            let n = calls.clone();
            b.staged.waiting = Rc::new(move || {
                n.set(n.get() + 1);
                n.get() % 2 == 0
            });
            let pending = b.staged.late.clone();
            let mut out = Vec::new();
            assert!(b.background(&mut out).unwrap());
            assert_eq!(b.sc.stage.stopped.get(), Some(Stop::Interrupted));
            assert!(out.is_empty());
            assert_eq!(b.staged.late, pending);
            let late = idle(&mut b);
            assert!(late.starts_with(&fix(2)), "{late}");
            assert_eq!(late.lines().count(), 1);
            if flush.is_some() {
                assert!(calls.get() > 10, "{}", calls.get());
            }
        }
        b.staged.flush = None;
        b.staged.waiting = Rc::new(|| false);

        // A new context, a withdrawn word and a reopened one drop the work.
        forget();
        assert_eq!(all(&mut b, &typed(3, &text)), "");
        send(&mut b, &["R\t4"]);
        assert_eq!(idle(&mut b), "");
        forget();
        assert_eq!(all(&mut b, &typed(5, &text)), "");
        send(&mut b, &["K\t5\t14"]);
        assert_eq!(b.chunks, ["I", "still", "need", "tot"]);
        assert!(!idle(&mut b).contains("ype"));
        send(
            &mut b,
            &["P\t5\t20\type", "B\t5", "O\t5", "P\t5\t21\ts", "B\t5"],
        );
        let late = idle(&mut b);
        assert!(!late.contains("tot ype\t"), "{late}");

        // Too far behind the caret: the app could not apply it any more.
        forget();
        b.staged.flush = Some(Duration::from_millis(95));
        assert_eq!(all(&mut b, &typed(6, &text)), "");
        for i in 0..8 {
            let word = format!("P\t6\t{}\tunderstand", 30 + i);
            send(&mut b, &[word.as_str(), "B\t6"]);
        }
        assert_eq!(idle(&mut b), "");

        b.staged.flush = None;

        // F overtakes B. The space yields even though its own time
        // hasn't expired. A later split must not freeze the earlier word.
        forget();
        b.staged.first = first;
        b.staged.returning = Rc::new(|gen| gen == 11);
        assert_eq!(all(&mut b, &typed(11, &text)), "");
        assert!(!b.staged.late.is_empty());
        b.staged.returning = Rc::new(|_| false);
        send(&mut b, &["P\t11\t16\tnowplease", "B\t11"]);
        b.emit(
            6,
            SpanFix {
                start: 6,
                end: 7,
                typed: "nowplease".into(),
                fixed: "now please".into(),
                posterior: 1.0,
                stage: "suggest",
            },
            &mut Vec::new(),
        )
        .unwrap();
        let reply = send(&mut b, &["F\t11"]);
        assert!(
            reply.starts_with(&fix(11)) && reply.ends_with("D\t11\n"),
            "{reply}"
        );
        assert_eq!(
            b.chunks,
            ["I", "still", "need", "to", "type", "quite", "now", "please"]
        );
        assert_eq!(idle(&mut b), "");

        // Preview's cold burst must deliver the fix before D even when
        // the first stage has had no time for any decode.
        forget();
        b.staged.first = Duration::ZERO;
        assert_eq!(all(&mut b, &typed(12, &["I", "thnik", "this"])), "");
        let reply = send(&mut b, &["P\t12\t13\tworks", "F\t12"]);
        assert!(
            reply.starts_with("S\t12\t11\t11\tthnik\tthink\t"),
            "{reply}"
        );
        assert!(reply.ends_with("D\t12\n"));
        assert_eq!(idle(&mut b), "");

        // An expired key cannot buy a fresh 95 ms or emit a cached fix
        // after D, even if a space had work outstanding.
        forget();
        assert_eq!(all(&mut b, &typed(13, &text)), "");
        b.staged.flush = Some(Duration::from_millis(95));
        let before = llm.stats.borrow().0;
        let mut reply = Vec::new();
        b.handle_with_age("F\t13", Duration::from_millis(96), &mut reply)
            .unwrap();
        assert_eq!(reply, b"D\t13\n");
        assert_eq!(idle(&mut b), "");
        assert_eq!(llm.stats.borrow().0, before);
        b.staged.flush = None;

        // A later space has time for a joint edit. It must leave the
        // decoder available for the unfinished word on its left.
        forget();
        b.staged.first = Duration::ZERO;
        assert_eq!(all(&mut b, &typed(14, &["I", "thnik", "thsi"])), "");
        assert_eq!(b.staged.late, [1]);
        b.staged.first = Duration::from_secs(10);
        let before = llm.stats.borrow().0;
        assert_eq!(send(&mut b, &["P\t14\t13\tworks", "B\t14"]), "");
        assert_eq!(llm.stats.borrow().0, before);
        assert_eq!(b.staged.late, [1, 2]);
        assert_eq!(b.next_slot(), Some(0));
        assert!(send(&mut b, &["F\t14"]).starts_with("S\t14\t11\t12\tthnik thsi\tthink this\t"));

        // The same dependency when the second word is fresh at F.
        forget();
        b.staged.first = Duration::ZERO;
        assert_eq!(all(&mut b, &typed(15, &["I", "thnik", "thsi"])), "");
        let reply = send(&mut b, &["P\t15\t13\tworks", "F\t15"]);
        assert!(
            reply.starts_with("S\t15\t11\t12\tthnik thsi\tthink this\t"),
            "{reply}"
        );

        // Rebase a queued chain across a split, then a merge. The
        // independent rightmost chain goes first, including across a gap
        // of two where both decisions could change the middle chunk.
        send(&mut b, &["R\t16"]);
        for word in ["a", "b", "c", "d", "e", "f", "g", "h"] {
            let id = b.chunks.len();
            send(&mut b, &[&format!("P\t16\t{id}\t{word}")]);
            b.open = false;
        }
        b.next = 8;
        b.staged.late = vec![0, 3, 4, 5, 7];
        assert_eq!(b.next_slot(), Some(1));
        b.staged.late.remove(1);
        let change = |start, end, typed: &str, fixed: &str| SpanFix {
            start,
            end,
            typed: typed.into(),
            fixed: fixed.into(),
            posterior: 1.0,
            stage: "suggest",
        };
        b.emit(3, change(3, 4, "d", "do it"), &mut Vec::new())
            .unwrap();
        assert_eq!(b.staged.late, [0, 5, 6, 8]);
        assert_eq!(b.next_slot(), Some(1));
        b.staged.late.remove(1);
        let mut reply = Vec::new();
        b.emit(5, change(5, 7, "e f", "ef"), &mut reply).unwrap();
        assert!(reply.starts_with(b"S\t16\t4\t5\te f\tef\t"));
        // The unflagged neighbor now sees a different word on its left.
        assert_eq!(b.staged.late, [0, 6, 7]);
        assert_eq!(b.next_slot(), Some(1));
        assert_eq!(b.ids[7][0].0, 7);

        // A negative decision releases a waiting fix in this call,
        // before scoring the speculative next word. Exercise both caps.
        for flush in [None, Some(Duration::from_millis(95))] {
            forget();
            b.staged.flush = flush;
            b.staged.first = Duration::ZERO;
            assert_eq!(
                all(&mut b, &typed(17, &["I", "think", "thsi", "works"])),
                ""
            );
            b.staged.late = vec![1, 2];
            assert_eq!(b.staged.ahead, Ahead::Score);
            let mut out = Vec::new();
            assert!(b.background(&mut out).unwrap());
            assert!(out.starts_with(b"S\t17\t12\t12\tthsi\tthis\t"), "{out:?}");
            assert!(b.staged.late.is_empty());
            assert_eq!(
                llm.control.max_batch.get(),
                if flush.is_some() { 4 } else { 10 }
            );
        }
        b.staged.flush = None;

        // With time and preparation the space itself answers. A veto holds in
        // both stages, and an outdated text stops even the first one.
        b.staged.first = first;
        let mut out = String::new();
        for line in typed(7, &text) {
            out += &send(&mut b, &[line.as_str()]);
            out += &idle(&mut b);
        }
        assert!(out.starts_with(&fix(7)), "{out}");
        send(&mut b, &["U\ttot ype\tto type"]);
        assert_eq!(all(&mut b, &typed(8, &text)) + &idle(&mut b), "");
        b.staged.first = Duration::ZERO;
        assert_eq!(all(&mut b, &typed(9, &text)) + &idle(&mut b), "");
        b.staged.outdated = Rc::new(|| true);
        b.staged.first = first;
        let before = llm.stats.borrow().0;
        all(&mut b, &typed(10, &["A", "wrld", "of", "thnigs"]));
        assert_eq!(send(&mut b, &["F\t10"]), "D\t10\n");
        assert_eq!(llm.stats.borrow().0, before);

        // A two-edit neighbour missing from the index. Exercise a bounded
        // flush without a rewrite, allowing enough time for the test CPU.
        let cfg = SpanConfig {
            staged: true,
            llm_cands: true,
            ..SpanConfig::default()
        };
        let mut b = SpanBrain::new(corrector(&model, &dicts, &llm, &trie, cfg));
        assert!(!model.candidates("grmmor", 2).contains("grammar"));
        b.staged.flush = Some(Duration::from_secs(30));
        for generation in [21, 22] {
            let before = llm.stats.borrow().0;
            let mut input = typed(generation, &["Please", "check", "my", "grmmor."]);
            input.pop(); // no space on the final word
            input.push(format!("F\t{generation}"));
            let reply = all(&mut b, &input);
            assert!(reply.contains("\t13\t13\tgrmmor.\tgrammar.\t"), "{reply}");
            assert_eq!(llm.control.max_batch.get(), 2);
            if generation == 22 {
                // Both the ranking row and the exact scores are reusable.
                assert_eq!(llm.stats.borrow().0, before);
            }
        }
        assert!(!b.sc.counts.borrow().contains_key("rewrites"));
    }

    #[test]
    fn line_end_protocol() {
        let (Ok(d), Ok(l)) = (std::env::var("TT_DICTS"), std::env::var("TT_LLM")) else {
            eprintln!("skipping: TT_DICTS / TT_LLM not set");
            return;
        };
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
        let model = trailtype_core::Model::load(&root.join("core/data/model.ttlm")).unwrap();
        let dicts = crate::Dicts::load(std::path::Path::new(&d)).unwrap();
        let weights = crate::LlamaWeights::load(std::path::Path::new(&l), 0).unwrap();
        let llm = weights.staged_scorer(Some(4)).unwrap();
        let check = weights.scorer(Some(4)).unwrap();
        let rw = weights.rewriter(Some(4)).unwrap();
        let trie = Trie::build(&llm);
        let cfg = SpanConfig {
            staged: true,
            ..SpanConfig::default()
        };
        let mut b = SpanBrain::new(corrector(&model, &dicts, &llm, &trie, cfg));
        let mut lf = LineFix::new(
            &rw,
            corrector(&model, &dicts, &check, &trie, SpanConfig::default()),
        );
        lf.return_word = true;
        b.line_fix = Some(lf);
        let mut out = Vec::new();

        // Simulate a completed check while the caret sits after a space.
        // A held edit supersedes an engine decision on those same ids.
        for mode in ["release", "reopen", "withdraw", "expire", "undo"] {
            for cmd in ["R\t2", "P\t2\t5\tfine", "B\t2"] {
                b.handle(cmd, &mut out).unwrap();
            }
            let lf = b.line_fix.as_mut().unwrap();
            lf.done = 1;
            lf.held.push(SpanFix {
                start: 0,
                end: 1,
                typed: "fine".into(),
                fixed: "find".into(),
                posterior: 0.999,
                stage: "line",
            });
            b.handle("F\t1", &mut out).unwrap();
            assert_eq!(out, b"D\t1\n");
            out.clear();
            match mode {
                "reopen" => {
                    b.handle("O\t2", &mut out).unwrap();
                    b.handle("P\t2\t6\tr", &mut out).unwrap();
                }
                "withdraw" => b.handle("K\t2\t5", &mut out).unwrap(),
                "expire" => b.staged.flush = Some(Duration::ZERO),
                "undo" => b.handle("U\tfine\tfind", &mut out).unwrap(),
                _ => {}
            }
            b.handle("F\t2", &mut out).unwrap();
            if mode == "release" {
                assert_eq!(out, b"S\t2\t5\t5\tfine\tfind\t0.999000\nD\t2\n");
            } else {
                assert_eq!(out, b"D\t2\n", "{mode}");
            }
            assert!(!b.background(&mut out).unwrap());
            assert!(b.line_fix.as_ref().unwrap().held.is_empty());
            b.staged.flush = None;
            out.clear();
        }

        // Real score, with a read-only prefix and two ids in the last
        // chunk. Neither the neutral prefix nor the newline may leak out.
        for cmd in [
            "R\t3",
            "C\t3\tI think it keeps ",
            "P\t3\t8\tcrashign",
            "P\t3\t9\t!",
            "F\t3",
        ] {
            b.handle(cmd, &mut out).unwrap();
        }
        assert!(
            out.starts_with(b"S\t3\t8\t9\tcrashign!\tcrashing!\t"),
            "{out:?}"
        );
        assert!(out.ends_with(b"D\t3\n"));
        assert!(!b.sc.stage.line_end.get());
        assert!(rw.stats.borrow().is_empty());
        assert!(!b.background(&mut out).unwrap());
    }

    #[test]
    fn line_end_keeps_the_ordinary_decision() {
        // Finished answers win; a stopped check changes nothing.
        let fix = SpanFix {
            start: 0,
            end: 1,
            typed: "thre".into(),
            fixed: "there".into(),
            posterior: 0.999,
            stage: "span",
        };
        assert_eq!(after_line_end(Some(None), None), Some(None));
        assert_eq!(after_line_end(None, None), None);
        assert_eq!(after_line_end(None, Some(None)), Some(None));
        assert_eq!(
            after_line_end(Some(None), Some(Some(fix.clone()))),
            Some(Some(fix))
        );

        let (Ok(d), Ok(l)) = (std::env::var("TT_DICTS"), std::env::var("TT_LLM")) else {
            eprintln!("skipping: TT_DICTS / TT_LLM not set");
            return;
        };
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
        let model = trailtype_core::Model::load(&root.join("core/data/model.ttlm")).unwrap();
        let dicts = crate::Dicts::load(std::path::Path::new(&d)).unwrap();
        let weights = crate::LlamaWeights::load(std::path::Path::new(&l), 0).unwrap();
        let rw = weights.rewriter(Some(4)).unwrap();
        // The same input with the check on and off, each with its own cache.
        let run = |on: bool, words: &[&str]| {
            let llm = weights.staged_scorer(Some(4)).unwrap();
            let check = weights.scorer(Some(4)).unwrap();
            let trie = Trie::build(&llm);
            let cfg = SpanConfig {
                staged: true,
                llm_cands: true,
                ..SpanConfig::default()
            };
            let mut b = SpanBrain::new(corrector(&model, &dicts, &llm, &trie, cfg));
            let mut lf = LineFix::new(
                &rw,
                corrector(&model, &dicts, &check, &trie, SpanConfig::default()),
            );
            lf.return_word = on;
            b.line_fix = Some(lf);
            b.staged.flush = Some(Duration::from_secs(30));
            let mut out = Vec::new();
            b.handle("R\t4", &mut out).unwrap();
            for (n, w) in words.iter().enumerate() {
                b.handle(&format!("P\t4\t{}\t{w}", 10 + n), &mut out)
                    .unwrap();
                if n + 1 < words.len() {
                    b.handle("B\t4", &mut out).unwrap();
                    while b.background(&mut out).unwrap() {}
                }
            }
            let decodes = llm.stats.borrow().0;
            b.handle("F\t4", &mut out).unwrap();
            let line =
                b.sc.bench
                    .borrow()
                    .samples("Return: whole-line score")
                    .len();
            let unfinished = b.sc.counts.borrow().get("Return: unfinished").copied();
            let out = String::from_utf8(out).unwrap();
            let decodes = llm.stats.borrow().0 - decodes;
            (out, decodes, line, unfinished)
        };
        // The ordinary decision fixes the word: the check adds no decode at
        // Return and the answer is the one without it.
        for words in [
            &["I", "think", "it", "keeps", "crashign"][..],
            &["Are", "you", "at", "hom"],
            &["See", "you", "tomorow"],
        ] {
            let (off, off_decodes, _, _) = run(false, words);
            let (on, on_decodes, line, unfinished) = run(true, words);
            assert!(on.starts_with("S\t4\t"), "{on}");
            // Same edit; the posterior may differ in the last digit
            // between a cached and a fresh decode.
            let edit = |s: &str| s.split('\t').take(5).collect::<Vec<_>>().join("\t");
            assert_eq!(edit(&on), edit(&off));
            assert!(
                on_decodes <= off_decodes,
                "{words:?} {on_decodes} > {off_decodes}"
            );
            assert_eq!((line, unfinished), (0, None), "{words:?}");
        }
        // No ordinary fix: the check runs after it and finishes.
        let (on, _, line, unfinished) = run(true, &["I", "left", "it", "over", "ther"]);
        assert!(on.ends_with("D\t4\n"), "{on}");
        assert_eq!((line, unfinished), (1, None));
    }

    #[test]
    fn overlapping_spaces_follow_serial_decisions() {
        let (Ok(d), Ok(l)) = (std::env::var("TT_DICTS"), std::env::var("TT_LLM")) else {
            eprintln!("skipping: TT_DICTS / TT_LLM not set");
            return;
        };
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
        let model = trailtype_core::Model::load(&root.join("core/data/model.ttlm")).unwrap();
        let dicts = crate::Dicts::load(std::path::Path::new(&d)).unwrap();
        let weights = crate::LlamaWeights::load(std::path::Path::new(&l), 0).unwrap();
        let serial = weights.scorer(Some(4)).unwrap();
        let trie = Trie::build(&serial);
        let mut reference = SpanBrain::new(corrector(
            &model,
            &dicts,
            &serial,
            &trie,
            SpanConfig::default(),
        ));

        // Compare original token ranges as well as the final text. The
        // marginal probabilities may differ across CPU batch sizes.
        fn edits(replies: &[u8]) -> Vec<&str> {
            std::str::from_utf8(replies)
                .unwrap()
                .lines()
                .filter(|s| s.starts_with("S\t"))
                .map(|s| s.rsplit_once('\t').unwrap().0)
                .collect()
        }
        for (text, expected) in [
            ("I thnik thsi works today", "I think this works today"),
            (
                "I wantto thnik about this now",
                "I want to think about this now",
            ),
            (
                "I am writ ing thsi message now",
                "I am writing this message now",
            ),
        ] {
            let mut input = vec!["R\t1".to_string()];
            for (id, word) in text.split_whitespace().enumerate() {
                input.push(format!("P\t1\t{id}\t{word}"));
                input.push("B\t1".into());
            }
            let mut want = Vec::new();
            for line in &input {
                reference.handle(line, &mut want).unwrap();
            }
            reference.handle("F\t1", &mut want).unwrap();
            assert_eq!(reference.chunks.join(" "), expected);
            for interrupt_at in [0, 1, 2] {
                let llm = weights.staged_scorer(Some(4)).unwrap();
                let cfg = SpanConfig {
                    // Scheduling of joint (two-word) edits: keep the plain shortlist,
                    // with which these cases are joint edits (TT_LLM_CANDS decides them
                    // one word at a time, with the same text).
                    llm_cands: false,
                    staged: true,
                    ..SpanConfig::default()
                };
                let mut b = SpanBrain::new(corrector(&model, &dicts, &llm, &trie, cfg));
                b.staged.first = Duration::ZERO;
                let mut got = Vec::new();
                for line in &input {
                    b.handle(line, &mut got).unwrap();
                }
                assert!(
                    got.is_empty() && b.staged.late.len() >= 2,
                    "{text}: {:?}",
                    b.staged.late
                );
                if interrupt_at != 0 {
                    let calls = Rc::new(std::cell::Cell::new(0));
                    let n = calls.clone();
                    b.staged.waiting = Rc::new(move || {
                        n.set(n.get() + 1);
                        n.get() % 3 == interrupt_at
                    });
                    while b.background(&mut got).unwrap() {}
                    assert!(calls.get() >= interrupt_at, "{text}: {}", calls.get());
                }
                b.handle("F\t1", &mut got).unwrap();
                assert!(got.ends_with(b"D\t1\n") && !b.background(&mut got).unwrap());
                assert_eq!(
                    b.chunks, reference.chunks,
                    "{text}, first interrupt at {interrupt_at}"
                );
                assert_eq!(
                    edits(&got),
                    edits(&want),
                    "{text}, first interrupt at {interrupt_at}"
                );
            }
        }

        // Force a rewrite even when the ordinary suggestions would suffice.
        // Repeated interruptions must resume the same search and reproduce
        // the uninterrupted verdict, including the original token range.
        let lines = [
            "R\t2",
            "P\t2\t1\tI",
            "B\t2",
            "P\t2\t2\tthnik",
            "B\t2",
            "P\t2\t3\tthis",
            "B\t2",
        ];
        let mut baseline = Vec::new();
        reference.sc.cfg.max_cands = 0;
        for cmd in lines {
            reference.handle(cmd, &mut baseline).unwrap();
        }
        reference.handle("F\t2", &mut baseline).unwrap();
        let llm = weights.staged_scorer(Some(4)).unwrap();
        let cfg = SpanConfig {
            staged: true,
            max_cands: 0,
            ..SpanConfig::default()
        };
        let mut b = SpanBrain::new(corrector(&model, &dicts, &llm, &trie, cfg));
        b.staged.first = Duration::ZERO;
        let mut replies = Vec::new();
        for cmd in lines {
            b.handle(cmd, &mut replies).unwrap();
        }
        let polls = std::cell::Cell::new(0);
        b.staged.waiting = Rc::new(move || {
            polls.set(polls.get() + 1);
            polls.get() % 2 == 0
        });
        while b.background(&mut replies).unwrap() {}
        b.handle("F\t2", &mut replies).unwrap();
        assert!(b.sc.counts.borrow()["resumed rewrite steps"] > 0);
        assert_eq!(edits(&replies), edits(&baseline));
        assert_eq!(b.chunks, reference.chunks);
    }

    /// Needs the model, dictionaries and an LLM: set TT_DICTS and TT_LLM.
    #[test]
    fn span_protocol() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
        let (Ok(d), Ok(l)) = (std::env::var("TT_DICTS"), std::env::var("TT_LLM")) else {
            eprintln!("skipping: TT_DICTS / TT_LLM not set");
            return;
        };
        let model = trailtype_core::Model::load(&root.join("core/data/model.ttlm")).unwrap();
        let dicts = crate::Dicts::load(std::path::Path::new(&d)).unwrap();
        let weights = crate::LlamaWeights::load(std::path::Path::new(&l), 0).unwrap();
        let llm = weights.scorer(None).unwrap();
        let trie = Trie::build(&llm);
        let sc = corrector(&model, &dicts, &llm, &trie, SpanConfig::default());
        let mut b = SpanBrain::new(sc);
        let mut out = Vec::new();
        b.handle("R\t1", &mut out).unwrap();
        // "I still need tot ype quite nicely" with ids 10.., spaces as B
        for (k, t) in ["I", "still", "need", "tot", "ype", "quite", "nicely"]
            .iter()
            .enumerate()
        {
            b.handle(&format!("P\t1\t{}\t{t}", 10 + k), &mut out)
                .unwrap();
            b.handle("B\t1", &mut out).unwrap();
        }
        b.handle("F\t1", &mut out).unwrap();
        let s = String::from_utf8(std::mem::take(&mut out)).unwrap();
        assert!(s.contains("S\t1\t13\t14\ttot ype\tto type\t"), "{s}");
        assert!(s.ends_with("D\t1\n"), "{s}");

        // A prepared flagged word can be withdrawn before lookahead.
        // It must never become a suggestion in the new context.
        b.sc.cfg.prepare = true;
        for cmd in ["R\t2", "P\t2\t1\twrld", "B\t2", "K\t2\t1", "F\t2"] {
            b.handle(cmd, &mut out).unwrap();
        }
        assert_eq!(out, b"D\t2\n");
        out.clear();

        // Backspace: "hello wrold" -> withdraw "wrold", retype "world,"; then
        // backspace over the space after "world," and glue "x" on.
        b.handle("R\t2", &mut out).unwrap();
        for (id, t) in [(1, "hello"), (2, "wrold")] {
            b.handle(&format!("P\t2\t{id}\t{t}"), &mut out).unwrap();
            b.handle("B\t2", &mut out).unwrap();
        }
        b.handle("K\t2\t2", &mut out).unwrap();
        assert_eq!(b.chunks, vec!["hello"]);
        b.handle("P\t2\t3\tworld", &mut out).unwrap();
        b.handle("P\t2\t4\t,", &mut out).unwrap();
        b.handle("B\t2", &mut out).unwrap();
        assert_eq!(b.chunks, vec!["hello", "world,"]);
        b.handle("O\t2", &mut out).unwrap();
        b.handle("P\t2\t5\tx", &mut out).unwrap();
        assert_eq!(b.chunks, vec!["hello", "world,x"]);
        b.handle("K\t2\t4", &mut out).unwrap();
        assert_eq!(b.chunks, vec!["hello", "world"]);
        b.handle("K\t2\t99", &mut out).unwrap();
        assert!(b.chunks.is_empty());

        // Context from the screen: frozen, last chunk open
        b.handle("R\t3", &mut out).unwrap();
        b.handle("C\t3\tSo this is it. world,", &mut out).unwrap();
        b.handle("P\t3\t7\tx", &mut out).unwrap();
        b.handle("B\t3", &mut out).unwrap();
        assert_eq!(b.chunks.last().unwrap(), "world,x");
        assert_eq!(b.frozen, 5);
        assert_eq!(b.sentence_start(4), 4);

        // A later boundary cannot move the start of an earlier sentence.
        b.handle("R\t4", &mut out).unwrap();
        b.handle("C\t4\tOne. Two three. Four!", &mut out).unwrap();
        assert_eq!(b.sentence_start(1), 1);
        assert_eq!(b.sentence_start(2), 1);
        assert_eq!(b.sentence_start(3), 3);
        b.handle("P\t3\t8\tstale", &mut out).unwrap();
        assert_eq!(b.chunks.last().unwrap(), "Four!");
        // Undo is durable across contexts. Never reissue a declined fix.
        b.handle("U\ttot ype\tto type", &mut out).unwrap();
        b.handle("R\t5", &mut out).unwrap();
        out.clear();
        for (k, t) in ["I", "still", "need", "tot", "ype", "quite", "nicely"]
            .iter()
            .enumerate()
        {
            b.handle(&format!("P\t5\t{k}\t{t}"), &mut out).unwrap();
            b.handle("B\t5", &mut out).unwrap();
        }
        b.handle("F\t5", &mut out).unwrap();
        assert!(!String::from_utf8_lossy(&out).contains("tot ype\tto type"));

        // The helper must never rewrite a fully valid Dutch opener to
        // fit the language of a read-only English prefix.
        b.sc.cfg.focused = true;
        out.clear();
        for cmd in [
            "R\t6",
            "C\t6\tI was reading a book in the garden. ",
            "P\t6\t10\tDit",
            "B\t6",
            "P\t6\t11\tis",
            "B\t6",
        ] {
            b.handle(cmd, &mut out).unwrap();
        }
        assert!(out.is_empty());
        assert!(b.sc.trace.borrow().is_empty(), "trace must be opt-in");

        // A held edit can acquire evidence of a language switch at the
        // next space. The left context alone cannot establish that.
        let switch = ["Almost", "ready", "wir", "sind"].map(String::from);
        assert!(!b.sc.protected(&switch[..3], 2));
        assert!(b.sc.protected(&switch, 2));
        assert!(!b.sc.safe_replacement("thunderclap", "thunder clap"));
        assert!(b.sc.safe_replacement("tothe", "to the"));
        assert!(b.sc.safe_replacement("teh", "the"));
        assert!(b.sc.safe_replacement("dnt", "don't"));

        // A pasted identifier must cost no alignment or LLM decode, and
        // must not pull a neighbouring typo into an oversized window.
        let blob = "a".repeat(8192);
        let chunks = [blob, String::from("wrld")];
        let calls = b.sc.llm.calls.borrow().len();
        for i in 0..2 {
            assert!(b.sc.decide(&chunks, i, 0, 0).is_none());
        }
        assert_eq!(b.sc.llm.calls.borrow().len(), calls);
    }
}
