//! Staged scoring for slow CPUs (`SpanConfig::staged`, off by default).
//!
//! A decode costs roughly 28 ms plus 17 ms per token on the reference laptop
//! CPU, so the time of a decision is the number of tokens decoded while the
//! user waits. This module keeps every decoded token in a tree that lives in
//! the KV cache. Left context, candidates and rewrite beams share it, so work
//! done while the next word is being typed is found again by the decision.
//!
//! * A candidate's score can only go down as more of its tokens are read
//!   (ln p <= 0). Candidates whose best possible score is `MARGIN` below a
//!   finished one cannot change the outcome and are never decoded.
//! * All work is a sequence of small decodes. Before each one the scorer asks
//!   [`Control`] whether to stop. A stopped computation is simply repeated
//!   later: what it decoded is still in the tree.

use std::cell::{Cell, RefCell};
use std::rc::Rc;
use std::time::Instant;

use llama_cpp_2::llama_batch::LlamaBatch;
use llama_cpp_2::token::LlamaToken;

use crate::{LlamaScorer, State, N_BATCH};

/// KV sequences, one per branch of the tree.
pub(crate) const TREE_SEQS: usize = 160;
/// Next-token rows kept, about 300 kB each.
const TREE_ROWS: usize = 128;
/// A candidate this far (in nats) below the best finished one is dropped.
/// 24 such candidates together hold less than 0.00015 of the probability.
pub const MARGIN: f64 = 12.0;
/// Prepare the continuation only for candidates likely to matter.
const TAIL_MARGIN: f64 = 7.0;

/// Why a staged computation ended early. Nothing decoded so far is lost.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stop {
    /// New input is waiting.
    Interrupted,
    /// The next decode would not fit in the time budget.
    Budget,
    /// llama.cpp refused. The cache was cleared.
    Failed,
}

/// Limits for the running computation, set by its caller.
pub struct Control {
    pub interrupt: RefCell<Option<Rc<dyn Fn() -> bool>>>,
    pub deadline: Cell<Option<Instant>>,
    /// Most tokens in one decode: the longest wait for an interrupt.
    pub max_batch: Cell<usize>,
    /// Measured decode time relative to the reference CPU.
    pace: Cell<f64>,
}

impl Default for Control {
    fn default() -> Self {
        Control {
            interrupt: RefCell::new(None),
            deadline: Cell::new(None),
            max_batch: Cell::new(N_BATCH),
            pace: Cell::new(1.0),
        }
    }
}

fn reference_ms(tokens: usize) -> f64 {
    28.0 + 17.0 * tokens as f64
}

impl Control {
    pub(crate) fn check(&self, tokens: usize) -> Result<(), Stop> {
        if self.interrupt.borrow().as_ref().is_some_and(|f| f()) {
            return Err(Stop::Interrupted);
        }
        if let Some(end) = self.deadline.get() {
            let left = end.saturating_duration_since(Instant::now());
            if left.as_secs_f64() * 1000.0 < self.pace.get() * reference_ms(tokens) {
                return Err(Stop::Budget);
            }
        }
        Ok(())
    }
    fn measured(&self, tokens: usize, start: Instant) {
        let now = start.elapsed().as_secs_f64() * 1000.0 / reference_ms(tokens);
        self.pace
            .set((0.8 * self.pace.get() + 0.2 * now).clamp(0.05, 20.0));
    }
}

/// Next-token log-probabilities, stored as -1024 ln p in 16 bits. The
/// rounding error (0.0005) is far below the difference between kernels.
pub struct Row(Vec<u16>);

impl Row {
    fn new(logits: &[f32]) -> Row {
        let m = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        // Skipping terms below e^-25 changes the sum by less than 3e-6.
        let z: f64 = logits
            .iter()
            .map(|&x| x - m)
            .filter(|&d| d > -25.0)
            .map(|d| f64::from(d.exp()))
            .sum();
        let top = m + z.ln() as f32;
        Row(logits
            .iter()
            .map(|&x| ((top - x) * 1024.0 + 0.5) as u16) // saturates at -64
            .collect())
    }
    pub fn lp(&self, id: i32) -> f64 {
        -f64::from(self.0[id as usize]) / 1024.0
    }
    pub fn to_vec(&self) -> Vec<f32> {
        self.0.iter().map(|&q| -f32::from(q) / 1024.0).collect()
    }
}

struct Node {
    token: i32,
    pos: i32,
    parent: usize,
    /// A KV sequence that contains the path from the root to here.
    seq: usize,
    row: Option<Rc<Row>>,
    kids: Vec<(i32, usize)>,
    used: u64,
}

/// Every sequence is one root-to-tip path and every node is one KV cell.
pub(crate) struct Tree {
    nodes: Vec<Node>,
    free: Vec<usize>,
    tips: Vec<usize>, // per sequence, 0 (the root) when unused
    clock: u64,
    pinned: u64, // nodes used since then are never evicted
    rows: usize,
}

impl Default for Tree {
    fn default() -> Self {
        Tree {
            nodes: vec![Node {
                token: -1,
                pos: -1,
                parent: 0,
                seq: 0,
                row: None,
                kids: Vec::new(),
                used: 0,
            }],
            free: Vec::new(),
            tips: vec![0; TREE_SEQS],
            clock: 1,
            pinned: 1,
            rows: 0,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
enum Parent {
    Old(usize),
    New(usize), // index of an earlier step in the same batch
}

#[derive(Clone, Copy, Debug)]
enum Step {
    Add {
        parent: Parent,
        token: i32,
        row: bool,
    },
    /// The token is cached but its next-token row is not.
    Row(usize),
}

impl Tree {
    fn kid(&self, node: usize, token: i32) -> Option<usize> {
        self.nodes[node]
            .kids
            .iter()
            .find(|k| k.0 == token)
            .map(|k| k.1)
    }

    fn touch(&mut self, node: usize) {
        self.nodes[node].used = self.clock;
    }

    /// Follow cached tokens. Returns the last node and how many matched.
    fn walk(&mut self, from: usize, ids: &[i32]) -> (usize, usize) {
        let mut node = from;
        for (k, &t) in ids.iter().enumerate() {
            let Some(next) = self.kid(node, t) else {
                return (node, k);
            };
            node = next;
            self.touch(node);
        }
        (node, ids.len())
    }

    fn cells(&self) -> usize {
        self.nodes.len() - 1 - self.free.len()
    }

    fn drop_row(&mut self, node: usize) {
        if self.nodes[node].row.take().is_some() {
            self.rows -= 1;
        }
    }

    /// Forget one branch, up to the first token that another branch shares or
    /// that the running computation uses. Returns the first position to
    /// remove from the sequence: 0 if it is free again.
    fn release(&mut self, seq: usize) -> i32 {
        let mut n = std::mem::take(&mut self.tips[seq]);
        while n != 0 && self.nodes[n].seq == seq {
            let up = self.nodes[n].parent;
            if let Some(&(_, kid)) = self.nodes[n].kids.first() {
                self.nodes[n].seq = self.nodes[kid].seq;
            } else if self.nodes[n].used >= self.pinned {
                self.tips[seq] = n;
                return self.nodes[n].pos + 1;
            } else {
                self.drop_row(n);
                self.nodes[up].kids.retain(|k| k.1 != n);
                self.free.push(n);
            }
            n = up;
        }
        0
    }

    fn oldest(&self) -> Option<usize> {
        (0..self.tips.len())
            .filter(|&s| self.tips[s] != 0 && self.nodes[self.tips[s]].used < self.pinned)
            .min_by_key(|&s| self.nodes[self.tips[s]].used)
    }

    /// Choose sequences for the new tokens. A token extends its parent's
    /// sequence if that ends there, otherwise it starts a copy of the path.
    /// Returns per step its sequence and all sequences it belongs to, and the
    /// copies to make first: (from, to, positions).
    #[allow(clippy::type_complexity)]
    fn assign(
        &self,
        steps: &[Step],
    ) -> Option<(Vec<usize>, Vec<Vec<i32>>, Vec<(usize, usize, i32)>)> {
        let mut tips: Vec<Option<Parent>> = self
            .tips
            .iter()
            .map(|&t| (t != 0).then_some(Parent::Old(t)))
            .collect();
        let mut own = Vec::with_capacity(steps.len());
        let mut member: Vec<Vec<i32>> = vec![Vec::new(); steps.len()];
        let mut copies = Vec::new();
        for (i, step) in steps.iter().enumerate() {
            let (parent, extend) = match *step {
                Step::Add { parent, .. } => (parent, true),
                Step::Row(n) => (Parent::Old(self.nodes[n].parent), false),
            };
            let from = match parent {
                Parent::Old(n) => self.nodes[n].seq,
                Parent::New(j) => own[j],
            };
            let seq = if extend && parent != Parent::Old(0) && tips[from] == Some(parent) {
                from
            } else {
                let seq = tips.iter().position(Option::is_none)?;
                // Cached ancestors are copied, ancestors in this batch
                // are decoded for this sequence too.
                let mut up = parent;
                while let Parent::New(j) = up {
                    member[j].push(seq as i32);
                    up = match steps[j] {
                        Step::Add { parent, .. } => parent,
                        Step::Row(_) => unreachable!(),
                    };
                }
                if let Parent::Old(n) = up {
                    if n != 0 {
                        copies.push((self.nodes[n].seq, seq, self.nodes[n].pos + 1));
                    }
                }
                seq
            };
            tips[seq] = Some(Parent::New(i));
            member[i].push(seq as i32);
            own.push(seq);
        }
        Some((own, member, copies))
    }

    /// Record decoded steps. Returns their nodes.
    fn commit(&mut self, steps: &[Step], own: &[usize], rows: Vec<Option<Rc<Row>>>) -> Vec<usize> {
        let mut made = Vec::with_capacity(steps.len());
        for (i, (step, row)) in steps.iter().zip(rows).enumerate() {
            self.rows += usize::from(row.is_some());
            let (parent, token) = match *step {
                Step::Row(n) => {
                    self.drop_row(n);
                    self.nodes[n].row = row;
                    made.push(n);
                    continue;
                }
                Step::Add { parent, token, .. } => (parent, token),
            };
            let parent = match parent {
                Parent::Old(n) => n,
                Parent::New(j) => made[j],
            };
            let node = Node {
                token,
                pos: self.nodes[parent].pos + 1,
                parent,
                seq: own[i],
                row,
                kids: Vec::new(),
                used: self.clock,
            };
            let id = match self.free.pop() {
                Some(id) => {
                    self.nodes[id] = node;
                    id
                }
                None => {
                    self.nodes.push(node);
                    self.nodes.len() - 1
                }
            };
            self.nodes[parent].kids.push((token, id));
            self.tips[own[i]] = id;
            made.push(id);
        }
        made
    }

    fn branches(&self) -> usize {
        self.tips.iter().filter(|&&n| n != 0).count()
    }

    /// Rows to drop so that `more` fit, oldest first.
    fn trim_rows(&mut self, more: usize) {
        if self.rows + more <= TREE_ROWS {
            return;
        }
        let mut old: Vec<usize> = (1..self.nodes.len())
            .filter(|&n| self.nodes[n].row.is_some() && self.nodes[n].used < self.pinned)
            .collect();
        old.sort_by_key(|&n| self.nodes[n].used);
        for n in old.into_iter().take(self.rows + more - TREE_ROWS) {
            self.drop_row(n);
        }
    }
}

fn clear(st: &mut State) {
    st.ctx.clear_kv_cache();
    let clock = st.tree.clock;
    st.tree = Tree {
        clock,
        pinned: clock,
        ..Tree::default()
    };
}

/// Decode new tokens, all in one batch. Returns their nodes.
fn decode(st: &mut State, steps: &[Step]) -> Option<Vec<usize>> {
    let rows = steps
        .iter()
        .filter(|s| !matches!(s, Step::Add { row: false, .. }))
        .count();
    while st.tree.cells() + steps.len() + 8 > st.ctx.n_ctx() as usize
        || st.tree.branches() + steps.len() > TREE_SEQS
    {
        let seq = st.tree.oldest()?;
        let from = st.tree.release(seq);
        st.ctx
            .kv_cache_seq_rm(seq as i32, Some(from as u32), None)
            .ok()?;
    }
    st.tree.trim_rows(rows);
    let (own, member, copies) = st.tree.assign(steps)?;
    for (from, to, end) in copies {
        st.ctx
            .kv_cache_seq_cp(from as i32, to as i32, None, Some(end as u32))
            .ok()?;
    }
    let mut batch = LlamaBatch::new(steps.len(), TREE_SEQS as i32);
    let mut pos = Vec::with_capacity(steps.len());
    for (i, step) in steps.iter().enumerate() {
        let (token, at, row) = match *step {
            Step::Add { parent, token, row } => {
                let up = match parent {
                    Parent::Old(n) => st.tree.nodes[n].pos,
                    Parent::New(j) => pos[j],
                };
                (token, up + 1, row)
            }
            Step::Row(n) => (st.tree.nodes[n].token, st.tree.nodes[n].pos, true),
        };
        pos.push(at);
        batch.add(LlamaToken(token), at, &member[i], row).ok()?;
    }
    st.ctx.decode(&mut batch).ok()?;
    st.ctx.synchronize();
    let rows: Vec<Option<Rc<Row>>> = steps
        .iter()
        .enumerate()
        .map(|(i, step)| {
            (!matches!(step, Step::Add { row: false, .. }))
                .then(|| Rc::new(Row::new(st.ctx.get_logits_ith(i as i32))))
        })
        .collect();
    for (step, seq) in steps.iter().zip(&own) {
        if matches!(step, Step::Row(_)) {
            // The extra copy of this token was only needed for its row.
            st.ctx.kv_cache_seq_rm(*seq as i32, None, None).ok()?;
        }
    }
    Some(st.tree.commit(steps, &own, rows))
}

/// What is known about one candidate.
#[derive(Clone, Copy, Debug)]
pub struct Bound {
    /// prior + ln p of the tokens read so far: exact, or an upper bound.
    pub value: f64,
    pub exact: bool,
}

struct Open {
    value: f64,
    node: usize,
    from: usize, // first suffix token that is not cached
    row: bool,   // only the row of `node` is missing
}

impl LlamaScorer<'_> {
    fn run_steps(&self, st: &mut State, steps: &[Step]) -> Result<Vec<usize>, Stop> {
        self.control.check(steps.len())?;
        let t = Instant::now();
        match decode(st, steps) {
            Some(nodes) => {
                self.control.measured(steps.len(), t);
                let mut s = self.stats.borrow_mut();
                s.0 += 1;
                s.1 += steps.len() as u64;
                s.2 += t.elapsed().as_secs_f64();
                self.decodes
                    .borrow_mut()
                    .push((steps.len(), t.elapsed().as_micros() as u64));
                Ok(nodes)
            }
            None => {
                clear(st);
                Err(Stop::Failed)
            }
        }
    }

    /// Tokens of `left`, cut from the front in large steps so that a long
    /// text does not invalidate the whole cached context at every word.
    fn tree_prefix(&self, left: &str) -> Vec<i32> {
        let mut ids: Vec<i32> = Vec::new();
        let bos = self.model.vocab().bos();
        if bos.0 >= 0 {
            ids.push(bos.0);
        }
        ids.extend(self.tok(left).iter().map(|t| t.0));
        let cap = crate::max_prefix_tokens();
        if ids.len() > cap {
            ids.drain(..(ids.len() - cap).div_ceil(50) * 50);
        }
        ids
    }

    /// Decode what is missing of the left context, with the last row.
    /// `extra` tokens that follow it are added to the last batch if they fit.
    fn tree_context(&self, st: &mut State, pre: &[i32], extra: &[i32]) -> Result<usize, Stop> {
        if pre.is_empty() || pre.len() > st.ctx.n_ctx() as usize / 2 {
            return Err(Stop::Failed);
        }
        loop {
            let (node, k) = st.tree.walk(0, pre);
            if k == pre.len() {
                if st.tree.nodes[node].row.is_none() {
                    self.run_steps(st, &[Step::Row(node)])?;
                }
                return Ok(node);
            }
            let max = self.control.max_batch.get().min(N_BATCH);
            let mut ids: Vec<i32> = pre[k..].to_vec();
            let end = ids.len();
            if end + extra.len() <= max {
                ids.extend(extra);
            }
            ids.truncate(max);
            let steps: Vec<Step> = ids
                .iter()
                .enumerate()
                .map(|(j, &token)| Step::Add {
                    parent: if j == 0 {
                        Parent::Old(node)
                    } else {
                        Parent::New(j - 1)
                    },
                    token,
                    row: j + 1 >= end,
                })
                .collect();
            self.run_steps(st, &steps)?;
        }
    }

    /// During a bounded flush, combine the word and prefix when the
    /// device has demonstrated enough throughput. The default pace is
    /// a CPU estimate, which dominates the first few samples on Metal.
    /// The caller restores the normal batch cap after this decision.
    pub(crate) fn candidate_batch(&self) {
        let (calls, tokens, secs) = *self.stats.borrow();
        if (1..=6).contains(&calls) {
            let reference = calls as f64 * reference_ms(0) + tokens as f64 * 17.0;
            self.control
                .pace
                .set((secs * 1000.0 / reference).clamp(0.05, 20.0));
        }
        if self.control.pace.get() < 0.5 && self.control.check(6).is_ok() {
            self.control.max_batch.set(6);
        }
    }

    /// The row predicting a word inside a scoring window. Keep the row
    /// before the window too, since the scorer also evaluates changes to
    /// its first word. Both are part of the ordinary as-typed path.
    pub(crate) fn tree_word_row(
        &self,
        left: &str,
        before: &str,
        typed: &str,
        tail: bool,
    ) -> Result<Rc<Row>, Stop> {
        let mut pre = self.tree_prefix(left);
        let mut extra: Vec<_> = self.tok(typed).iter().map(|t| t.0).collect();
        if !tail {
            extra.pop();
        }
        let prior: Vec<_> = self.tok(before).iter().map(|t| t.0).collect();
        let st = &mut *self.state.borrow_mut();
        st.tree.clock += 1;
        st.tree.pinned = st.tree.clock;
        let max = self.control.max_batch.get();
        let missing = pre.len() - st.tree.walk(0, &pre).1;
        let draft = if extra.starts_with(&prior) && missing + extra.len() <= max {
            &extra
        } else {
            &prior
        };
        let mut n = self.tree_context(st, &pre, draft)?;
        if !prior.is_empty() {
            pre.extend(prior);
            n = self.tree_context(st, &pre, &[])?;
        }
        Ok(st.tree.nodes[n].row.clone().unwrap())
    }

    /// Read the left context ahead of time. With `min` > 1 small amounts are
    /// left for later, so that ordinary typing costs few, larger decodes.
    pub(crate) fn tree_warm(&self, left: &str, min: usize) -> Result<(), Stop> {
        let pre = self.tree_prefix(left);
        let st = &mut *self.state.borrow_mut();
        st.tree.clock += 1;
        st.tree.pinned = st.tree.clock;
        let k = st.tree.walk(0, &pre).1;
        if pre.len() - k >= min {
            self.tree_context(st, &pre, &[])?;
        }
        Ok(())
    }

    /// Score `suffixes` after `left`. `priors` is the rest of each score and
    /// `weight` scales the LLM part. Candidates that cannot come within
    /// `MARGIN` of the best (or of `floor`) keep an upper bound.
    /// `tail`: the text goes on after the suffix. Also prepare the rows that
    /// predict the next word. The first suffix should be the text as typed.
    /// `enough`: what is known already settles the caller's question.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn tree_score(
        &self,
        left: &str,
        suffixes: &[String],
        priors: &[f64],
        weight: f64,
        floor: f64,
        tail: bool,
        enough: &dyn Fn(&[Bound]) -> bool,
    ) -> Result<Vec<Bound>, Stop> {
        let pre = self.tree_prefix(left);
        let sufs: Vec<Vec<i32>> = suffixes
            .iter()
            .map(|s| self.tok(s).iter().map(|t| t.0).collect())
            .collect();
        let st = &mut *self.state.borrow_mut();
        st.tree.clock += 1;
        st.tree.pinned = st.tree.clock;
        let first: &[i32] = match sufs.first() {
            Some(s) if floor == f64::NEG_INFINITY => {
                &s[..s.len().saturating_sub(usize::from(!tail))]
            }
            _ => &[],
        };
        let root = self.tree_context(st, &pre, first)?;
        loop {
            let mut out: Vec<Bound> = Vec::with_capacity(sufs.len());
            let mut open: Vec<(Open, &[i32], f64)> = Vec::new();
            for (ids, prior) in sufs.iter().zip(priors) {
                let path = &ids[..ids.len().saturating_sub(usize::from(!tail))];
                let mut value = *prior;
                let mut node = root;
                let mut exact = true;
                for (j, &t) in ids.iter().enumerate() {
                    let last = j + 1 == ids.len();
                    let missing = |value, row| Open {
                        value,
                        node,
                        from: j,
                        row,
                    };
                    let Some(row) = st.tree.nodes[node].row.clone() else {
                        exact = false;
                        open.push((missing(value, true), path, MARGIN));
                        break;
                    };
                    value += weight * row.lp(t);
                    if last && !tail {
                        break;
                    }
                    let Some(next) = st.tree.kid(node, t) else {
                        exact = last;
                        let margin = if last { TAIL_MARGIN } else { MARGIN };
                        open.push((missing(value, false), path, margin));
                        break;
                    };
                    node = next;
                    st.tree.touch(node);
                    if last && st.tree.nodes[node].row.is_none() {
                        let o = Open {
                            value,
                            node,
                            from: j,
                            row: true,
                        };
                        open.push((o, path, TAIL_MARGIN));
                    }
                }
                out.push(Bound { value, exact });
            }
            let best = out
                .iter()
                .filter(|b| b.exact)
                .map(|b| b.value)
                .fold(floor, f64::max);
            let mut want: Vec<(Open, &[i32])> = open
                .into_iter()
                .filter(|(o, _, margin)| o.value >= best - margin)
                .map(|(o, path, _)| (o, path))
                .collect();
            if want.is_empty() || enough(&out) {
                return Ok(out);
            }
            want.sort_by(|a, b| b.0.value.total_cmp(&a.0.value));
            let steps = plan(&want, self.control.max_batch.get().min(16));
            self.run_steps(st, &steps)?;
        }
    }

    /// Start a beam after `left`. Returns the node to expand.
    pub(crate) fn tree_beam(&self, left: &str) -> Result<usize, Stop> {
        let pre = self.tree_prefix(left);
        let st = &mut *self.state.borrow_mut();
        st.tree.clock += 1;
        st.tree.pinned = st.tree.clock;
        self.tree_context(st, &pre, &[])
    }

    pub(crate) fn tree_row(&self, node: usize) -> Rc<Row> {
        let st = self.state.borrow();
        st.tree.nodes[node].row.clone().expect("row of a live node")
    }

    /// One beam step: the nodes, with rows, of (parent node, token) children.
    pub(crate) fn tree_expand(&self, children: &[(usize, i32)]) -> Result<Vec<usize>, Stop> {
        let st = &mut *self.state.borrow_mut();
        st.tree.clock += 1; // `pinned` stays: the whole beam is protected
        loop {
            let mut steps = Vec::new();
            let mut nodes = Vec::with_capacity(children.len());
            for &(parent, token) in children {
                match st.tree.kid(parent, token) {
                    Some(n) => {
                        st.tree.touch(n);
                        if st.tree.nodes[n].row.is_none() {
                            steps.push(Step::Row(n));
                        }
                        nodes.push(n);
                    }
                    None => steps.push(Step::Add {
                        parent: Parent::Old(parent),
                        token,
                        row: true,
                    }),
                }
            }
            if steps.is_empty() {
                return Ok(nodes);
            }
            steps.truncate(self.control.max_batch.get());
            self.run_steps(st, &steps)?;
        }
    }
}

/// The next batch: the first missing token of every open candidate, best
/// first, and the whole remaining path of the best few and of short paths.
fn plan(want: &[(Open, &[i32])], max: usize) -> Vec<Step> {
    let mut steps: Vec<Step> = Vec::new();
    let mut index = std::collections::HashMap::new();
    let mut add = |steps: &mut Vec<Step>, parent: Parent, token: i32| {
        *index.entry((parent, token)).or_insert_with(|| {
            steps.push(Step::Add {
                parent,
                token,
                row: true,
            });
            steps.len() - 1
        })
    };
    let mut rows = std::collections::HashSet::new();
    let top = want[0].0.value;
    for (rank, (o, ids)) in want.iter().enumerate() {
        if steps.len() >= max {
            break;
        }
        if o.row {
            if rows.insert(o.node) {
                steps.push(Step::Row(o.node));
            }
            continue;
        }
        let rest = &ids[o.from..];
        let chase = rank < 2 || (rest.len() <= 2 && o.value > top - TAIL_MARGIN);
        let mut parent = Parent::Old(o.node);
        for &t in rest.iter().take(if chase { rest.len() } else { 1 }) {
            if steps.len() >= max {
                break;
            }
            parent = Parent::New(add(&mut steps, parent, t));
        }
    }
    steps
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_are_normalized_and_close_to_exact() {
        let logits = [1.0f32, 3.5, -2.0, 0.25, -200.0];
        let row = Row::new(&logits);
        let z: f64 = logits.iter().map(|&x| f64::from(x).exp()).sum();
        for (i, &x) in logits.iter().take(4).enumerate() {
            assert!((row.lp(i as i32) - (f64::from(x) - z.ln())).abs() < 0.001);
        }
        assert!(row.lp(4) < -60.0 && row.lp(4).is_finite());
        assert_eq!(row.to_vec().len(), logits.len());
    }

    #[test]
    fn first_missing_tokens_before_long_paths_and_no_duplicates() {
        let open = |value, node, from| Open {
            value,
            node,
            from,
            row: false,
        };
        let long = [7, 8, 9, 10];
        let want: Vec<(Open, &[i32])> = vec![
            (open(0.0, 3, 1), &long),
            (open(-1.0, 3, 1), &long[..2]),
            (open(-1.5, 3, 1), &[7, 8, 5, 5, 5]),
            (open(-9.0, 4, 0), &long),
        ];
        let steps = plan(&want, 16);
        // 8 9 10 of the first, nothing new for the second, only the first
        // missing token (shared) of the third, one token of the last.
        assert_eq!(steps.len(), 4);
        assert!(matches!(
            steps[1],
            Step::Add {
                parent: Parent::New(0),
                token: 9,
                row: true
            }
        ));
        assert!(matches!(
            steps[3],
            Step::Add {
                parent: Parent::Old(4),
                token: 7,
                ..
            }
        ));
        assert_eq!(plan(&want, 2).len(), 2);
    }

    /// Random decodes and evictions against a plain model of the KV cache:
    /// every node's sequence must hold exactly the path to it.
    #[test]
    fn sequences_always_hold_the_path_of_their_nodes() {
        let mut seed = 4711u64;
        let mut random = |n: usize| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            (seed >> 33) as usize % n
        };
        let mut tree = Tree::default();
        let mut kv: Vec<Vec<i32>> = vec![Vec::new(); TREE_SEQS];
        let mut evicted = 0;
        for round in 0..3000 {
            tree.clock += 1;
            tree.pinned = tree.clock;
            // Follow or grow a few random paths, sharing prefixes.
            let mut steps = Vec::new();
            let mut index: std::collections::HashMap<(Parent, i32), usize> = Default::default();
            for _ in 0..1 + random(6) {
                let path: Vec<i32> = (0..1 + random(12)).map(|_| random(3) as i32).collect();
                let (node, k) = tree.walk(0, &path);
                let mut parent = Parent::Old(node);
                for &token in &path[k..] {
                    let i = *index.entry((parent, token)).or_insert_with(|| {
                        steps.push(Step::Add {
                            parent,
                            token,
                            row: true,
                        });
                        steps.len() - 1
                    });
                    parent = Parent::New(i);
                }
                if node != 0 && random(4) == 0 && k == path.len() {
                    steps.push(Step::Row(node));
                }
            }
            while tree.branches() + steps.len() > TREE_SEQS || (round % 7 == 0 && tree.cells() > 90)
            {
                let Some(seq) = tree.oldest() else { break };
                let from = tree.release(seq);
                kv[seq].truncate(from as usize);
                evicted += 1;
            }
            let (own, member, copies) = tree.assign(&steps).unwrap();
            for (from, to, end) in copies {
                assert!(kv[to].is_empty());
                kv[to] = kv[from][..end as usize].to_vec();
            }
            for (i, step) in steps.iter().enumerate() {
                let (token, pos) = match *step {
                    Step::Add { token, parent, .. } => {
                        let mut pos = 0;
                        let mut up = parent;
                        while let Parent::New(j) = up {
                            pos += 1;
                            let Step::Add { parent, .. } = steps[j] else {
                                unreachable!()
                            };
                            up = parent;
                        }
                        let Parent::Old(n) = up else { unreachable!() };
                        (token, pos + tree.nodes[n].pos + 1)
                    }
                    Step::Row(n) => (tree.nodes[n].token, tree.nodes[n].pos),
                };
                for &seq in &member[i] {
                    // llama.cpp refuses gaps and overwrites nothing.
                    assert_eq!(kv[seq as usize].len(), pos as usize);
                    kv[seq as usize].push(token);
                }
            }
            for (step, &seq) in steps.iter().zip(&own) {
                if matches!(step, Step::Row(_)) {
                    kv[seq].clear();
                }
            }
            let rows = steps.iter().map(|_| Some(Rc::new(Row(vec![])))).collect();
            tree.trim_rows(steps.len());
            tree.commit(&steps, &own, rows);
            let dead: std::collections::HashSet<_> = tree.free.iter().copied().collect();
            let mut live = 0;
            for n in (1..tree.nodes.len()).filter(|n| !dead.contains(n)) {
                live += usize::from(tree.nodes[n].row.is_some());
                let mut path = Vec::new();
                let mut up = n;
                while up != 0 {
                    assert!(!dead.contains(&up));
                    path.push(tree.nodes[up].token);
                    up = tree.nodes[up].parent;
                }
                path.reverse();
                assert_eq!(kv[tree.nodes[n].seq][..path.len()], path, "round {round}");
            }
            assert_eq!(live, tree.rows);
            for (seq, &tip) in tree.tips.iter().enumerate() {
                assert_eq!(kv[seq].len() as i32, tree.nodes[tip].pos + 1);
            }
        }
        assert!(evicted > 100);
    }

    /// Needs TT_LLM: the same scores as the original batch scorer.
    #[test]
    #[ignore = "needs TT_LLM, runs the model on CPU"]
    fn scores_equal_the_batch_scorer() {
        use trailtype_core::ContextScorer;
        let path = std::env::var("TT_LLM").unwrap();
        let weights = crate::LlamaWeights::load(std::path::Path::new(&path), 0).unwrap();
        let batch = weights.scorer(Some(4)).unwrap();
        let tree = weights.staged_scorer(Some(4)).unwrap();
        let words = ["plants", "flowers", "blommen", "thinking", "an", "antique"];
        for round in 0..12 {
            let left = format!("A sentence about {} and", words[..round % 6].join(" "));
            let suffixes: Vec<String> = words
                .iter()
                .flat_map(|w| [format!(" {w}"), format!(" {w} grow unusually well")])
                .collect();
            let want = batch.suffix_logp(&left, &suffixes).unwrap();
            // All kept: equal priors that differ by less than the margin.
            let priors: Vec<f64> = want.iter().map(|lp| -lp).collect();
            tree.control.max_batch.set([64, 6, 1][round % 3]);
            let stops = Rc::new(Cell::new(0));
            if round % 2 == 1 {
                // Interrupt every other decode. Work must not be lost.
                let n = stops.clone();
                *tree.control.interrupt.borrow_mut() = Some(Rc::new(move || {
                    n.set(n.get() + 1);
                    n.get() % 2 == 0
                }));
            } else {
                *tree.control.interrupt.borrow_mut() = None;
            }
            let got = loop {
                match tree.tree_score(
                    &left,
                    &suffixes,
                    &priors,
                    1.0,
                    f64::NEG_INFINITY,
                    round % 4 == 0,
                    &|_| false,
                ) {
                    Ok(b) => break b,
                    Err(why) => assert_eq!(why, Stop::Interrupted),
                }
            };
            for (i, b) in got.iter().enumerate() {
                assert!(b.exact && b.value.abs() < 0.05, "{} {b:?}", suffixes[i]);
            }
        }
        // The budget stops before the decode that would not fit.
        *tree.control.interrupt.borrow_mut() = None;
        tree.control.deadline.set(Some(Instant::now()));
        assert_eq!(tree.tree_warm("Something new", 1), Err(Stop::Budget));
    }
}
