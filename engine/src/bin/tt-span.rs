//! Option C evaluation: runs the span corrector over TSV files
//! (typed<TAB>intended) like live typing, chunk by chunk, and prints
//! precision / recall / false fixes per mode, then time per stage.
//!
//!   tt-span --model data/model.ttlm --dicts DIR --llm model.gguf [--gpu 99]
//!           [--modes words,suggest,full] [--tau 0.99] [--examples] [--debug]
//!           [--protocol [--return-ms 150]] eval/fast-typing.tsv eval/fast-synth.tsv
//!
//! --protocol replays each row through the production helper's R/P/B/F path.
//! --return-ms drops replies at or beyond the limit. Paced replay includes
//! queue time, but excludes pipe, UI Automation and app scheduling costs.
//!
//! --staged answers in two stages (see span_brain.rs). --first-ms is the time
//! budget of stage one, --no-late drops everything stage two finds.
//! --pace MS types one key every MS milliseconds on a simulated clock: the
//! helper's work takes its real time, and only idle time is skipped. Replies
//! that come when the caret is over 60 characters further are not applied.
//! With --return-ms N nothing that comes N ms after the Return key or later is
//! applied (the live app), else everything is (the preview editor). Without
//! --pace the user waits at every space until all background work is done.
//! --line-fix (with --staged) adds the helper's whole-line pass (llmfix.rs).

use std::cell::{Cell, RefCell};
use std::path::PathBuf;
use std::rc::Rc;
use std::time::{Duration, Instant};

use trailtype_core::{Channel, ChannelParams, Keyboard, Layout, Model};
use trailtype_engine::bench::Bench;
use trailtype_engine::span::{SpanChannel, SpanConfig, SpanCorrector, SpanStats, Trie};
use trailtype_engine::span_brain::{LineFix, SpanBrain};
use trailtype_engine::{Dicts, LlamaWeights};

/// Drop-letter rate for span mode, fitted on the Mac evals (2026-12-15):
/// 0.01 beats the core default 0.004 (more right fixes, same false/1k).
const SPAN_P_OMIT: f64 = 0.01;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let get = |k: &str| {
        args.iter()
            .position(|a| a == k)
            .and_then(|i| args.get(i + 1))
            .cloned()
    };
    let flag = |k: &str| args.iter().any(|a| a == k);
    let valued = [
        "--model",
        "--dicts",
        "--llm",
        "--gpu",
        "--threads",
        "--threads-batch",
        "--max-cands",
        "--score-tokens",
        "--beam",
        "--modes",
        "--tau",
        "--lm-weight",
        "--rewrite-steps",
        "--surprise",
        "--lang-oov-len",
        "--lang-decay",
        "--p-omit",
        "--left-words",
        "--return-ms",
        "--seed-lines",
        "--first-ms",
        "--pace",
        "--llm-tau",
        "--llm-tau-engine",
        "--llm-tau-unknown",
        "--llm-tau-other",
        "--llm-window",
        "--rewrite-llm",
    ];
    let files: Vec<String> = args
        .iter()
        .enumerate()
        .skip(1)
        .filter(|(i, a)| !a.starts_with("--") && !valued.contains(&args[i - 1].as_str()))
        .map(|(_, a)| a.clone())
        .collect();

    let protocol = flag("--protocol");
    let seed_lines: usize = get("--seed-lines").map_or(0, |v| v.parse().expect("--seed-lines N"));
    let sweep = flag("--sweep");
    let staged = flag("--staged");
    let pace: Option<f64> = get("--pace").map(|v| v.parse().expect("--pace MS"));
    assert!(
        protocol || (!staged && pace.is_none()),
        "--staged and --pace require --protocol"
    );
    assert!(
        protocol || (!sweep && seed_lines == 0),
        "sweep and seed-lines require --protocol"
    );
    let budget = if flag("--return-ms") {
        assert!(protocol, "--return-ms requires --protocol");
        Some(Duration::from_millis(
            get("--return-ms")
                .and_then(|v| v.parse().ok())
                .expect("--return-ms N"),
        ))
    } else {
        None
    };
    let mut lines = Vec::new();
    for f in &files {
        let mut history: Vec<&str> = Vec::new();
        let data = std::fs::read_to_string(f).expect("tsv");
        for (i, l) in data.lines().enumerate() {
            if l.trim().is_empty() || (l.starts_with('#') && !l.contains('\t')) {
                continue;
            }
            let (typed, want) = parse_row(l)
                .unwrap_or_else(|| panic!("{f}:{}: expected typed<TAB>gold[<TAB>note]", i + 1));
            let seed = history[history.len().saturating_sub(seed_lines)..].join(" ");
            lines.push((typed.to_string(), want.to_string(), seed));
            history.push(want);
        }
    }
    assert!(
        !lines.is_empty(),
        "expected at least one typed<TAB>gold row"
    );

    let t0 = Instant::now();
    let model = Model::load(&PathBuf::from(
        get("--model").unwrap_or_else(|| "data/model.ttlm".into()),
    ))
    .expect("model");
    let dicts = Dicts::load(&PathBuf::from(get("--dicts").expect("--dicts DIR"))).expect("dicts");
    let gpu = get("--gpu").and_then(|g| g.parse().ok()).unwrap_or(0);
    let threads = get("--threads").and_then(|g| g.parse().ok());
    // --rewrite-llm: a separate (smaller) model for the proposals only.
    // Loaded before the main model: everything below borrows both.
    let rewrite_weights = get("--rewrite-llm")
        .map(|p| LlamaWeights::load(&PathBuf::from(p), gpu).expect("--rewrite-llm"));
    let weights = LlamaWeights::load(&PathBuf::from(get("--llm").expect("--llm model.gguf")), gpu)
        .expect("llm");
    let batch = get("--threads-batch").map(|v| v.parse().expect("--threads-batch N"));
    let llm = if staged {
        weights.staged_scorer(threads)
    } else {
        weights.scorer_with_batch(threads, batch)
    }
    .expect("context");
    // Whole-line proposals (modes "llm" and "full+llm"), see llmfix.rs.
    let line_fix = staged && flag("--line-fix");
    let rewriter = (line_fix || get("--modes").is_some_and(|m| m.contains("llm"))).then(|| {
        rewrite_weights
            .as_ref()
            .unwrap_or(&weights)
            .rewriter(threads)
            .expect("rewriter")
    });
    let line_scorer = line_fix.then(|| {
        weights
            .abortable_scorer(threads, &trailtype_engine::LINE_ABORT)
            .expect("line scorer")
    });
    let d = trailtype_engine::llmfix::Gates::default();
    let gates = trailtype_engine::llmfix::Gates {
        unknown: get("--llm-tau-unknown")
            .map_or(d.unknown, |v| v.parse().expect("--llm-tau-unknown P")),
        real: get("--llm-tau").map_or(d.real, |v| v.parse().expect("--llm-tau P")),
        real_other: get("--llm-tau-other")
            .map_or(d.real_other, |v| v.parse().expect("--llm-tau-other P")),
        engine: get("--llm-tau-engine")
            .map_or(d.engine, |v| v.parse().expect("--llm-tau-engine P")),
    };
    let line_lag: usize = std::env::var("TT_LLMFIX_LAG")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    let window_words: usize =
        get("--llm-window").map_or(12, |v| v.parse().expect("--llm-window N"));
    let mut dump = std::env::var("TT_LLMFIX_DUMP")
        .ok()
        .map(|p| std::fs::File::create(p).expect("TT_LLMFIX_DUMP"));
    if flag("--warmup") && !staged {
        use trailtype_core::ContextScorer;
        let suffixes = [
            " warm up",
            " run quickly",
            " check this sentence",
            " try again",
        ]
        .map(String::from);
        llm.suffix_logp("Please", &suffixes).expect("warmup");
        llm.calls.borrow_mut().clear();
    }
    let tt = Instant::now();
    let trie = Trie::build(&llm);
    eprintln!(
        "loaded in {:.1}s (vocabulary trie {:.2}s, {} tokens)",
        t0.elapsed().as_secs_f64(),
        tt.elapsed().as_secs_f64(),
        trie.text.len()
    );

    let tau: f64 = get("--tau").and_then(|t| t.parse().ok()).unwrap_or(0.995);
    let modes = get("--modes").unwrap_or_else(|| "words,suggest,full".into());
    let total_words: usize = lines.iter().map(|l| l.0.split_whitespace().count()).sum();
    println!(
        "{} lines, {} typed words, from {:?}",
        lines.len(),
        total_words,
        files
    );
    for mode in modes.split(',') {
        let surprise: Option<f64> = get("--surprise").and_then(|t| t.parse().ok());
        let short_words = !flag("--no-short");
        let lang = !flag("--no-lang");
        let cfg = match mode {
            "words" => SpanConfig {
                tau,
                suggest: false,
                space_moves: false,
                rewrite: false,
                ..SpanConfig::default()
            },
            "suggest" => SpanConfig {
                tau,
                rewrite: false,
                ..SpanConfig::default()
            },
            _ => SpanConfig {
                tau,
                ..SpanConfig::default()
            },
        };
        let lang_oov_len: usize = get("--lang-oov-len")
            .and_then(|t| t.parse().ok())
            .unwrap_or(3);
        let lang_decay: f64 = get("--lang-decay")
            .and_then(|t| t.parse().ok())
            .unwrap_or(0.6);
        let left_words: usize = get("--left-words")
            .and_then(|t| t.parse().ok())
            .unwrap_or(40);
        let cfg = SpanConfig {
            surprise,
            prepare: flag("--prepare"),
            staged,
            score_tokens: get("--score-tokens").map(|v| v.parse().expect("--score-tokens N")),
            rewrite: cfg.rewrite && !flag("--no-rewrite"),
            max_cands: get("--max-cands")
                .map_or(cfg.max_cands, |v| v.parse().expect("--max-cands N")),
            beam: get("--beam").map_or(cfg.beam, |v| v.parse().expect("--beam N")),
            short_words,
            lang,
            lm_weight: get("--lm-weight").map_or(1.0, |v| {
                let weight: f64 = v.parse().expect("--lm-weight N");
                assert!(weight.is_finite() && weight > 0.0);
                weight
            }),
            rewrite_steps: get("--rewrite-steps").map(|v| v.parse().expect("--rewrite-steps N")),
            lang_oov_len,
            lang_decay,
            left_words,
            ..cfg
        };
        let make = |llm, cfg| SpanCorrector {
            model: &model,
            chan: SpanChannel {
                ch: Channel::new(
                    Keyboard::new(Layout::UsIntl),
                    ChannelParams {
                        p_omit: get("--p-omit")
                            .and_then(|t| t.parse().ok())
                            .unwrap_or(SPAN_P_OMIT),
                        ..ChannelParams::default()
                    },
                ),
            },
            dicts: &dicts,
            llm,
            trie: &trie,
            cfg,
            bench: RefCell::new(Bench::default()),
            counts: RefCell::new(Default::default()),
            debug: flag("--debug"),
            trace: RefCell::new(Vec::new()),
            cur_lang: Default::default(),
            stage: Default::default(),
        };
        let checker_cfg = SpanConfig {
            staged: false,
            ..cfg.clone()
        };
        let mut brain = SpanBrain::new(make(&llm, cfg));
        if let (Some(rw), Some(ls)) = (rewriter.as_ref(), line_scorer.as_ref()) {
            let mut lf = LineFix::new(rw, make(ls, checker_cfg));
            lf.gates = gates;
            lf.window = window_words;
            brain.line_fix = Some(lf);
        }
        let clock = Clock::new(pace);
        brain.staged.waiting = clock.waiting();
        let c = clock.clone();
        brain.staged.returning = Rc::new(move |_| c.now() >= c.enter.get());
        brain.staged.late_fixes = !flag("--no-late");
        // Like the live app: leave time to send the answer.
        brain.staged.flush = budget.map(|b| b.saturating_sub(Duration::from_millis(15)));
        if let Some(ms) = get("--first-ms") {
            brain.staged.first = Duration::from_millis(ms.parse().expect("--first-ms N"));
        }
        let mut st = SpanStats::default();
        let mut audit = Audit::default();
        let mut llm_times: Vec<(u64, u64)> = Vec::new();
        let tm = Instant::now();
        let mut cuts: Vec<_> = [0.995, 0.997, 0.999, 0.9995, 0.9999, 0.99999]
            .into_iter()
            .filter(|v| sweep && *v >= tau)
            .map(|v| (v, SpanStats::default()))
            .collect();
        for (typed, want, seed) in &lines {
            let (out, fixes) = if protocol {
                let accepted = if staged || pace.is_some() {
                    replay_staged(&mut brain, typed, seed, budget, &mut audit, &clock)
                } else {
                    replay(&mut brain, typed, seed, budget, &mut audit)
                };
                for (cut, stats) in &mut cuts {
                    let filtered = accepted
                        .lines()
                        .filter(|r| r.rsplit_once('\t').unwrap().1.parse::<f64>().unwrap() >= *cut)
                        .collect::<Vec<_>>()
                        .join("\n");
                    stats.add_line(typed, want, &apply_replies(typed, &filtered).0);
                }
                apply_replies(typed, &accepted)
            } else if mode.contains("llm") {
                use std::io::Write;
                let rw = rewriter.as_ref().unwrap();
                let (base, mut n) = if mode.starts_with("full") {
                    let (out, fixes) = brain.sc.run(typed);
                    (out, fixes.len())
                } else {
                    (typed.split_whitespace().collect::<Vec<_>>().join(" "), 0)
                };
                if mode.ends_with("-inc") {
                    // Live order: after each space, rewrite and check the text so
                    // far. Applied words are final. The last word before Return
                    // gets no rewrite (the Return budget is ~95 ms); only the
                    // engine's own pass above handled it.
                    let mut words: Vec<String> =
                        base.split_whitespace().map(String::from).collect();
                    let mut locked = vec![false; words.len()];
                    let mut k = 1;
                    while k < words.len() {
                        let prefix = words[..k].join(" ");
                        let from = trailtype_engine::llmfix::window(&words[..k], window_words);
                        let part = words[from..k].join(" ");
                        let t_rw = Instant::now();
                        let proposal = rw.rewrite(&part).unwrap_or_else(|| part.clone());
                        let rw_us = t_rw.elapsed().as_micros() as u64;
                        if std::env::var_os("TT_LLMFIX_DEBUG").is_some() {
                            eprintln!("[llmfix] rewrite {part:?} -> {proposal:?}");
                        }
                        let t_ck = Instant::now();
                        let mut ch = trailtype_engine::llmfix::changes_at(&part, &proposal, from);
                        brain.sc.flag_words(&prefix, k.saturating_sub(2), &mut ch);
                        brain.sc.check_changes(seed, &prefix, &mut ch, &|| false);
                        let ck_us = t_ck.elapsed().as_micros() as u64;
                        llm_times.push((rw_us, ck_us));
                        let mut ok: Vec<_> = ch
                            .into_iter()
                            .filter(|c| {
                                c.reject.is_none() && c.fixed != c.typed && c.post >= gates.tau(c)
                            })
                            .filter(|c| !locked[c.start..c.end].iter().any(|&l| l))
                            .filter(|c| c.end + line_lag <= k)
                            .collect();
                        ok.sort_by_key(|c| std::cmp::Reverse(c.start));
                        for c in ok {
                            let new: Vec<String> =
                                c.fixed.split_whitespace().map(String::from).collect();
                            let len = new.len();
                            let shift = len as isize - (c.end - c.start) as isize;
                            words.splice(c.start..c.end, new);
                            locked.splice(c.start..c.end, vec![true; len]);
                            k = (k as isize + shift) as usize;
                            n += 1;
                        }
                        k += 1;
                    }
                    (words.join(" "), n)
                } else {
                    let got = rw.rewrite(&base);
                    if std::env::var_os("TT_LLMFIX_DEBUG").is_some() {
                        eprintln!("[llmfix] rewrite {base:?} -> {got:?}");
                    }
                    let proposal = got.unwrap_or_else(|| base.clone());
                    let mut ch = trailtype_engine::llmfix::changes(&base, &proposal);
                    if !flag("--no-flag-words") {
                        brain.sc.flag_words(&base, 0, &mut ch);
                    }
                    brain.sc.check_changes(seed, &base, &mut ch, &|| false);
                    let (out, k) = trailtype_engine::llmfix::apply(&base, &ch, gates);
                    n += k;
                    if let Some(f) = dump.as_mut() {
                        for c in &ch {
                            writeln!(
                            f,
                            "{mode}\t{typed}\t{want}\t{base}\t{proposal}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.3}\t{:.3}\t{:.6}\t{}\t{}",
                            c.typed, c.fixed, c.reject.unwrap_or("-"), c.start, c.dist, c.typed_oov, c.chan, c.lm_gain, c.post, c.from_engine, c.english
                        )
                        .unwrap();
                        }
                    }
                    (out, n)
                }
            } else {
                let (out, fixes) = brain.sc.run(typed);
                (out, fixes.len())
            };
            st.add_line(typed, want, &out);
            audit.add(typed, want, &out, fixes);
            brain.sc.trace.borrow_mut().clear();
        }
        let secs = tm.elapsed().as_secs_f64();
        if !llm_times.is_empty() {
            let pct = |mut v: Vec<u64>, q: f64| {
                v.sort_unstable();
                v[((v.len() - 1) as f64 * q).round() as usize] as f64 / 1000.0
            };
            let rw: Vec<u64> = llm_times.iter().map(|t| t.0).collect();
            let ck: Vec<u64> = llm_times.iter().map(|t| t.1).collect();
            let all: Vec<u64> = llm_times.iter().map(|t| t.0 + t.1).collect();
            println!(
                "  per word (n={}): rewrite ms median {:.0} p95 {:.0} | check median {:.0} p95 {:.0} | both median {:.0} p95 {:.0} max {:.0}",
                rw.len(), pct(rw.clone(), 0.5), pct(rw, 0.95), pct(ck.clone(), 0.5), pct(ck, 0.95),
                pct(all.clone(), 0.5), pct(all.clone(), 0.95), pct(all, 1.0)
            );
            llm_times.clear();
        }
        if let Some(rw) = rewriter.as_ref() {
            let stats = std::mem::take(&mut *rw.stats.borrow_mut());
            if !stats.is_empty() {
                let n = stats.len() as f64;
                let avg = |f: &dyn Fn(&trailtype_engine::llmfix::RewriteStat) -> usize| {
                    stats.iter().map(f).sum::<usize>() as f64 / n
                };
                println!(
                    "  rewrites (n={}): prompt tokens {:.1}, new {:.1}, output {:.1}, decodes {:.1}",
                    stats.len(),
                    avg(&|s| s.prompt_tokens),
                    avg(&|s| s.prompt_new),
                    avg(&|s| s.out_tokens),
                    avg(&|s| s.decodes)
                );
            }
        }
        let sc = brain.sc;
        let decodes = std::mem::take(&mut *llm.decodes.borrow_mut());
        if !decodes.is_empty() {
            let tokens: usize = decodes.iter().map(|d| d.0).sum();
            let ms: u64 = decodes.iter().map(|d| d.1 / 1000).sum();
            println!("decodes={} tokens={tokens} decode_ms={ms}", decodes.len());
        }
        sc.bench
            .borrow_mut()
            .drain(None, Some(&dicts), Some(&llm), "", None);
        let mut counts: Vec<_> = sc
            .counts
            .borrow()
            .iter()
            .map(|(k, v)| format!("{k}={v}"))
            .collect();
        counts.sort();
        println!("{}  secs={secs:.1}  [{}]", st.row(mode), counts.join(", "));
        audit.report(protocol, budget);
        // Same population as the key-to-fix percentiles, before the client
        // rejects any late or unreachable replies.
        let bench = sc.bench.borrow();
        let fixes = bench.samples("typist: key to fix");
        if !fixes.is_empty() {
            for limit in [500, 1000] {
                let count = fixes.iter().filter(|&&us| us <= limit * 1000).count();
                println!(
                    "  fixes within {limit} ms: {count}/{} ({:.3}%)",
                    fixes.len(),
                    100.0 * count as f64 / fixes.len() as f64
                );
            }
        }
        for (cut, stats) in cuts {
            // Diagnostics only: suppressing an earlier edit may change later
            // model input. Confirm any proposed setting with a fresh --tau run.
            println!("  frozen replay {}", stats.row(&format!("{cut:.5}")));
        }
        if st.edits == 0 || st.errors == 0 || st.clean == 0 {
            println!("  legacy row: precision is undefined without edits, recall without errors, false/1k without clean words");
        }
        if flag("--examples") {
            for (k, t, o, g) in &st.examples {
                println!("    {k:<5} typed={t:<28} out={o:<28} gold={g}");
            }
        }
        println!("  time per stage, mode {mode}:");
        for l in sc
            .bench
            .borrow()
            .report()
            .lines()
            .filter(|l| !l.starts_with("decisions"))
        {
            println!("    {l}");
        }
    }
}

// real-slips.tsv includes a third, descriptive column.
fn parse_row(row: &str) -> Option<(&str, &str)> {
    let mut fields = row.split('\t');
    let (typed, gold) = (fields.next()?, fields.next()?);
    if typed.trim().is_empty() || gold.trim().is_empty() || fields.nth(1).is_some() {
        return None;
    }
    Some((typed, gold))
}

fn replay(
    brain: &mut SpanBrain<'_, '_>,
    typed: &str,
    seed: &str,
    budget: Option<Duration>,
    audit: &mut Audit,
) -> String {
    let mut replies = Vec::new();
    for command in commands(typed) {
        brain.handle(&command, &mut replies).expect("replay");
        if !seed.is_empty() && command.starts_with("R\t") {
            brain
                .handle(&format!("C\t1\t{seed} "), &mut replies)
                .expect("seed");
        }
    }
    let boundary = replies.len();
    let start = Instant::now();
    brain.handle("F\t1", &mut replies).expect("flush");
    let elapsed = start.elapsed();
    brain
        .sc
        .bench
        .borrow_mut()
        .record("protocol: Return (helper only)", elapsed.as_micros() as u64);
    let replies = std::str::from_utf8(&replies)
        .unwrap()
        .strip_suffix("D\t1\n")
        .expect("helper did not finish Return");
    let accepted = audit.accept(replies, boundary, elapsed, budget);
    accepted.to_owned()
}

/// A typist at constant speed. Virtual time passes as fast as real time
/// while the helper works, and jumps to the next key when it is idle.
struct Clock {
    pace: Option<f64>,
    now: Cell<f64>, // virtual ms when `real` was taken
    real: Cell<Instant>,
    enter: Cell<f64>, // key-down, even during a space decision
    next: Cell<f64>,  // arrival of the next command
}

impl Clock {
    fn new(pace: Option<f64>) -> Rc<Clock> {
        Rc::new(Clock {
            pace,
            now: Cell::new(0.0),
            real: Cell::new(Instant::now()),
            enter: Cell::new(f64::INFINITY),
            next: Cell::new(f64::INFINITY),
        })
    }
    fn now(&self) -> f64 {
        self.now.get() + self.real.get().elapsed().as_secs_f64() * 1000.0
    }
    fn set(&self, now: f64) {
        self.now.set(now);
        self.real.set(Instant::now());
    }
    fn waiting(self: &Rc<Self>) -> Rc<dyn Fn() -> bool> {
        let c = self.clone();
        Rc::new(move || c.now() >= c.next.get())
    }
}

fn replay_staged(
    brain: &mut SpanBrain<'_, '_>,
    typed: &str,
    seed: &str,
    budget: Option<Duration>,
    audit: &mut Audit,
    clock: &Clock,
) -> String {
    const REACH: usize = 60;
    let pace = clock.pace.unwrap_or(0.0);
    // Where each word ends, in characters, and when the key after it came.
    let (mut ends, mut at) = (Vec::new(), 0);
    for (k, word) in typed.split(char::is_whitespace).enumerate() {
        at += usize::from(k > 0) + word.chars().count();
        if !word.is_empty() {
            ends.push(at);
        }
    }
    let record = |brain: &SpanBrain, name: &'static str, ms: f64| {
        let mut b = brain.sc.bench.borrow_mut();
        b.record(name, (ms * 1000.0).max(0.0) as u64);
    };
    // The key that completed the window of the word with this id.
    let key = |id: usize| 1000.0 + pace * (ends.get(id).copied().unwrap_or(at) + 1) as f64;
    let last_id = |line: &str| -> usize { line.split('\t').nth(3).unwrap().parse().unwrap() };
    let mut due = Vec::new(); // (arrival, command)
    let mut words = 0;
    for command in commands(typed) {
        let reset = command.starts_with("R\t");
        if command.starts_with("P\t") {
            words += 1;
        }
        // Screen context is read at the start, a second before typing.
        let keys = if reset { 0 } else { ends[words - 1] + 1 };
        let time = if reset {
            0.0
        } else {
            1000.0 + pace * keys as f64
        };
        due.push((time, command));
        if reset && !seed.is_empty() {
            due.push((0.0, format!("C\t1\t{seed} ")));
        }
    }
    let enter = 1000.0 + pace * (typed.chars().count() + 1) as f64;
    due.push((enter, "F\t1".into()));
    if clock.pace.is_none() {
        // Wait for the background work after every command.
        for d in &mut due {
            d.0 = 0.0;
        }
    }
    clock.set(0.0);
    clock.enter.set(if clock.pace.is_some() {
        enter
    } else {
        f64::INFINITY
    });
    let mut accepted = String::new();
    for (k, (arrival, command)) in due.iter().enumerate() {
        if clock.now() < *arrival || clock.pace.is_none() {
            clock.set(*arrival);
        }
        let arrival = if clock.pace.is_none() {
            clock.now()
        } else {
            *arrival
        };
        let mut replies = Vec::new();
        let before = *brain.sc.llm.stats.borrow();
        let start = Instant::now();
        let age = Duration::from_secs_f64((clock.now() - arrival).max(0.0) / 1000.0);
        brain
            .handle_with_age(command, age, &mut replies)
            .expect("replay");
        let waited = clock.now() - arrival;
        let flush = command.starts_with("F\t");
        if flush {
            record(
                brain,
                "protocol: Return (helper only)",
                start.elapsed().as_secs_f64() * 1000.0,
            );
            record(brain, "typist: Return to D", waited);
            let after = *brain.sc.llm.stats.borrow();
            audit.return_decodes += after.0 - before.0;
            audit.return_tokens += after.1 - before.1;
            audit.return_llm_seconds += after.2 - before.2;
        }
        if brain.staged.answered {
            record(brain, "typist: key to first answer (flagged)", waited);
        }
        let text = std::str::from_utf8(&replies).unwrap();
        let text = text.strip_suffix("D\t1\n").unwrap_or(text);
        let keep = |brain: &SpanBrain,
                    audit: &mut Audit,
                    accepted: &mut String,
                    text: &str,
                    late: bool| {
            for line in text.lines() {
                let last = last_id(line);
                let now = clock.now();
                if clock.pace.is_some() {
                    record(brain, "typist: key to fix", now - key(last));
                }
                let name = if late {
                    "typist: key to fix, stage two"
                } else {
                    "typist: key to fix, stage one"
                };
                if clock.pace.is_some() && !flush {
                    record(brain, name, now - key(last));
                    let caret = ((now - 1000.0) / pace) as usize;
                    if caret.min(at) > ends[last - 1] + REACH {
                        audit.unreachable += 1;
                        continue;
                    }
                    if budget.is_some_and(|b| now >= enter + b.as_secs_f64() * 1000.0) {
                        audit.dropped += 1;
                        continue;
                    }
                }
                audit.late += usize::from(late);
                accepted.push_str(line);
                accepted.push('\n');
            }
        };
        if flush {
            if clock.pace.is_some() {
                for line in text.lines() {
                    record(
                        brain,
                        "typist: key to fix",
                        clock.now() - key(last_id(line)),
                    );
                }
            }
            let waited = Duration::from_secs_f64(waited / 1000.0);
            accepted.push_str(audit.accept(text, 0, waited, budget));
            break; // D is final, even for Preview.
        }
        keep(brain, audit, &mut accepted, text, false);
        // Idle until the next command.
        let next = due.get(k + 1).map_or(f64::INFINITY, |d| d.0);
        clock.next.set(if clock.pace.is_none() {
            f64::INFINITY
        } else {
            next
        });
        loop {
            if clock.pace.is_some() && clock.now() >= next {
                break;
            }
            // Like the helper's input reader: the Return stops a running
            // line-pass decode the moment it arrives, whatever runs then.
            let enter_at = due[k + 1..]
                .iter()
                .find(|d| d.1.starts_with("F\t"))
                .map(|d| d.0);
            let urgent = enter_at.is_some_and(|at| at <= next);
            if let (Some(_), Some(at)) = (clock.pace, enter_at) {
                let left = Duration::from_secs_f64((at - clock.now()).max(0.0) / 1000.0);
                trailtype_engine::LINE_ABORT.set_deadline(Some(Instant::now() + left));
            }
            let mut late = Vec::new();
            let more = brain.background(&mut late).expect("background");
            trailtype_engine::LINE_ABORT.set_deadline(None);
            if clock.pace.is_some() && clock.now() > next {
                // Idle work that ran past the next command's arrival.
                let over = clock.now() - next;
                record(brain, "replay: idle work past the next key", over);
                if over > 50.0 && std::env::var_os("TT_REPLAY_SLOW").is_some() {
                    eprintln!(
                        "[replay] {over:.0} ms past the next key in {:?}, return {}",
                        brain.last_work, urgent
                    );
                }
            }
            keep(
                brain,
                audit,
                &mut accepted,
                std::str::from_utf8(&late).unwrap(),
                true,
            );
            if !more {
                break;
            }
        }
    }
    accepted
}

// One stable id per whitespace chunk. Without backspacing, consecutive P
// tokens for punctuation and letters would be concatenated by the helper.
// Return closes the final chunk itself unless a space was actually typed.
fn commands(typed: &str) -> Vec<String> {
    let mut commands = vec!["R\t1".into()];
    let mut words = typed.split_whitespace().peekable();
    let mut id = 0;
    while let Some(word) = words.next() {
        id += 1;
        commands.push(format!("P\t1\t{id}\t{word}"));
        if words.peek().is_some() || typed.ends_with(char::is_whitespace) {
            commands.push("B\t1".into());
        }
    }
    commands
}

// The helper never changes a fix again. The ranges must be disjoint and
// match original ids/text even after a merge or split earlier in the line.
// A late fix can come after one of a later word.
fn apply_replies(typed: &str, replies: &str) -> (String, usize) {
    let words: Vec<_> = typed.split_whitespace().collect();
    let mut out = Vec::new();
    let mut cursor = 0;
    let mut lines: Vec<&str> = replies.lines().collect();
    lines.sort_by_key(|l| l.split('\t').nth(2).and_then(|id| id.parse::<usize>().ok()));
    for line in lines {
        let fields: Vec<_> = line.split('\t').collect();
        let ["S", "1", first, last, before, fixed, _] = fields.as_slice() else {
            panic!("bad helper reply: {line}");
        };
        let start = first.parse::<usize>().unwrap() - 1;
        let end = last.parse::<usize>().unwrap();
        assert!(
            cursor <= start && start < end && end <= words.len(),
            "invalid ids: {line}"
        );
        assert_eq!(words[start..end].join(" "), *before);
        out.extend_from_slice(&words[cursor..start]);
        out.push(*fixed);
        cursor = end;
    }
    out.extend_from_slice(&words[cursor..]);
    (out.join(" "), replies.lines().count())
}

// The historical diff groups adjacent changes and can count a shifted
// space as two errors. These measurements do not depend on diff alignment.
#[derive(Default)]
struct Audit {
    fixes: usize,
    clean_fixes: usize,
    clean_words: usize,
    typo_lines: usize,
    return_decodes: u64,
    return_tokens: u64,
    return_llm_seconds: f64,
    last_errors: usize,
    last_restored: usize,
    restored: usize,
    timeouts: usize,
    dropped: usize,
    late: usize,
    unreachable: usize,
}

impl Audit {
    // All earlier replies survive a timeout, even when F includes more than one edit.
    fn accept<'a>(
        &mut self,
        replies: &'a str,
        boundary: usize,
        elapsed: Duration,
        budget: Option<Duration>,
    ) -> &'a str {
        if budget.is_some_and(|limit| elapsed >= limit) {
            self.timeouts += 1;
            self.dropped += replies[boundary..].lines().count();
            &replies[..boundary]
        } else {
            replies
        }
    }

    fn add(&mut self, typed: &str, gold: &str, out: &str, fixes: usize) {
        self.fixes += fixes;
        // Exact final whitespace chunk, including punctuation. A split can
        // restore the last chunk even if an earlier word is still wrong.
        let last = gold.split_whitespace().next_back();
        if last.is_some() && typed.split_whitespace().next_back() != last {
            self.last_errors += 1;
            self.last_restored += usize::from(out.split_whitespace().next_back() == last);
        }
        if typed.split_whitespace().eq(gold.split_whitespace()) {
            self.clean_words += typed.split_whitespace().count();
            self.clean_fixes += fixes;
        } else {
            self.typo_lines += 1;
            self.restored += usize::from(out.split_whitespace().eq(gold.split_whitespace()));
        }
    }

    fn report(&self, protocol: bool, budget: Option<Duration>) {
        let rate = if self.clean_words == 0 {
            "n/a".to_string()
        } else {
            format!(
                "{:.3}",
                1000. * self.clean_fixes as f64 / self.clean_words as f64
            )
        };
        let path = if protocol { "protocol" } else { "simulation" };
        println!("  {path}: fixes={} typo_lines_restored={}/{} clean_line_fixes={} clean_line_words={} clean_line_false/1k={rate}",
            self.fixes, self.restored, self.typo_lines, self.clean_fixes, self.clean_words);
        println!(
            "  last word restored={}/{}",
            self.last_restored, self.last_errors
        );
        if self.return_decodes > 0 {
            println!(
                "  Return scoring: decodes={} tokens={} llm_us={:.0}",
                self.return_decodes, self.return_tokens, self.return_llm_seconds * 1e6
            );
        }
        if self.late + self.unreachable > 0 {
            println!(
                "  stage two: fixes={} out_of_reach={}",
                self.late, self.unreachable
            );
        }
        if let Some(limit) = budget {
            println!(
                "  helper budget: {}ms timeouts={} dropped_fixes={}",
                limit.as_millis(),
                self.timeouts,
                self.dropped
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_allow_notes_and_preserve_trailing_spaces() {
        assert_eq!(parse_row("a \tb\tnote"), Some(("a ", "b")));
        assert_eq!(parse_row("a\tb"), Some(("a", "b")));
        for malformed in ["no gold", "a\t", "\tb", "a\tb\tc\td"] {
            assert_eq!(parse_row(malformed), None);
        }
    }

    #[test]
    fn last_word_counts_exact_endings_independently_of_earlier_edits() {
        let mut audit = Audit::default();
        audit.add("teh wrold? ", "the world?", "teh world?", 1);
        audit.add("try agian!", "try again!", "try again", 1);
        audit.add("no change", "no change", "no change", 0);
        assert_eq!((audit.last_restored, audit.last_errors), (1, 2));
    }

    #[test]
    fn only_actual_spaces_trigger_boundaries_before_return() {
        assert_eq!(
            commands("It's  spät!"),
            ["R\t1", "P\t1\t1\tIt's", "B\t1", "P\t1\t2\tspät!"]
        );
        assert_eq!(commands("hi "), ["R\t1", "P\t1\t1\thi", "B\t1"]);
    }

    #[test]
    fn stable_ids_survive_adjacent_merge_and_split() {
        let replies = "S\t1\t2\t3\the llo\thello\t1.0\nS\t1\t4\t4\ttothe\tto the\t1.0\n";
        assert_eq!(
            apply_replies("say he llo tothe team", replies),
            ("say hello to the team".into(), 2)
        );
    }

    #[test]
    fn late_merge_after_a_split_preserves_original_ids() {
        let replies = "S\t1\t4\t4\ttothe\tto the\t1.0\nS\t1\t2\t3\the llo\thello\t1.0\n";
        assert_eq!(
            apply_replies("say he llo tothe team", replies),
            ("say hello to the team".into(), 2)
        );
    }

    #[test]
    #[should_panic(expected = "invalid ids")]
    fn overlapping_fixes_are_rejected() {
        apply_replies("a b", "S\t1\t1\t2\ta b\tab\t1.0\nS\t1\t2\t2\tb\tc\t1.0\n");
    }

    #[test]
    fn deadline_is_exclusive_and_keeps_pre_return_replies() {
        let mut a = Audit::default();
        let before = "S\t1\t1\t1\tfürs\tfür\t1.0\n";
        let all = format!("{before}S\t1\t2\t2\tab\tba\t1.0\nS\t1\t3\t3\tcd\tdc\t1.0\n");
        let budget = Some(Duration::from_millis(150));
        assert_eq!(
            a.accept(&all, before.len(), Duration::from_millis(149), budget),
            all
        );
        assert_eq!(
            a.accept(&all, before.len(), Duration::from_millis(150), budget),
            before
        );
        assert_eq!(
            a.accept(&all, before.len(), Duration::from_millis(200), None),
            all
        );
        assert_eq!((a.timeouts, a.dropped), (1, 2));
    }

    #[test]
    fn adjacent_clean_fixes_count_twice_and_moved_space_counts_once() {
        let mut a = Audit::default();
        a.add("hi  Jo", "hi Jo", "hey Joe", 2);
        a.add("I ca nsee", "I can see", "I can see", 1);
        a.add("it wo rks", "it works", "it wo rks", 0);
        assert_eq!((a.clean_fixes, a.clean_words, a.fixes), (2, 2, 3));
        assert_eq!((a.restored, a.typo_lines), (1, 2));
    }
}
