//! The Trailtype helper process. Started by the app with pipes; see `brain.rs`
//! for the protocol. Loads the core model, the dictionaries and (optionally)
//! the LLM, then serves decisions until stdin closes.
//!
//!   trailtype-brain --model model.ttlm [--dicts DIR] [--llm model.gguf] [--gpu 99] [--real]
//!                   [--layout us-intl] [--pause-ms 300] [--trace decisions.jsonl]
//!
//! --span   option C: the span corrector (flag, suggest, constrained LLM
//!          rewrite) instead of the word decoder; needs --dicts and --llm.
//!          Protocol in span_brain.rs. No sentence-level real-word check yet.
//! --staged with --span, for slow CPUs (used on Windows): answer each space or
//!          Return within a time budget (--first-ms 350, --return-ms N) and
//!          finish hard words while the user types on. See span_brain.rs.
//! --rewrite-llm PATH with --line-fix: a separate model for the proposals
//!          (the check keeps --llm).
//! --line-fix with --staged: whole-line proposals. In idle moments the LLM
//!          rewrites the current sentence (at most --llm-window 12 words) and
//!          a second, non-staged scorer checks each changed word. Costs one
//!          more LLM context.
//! --trace  local decision log: one JSON line per decided word (the word, its
//!          best candidate, the reason, timings). Off unless given.
//! On exit, and on the `S` command, a per-stage timing table goes to stderr.

use std::cell::{Cell, RefCell};
use std::collections::VecDeque;
use std::io::{BufRead, BufWriter, Write};
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::mpsc::{Receiver, RecvTimeoutError, TryRecvError};
use std::time::{Duration, Instant};

use trailtype_core::{Channel, ChannelParams, Config, Decoder, Keyboard, Layout, Model};
use trailtype_engine::bench::Bench;
use trailtype_engine::brain::Brain;
use trailtype_engine::span::{SpanChannel, SpanConfig, SpanCorrector, Trie};
use trailtype_engine::span_brain::{LineFix, SpanBrain};
use trailtype_engine::{Dicts, LlamaWeights};

/// Drop-letter rate for span mode, fitted on the Mac evals (2026-12-15):
/// 0.01 beats the core default 0.004 (more right fixes, same false/1k).
const SPAN_P_OMIT: f64 = 0.01;

/// One thread per physical core this process may use, at most eight. Two
/// threads on one core share its vector units. On a hybrid 12-core CPU ten
/// threads were only 10% faster than eight, and eight leave room for the apps.
#[cfg(windows)]
fn default_threads() -> i32 {
    #[link(name = "kernel32")]
    extern "system" {
        fn GetLogicalProcessorInformation(buffer: *mut [u64; 4], length: *mut u32) -> i32;
    }
    let logical = std::thread::available_parallelism().map_or(4, |n| n.get());
    // SYSTEM_LOGICAL_PROCESSOR_INFORMATION is 32 bytes on x64. The second
    // word holds the relationship, and zero means one physical core.
    let mut info = vec![[0u64; 4]; 1024];
    let mut length = (info.len() * 32) as u32;
    let ok = unsafe { GetLogicalProcessorInformation(info.as_mut_ptr(), &mut length) } != 0;
    let count = if ok { length as usize / 32 } else { 0 };
    let cores = info[..count].iter().filter(|i| i[1] as u32 == 0).count();
    let usable = if cores == 0 {
        logical
    } else {
        cores.min(logical)
    };
    usable.clamp(1, 8) as i32
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let get = |k: &str| {
        args.iter()
            .position(|a| a == k)
            .and_then(|i| args.get(i + 1))
            .cloned()
    };
    let die = |m: String| -> ! {
        eprintln!("trailtype-brain: {m}");
        std::process::exit(2)
    };
    let staged = args.iter().any(|a| a == "--span") && args.iter().any(|a| a == "--staged");
    #[cfg(windows)]
    let windows_cpu =
        cfg!(windows) && args.iter().any(|a| a == "--span") && get("--gpu").as_deref() == Some("0");
    let t0 = Instant::now();
    let model_path = PathBuf::from(get("--model").unwrap_or_else(|| die("--model missing".into())));
    let model = Model::load(&model_path).unwrap_or_else(|e| die(format!("model: {e:?}")));
    let layout = get("--layout")
        .and_then(|l| Layout::parse(&l))
        .unwrap_or(Layout::UsIntl);
    let cfg = Config {
        real_word_pass: args.iter().any(|a| a == "--real"),
        ..Config::default()
    };
    // Drop the decoder and context before their backing resources.
    let dictionaries;
    // Declared first: everything below borrows the models.
    let rewrite_weights;
    let weights;
    let scorer;
    let line_scorer;
    let rewriter;
    let mut dec = Decoder::new(
        &model,
        Channel::new(Keyboard::new(layout), ChannelParams::default()),
        cfg,
    );
    dec.trace = Some(RefCell::new(Vec::new()));
    let mut dicts = None;
    if let Some(d) = get("--dicts") {
        dictionaries =
            Dicts::load(&PathBuf::from(d)).unwrap_or_else(|e| die(format!("dicts: {e}")));
        let dl = &dictionaries;
        dec.dict = Some(Box::new(dl));
        dicts = Some(dl);
    }
    let mut llm = None;
    let mut loaded: Option<&LlamaWeights> = None;
    let mut threads = None;
    if let Some(m) = get("--llm") {
        let gpu = get("--gpu").and_then(|g| g.parse().ok()).unwrap_or(99);
        weights =
            LlamaWeights::load(&PathBuf::from(m), gpu).unwrap_or_else(|e| die(format!("llm: {e}")));
        threads = get("--threads")
            .map(|v| v.parse().expect("--threads N"))
            .or_else(|| {
                #[cfg(windows)]
                let threads = windows_cpu.then(default_threads);
                #[cfg(not(windows))]
                let threads = None;
                threads
            });
        let batch = get("--threads-batch").map(|v| v.parse().expect("--threads-batch N"));
        scorer = if staged {
            weights.staged_scorer(threads)
        } else {
            weights.scorer_with_batch(threads, batch)
        }
        .unwrap_or_else(|e| die(format!("context: {e}")));
        loaded = Some(&weights);
        let sc = &scorer;
        dec.scorer = Some(Box::new(sc));
        llm = Some(sc);
    }
    let mut log: Option<Box<dyn Write>> = get("--trace").map(|p| {
        let mut options = std::fs::OpenOptions::new();
        // An explicitly enabled trace contains typing. Create it owner-only.
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        let f = options
            .create(true)
            .append(true)
            .open(&p)
            .unwrap_or_else(|e| die(format!("trace: {e}")));
        Box::new(BufWriter::new(f)) as Box<dyn Write>
    });
    if args.iter().any(|a| a == "--span") {
        let (Some(dl), Some(sc)) = (dicts, llm) else {
            die("--span needs --dicts and --llm".into())
        };
        let trie = &Trie::build(sc);
        let left_words = get("--left-words")
            .and_then(|t| t.parse().ok())
            .unwrap_or(SpanConfig::default().left_words);
        let make = |llm, staged| SpanCorrector {
            model: &model,
            chan: SpanChannel {
                ch: Channel::new(
                    Keyboard::new(layout),
                    ChannelParams {
                        p_omit: get("--p-omit")
                            .and_then(|t| t.parse().ok())
                            .unwrap_or(SPAN_P_OMIT),
                        ..ChannelParams::default()
                    },
                ),
            },
            dicts: dl,
            llm,
            trie,
            cfg: SpanConfig {
                prepare: args.iter().any(|a| a == "--prepare"),
                staged,
                trace_text: log.is_some(),
                left_words,
                ..SpanConfig::default()
            },
            bench: RefCell::new(Bench::default()),
            counts: RefCell::new(Default::default()),
            debug: false,
            trace: RefCell::new(Vec::new()),
            cur_lang: Default::default(),
            stage: Default::default(),
        };
        let corrector = make(sc, staged);
        let line_fix = if staged && args.iter().any(|a| a == "--line-fix") {
            let w = loaded.unwrap();
            rewrite_weights = get("--rewrite-llm").map(|p| {
                let gpu = get("--gpu").and_then(|g| g.parse().ok()).unwrap_or(99);
                LlamaWeights::load(&PathBuf::from(p), gpu)
                    .unwrap_or_else(|e| die(format!("--rewrite-llm: {e}")))
            });
            rewriter = rewrite_weights
                .as_ref()
                .unwrap_or(w)
                .rewriter(threads)
                .unwrap_or_else(|e| die(format!("rewriter: {e}")));
            line_scorer = w
                .abortable_scorer(threads, &trailtype_engine::LINE_ABORT)
                .unwrap_or_else(|e| die(format!("line scorer: {e}")));
            let mut lf = LineFix::new(&rewriter, make(&line_scorer, false));
            if let Some(n) = get("--llm-window").and_then(|v| v.parse().ok()) {
                lf.window = n;
            }
            Some(lf)
        } else {
            None
        };
        eprintln!(
            "trailtype-brain: span mode, {} threads, ready in {:.2}s",
            threads.map_or("default".into(), |n: i32| n.to_string()),
            t0.elapsed().as_secs_f64()
        );
        let mut brain = SpanBrain::new(corrector);
        brain.line_fix = line_fix;
        let ms = |k: &str| {
            get(k)
                .map(|v| Duration::from_millis(v.parse().unwrap_or_else(|_| die(format!("{k} N")))))
        };
        if let Some(time) = ms("--first-ms") {
            brain.staged.first = time;
        }
        brain.staged.flush = ms("--return-ms");
        return serve_span(brain, log);
    }
    eprintln!(
        "trailtype-brain: ready in {:.2}s",
        t0.elapsed().as_secs_f64()
    );
    let mut brain = Brain::new(dec);
    let mut bench = Bench::default();
    let stdout = std::io::stdout();
    let mut out = BufWriter::new(stdout.lock());

    // Run one command or idle step, then account its time and decisions.
    macro_rules! timed {
        ($stage:expr, $cmd:expr, $body:expr) => {{
            let t = Instant::now();
            let r = $body;
            bench.record($stage, t.elapsed().as_micros() as u64);
            bench.drain(
                brain.dec.trace.as_ref(),
                dicts,
                llm,
                $cmd,
                log.as_mut().map(|l| l.as_mut() as &mut dyn Write),
            );
            if let Some(l) = log.as_mut() {
                let _ = l.flush();
            }
            r
        }};
    }

    // Lines arrive on their own thread so the sentence-level check can run in
    // the pauses between them and stop as soon as the user types again.
    let rx = read_lines();
    let pause = std::time::Duration::from_millis(
        get("--pause-ms")
            .and_then(|p| p.parse().ok())
            .unwrap_or(300),
    );
    let mut idle_work = false;
    'serve: loop {
        let next = if idle_work {
            rx.recv_timeout(pause)
        } else {
            rx.recv().map_err(|_| RecvTimeoutError::Disconnected)
        };
        let mut line = match next {
            Ok(l) => Some(l),
            Err(RecvTimeoutError::Disconnected) => break,
            Err(RecvTimeoutError::Timeout) => None,
        };
        loop {
            if let Some(l) = line.take() {
                if l == "S" {
                    eprint!("{}", bench.report());
                    continue 'serve;
                }
                let (stage, cmd) = match l.as_bytes().first() {
                    Some(b'P') => ("brain command P (finished word)", "P"),
                    Some(b'F') => ("brain command F (Return)", "F"),
                    _ => ("brain command other", "other"),
                };
                if timed!(stage, cmd, brain.handle(&l, &mut out)).is_err() {
                    break 'serve; // app went away
                }
                idle_work = true;
                continue 'serve;
            }
            // A pause: check words one at a time until there is input again.
            match timed!(
                "brain idle step (real-word check)",
                "idle",
                brain.idle_step(&mut out)
            ) {
                Ok(true) => {}
                Ok(false) => {
                    idle_work = false;
                    continue 'serve;
                }
                Err(_) => break 'serve,
            }
            match rx.try_recv() {
                Ok(l) => line = Some(l),
                Err(std::sync::mpsc::TryRecvError::Empty) => {}
                Err(std::sync::mpsc::TryRecvError::Disconnected) => break 'serve,
            }
        }
    }
    eprint!("{}", bench.report());
    drop(out); // flushes and releases stdout
    if let Some(mut l) = log {
        let _ = l.flush();
    }
}

/// Lines from the app, read on their own thread.
fn read_lines() -> Receiver<String> {
    let (tx, rx) = std::sync::mpsc::channel::<String>();
    std::thread::spawn(move || {
        for line in std::io::stdin().lock().lines() {
            let Ok(line) = line else { break };
            // Return or a new context waits: stop a running line pass
            // mid-decode. Other input stops it at the next decode, so a
            // nearly finished pass is not thrown away at every word.
            let urgent = line.starts_with("F\t") || line.starts_with("R\t");
            if tx.send(line).is_err() {
                break;
            }
            if urgent {
                trailtype_engine::LINE_ABORT.raise();
            }
        }
        trailtype_engine::LINE_ABORT.raise();
    });
    rx
}

/// Input that has arrived but is not handled yet.
struct Inbox {
    rx: Receiver<String>,
    lines: RefCell<VecDeque<String>>,
    closed: Cell<bool>,
}

impl Inbox {
    fn poll(&self) {
        loop {
            match self.rx.try_recv() {
                Ok(l) => self.lines.borrow_mut().push_back(l),
                Err(TryRecvError::Empty) => return,
                Err(TryRecvError::Disconnected) => return self.closed.set(true),
            }
        }
    }
    /// Something to handle, or the app is gone.
    fn waiting(&self) -> bool {
        self.poll();
        self.closed.get() || !self.lines.borrow().is_empty()
    }
    /// A new context is waiting: nobody needs the current decision.
    fn outdated(&self) -> bool {
        self.poll();
        self.closed.get() || self.lines.borrow().iter().any(|l| l.starts_with("R\t"))
    }
    fn returning(&self, gen: u64) -> bool {
        self.poll();
        self.lines.borrow().iter().any(|l| {
            l.strip_prefix("F\t")
                .and_then(|f| f.split('\t').next()?.parse().ok())
                == Some(gen)
        })
    }
    /// The next line. None: the app is gone.
    fn next(&self) -> Option<String> {
        let line = self.lines.borrow_mut().pop_front();
        line.or_else(|| self.rx.recv().ok())
    }
}

/// Stopwatch.GetTimestamp and QPC share one machine-wide monotonic clock.
/// Plain two-field F (Preview, Mac, older clients) has no sender timestamp.
#[cfg(windows)]
fn key_age(line: &str) -> Duration {
    #[link(name = "kernel32")]
    extern "system" {
        fn QueryPerformanceCounter(value: *mut i64) -> i32;
        fn QueryPerformanceFrequency(value: *mut i64) -> i32;
    }
    let Some(key) = line.split('\t').nth(2).and_then(|v| v.parse::<i64>().ok()) else {
        return Duration::ZERO;
    };
    let (mut now, mut freq) = (0, 0);
    // SAFETY: both calls write a LARGE_INTEGER to a valid 64-bit slot.
    unsafe {
        QueryPerformanceFrequency(&mut freq);
        QueryPerformanceCounter(&mut now);
    }
    if key <= 0 || freq <= 0 || key > now {
        return Duration::MAX;
    }
    Duration::from_secs_f64((now - key) as f64 / freq as f64)
}

/// Span mode: one line at a time. Without input, staged mode works ahead.
/// Times per command plus the corrector's own stages go to stderr on `S` and
/// on exit.
fn serve_span(mut brain: SpanBrain, mut log: Option<Box<dyn Write>>) {
    let inbox = Rc::new(Inbox {
        rx: read_lines(),
        lines: RefCell::default(),
        closed: Cell::new(false),
    });
    let (a, b) = (inbox.clone(), inbox.clone());
    brain.staged.waiting = Rc::new(move || a.waiting());
    brain.staged.outdated = Rc::new(move || b.outdated());
    let c = inbox.clone();
    brain.staged.returning = Rc::new(move |gen| c.returning(gen));
    let mut bench = Bench::default();
    let stdout = std::io::stdout();
    let mut out = BufWriter::new(stdout.lock());
    let report = |bench: &Bench, brain: &SpanBrain| {
        let mut counts: Vec<String> = brain
            .sc
            .counts
            .borrow()
            .iter()
            .map(|(k, v)| format!("{k}={v}"))
            .collect();
        counts.sort();
        eprintln!(
            "{}{}counts: {}",
            bench.report(),
            brain.sc.bench.borrow().report(),
            counts.join(", ")
        );
    };
    let mut more = false;
    loop {
        let mut stage = "brain: one step ahead";
        let t = Instant::now();
        let r = if more && !inbox.waiting() {
            brain.background(&mut out).map(|left| more = left)
        } else {
            let Some(l) = inbox.next() else { break };
            if l == "S" {
                report(&bench, &brain);
                continue;
            }
            stage = match l.as_bytes().first() {
                Some(b'P') => "brain command P (finished token)",
                Some(b'B') => "brain command B (space: decide)",
                Some(b'F') => "brain command F (Return)",
                _ => "brain command other",
            };
            more = brain.sc.cfg.staged;
            #[cfg(windows)]
            let age = if brain.staged.flush.is_some() && l.starts_with("F\t") {
                key_age(&l)
            } else {
                Duration::ZERO
            };
            #[cfg(not(windows))]
            let age = Duration::ZERO;
            brain.handle_with_age(&l, age, &mut out)
        };
        bench.record(stage, t.elapsed().as_micros() as u64);
        // The legacy decoder drains these per-call samples into its own
        // benchmark. Span mode keeps its own timing aggregates.
        brain.sc.llm.calls.borrow_mut().clear();
        brain.sc.llm.decodes.borrow_mut().clear();
        brain.sc.dicts.lookups.borrow_mut().clear();
        if let Some(l) = log.as_mut() {
            for j in brain.sc.trace.borrow_mut().drain(..) {
                let _ = writeln!(l, "{j}");
            }
            let _ = l.flush();
        }
        if r.is_err() {
            break;
        }
    }
    report(&bench, &brain);
    drop(out);
}
