//! Offline driver: one sentence per line on stdin (text before a TAB), the
//! corrected sentence and its fixes on stdout, then a per-stage timing table
//! on stderr. Each sentence is fed word by word like live typing (Session
//! push, then finish), so the timings match the helper's.
//!
//!   tt-engine --model model.ttlm [--dicts DIR] [--llm model.gguf] [--gpu 99] [--real] [--trace out.jsonl] < lines.txt

use std::cell::RefCell;
use std::io::{BufRead, BufWriter, Write};
use std::path::PathBuf;
use std::time::Instant;

use trailtype_core::{
    detok, tokenize, Channel, ChannelParams, Config, Decoder, Keyboard, Layout, Model, Session,
};
use trailtype_engine::bench::Bench;
use trailtype_engine::{Dicts, LlamaWeights};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let get = |k: &str| {
        args.iter()
            .position(|a| a == k)
            .and_then(|i| args.get(i + 1))
            .cloned()
    };
    let model_path = PathBuf::from(get("--model").unwrap_or_else(|| "data/model.ttlm".into()));
    let t0 = Instant::now();
    let model = Model::load(&model_path).expect("model");
    eprintln!(
        "word-pair model loaded in {:.2}s",
        t0.elapsed().as_secs_f64()
    );
    let cfg = Config {
        real_word_pass: args.iter().any(|a| a == "--real"),
        ..Config::default()
    };
    // Drop the decoder and context before their backing resources.
    let dictionaries;
    let weights;
    let scorer;
    let mut dec = Decoder::new(
        &model,
        Channel::new(Keyboard::new(Layout::UsIntl), ChannelParams::default()),
        cfg,
    );
    dec.trace = Some(RefCell::new(Vec::new()));
    let mut dicts = None;
    if let Some(d) = get("--dicts") {
        let t0 = Instant::now();
        dictionaries = Dicts::load(&PathBuf::from(d)).expect("dicts");
        let dl = &dictionaries;
        eprintln!("dictionaries loaded in {:.2}s", t0.elapsed().as_secs_f64());
        dec.dict = Some(Box::new(dl));
        dicts = Some(dl);
    }
    let mut llm = None;
    if let Some(m) = get("--llm") {
        let gpu = get("--gpu").and_then(|g| g.parse().ok()).unwrap_or(0);
        let threads = get("--threads").and_then(|g| g.parse().ok());
        let t0 = Instant::now();
        weights = LlamaWeights::load(&PathBuf::from(m), gpu).expect("llm");
        scorer = weights.scorer(threads).expect("context");
        let sc = &scorer;
        eprintln!("llm loaded in {:.2}s", t0.elapsed().as_secs_f64());
        dec.scorer = Some(Box::new(sc));
        llm = Some(sc);
    }
    let mut log: Option<Box<dyn Write>> = get("--trace").map(|p| {
        Box::new(BufWriter::new(std::fs::File::create(p).expect("trace"))) as Box<dyn Write>
    });
    let mut bench = Bench::default();
    for line in std::io::stdin().lock().lines() {
        let line = line.unwrap();
        let typed = line.split('\t').next().unwrap_or("").to_string();
        if typed.trim().is_empty() || typed.starts_with('#') {
            continue;
        }
        let toks = tokenize(&typed);
        let mut sess = Session::new();
        let mut fixes = Vec::new();
        let ts = Instant::now();
        for t in &toks {
            let tp = Instant::now();
            fixes.extend(sess.push(&dec, t));
            bench.record("push one word (all work)", tp.elapsed().as_micros() as u64);
            bench.drain(
                dec.trace.as_ref(),
                dicts,
                llm,
                "P",
                log.as_mut().map(|l| l.as_mut() as &mut dyn Write),
            );
        }
        let tf = Instant::now();
        fixes.extend(sess.finish(&dec));
        bench.record(
            "finish line (Return, all work)",
            tf.elapsed().as_micros() as u64,
        );
        bench.drain(
            dec.trace.as_ref(),
            dicts,
            llm,
            "F",
            log.as_mut().map(|l| l.as_mut() as &mut dyn Write),
        );
        let ms = ts.elapsed().as_secs_f64() * 1e3;
        let fx: Vec<String> = fixes
            .iter()
            .map(|f| format!("{}->{} {:.3}", f.typed, f.fixed, f.posterior))
            .collect();
        println!("{}\t[{}]\t{:.0} ms", detok(&sess.out), fx.join(", "), ms);
    }
    if let Some(mut l) = log {
        let _ = l.flush();
    }
    eprint!("{}", bench.report());
}
