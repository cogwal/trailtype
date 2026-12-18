//! tt-bench MODEL [TEXT...]: load the model, decode TEXT (or a built-in
//! sentence), print the result and per-token latency.
use std::path::Path;
use std::time::Instant;

use trailtype_core::{tokenize, Channel, ChannelParams, Config, Decoder, Keyboard, Layout, Model};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let Some(path) = args.get(1) else {
        eprintln!("usage: tt-bench MODEL [TEXT...]");
        std::process::exit(2);
    };
    let t0 = Instant::now();
    let model = Model::load(Path::new(path)).unwrap_or_else(|e| {
        eprintln!("{e}");
        std::process::exit(1)
    });
    println!("model loaded in {:.2?}", t0.elapsed());
    let text = if args.len() > 2 {
        args[2..].join(" ")
    } else {
        "I will send teh report tomorrow adn call you . Ich habe das nciht gesehen . Het kidn is ziek .".to_string()
    };
    let dec = Decoder::new(
        &model,
        Channel::new(Keyboard::new(Layout::UsIntl), ChannelParams::default()),
        Config::default(),
    );
    let toks = tokenize(&text);
    let t1 = Instant::now();
    let (out, fixes) = dec.run(&toks);
    let dt = t1.elapsed();
    println!("typed : {}", toks.join(" "));
    println!("result: {}", out.join(" "));
    for f in &fixes {
        println!("  {:?} -> {:?}  p={:.4}", f.typed, f.fixed, f.posterior);
    }
    println!(
        "{:.3} ms/token over {} tokens",
        dt.as_secs_f64() * 1e3 / toks.len() as f64,
        toks.len()
    );
}
