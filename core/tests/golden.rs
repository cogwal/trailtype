//! The Rust core must produce the same text as the Python reference decoder.
//! Data: `python -m trailtype.export --model core/data/model.ttlm --golden core/data/golden.tsv`
//! (or set TRAILTYPE_MODEL / TRAILTYPE_GOLDEN). Skipped when the files are absent.

use std::collections::HashMap;
use std::path::PathBuf;
use std::time::Instant;

use trailtype_core::{Channel, ChannelParams, Config, Decoder, Keyboard, Layout, Model, WordCheck};

/// Replays the Hunspell answers the Python reference recorded ('V' lines).
struct Recorded(HashMap<String, bool>);

impl WordCheck for Recorded {
    fn valid(&self, word: &str) -> bool {
        *self
            .0
            .get(word)
            .unwrap_or_else(|| panic!("Rust asked about {word:?}, Python never did"))
    }
}

fn data(var: &str, default: &str) -> PathBuf {
    std::env::var(var)
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(default))
}

#[test]
fn matches_python_reference() {
    check(data("TRAILTYPE_GOLDEN", "data/golden.tsv"));
}

#[test]
fn matches_python_reference_with_dictionaries() {
    check(data("TRAILTYPE_GOLDEN_DICTS", "data/golden-dicts.tsv"));
}

fn check(gp: PathBuf) {
    let mp = data("TRAILTYPE_MODEL", "data/model.ttlm");
    if !mp.exists() || !gp.exists() {
        eprintln!("skipping: {} or {} missing", mp.display(), gp.display());
        return;
    }
    let model = Model::load(&mp).expect("model");
    let text = std::fs::read_to_string(&gp).unwrap();
    let layout = text
        .lines()
        .next()
        .and_then(|l| {
            l.split_whitespace()
                .find_map(|kv| kv.strip_prefix("layout="))
        })
        .and_then(Layout::parse)
        .unwrap_or(Layout::UsIntl);
    let mut dec = Decoder::new(
        &model,
        Channel::new(Keyboard::new(layout), ChannelParams::default()),
        Config::default(),
    );
    let recorded: HashMap<String, bool> = text
        .lines()
        .filter_map(|l| l.strip_prefix("V\t"))
        .filter_map(|r| r.rsplit_once('\t'))
        .map(|(w, v)| (w.to_string(), v == "1"))
        .collect();
    if !recorded.is_empty() {
        dec.dict = Some(Box::new(Recorded(recorded)));
    }
    let (mut cases, mut tokens, mut mismatches) = (0, 0, Vec::new());
    let mut typed: Option<Vec<String>> = None;
    let t0 = Instant::now();
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("T\t") {
            typed = Some(rest.split('\t').map(String::from).collect());
        } else if let Some(rest) = line.strip_prefix("P\t") {
            let t = typed.take().expect("P without T");
            let expected: Vec<String> = rest.split('\t').map(String::from).collect();
            let (out, _) = dec.run(&t);
            cases += 1;
            tokens += t.len();
            for (i, (o, e)) in out.iter().zip(&expected).enumerate() {
                if o != e {
                    mismatches.push(format!(
                        "case {cases} token {i}: typed {:?} python {:?} rust {:?}",
                        t[i], e, o
                    ));
                }
            }
        }
    }
    let dt = t0.elapsed();
    eprintln!(
        "{cases} cases, {tokens} tokens, {:.3} ms/token",
        dt.as_secs_f64() * 1e3 / tokens as f64
    );
    for m in mismatches.iter().take(20) {
        eprintln!("{m}");
    }
    assert!(cases > 0, "no cases");
    assert!(mismatches.is_empty(), "{} mismatches", mismatches.len());
}
