//! Speed/quality probe of Hunspell suggestions (spellbook) for missed typos.
use std::time::Instant;
fn main() {
    let dir = std::env::args().nth(1).expect("dicts dir");
    let load = |f: &str| {
        let aff = std::fs::read(format!("{dir}/{f}.aff")).unwrap();
        let dic = std::fs::read(format!("{dir}/{f}.dic")).unwrap();
        let l1 = f.starts_with("de");
        let t = |b: Vec<u8>| {
            if l1 {
                b.iter().map(|&c| c as char).collect::<String>()
            } else {
                String::from_utf8(b).unwrap()
            }
        };
        spellbook::Dictionary::new(&t(aff), &t(dic)).unwrap()
    };
    let en = load("en_US");
    let de = load("de_DE_frami");
    for (w, d) in [
        ("qesrions", &en),
        ("tommorow", &en),
        ("Ecnter", &en),
        ("Equjty", &en),
        ("Deutshoand", &de),
        ("rechtmäßug", &de),
        ("Landdstraßen", &de),
        ("Maßz", &de),
        ("vordette", &de),
        ("Gehueime", &de),
    ] {
        let t = Instant::now();
        let mut out = Vec::new();
        d.suggest(w, &mut out);
        out.truncate(5);
        println!(
            "{w:<14} {:>8.1} ms  {:?}",
            t.elapsed().as_secs_f64() * 1e3,
            out
        );
    }
}
