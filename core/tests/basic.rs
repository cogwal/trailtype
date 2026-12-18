//! Fast unit tests that need no model file.
use trailtype_core::model::{is_word, tokenize};
use trailtype_core::{Channel, ChannelParams, Keyboard, Layout};

fn chars(s: &str) -> Vec<char> {
    s.chars().collect()
}

#[test]
fn tokenizer_matches_python_rules() {
    assert_eq!(
        tokenize("It's teh cat, ok?"),
        vec!["It's", "teh", "cat", ",", "ok", "?"]
    );
    assert_eq!(tokenize("über Straße"), vec!["über", "Straße"]);
}

#[test]
fn word_shape() {
    assert!(is_word("Straße"));
    assert!(is_word("don't"));
    assert!(!is_word("abc123"));
    assert!(!is_word("<unk>"));
}

#[test]
fn channel_prefers_plausible_slips() {
    let ch = Channel::new(Keyboard::new(Layout::UsIntl), ChannelParams::default());
    let adj = ch.logp(&chars("tge"), &chars("the")); // g next to h
    let far = ch.logp(&chars("tpe"), &chars("the"));
    let swap = ch.logp(&chars("teh"), &chars("the"));
    assert!(adj > far);
    assert!(swap > far);
    // dead-key slip on US International: "and typed as änd
    let dead = ch.logp(&chars("änd"), &chars("and"));
    assert!(dead > far, "{dead} vs {far}");
}
