//! Physical keyboard geometry (port of `proto/trailtype/keyboard.py`).
//!
//! Key positions in key-width units with the usual row stagger. The channel
//! model uses distances to judge how plausible a slip onto another key is.

use std::collections::HashMap;

/// Base letter a user types when skipping the diacritic (ü -> u).
pub fn diacritic_base(c: char) -> Option<char> {
    Some(match c {
        'ä' => 'a',
        'ö' => 'o',
        'ü' => 'u',
        'ß' => 's',
        'é' => 'e',
        'è' => 'e',
        'ë' => 'e',
        'ï' => 'i',
        'á' => 'a',
        'ó' => 'o',
        'ú' => 'u',
        _ => return None,
    })
}

/// True if `c` is one of the diacritic_base values.
pub fn is_diacritic_base_value(c: char) -> bool {
    matches!(c, 'a' | 'o' | 'u' | 's' | 'e' | 'i')
}

/// US International dead-key slip: typed umlaut where the bare vowel was meant
/// (`"and` -> `änd`). typed -> intended.
pub fn dead_key_slip(typed: char) -> Option<char> {
    Some(match typed {
        'ä' => 'a',
        'ë' => 'e',
        'ï' => 'i',
        'ö' => 'o',
        'ü' => 'u',
        'ÿ' => 'y',
        _ => return None,
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layout {
    Us,
    UsIntl,
    De,
}

impl Layout {
    pub fn parse(s: &str) -> Option<Layout> {
        match s {
            "us" => Some(Layout::Us),
            "us-intl" => Some(Layout::UsIntl),
            "de" => Some(Layout::De),
            _ => None,
        }
    }

    fn rows(self) -> &'static [(&'static str, f64)] {
        match self {
            Layout::Us | Layout::UsIntl => &[
                ("1234567890-=", 0.0),
                ("qwertyuiop[]", 0.5),
                ("asdfghjkl;'", 0.75),
                ("zxcvbnm,./", 1.25),
            ],
            Layout::De => &[
                ("1234567890ß´", 0.0),
                ("qwertzuiopü+", 0.5),
                ("asdfghjklöä#", 0.75),
                ("<yxcvbnm,.-", 0.25),
            ],
        }
    }
}

pub struct Keyboard {
    pub layout: Layout,
    pub dead_keys: bool,
    pos: HashMap<char, (f64, f64)>,
}

impl Keyboard {
    pub fn new(layout: Layout) -> Keyboard {
        let mut pos = HashMap::new();
        for (row, (keys, offset)) in layout.rows().iter().enumerate() {
            for (col, ch) in keys.chars().enumerate() {
                pos.insert(ch, (col as f64 + offset, row as f64));
            }
        }
        Keyboard {
            layout,
            dead_keys: layout == Layout::UsIntl,
            pos,
        }
    }

    pub fn has_key(&self, c: char) -> bool {
        self.pos.contains_key(&c)
    }

    pub fn distance(&self, a: char, b: char) -> f64 {
        let a = if self.pos.contains_key(&a) {
            a
        } else {
            diacritic_base(a).unwrap_or(a)
        };
        let b = if self.pos.contains_key(&b) {
            b
        } else {
            diacritic_base(b).unwrap_or(b)
        };
        match (self.pos.get(&a), self.pos.get(&b)) {
            (Some(pa), Some(pb)) => (pa.0 - pb.0).hypot(pa.1 - pb.1),
            _ => 99.0,
        }
    }

    pub fn adjacent(&self, a: char, b: char) -> bool {
        let d = self.distance(a, b);
        d > 0.0 && d < 1.3
    }

    pub fn same_hand(&self, a: char, b: char) -> bool {
        match (self.pos.get(&a), self.pos.get(&b)) {
            (Some(pa), Some(pb)) => (pa.0 - pa.1 * 0.5 < 5.0) == (pb.0 - pb.1 * 0.5 < 5.0),
            _ => false,
        }
    }
}
