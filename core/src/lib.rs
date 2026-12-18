//! Trailtype core: the decoder that turns noisy keystrokes into the text the
//! user meant. Pure computation: it reads one model file and does no other
//! I/O, and it contains no networking code at all.
//!
//! The Python prototype in `proto/` is the reference; `tests/golden.rs`
//! checks that this port produces the same output on the same input.

pub mod channel;
pub mod decoder;
pub mod ffi;
pub mod keyboard;
pub mod model;

pub use channel::{Channel, ChannelParams};
pub use decoder::{detok, Config, ContextScorer, Decision, Decoder, Fix, FixKind, Session, WordCheck};
pub use keyboard::{Keyboard, Layout};
pub use model::{tokenize, Model};
