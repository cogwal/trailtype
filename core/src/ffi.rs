#![allow(clippy::missing_safety_doc)] // see the # Safety section on tt_model_load
//! C ABI for the platform shells (Swift on macOS, Win32 on Windows).
//! See `include/trailtype.h`. All strings are UTF-8, NUL-terminated.
//! Pointers returned by `tt_session_fix` stay valid until the next call that
//! mutates the session.

use std::ffi::{c_char, c_int, CStr, CString};
use std::path::Path;

use crate::{Channel, ChannelParams, Config, Decoder, Fix, Keyboard, Layout, Model, Session};

pub struct TtModel(Model);

pub struct TtSession {
    // The decoder borrows the model; the model must outlive the session
    // (documented in the header). We keep a raw pointer to tie lifetimes manually.
    model: *const Model,
    channel_layout: Layout,
    cfg: Config,
    personal: std::collections::HashSet<String>,
    blocked: std::collections::HashSet<(String, String)>,
    session: Session,
    last: Vec<(Fix, CString, CString)>,
    history: Vec<Fix>,
}

#[repr(C)]
pub struct TtFix {
    /// How many tokens after the fixed one have been pushed (0 = last pushed).
    pub tokens_back: u32,
    pub typed: *const c_char,
    pub fixed: *const c_char,
    pub posterior: f64,
}

unsafe fn cstr<'a>(p: *const c_char) -> Option<&'a str> {
    if p.is_null() {
        return None;
    }
    CStr::from_ptr(p).to_str().ok()
}

impl TtSession {
    fn with_decoder<R>(&mut self, f: impl FnOnce(&mut Decoder, &mut Session) -> R) -> R {
        // SAFETY: the header requires the model to outlive every session.
        let model = unsafe { &*self.model };
        let mut dec = Decoder::new(
            model,
            Channel::new(Keyboard::new(self.channel_layout), ChannelParams::default()),
            self.cfg.clone(),
        );
        dec.personal = std::mem::take(&mut self.personal);
        dec.blocked = std::mem::take(&mut self.blocked);
        let r = f(&mut dec, &mut self.session);
        self.personal = std::mem::take(&mut dec.personal);
        self.blocked = std::mem::take(&mut dec.blocked);
        r
    }
}

/// Load a model file. Returns NULL on failure.
///
/// # Safety
/// `path` must be NULL or a valid NUL-terminated string. All `tt_*` functions
/// take pointers previously returned by this API (or NULL), per `trailtype.h`.
#[no_mangle]
pub unsafe extern "C" fn tt_model_load(path: *const c_char) -> *mut TtModel {
    let Some(p) = cstr(path) else {
        return std::ptr::null_mut();
    };
    match Model::load(Path::new(p)) {
        Ok(m) => Box::into_raw(Box::new(TtModel(m))),
        Err(_) => std::ptr::null_mut(),
    }
}

#[no_mangle]
pub unsafe extern "C" fn tt_model_free(m: *mut TtModel) {
    if !m.is_null() {
        drop(Box::from_raw(m));
    }
}

/// New session for one text field. layout: "us", "us-intl" or "de".
#[no_mangle]
pub unsafe extern "C" fn tt_session_new(
    m: *const TtModel,
    layout: *const c_char,
) -> *mut TtSession {
    if m.is_null() {
        return std::ptr::null_mut();
    }
    let Some(layout) = cstr(layout).and_then(Layout::parse) else {
        return std::ptr::null_mut();
    };
    Box::into_raw(Box::new(TtSession {
        model: &(*m).0,
        channel_layout: layout,
        cfg: Config::default(),
        personal: Default::default(),
        blocked: Default::default(),
        session: Session::new(),
        last: Vec::new(),
        history: Vec::new(),
    }))
}

#[no_mangle]
pub unsafe extern "C" fn tt_session_free(s: *mut TtSession) {
    if !s.is_null() {
        drop(Box::from_raw(s));
    }
}

/// The caret moved or focus changed: forget the context.
#[no_mangle]
pub unsafe extern "C" fn tt_session_reset(s: *mut TtSession) {
    if let Some(s) = s.as_mut() {
        s.session.reset();
        s.last.clear();
    }
}

fn store(s: &mut TtSession, fixes: Vec<Fix>) -> c_int {
    s.last.clear();
    for f in fixes {
        let t = CString::new(f.typed.clone()).unwrap_or_default();
        let x = CString::new(f.fixed.clone()).unwrap_or_default();
        s.history.push(f.clone());
        s.last.push((f, t, x));
    }
    s.last.len() as c_int
}

/// Push one finished token (word or punctuation). Returns the number of fixes
/// ready to apply now (read them with tt_session_fix), or -1 on bad input.
#[no_mangle]
pub unsafe extern "C" fn tt_session_push(s: *mut TtSession, token: *const c_char) -> c_int {
    let (Some(s), Some(tok)) = (s.as_mut(), cstr(token)) else {
        return -1;
    };
    let tok = tok.to_string();
    let fixes = s.with_decoder(|d, sess| sess.push(d, &tok));
    store(s, fixes)
}

/// The line ended (Return): decide every word not yet decided, with the
/// context typed so far. Returns the number of fixes like tt_session_push.
#[no_mangle]
pub unsafe extern "C" fn tt_session_finish(s: *mut TtSession) -> c_int {
    let Some(s) = s.as_mut() else {
        return -1;
    };
    let fixes = s.with_decoder(|d, sess| sess.finish(d));
    store(s, fixes)
}

/// Fix `i` (0-based) from the last tt_session_push. Returns 0 on success.
#[no_mangle]
pub unsafe extern "C" fn tt_session_fix(s: *const TtSession, i: c_int, out: *mut TtFix) -> c_int {
    let (Some(s), Some(out)) = (s.as_ref(), out.as_mut()) else {
        return -1;
    };
    let Some((f, t, x)) = s.last.get(i as usize) else {
        return -1;
    };
    let n = s.session.out.len();
    out.tokens_back = (n - 1 - f.index) as u32;
    out.typed = t.as_ptr();
    out.fixed = x.as_ptr();
    out.posterior = f.posterior;
    0
}

/// The user pressed undo on the most recent fix: never make it again.
#[no_mangle]
pub unsafe extern "C" fn tt_session_undo_last(s: *mut TtSession) -> c_int {
    let Some(s) = s.as_mut() else { return -1 };
    let Some(f) = s.history.pop() else { return 1 };
    s.with_decoder(|d, _| d.undo(&f));
    if f.index < s.session.out.len() {
        s.session.out[f.index] = f.typed.clone();
    }
    0
}

/// Restore a learned undo (from the user's local store) at startup:
/// `typed` will never again be changed into `fixed`, and `typed` is treated
/// as a personal word. Returns 0 on success.
#[no_mangle]
pub unsafe extern "C" fn tt_session_learn_undo(s: *mut TtSession, typed: *const c_char, fixed: *const c_char) -> c_int {
    let (Some(s), Some(t), Some(f)) = (s.as_mut(), cstr(typed), cstr(fixed)) else { return -1 };
    let (t, f) = (crate::model::lower(t), crate::model::lower(f));
    s.blocked.insert((t.clone(), f));
    s.personal.insert(t);
    0
}
