"""The Trailtype decoder: prediction and correction as one noisy-channel model.

    best = argmax_w  P(typed | w) * P(w | left context) * P(right context | w)

Everything is applied conservatively, following the project rules:
  * the word under the cursor is never touched (the decoder only sees words
    that are finished, i.e. followed by a space or punctuation);
  * word-level fixes (non-words) are decided once `lag` more words are typed
    (lag=1 gives right-context and keeps fixes ~2 words behind the cursor);
  * sentence-level fixes (real-word errors) only run at sentence end, with a
    stricter threshold;
  * a fix is applied only when its posterior beats `tau`; otherwise nothing;
  * undo of a fix adds the typed word to the personal lexicon (never fixed again).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable

from .channel import Channel
from .lm import LANGS, LanguageModel, is_word

SENT_END = {".", "!", "?"}


@dataclass
class DecoderConfig:
    lag: int = 1                 # words after the target before a word-level decision
    tau_word: float = 0.99       # posterior needed for a non-word fix
    tau_real: float = 0.995      # posterior needed for a real-word fix
    min_len: int = 3             # never touch shorter tokens
    trusted_zipf: float = 3.5    # words this frequent are "real": only sentence-level
    oov_mass: float = 0.02       # share of typed words that are legit but unknown to us
    oov_name_boost: float = 200.0 # Capitalized mid-sentence: names are common
    rare_discount: float = 0.5   # rare lexicon words are often typos in web corpora
    suspicious_gap: float = 2.0  # zipf gap to a near neighbour that marks a likely typo
    real_word_pass: bool = False  # off until a stronger LM lands (precision 82% with bigrams)
    lang_stickiness: float = 0.85
    nondict_discount: float = 0.05  # word-list entries that no spelling dictionary knows
    always_trusted_zipf: float = 4.5  # this frequent: real even if no dictionary has it (okay, google)


@dataclass
class Fix:
    index: int
    typed: str
    fixed: str
    posterior: float
    kind: str  # "word" | "real"


@dataclass
class Decoder:
    lm: LanguageModel
    channel: Channel
    cfg: DecoderConfig = field(default_factory=DecoderConfig)
    personal: set[str] = field(default_factory=set)   # never "fix" these
    blocked: set[tuple[str, str]] = field(default_factory=set)  # undone (typed, fixed)
    dict_valid: Callable[[str], bool] | None = None  # spelling dictionaries (Hunspell), optional

    # ---------- helpers ----------
    def _eligible(self, tok: str) -> bool:
        if len(tok) < self.cfg.min_len or not is_word(tok):
            return False
        if any(c.isupper() for c in tok[1:]):          # ACRONYM, camelCase
            return False
        return tok.lower() not in self.personal

    @staticmethod
    def _match_case(src: str, w: str) -> str:
        if src[:1].isupper():
            return w[:1].upper() + w[1:]
        return w

    def _lang_update(self, post: dict[str, float], prev: str, w: str) -> dict[str, float]:
        s = self.cfg.lang_stickiness
        new = {l: post[l] * self.lm.p(w, prev, l) for l in LANGS}
        z = sum(new.values()) or 1.0
        return {l: s * new[l] / z + (1 - s) / len(LANGS) for l in LANGS}

    def _posterior(self, typed: str, prev: str, nxt: str | None,
                   lang: dict[str, float], real_word: bool) -> tuple[str, float]:
        t = typed.lower()
        in_vocab = t in self.lm.vocab
        hyps: dict[str, float] = {}
        # Hypothesis: the user meant exactly what they typed.
        mid_sentence_cap = typed[:1].isupper() and prev not in ("<s>", ".", "!", "?", ":")
        max_edits = 1 if real_word else 2
        for c in self.lm.candidates(t, max_edits):
            if c == t or (t, c) in self.blocked or self._inflection_pair(t, c) or not self._candidate_ok(c):
                continue
            ch = self.channel.logp(t, c)
            if ch < -25:
                continue
            hyps[c] = math.log(max(self.lm.p_mix(c, prev, lang), 1e-30)) + ch
        # Hypothesis: the user meant exactly what they typed.
        l_oov = math.log(self.cfg.oov_mass) + self.lm.logp_oov(t, lang)
        if mid_sentence_cap:
            l_oov += math.log(self.cfg.oov_name_boost)
        l_der = self.lm.derived_logp(t, lang)
        if l_der is not None:
            l_oov = max(l_oov, l_der)
        if in_vocab:
            l_lex = math.log(max(self.lm.p_mix(t, prev, lang), 1e-30))
            if not self._known(t):
                l_lex += math.log(self.cfg.nondict_discount)  # web-list word no dictionary knows ("teh")
            if not real_word and l_der is None:
                # Rare lexicon entries are often typos themselves ("teh"): the
                # more a 1-edit neighbour dominates, the less we trust them.
                z_self = self.lm.max_zipf(t)
                z_near = max((self.lm.max_zipf(c) for c in hyps if self.channel.logp(t, c) > -7), default=0)
                gap = z_near - z_self
                l_lex += math.log(self.cfg.rare_discount)
                if gap > self.cfg.suspicious_gap:
                    l_lex -= (gap - self.cfg.suspicious_gap) * math.log(10)
            l_self = max(l_lex, l_oov)
        else:
            l_self = l_oov
        hyps[t] = l_self + self.channel.logp_exact(t)
        if nxt is not None and is_word(nxt):
            for c in hyps:
                ctx = c if (c in self.lm.vocab) else "<unk>"
                hyps[c] += math.log(max(self.lm.p_mix(nxt, ctx, lang), 1e-30))
        m = max(hyps.values())
        z = sum(math.exp(v - m) for v in hyps.values())
        best = max(hyps, key=hyps.get)
        return best, math.exp(hyps[best] - m) / z

    def _known(self, t: str) -> bool:
        """In the word list, and (if dictionaries are loaded) a real word."""
        return t in self.lm.vocab and (self.dict_valid is None or self.dict_valid(t))

    def _candidate_ok(self, c: str) -> bool:
        # Junk in the web word list ("teh") must never be a fix target.
        return self.dict_valid is None or self.dict_valid(c) or self.lm.max_zipf(c) >= 4.0

    INFLECTIONS = {"e", "n", "en", "s", "es", "er", "em", "t", "d", "de", "te", "st", "'s"}

    def _inflection_pair(self, a: str, b: str) -> bool:
        """a and b differ only by an inflectional ending (treuhänderisch/-e).

        Choosing between those is grammar, not a typing slip: leave it to the
        sentence-level pass and never decide it at word level.
        """
        if len(a) > len(b):
            a, b = b, a
        return len(a) >= 5 and b.startswith(a) and b[len(a):] in self.INFLECTIONS

    # ---------- main API ----------
    def decide(self, tokens: list[str], i: int, lang: dict[str, float],
               sentence_end: bool) -> Fix | None:
        """Decide on token i given finished tokens; returns a Fix or None."""
        tok = tokens[i]
        if not self._eligible(tok):
            return None
        prev_tok = tokens[i - 1] if i > 0 else "<s>"
        if (tok[:1].isupper() and prev_tok not in ("<s>", ".", "!", "?", ":", '"')
                and lang.get("de", 0) < 0.5):
            return None  # mid-sentence Capital outside German: almost always a name
        valid = self.dict_valid(tok) if self.dict_valid is not None else None
        z = self.lm.max_zipf(tok)
        trusted = z >= self.cfg.always_trusted_zipf or (z >= self.cfg.trusted_zipf and valid is not False)
        if valid and not trusted and not (sentence_end and self.cfg.real_word_pass):
            return None  # a real (often compound) word: only the sentence-level pass may touch it
        if trusted and not (sentence_end and self.cfg.real_word_pass):
            return None
        prev = tokens[i - 1] if i > 0 else "<s>"
        nxt = tokens[i + 1] if i + 1 < len(tokens) else None
        best, post = self._posterior(tok, prev, nxt, lang, real_word=trusted)
        tau = self.cfg.tau_real if trusted else self.cfg.tau_word
        if best == tok.lower() or post < tau:
            return None
        return Fix(i, tok, self._match_case(tok, best), post, "real" if trusted else "word")

    def run(self, tokens: list[str]) -> tuple[list[str], list[Fix]]:
        """Simulate typing `tokens` left to right; return the text after fixes.

        The token at position k is 'finished' when token k+1 starts. Word-level
        decisions for token i happen when token i+lag is finished; real-word
        decisions for a sentence happen when its end punctuation is typed.
        """
        out = list(tokens)
        fixes: list[Fix] = []
        lang = {l: 1 / len(LANGS) for l in LANGS}
        sent_start = 0
        decided: set[int] = set()
        for k in range(len(tokens)):
            # token k is now finished
            i = k - self.cfg.lag
            seen = out[: k + 1]  # the decoder never sees text not yet typed
            if i >= sent_start and i not in decided:
                f = self.decide(seen, i, lang, sentence_end=False)
                decided.add(i)
                if f:
                    out[i] = f.fixed
                    fixes.append(f)
                if is_word(out[i]):
                    prev = out[i - 1] if i > 0 else "<s>"
                    lang = self._lang_update(lang, prev, out[i].lower())
            if tokens[k] in SENT_END or k == len(tokens) - 1:
                # flush remaining word-level decisions, then the real-word pass
                for j in range(sent_start, k + 1):
                    if j not in decided:
                        f = self.decide(out[: k + 1], j, lang, sentence_end=False)
                        decided.add(j)
                        if f:
                            out[j] = f.fixed
                            fixes.append(f)
                if self.cfg.real_word_pass:
                    fixed_here = {f.index for f in fixes}
                    for j in range(sent_start, k + 1):
                        if j in fixed_here:
                            continue
                        f = self.decide(out[: k + 1], j, lang, sentence_end=True)
                        if f and f.kind == "real":
                            out[j] = f.fixed
                            fixes.append(f)
                sent_start = k + 1
        return out, fixes

    def undo(self, fix: Fix) -> None:
        """User pressed undo on this fix: learn from it."""
        self.blocked.add((fix.typed.lower(), fix.fixed.lower()))
        self.personal.add(fix.typed.lower())
