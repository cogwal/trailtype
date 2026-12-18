"""D5 option C: flag a span, propose fixes (dictionary, then a constrained LLM
rewrite), score everything with channel + LLM, apply only past the gate.

Works on whitespace chunks of the raw text (not tokens), so it can repair
spaces: "tot ype" -> "to type", "gof or" -> "go for", "dont" -> "don't".

Per finished chunk (lag 1: the chunk before the one just finished):

1. Flag (cheap, no LLM). A chunk is suspicious when its letters are not a
   dictionary word (or a very frequent web word), or it has punctuation
   between letters ("Let;a"). Capitalised words mid-sentence are names: not
   flagged. Unflagged chunks never cost an LLM call here.
2. Suggest. Candidates for the window [i-1, i+1]: noisy-channel word
   candidates, Hunspell suggestions (incl. splits), merging neighbours,
   moving the space between neighbours. All scored by
       log P_channel(typed | H) + log P_llm(H | left) + oov penalties
   and the gate (tau) decides.
3. Rewrite (only when 2 did not pass the gate). The LLM continues the left
   context, constrained token by token to stay a plausible typo of what was
   typed (beam search ranked by LLM + channel). Its proposals join the
   hypotheses from 2, then the same scoring and gate.

    python -m trailtype.span --model ~/models/Qwen3-1.7B-Q8_0.gguf --dicts ~/data/dicts \
        --slips ../eval/fast-typing.tsv
    python -m trailtype.span --model ... --dicts ... --sentences 50 --typo-rate 0.15
"""
from __future__ import annotations

import argparse
import difflib
import math
import random
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .channel import Channel
from .keyboard import Keyboard
from .noise import Noise

LETTERS = "a-zA-ZäöüÄÖÜßéèëïáóúàâêîôûç"
CORE_RE = re.compile(rf"^([^{LETTERS}]*)(.*?)([^{LETTERS}]*)$")
SPACE_NEIGHBOURS = set("cvbnm")
TOKEN_CHARS = set("abcdefghijklmnopqrstuvwxyz0123456789 .,;:!?'’\"-()äöüßéèëïáóúàâêîôûç")


class SpanChannel(Channel):
    """The word channel plus space and punctuation slips."""

    p_space_omit = 0.006     # two words run together ("dont", "inthe")
    p_space_insert = 0.003
    p_space_sub = 0.004      # thumb hits b/n/m instead of space, or the reverse

    def _sub(self, intended: str, typed: str) -> float:
        if intended == " " or typed == " ":
            other = typed if intended == " " else intended
            return self._lp(self.p_space_sub if other in SPACE_NEIGHBOURS else 1e-5)
        return super()._sub(intended, typed)

    def _ins(self, typed: str, prev: str, nxt: str) -> float:
        if typed == " ":
            return self._lp(self.p_space_insert)
        return super()._ins(typed, prev, nxt)

    def _omit(self, intended: str, prev: str) -> float:
        if intended == " ":
            return self._lp(self.p_space_omit)
        return super()._omit(intended, prev)

    # Incremental alignment for the beam: rows over typed prefixes, one per
    # intended (generated) character.
    def start(self, typed: str):
        t = typed.lower()
        row = [0.0]
        for j in range(1, len(t) + 1):
            row.append(row[-1] + self._ins(t[j - 1], "", ""))
        return (t, None, row, "", "")

    def extend(self, state, ch: str):
        t, prev2, prev, c1, c2 = state  # c1 = last intended char, c2 = the one before
        w = ch.lower()
        m = len(t)
        row = [prev[0] + self._omit(w, c1)]
        for j in range(1, m + 1):
            step = self.l_ok if w == t[j - 1] else self._sub(w, t[j - 1])
            best = prev[j - 1] + step
            best = max(best, prev[j] + self._omit(w, c1))
            best = max(best, row[j - 1] + self._ins(t[j - 1], w, ""))
            if prev2 is not None and j > 1 and w == t[j - 2] and c1 == t[j - 1] and w != c1:
                best = max(best, prev2[j - 2] + self._transpose(c1, w))
            row.append(best)
        return (t, prev, row, w, c1)


@dataclass
class SpanConfig:
    tau: float = 0.99
    left_words: int = 40
    oov_penalty: float = math.log(0.02)   # per unknown word in a hypothesis
    always_trusted_zipf: float = 5.0      # this frequent counts as a word without a dictionary
    rare_zipf: float = 2.5                # dictionary words of <= 4 letters rarer than this are suspicious
    suggest: bool = True                  # Hunspell suggestions
    space_moves: bool = True              # merge / move the space between chunks
    rewrite: bool = True                  # constrained LLM rewrite when 2 fails
    beam: int = 10
    per_bucket: int = 2
    expand: int = 40                      # top tokens tried per beam item
    budget_per_char: float = 3.0          # channel log-prob allowed per typed letter
    budget_min: float = 12.0
    max_cands: int = 24
    slack: float = 6.0                    # channel log-prob a token may lose vs the best alignment
    slack_per_char: float = 2.0           # ... plus this per character of the token
    progress_bonus: float = 2.0           # beam ranking: reward for consuming typed letters


@dataclass
class SpanFix:
    start: int          # first chunk replaced
    typed: str
    fixed: str
    posterior: float
    stage: str          # "suggest" | "rewrite"


def split_core(chunk: str) -> tuple[str, str, str]:
    m = CORE_RE.match(chunk)
    return m.group(1), m.group(2), m.group(3)


@dataclass
class SpanCorrector:
    lm: object
    channel: SpanChannel
    scorer: object                     # trailtype.llm.LLMScorer
    dicts: object                      # trailtype.dicts.Dicts (valid + suggest)
    cfg: SpanConfig = field(default_factory=SpanConfig)
    debug: int = 0
    short_ok: frozenset = frozenset({"a", "i", "o", "u", "y", "ä", "ö", "ü", "é"})
    stats: dict = field(default_factory=lambda: {"flagged": 0, "suggest_calls": 0, "rewrite_calls": 0,
                                                 "suggest_s": 0.0, "rewrite_s": 0.0, "llm_evals": 0,
                                                 "beam_steps": 0})

    # ---------- flagging ----------
    def word_ok(self, core: str) -> bool:
        """Not suspicious: a dictionary word that is not very rare, or a very
        frequent web word. Rare short dictionary entries ("ype", "nd") are far
        more often slips than meant."""
        if not core:
            return True
        core = core.replace("’", "'")
        z = self.lm.max_zipf(core)
        if z >= self.cfg.always_trusted_zipf:
            return True
        if not self.dicts.valid(core):
            return False
        if len(core) <= 2 and z < 4.0 and core.lower() not in self.short_ok:
            return False
        return z >= self.cfg.rare_zipf or len(core) > 4

    def flagged(self, chunks: list[str], i: int, sent_start: bool) -> bool:
        _, core, _ = split_core(chunks[i])
        if not core or any(ch.isdigit() for ch in core) or "@" in core or "/" in core:
            return False
        if re.search(rf"[{LETTERS}][^{LETTERS}'’-]+[{LETTERS}]", core):
            return True  # punctuation between letters: "Let;a"
        if core[:1].isupper() and not sent_start and not self.dicts.valid(core):
            return False  # mid-sentence capital that no dictionary knows: a name
        if any(c.isupper() for c in core[1:]):
            return False  # ACRONYM, camelCase
        return not self.word_ok(core)

    # ---------- hypotheses ----------
    def _oov_count(self, text: str) -> int:
        n = 0
        for i, ch in enumerate(text.split()):
            _, core, _ = split_core(ch)
            if core and not self.word_ok(core) and not (core[:1].isupper() and i > 0):
                n += 1
        return n

    def _word_cands(self, core: str) -> list[str]:
        t = core.lower()
        out: list[str] = []
        base = re.sub(rf"[^{LETTERS}]", "'", t)  # "let;a" -> "let'a"
        for src in {t, base}:
            for c in self.lm.candidates(src, 2):
                if c != t and (self.dicts.valid(c) or self.lm.max_zipf(c) >= 4.0):
                    out.append(c)
        out.sort(key=lambda c: self.channel.logp(t, c) + self.lm.max_zipf(c) * math.log(10), reverse=True)
        out = out[:8]
        if self.cfg.space_moves:
            # missing space: every split into two real words ("ingrootte" -> "in grootte")
            for cut in range(1, len(t)):
                l, r = t[:cut], t[cut:]
                if (self.dicts.valid(l) and self.dicts.valid(r) and (len(l) > 1 or l in self.short_ok)
                        and (len(r) > 1 or r in self.short_ok)):
                    out.append(l + " " + r)
        if self.cfg.suggest and len(core) >= 2:
            for s in self.dicts.suggest(core)[:8]:
                if s.lower() != t and s not in out:
                    out.append(s)
        return out

    @staticmethod
    def _case(src: str, w: str) -> str:
        return w[:1].upper() + w[1:] if src[:1].isupper() and w[:1].islower() else w

    def _suggest(self, chunks: list[str], a: int, i: int, b: int) -> set[str]:
        """Hypotheses for window chunks[a:b] (target i), as strings."""
        win = chunks[a:b]
        k = i - a
        hyps: set[str] = set()
        # every suspicious chunk in the window gets its own candidates; the
        # hypotheses combine the best few of each (joint, so "itming ehwen
        # uing" can become "timing when using" in one decision)
        options: list[list[str]] = []
        for x, chunk in enumerate(win):
            pre, core, post = split_core(chunk)
            if x == k or (core and not self.word_ok(core) and self.flagged(win, x, sent_start=False)):
                cands = self._word_cands(core)[: (8 if x == k else 3)]
                options.append([chunk] + [pre + self._case(core, c) + post for c in cands])
            else:
                options.append([chunk])
        combos = [[]]
        for opt in options:
            combos = [c + [o] for c in combos for o in opt]
        for c in combos[:64]:
            hyps.add(" ".join(c))
        if self.cfg.space_moves:
            # merge with a neighbour, or move the boundary by 1-2 letters
            for x in (k - 1, k):
                if x < 0 or x + 1 >= len(win):
                    continue
                l, r = win[x], win[x + 1]
                joined = l + r
                cands = [joined] + [c for c in self.lm.candidates(joined.lower(), 1)
                                    if self.dicts.valid(c)][:4]
                for jc in cands:
                    if self.word_ok(split_core(jc)[1]):
                        new = win[:x] + [self._case(l, jc)] + win[x + 2:]
                        hyps.add(" ".join(new))
                for s in (-2, -1, 1, 2):
                    cut = len(l) + s
                    if 1 <= cut < len(joined):
                        nl, nr = joined[:cut], joined[cut:]
                        if self.word_ok(split_core(nl)[1]) and self.word_ok(split_core(nr)[1]):
                            hyps.add(" ".join(win[:x] + [nl, nr] + win[x + 2:]))
        hyps.discard(" ".join(win))
        return hyps

    # ---------- constrained rewrite ----------
    def _trie(self):
        """Prefix tree over the LLM's vocabulary (lower case), built once."""
        if getattr(self, "_trie_root", None) is None:
            llm = self.scorer.llm
            root: dict = {}
            for tid in range(llm.n_vocab()):
                try:
                    piece = llm.detokenize([tid]).decode("utf-8")
                except UnicodeDecodeError:
                    continue  # byte fragments: never needed for EN/DE/NL text
                if not piece or len(piece) > 16 or not set(piece.lower()) <= TOKEN_CHARS:
                    continue
                node = root
                for ch in piece.lower():
                    node = node.setdefault(ch, {})
                node.setdefault("", []).append(tid)
            self._trie_root = root
        return self._trie_root

    def _matching_tokens(self, st, first: bool, slack: float, cap: int = 3000) -> list[tuple[int, object]]:
        """Tokens whose text keeps the alignment with the typed text within
        `slack` of the best so far (a Levenshtein walk over the vocabulary trie)."""
        base = max(st[2]) - slack
        out: list[tuple[int, object]] = []
        stack = [(self._trie(), st, 0)]
        while stack and len(out) < cap:
            node, s, depth = stack.pop()
            for ch, child in node.items():
                if ch == "":
                    if depth:
                        out += [(tid, s) for tid in child]
                    continue
                if first and depth == 0 and ch != " ":
                    continue
                s2 = self.channel.extend(s, ch)
                if max(s2[2]) >= base - self.cfg.slack_per_char * depth:
                    stack.append((child, s2, depth + 1))
        return out

    def _rewrite(self, left: str, typed: str) -> list[str]:
        sc = self.scorer
        llm = sc.llm
        lead = " " if left else ""
        target = lead + typed
        budget = -max(self.cfg.budget_min, self.cfg.budget_per_char * len(typed.replace(" ", "")))
        sc.suffix_logp(left, [" x"])
        n0 = sc.last_n0
        st0 = self.channel.start(target)
        beam = [((), "", 0.0, st0)]  # ids, text, llm logp, channel state
        found: dict[str, float] = {}
        max_steps = len(sc._tok(target)) + 3
        gamma = self.cfg.progress_bonus

        def rank(b):
            row = b[3][2]
            return b[2] + max(v + gamma * j for j, v in enumerate(row))

        for _ in range(max_steps):
            new_beam = []
            for ids, text, lp, st in beam:
                sc._truncate(n0)
                if ids:
                    llm.eval(list(ids))
                    self.stats["llm_evals"] += 1
                row = np.asarray(llm.scores[n0 + len(ids) - 1], dtype=np.float32)
                mx = row.max()
                lse = mx + math.log(float(np.exp(row - mx).sum()))
                for tok, s2 in self._matching_tokens(st, first=not text and bool(lead), slack=self.cfg.slack):
                    if max(s2[2]) < budget:
                        continue
                    piece = llm.detokenize([tok]).decode("utf-8")
                    new_beam.append((ids + (tok,), text + piece, lp + float(row[tok]) - lse, s2))
            self.stats["beam_steps"] += 1
            if not new_beam:
                break
            # keep the best few per amount of typed text consumed, so a long
            # token (" mistakes") isn't crowded out by short ones (" mist")
            new_beam.sort(key=rank, reverse=True)
            per: dict[int, int] = {}
            beam = []
            for b in new_beam:
                row = b[3][2]
                j = max(range(len(row)), key=lambda x: row[x] + gamma * x)
                if per.get(j, 0) < self.cfg.per_bucket:
                    per[j] = per.get(j, 0) + 1
                    beam.append(b)
                if len(beam) >= self.cfg.beam:
                    break
            if self.debug > 1:
                print("        beam", [(b[1], round(b[2], 1), round(max(b[3][2]), 1), round(b[3][2][-1], 1)) for b in beam])
            for ids, text, lp, st in beam:
                full = st[2][-1]
                if full >= budget and full >= max(st[2]) - 1e-9:
                    h = text[len(lead):]
                    if h.strip() and not h.endswith(" ") and h.lower() != typed.lower():
                        found[h] = max(found.get(h, -1e9), lp + full)
        sc._truncate(n0)
        return [h for h, _ in sorted(found.items(), key=lambda kv: kv[1], reverse=True)[:6]]

    # ---------- scoring ----------
    def _score(self, left: str, typed: str, hyps: list[str]) -> dict[str, float]:
        lead = " " if left else ""
        lps = self.scorer.suffix_logp(left, [lead + h for h in hyps])
        out = {}
        for h, lp in zip(hyps, lps):
            ch = self.channel.logp_exact(typed) if h == typed else self.channel.logp(typed, h)
            out[h] = ch + lp + self.cfg.oov_penalty * self._oov_count(h)
        return out

    @staticmethod
    def _post(scores: dict[str, float], typed: str = "") -> tuple[str, float]:
        """Best hypothesis and its posterior. Spellings that differ only in case
        or apostrophe style count as one; of those, the one whose capitals
        match what was typed is applied (the user's case wins over the LLM's)."""
        m = max(scores.values())
        z = sum(math.exp(v - m) for v in scores.values())
        best = max(scores, key=scores.get)
        key = lambda h: h.lower().replace("’", "'")
        group = [h for h in scores if key(h) == key(best)]
        mass = sum(math.exp(scores[h] - m) for h in group)
        tw = typed.split()

        def case_match(h: str) -> int:
            hw = h.split()
            return sum(1 for a, b in zip(tw, hw) if a[:1].isupper() == b[:1].isupper())

        if typed:
            best = max(group, key=lambda h: (case_match(h), scores[h]))
        return best, mass / z

    def decide(self, chunks: list[str], i: int, frozen: int, sent_start_idx: int) -> SpanFix | None:
        if not self.flagged(chunks, i, sent_start=(i == sent_start_idx)):
            return None
        self.stats["flagged"] += 1
        a = max(frozen, i - 1, 0)
        b = min(len(chunks), i + 2)
        typed = " ".join(chunks[a:b])
        words = " ".join(chunks[:a]).split()[-self.cfg.left_words:]
        left = " ".join(words)
        t0 = time.perf_counter()
        hyps = sorted(self._suggest(chunks, a, i, b))[: self.cfg.max_cands]
        scores = self._score(left, typed, [typed] + hyps)
        self.stats["suggest_calls"] += 1
        self.stats["suggest_s"] += time.perf_counter() - t0
        best, post = self._post(scores, typed)
        stage = "suggest"
        same = lambda h: h.lower().replace("’", "'") == typed.lower().replace("’", "'")
        if (same(best) or post < self.cfg.tau) and self.cfg.rewrite:
            t1 = time.perf_counter()
            new = [h for h in self._rewrite(left, typed) if h not in scores]
            if new:
                scores.update(self._score(left, typed, new))
            self.stats["rewrite_calls"] += 1
            self.stats["rewrite_s"] += time.perf_counter() - t1
            best, post = self._post(scores, typed)
            stage = "rewrite" if best in new else "suggest"
        if self.debug:
            top = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:4]
            print(f"      [{stage}] {typed!r} post={post:.3f} " + "  ".join(f"{h!r}:{v:.1f}" for h, v in top))
        if same(best) or post < self.cfg.tau:
            return None
        return SpanFix(a, typed, best, post, stage)

    def run(self, text: str) -> tuple[str, list[SpanFix]]:
        """Simulate typing `text` chunk by chunk; return the text after fixes."""
        src = text.split()
        out: list[str] = []
        fixes: list[SpanFix] = []
        frozen = 0
        sent_start = 0
        for k, ch in enumerate(src + [None]):
            if ch is not None:
                out.append(ch)
            # chunk len(out)-1 is finished; decide the one before it (lag 1),
            # or at the very end everything left.
            targets = [len(out) - 2] if ch is not None else [len(out) - 2, len(out) - 1]
            for i in targets:
                if i < frozen or i < 0:
                    continue
                f = self.decide(out, i, frozen, sent_start)
                if f:
                    b = min(len(out), i + 2)
                    new = f.fixed.split()
                    out[f.start:b] = new
                    frozen = f.start + len(new)
                    fixes.append(f)
            if ch is not None and ch[-1:] in ".!?":
                sent_start = len(out)
        return " ".join(out), fixes


# ---------- evaluation ----------
@dataclass
class SpanStats:
    errors: int = 0
    clean: int = 0
    right: int = 0         # error units fixed exactly
    edits: int = 0
    edits_right: int = 0
    edits_false: int = 0   # changed only clean words
    edits_wrong: int = 0
    examples: list = field(default_factory=list)

    def add_line(self, typed: str, gold: str, out: str) -> None:
        t, g, o = typed.split(), gold.split(), out.split()
        units = []  # (typed range, gold range, is_error)
        for op, a1, a2, b1, b2 in difflib.SequenceMatcher(a=t, b=g, autojunk=False).get_opcodes():
            if op == "equal":
                units += [((x, x + 1), (b1 + x - a1, b1 + x - a1 + 1), False) for x in range(a1, a2)]
            elif op == "replace" and a2 - a1 == b2 - b1:
                units += [((a1 + x, a1 + x + 1), (b1 + x, b1 + x + 1), t[a1 + x] != g[b1 + x])
                          for x in range(a2 - a1)]
            else:
                units.append(((a1, a2), (b1, b2), True))
        self.errors += sum(1 for u in units if u[2])
        self.clean += sum(1 for u in units if not u[2])
        # edits made by the corrector, in typed coordinates
        for op, a1, a2, c1, c2 in difflib.SequenceMatcher(a=t, b=o, autojunk=False).get_opcodes():
            if op == "equal":
                continue
            cover = [u for u in units if u[0][0] < max(a2, a1 + 1) and u[0][1] > a1
                     or (u[0][0] == u[0][1] == a1)]
            if not cover:
                continue
            ta = min(u[0][0] for u in cover)
            tb = max(u[0][1] for u in cover)
            ga = min(u[1][0] for u in cover)
            gb = max(u[1][1] for u in cover)
            # output segment for typed [ta, tb): extend the edit by the equal parts
            oa = c1 - (a1 - ta)
            ob = c2 + (tb - a2)
            self.edits += 1
            if o[oa:ob] == g[ga:gb] and any(u[2] for u in cover):
                self.edits_right += 1
                self.right += sum(1 for u in cover if u[2])
                kind = "RIGHT"
            elif not any(u[2] for u in cover):
                self.edits_false += 1
                kind = "FALSE"
            else:
                self.edits_wrong += 1
                kind = "WRONG"
            self.examples.append((kind, " ".join(t[ta:tb]), " ".join(o[oa:ob]), " ".join(g[ga:gb])))

    def row(self, name: str) -> str:
        p = self.edits_right / self.edits if self.edits else 1.0
        r = self.right / self.errors if self.errors else 0.0
        fpk = 1000 * self.edits_false / self.clean if self.clean else 0.0
        return (f"{name:<14} errors={self.errors:>4} clean={self.clean:>5} precision={p:6.1%} recall={r:6.1%} "
                f"false/1k={fpk:5.2f} edits={self.edits} right={self.edits_right} wrong={self.edits_wrong} "
                f"false={self.edits_false}")


def fast_noise(text: str, kb: Keyboard, rng: random.Random, rate: float) -> str:
    """Fast-typing slips: word slips (also 2-letter words, sometimes two in one
    word), run-together words and a space hit one letter early or late."""
    noise = Noise(kb, rng)
    ch = text.split()
    out: list[str] = []
    i = 0
    while i < len(ch):
        w = ch[i]
        pre, core, post = split_core(w)
        r = rng.random()
        if core and len(core) >= 2 and r < rate:
            kind = rng.random()
            nxt = ch[i + 1] if i + 1 < len(ch) else None
            if kind < 0.12 and nxt and not post and split_core(nxt)[1]:
                out.append(w + nxt)                      # dont, inthe
                i += 2
                continue
            if kind < 0.24 and nxt and not post and split_core(nxt)[1] and len(core) >= 3:
                if rng.random() < 0.5:                   # gof or
                    npre, ncore, npost = split_core(nxt)
                    out += [w + ncore[0], npre + ncore[1:] + npost]
                else:                                    # tot ype
                    out += [w[:-1], w[-1] + nxt] if len(core) >= 3 else [w, nxt]
                i += 2
                continue
            c = noise._one(core.lower())
            if len(core) >= 5 and rng.random() < 0.3:
                c = noise._one(c)
            if core[:1].isupper():
                c = c[:1].upper() + c[1:]
            out.append(pre + c + post)
        else:
            out.append(w)
        i += 1
    return " ".join(out)


def load_raw(ud: Path, lang: str) -> list[str]:
    from .evaluate import TEST_FILES
    out = []
    for f in TEST_FILES[lang]:
        with open(ud / f, encoding="utf-8") as fh:
            out += [l[9:].strip() for l in fh if l.startswith("# text = ")]
    return [s for s in out if len(s.split()) >= 4]


def main() -> None:
    from .dicts import Dicts
    from .evaluate import get_lm
    from .llm import LLMScorer

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--dicts", type=Path, required=True)
    ap.add_argument("--ud", type=Path, default=Path.home() / "data/ud")
    ap.add_argument("--cache", type=Path, default=Path.home() / ".cache/trailtype_lm_sa.pkl")
    ap.add_argument("--slips", type=Path, help="TSV typed<TAB>intended")
    ap.add_argument("--sentences", type=int, default=0, help="per language, synthetic fast typing")
    ap.add_argument("--typo-rate", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--tau", type=float, default=0.99)
    ap.add_argument("--modes", default="words,suggest,full",
                    help="words = channel candidates only, suggest = + Hunspell + spaces, full = + rewrite")
    ap.add_argument("--examples", action="store_true")
    ap.add_argument("--debug", type=int, default=0)
    ap.add_argument("--threads", type=int)
    a = ap.parse_args()

    lm = get_lm(a.ud, a.cache)
    dicts = Dicts(a.dicts)
    ch = SpanChannel(Keyboard("us-intl"))
    scorer = LLMScorer(a.model, threads=a.threads)

    lines: list[tuple[str, str]] = []
    if a.slips:
        for line in a.slips.read_text(encoding="utf-8").splitlines():
            if line.strip() and not line.startswith("#"):
                typed, want = line.split("\t")[:2]
                lines.append((typed, want))
    if a.sentences:
        kb = Keyboard("us-intl")
        for lang in ("en", "de", "nl"):
            rng = random.Random(a.seed)
            sents = load_raw(a.ud, lang)
            rng.shuffle(sents)
            for s in sents[: a.sentences]:
                lines.append((fast_noise(s, kb, rng, a.typo_rate), s))

    modes = {"words": SpanConfig(tau=a.tau, suggest=False, space_moves=False, rewrite=False),
             "suggest": SpanConfig(tau=a.tau, rewrite=False),
             "full": SpanConfig(tau=a.tau)}
    for name in a.modes.split(","):
        sc = SpanCorrector(lm, ch, scorer, dicts, modes[name], debug=a.debug)
        st = SpanStats()
        t0 = time.perf_counter()
        for typed, want in lines:
            out, fixes = sc.run(typed)
            st.add_line(typed, want, out)
            if a.slips and not a.sentences:
                print(f"  {'OK ' if out == want else '   '}{out}")
        secs = time.perf_counter() - t0
        print(st.row(name), f"secs={secs:.0f}", {k: (round(v, 1) if isinstance(v, float) else v)
                                                for k, v in sc.stats.items()}, flush=True)
        if a.examples:
            for e in st.examples:
                print("    %-5s typed=%-24s out=%-24s gold=%s" % e)


if __name__ == "__main__":
    main()
