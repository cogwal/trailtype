"""D3 option A: a small pretrained LLM scores the noisy-channel candidates.

The LLM never generates text. For a target word it only rescores the
candidates the channel already proposed (plus "the user meant what they
typed"), using the left context and the right context that is already typed:

    score(c) = channel(typed | c) + w_llm * log P_llm(c + right | left)
                                  + (1 - w_llm) * log P_ngram(c | prev, next)

The confidence gate (tau) stays as it is, so "when unsure, do nothing" holds.

Runs on llama.cpp (GGUF, the same runtime the app would embed). The left
context is evaluated once and cached; each candidate only costs its suffix.

    python -m trailtype.llm --model ~/models/Qwen3-0.6B-Q8_0.gguf --sentences 150
"""
from __future__ import annotations

import argparse
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .decoder import Decoder, DecoderConfig
from .lm import is_word

NO_SPACE_BEFORE = set(".,;:!?)]}%'\"")


def detok(tokens: list[str]) -> str:
    out = ""
    for t in tokens:
        if out and not (t in NO_SPACE_BEFORE or t.startswith("'") or out.endswith(("(", "[", "{"))):
            out += " "
        out += t
    return out


class LLMScorer:
    """log P(suffix | prefix) with llama.cpp, caching the prefix state."""

    def __init__(self, path: Path, n_ctx: int = 512, threads: int | None = None) -> None:
        from llama_cpp import Llama  # optional dependency, only for this experiment

        self.llm = Llama(model_path=str(path), n_ctx=n_ctx, logits_all=True, verbose=False,
                         n_threads=threads, n_batch=n_ctx)
        self.bos = self.llm.token_bos()
        self.calls = 0
        self.tokens = 0
        self.secs = 0.0

    def _truncate(self, n: int) -> None:
        if self.llm.n_tokens > n:
            self.llm._ctx.kv_cache_seq_rm(-1, n, -1)
            self.llm.n_tokens = n

    def _tok(self, s: str) -> list[int]:
        return self.llm.tokenize(s.encode("utf-8"), add_bos=False, special=False)

    def _logsoftmax_at(self, pos: int, tok: int) -> float:
        row = np.asarray(self.llm.scores[pos], dtype=np.float64)
        m = row.max()
        return float(row[tok] - m - math.log(np.exp(row - m).sum()))

    def suffix_logp(self, prefix: str, suffixes: list[str]) -> list[float]:
        """log P(s | prefix) for each s. The prefix is evaluated once."""
        t0 = time.perf_counter()
        pre = [self.bos] + self._tok(prefix) if self.bos is not None and self.bos >= 0 else self._tok(prefix)
        pre = pre[-200:]
        # Keep whatever prefix is already in the KV cache, evaluate the rest.
        have = list(self.llm._input_ids[: self.llm.n_tokens])
        common = 0
        for x, y in zip(have, pre):
            if x != y:
                break
            common += 1
        common = min(common, len(pre) - 1)  # always re-run the last prefix token: fresh logits
        self._truncate(common)
        self.llm.eval(pre[common:])
        self.tokens += len(pre) - common
        n0 = len(pre)
        self.last_n0 = n0
        out = []
        for s in suffixes:
            ids = self._tok(s)
            self._truncate(n0)
            self.llm.eval(ids)
            self.tokens += len(ids)
            lp = 0.0
            for j, tok in enumerate(ids):
                lp += self._logsoftmax_at(n0 - 1 + j, tok)
            out.append(lp)
        self.calls += 1
        self.secs += time.perf_counter() - t0
        return out


def _osa(a: str, b: str) -> int:
    d = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(len(a) + 1):
        d[i][0] = i
    for j in range(len(b) + 1):
        d[0][j] = j
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + (a[i - 1] != b[j - 1]))
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                d[i][j] = min(d[i][j], d[i - 2][j - 2] + 1)
    return d[-1][-1]


def propose_words(sc: "LLMScorer", prefix: str, k_first: int = 40, max_steps: int = 5) -> list[str]:
    """Words the LLM expects next after `prefix` (top first tokens, each
    completed greedily to the end of the word). Prototype: sequential evals."""
    sc.suffix_logp(prefix, [" x"])  # make sure the prefix is evaluated and cached
    llm = sc.llm
    n0 = sc.last_n0
    row = np.asarray(llm.scores[n0 - 1], dtype=np.float32)
    first = np.argsort(-row)[: k_first * 3]
    words: list[str] = []
    for tok in first:
        txt = llm.detokenize([int(tok)]).decode("utf-8", "ignore")
        w = txt.strip()
        if not w or not w[0].isalpha() or (prefix and not txt.startswith(" ")):
            continue
        ids = [int(tok)]
        for _ in range(max_steps):
            sc._truncate(n0)
            llm.eval(ids)
            nxt = int(np.argmax(llm.scores[n0 + len(ids) - 1]))
            t2 = llm.detokenize([nxt]).decode("utf-8", "ignore")
            if not t2 or t2[0].isspace() or not t2[0].isalpha():
                break
            ids.append(nxt)
        word = llm.detokenize(ids).decode("utf-8", "ignore").strip()
        if word and word not in words:
            words.append(word)
        if len(words) >= k_first:
            break
    sc._truncate(n0)
    return words


@dataclass
class LLMConfig:
    w_llm: float = 1.0          # weight of the LLM vs the n-gram LM
    top_k: int = 8              # candidates rescored per decision (by n-gram score)
    right_words: int = 2        # right-context tokens included in the suffix
    right_words_real: int = 12  # same, for the sentence-level pass (bounds its cost)
    left_words: int = 40        # left-context tokens
    min_len: int = 3
    oov_penalty: float = math.log(0.02)
    propose: bool = False       # add LLM-proposed words (from left context) to the candidates
    propose_k: int = 40  # typed non-word is legit this often (LLMs have seen typos)


@dataclass
class LLMDecoder(Decoder):
    scorer: LLMScorer | None = None
    lcfg: LLMConfig = field(default_factory=LLMConfig)
    _ctx: tuple[list[str], int] | None = None
    proposed: set = field(default_factory=set)

    def decide(self, tokens, i, lang, sentence_end):
        self._ctx = (tokens, i)
        return super().decide(tokens, i, lang, sentence_end)

    def _posterior(self, typed, prev, nxt, lang, real_word):
        # n-gram posterior components first (same as the baseline)
        base = self._ngram_hyps(typed, prev, nxt, lang, real_word)
        self.proposed = set()
        if self.lcfg.propose and self.scorer is not None and self._ctx is not None:
            tokens, i = self._ctx
            t = typed.lower()
            limit = max(2, round(len(t) * 0.34))
            for w in propose_words(self.scorer, detok(tokens[max(0, i - self.lcfg.left_words): i]), self.lcfg.propose_k):
                c = w.lower()
                if c != t and c not in base and _osa(t, c) <= limit and (t, c) not in self.blocked:
                    # n-gram part unknown for words outside the list: channel only
                    base[c] = self.channel.logp(t, c) - 20.0
                    self.proposed.add(c)
        if self.scorer is None or self._ctx is None or len(base) < 2:
            m = max(base.values())
            z = sum(math.exp(v - m) for v in base.values())
            best = max(base, key=base.get)
            return best, math.exp(base[best] - m) / z
        tokens, i = self._ctx
        t = typed.lower()
        keep = sorted((c for c in base if c != t and c not in self.proposed), key=base.get, reverse=True)[: self.lcfg.top_k]
        keep += [c for c in base if c in self.proposed][: 8]
        keep.append(t)
        left = tokens[max(0, i - self.lcfg.left_words): i]
        # Sentence-level (real-word) decisions run at sentence end: use all of it.
        right = tokens[i + 1: i + 1 + (self.lcfg.right_words_real if real_word else self.lcfg.right_words)]
        prefix = detok(left)

        def surface(c: str) -> str:
            w = self._match_case(typed, c)
            s = detok(left + [w] + right)
            return s[len(prefix):]

        lps = self.scorer.suffix_logp(prefix, [surface(c) for c in keep])
        hyps = {}
        for c, lp in zip(keep, lps):
            ch = self.channel.logp_exact(t) if c == t else self.channel.logp(t, c)
            hyps[c] = ch + self.lcfg.w_llm * lp + (1 - self.lcfg.w_llm) * (base[c] - ch)
            if c == t and not self._known(t) and self.lm.derived_logp(t, lang) is None:
                hyps[c] += self.lcfg.oov_penalty
        m = max(hyps.values())
        z = sum(math.exp(v - m) for v in hyps.values())
        best = max(hyps, key=hyps.get)
        return best, math.exp(hyps[best] - m) / z

    def _ngram_hyps(self, typed, prev, nxt, lang, real_word) -> dict[str, float]:
        """The baseline's hypothesis scores (log), before normalisation."""
        captured: dict[str, float] = {}
        t = typed.lower()
        in_vocab = t in self.lm.vocab
        mid_sentence_cap = typed[:1].isupper() and prev not in ("<s>", ".", "!", "?", ":")
        max_edits = 1 if real_word else 2
        for c in self.lm.candidates(t, max_edits):
            if c == t or (t, c) in self.blocked or self._inflection_pair(t, c) or not self._candidate_ok(c):
                continue
            ch = self.channel.logp(t, c)
            if ch < -25:
                continue
            captured[c] = math.log(max(self.lm.p_mix(c, prev, lang), 1e-30)) + ch
        l_oov = math.log(self.cfg.oov_mass) + self.lm.logp_oov(t, lang)
        if mid_sentence_cap:
            l_oov += math.log(self.cfg.oov_name_boost)
        l_der = self.lm.derived_logp(t, lang)
        if l_der is not None:
            l_oov = max(l_oov, l_der)
        if in_vocab:
            l_lex = math.log(max(self.lm.p_mix(t, prev, lang), 1e-30))
            if not self._known(t):
                l_lex += math.log(self.cfg.nondict_discount)
            l_self = max(l_lex, l_oov)
        else:
            l_self = l_oov
        captured[t] = l_self + self.channel.logp_exact(t)
        if nxt is not None and is_word(nxt):
            for c in captured:
                ctx = c if (c in self.lm.vocab) else "<unk>"
                captured[c] += math.log(max(self.lm.p_mix(nxt, ctx, lang), 1e-30))
        return captured


def main() -> None:
    from .channel import Channel
    from .evaluate import evaluate, get_lm
    from .keyboard import Keyboard
    from .lm import tokenize

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--ud", type=Path, default=Path.home() / "data/ud")
    ap.add_argument("--dicts", type=Path, help="folder with Hunspell en_US, de_DE_frami, nl_NL")
    ap.add_argument("--cache", type=Path, default=Path.home() / ".cache/trailtype_lm_sa.pkl")
    ap.add_argument("--sentences", type=int, default=150)
    ap.add_argument("--typo-rate", type=float, default=0.08)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--tau", type=float, nargs="+", default=[0.99])
    ap.add_argument("--w-llm", type=float, default=1.0)
    ap.add_argument("--oov-penalty", type=float, default=math.log(0.02))
    ap.add_argument("--real", action="store_true", help="also run the sentence-level real-word pass")
    ap.add_argument("--min-len", type=int, default=3)
    ap.add_argument("--slips", type=Path, help="TSV typed<TAB>intended, e.g. eval/real-slips.tsv")
    ap.add_argument("--baseline", action="store_true", help="run the n-gram decoder too")
    ap.add_argument("--examples", type=int, default=0)
    a = ap.parse_args()

    lm = get_lm(a.ud, a.cache)
    from .dicts import Dicts
    dv = Dicts(a.dicts).valid if a.dicts else None
    ch = Channel(Keyboard("us-intl"))
    scorer = LLMScorer(a.model)

    if a.slips:
        for line in a.slips.read_text(encoding="utf-8").splitlines():
            if not line.strip() or line.startswith("#"):
                continue
            typed, want = line.split("\t")[:2]
            for name, dec in (("ngram", Decoder(lm, ch, dict_valid=dv, cfg=DecoderConfig(real_word_pass=a.real, min_len=a.min_len))),
                              ("llm", LLMDecoder(lm, ch, dict_valid=dv, cfg=DecoderConfig(real_word_pass=a.real, min_len=a.min_len,
                                                                       tau_word=a.tau[0]), scorer=scorer,
                                                 lcfg=LLMConfig(w_llm=a.w_llm, oov_penalty=a.oov_penalty)))):
                out, fixes = dec.run(tokenize(typed))
                ok = "OK " if detok(out) == want else "   "
                print(f"{ok}{name:<6} {detok(out)}   {[(f.typed, f.fixed, round(f.posterior, 3)) for f in fixes]}")
            print()
        return

    if a.baseline:
        st = evaluate(Decoder(lm, ch, dict_valid=dv, cfg=DecoderConfig(real_word_pass=a.real, min_len=a.min_len)), a.ud,
                      a.sentences, a.typo_rate, a.seed, quiet=True)
        print(st.row("ngram"))
    for tau in a.tau:
        scorer.calls = scorer.tokens = 0
        scorer.secs = 0.0
        dec = LLMDecoder(lm, ch, dict_valid=dv, cfg=DecoderConfig(tau_word=tau, tau_real=max(tau, 0.995), real_word_pass=a.real,
                                               min_len=a.min_len),
                         scorer=scorer, lcfg=LLMConfig(w_llm=a.w_llm, oov_penalty=a.oov_penalty))
        st = evaluate(dec, a.ud, a.sentences, a.typo_rate, a.seed, collect=a.examples, quiet=True)
        print(st.row(f"llm t{tau}"))
        print(f"   llm calls={scorer.calls} tokens={scorer.tokens} "
              f"ms/call={1000 * scorer.secs / max(scorer.calls, 1):.1f}")
        for e in st.examples:
            print("  %-5s gold=%-16s typed=%-16s out=%s" % e)


if __name__ == "__main__":
    main()
