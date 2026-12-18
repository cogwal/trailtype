#!/usr/bin/env bash
# Benchmark the span corrector (option C) across LLMs and left-context sizes.
# Runs on the Mac (Apple silicon, Metal). Never in the cloud.
#
#   scripts/bench-models.sh [--quick] [--models "a b c"] [--left "40 80 160"]
#
# Downloads missing GGUF models into $MODELS (default ~/models), builds tt-span
# with Metal, runs every (model, left-words) pair on the eval files at gate
# 0.995, and writes:
#   bench/<stamp>/<model>__L<left>.txt   full tt-span output (rows, edits, timing)
#   bench/<stamp>/summary.tsv            one line per run (see header)
# --quick: only eval/fast-typing.tsv + eval/live-2026-12-15.tsv (minutes, not an hour).
# --seeded: use six previous gold lines as a read-only screen seed via the
#           actual protocol. Combine with --quick to screen on real typing.
# --long:  eval/long-context.tsv (each line has 6 clean sentences before it;
#          scripts/make_long_eval.py), the file where --left-words can matter.
# Peak memory comes from /usr/bin/time -l; each model's SHA-256 is logged in
# models.sha256 (no published checksums for most of them).
set -euo pipefail
cd "$(dirname "$0")/.."

S="$HOME/Library/Application Support/Trailtype"
MODELS="${MODELS:-$HOME/models}"
mkdir -p "$MODELS"

# name|huggingface repo|file   (checked to exist on 2026-12-15)
CATALOG=(
  "qwen3-base-1.7b|mradermacher/Qwen3-1.7B-Base-GGUF|Qwen3-1.7B-Base.Q8_0.gguf"
  "qwen3-0.6b|Qwen/Qwen3-0.6B-GGUF|Qwen3-0.6B-Q8_0.gguf"
  "qwen3-1.7b|Qwen/Qwen3-1.7B-GGUF|Qwen3-1.7B-Q8_0.gguf"
  "qwen3-4b|Qwen/Qwen3-4B-GGUF|Qwen3-4B-Q4_K_M.gguf"
  "gemma3-1b|unsloth/gemma-3-1b-it-GGUF|gemma-3-1b-it-Q8_0.gguf"
  "gemma3-4b|unsloth/gemma-3-4b-it-GGUF|gemma-3-4b-it-Q4_K_M.gguf"
  "llama3.2-1b|bartowski/Llama-3.2-1B-Instruct-GGUF|Llama-3.2-1B-Instruct-Q8_0.gguf"
  "llama3.2-3b|bartowski/Llama-3.2-3B-Instruct-GGUF|Llama-3.2-3B-Instruct-Q4_K_M.gguf"
  "smollm3-3b|ggml-org/SmolLM3-3B-GGUF|SmolLM3-Q4_K_M.gguf"
  "phi4-mini|unsloth/Phi-4-mini-instruct-GGUF|Phi-4-mini-instruct-Q4_K_M.gguf"
)

WANT="qwen3-1.7b qwen3-0.6b qwen3-4b gemma3-1b gemma3-4b llama3.2-3b smollm3-3b phi4-mini"
LEFT="40 80 160"
ARGS=(--examples)
REPLAY=simulation
FILES="eval/fast-synth.tsv eval/fast-typing.tsv eval/live-2026-12-15.tsv"
while [ $# -gt 0 ]; do
  case "$1" in
    --quick) FILES="eval/fast-typing.tsv eval/live-2026-12-15.tsv" ;;
    --long) FILES="eval/long-context.tsv" ;;
    --protocol) ARGS=(--examples --protocol); REPLAY=protocol ;;
    --seeded) ARGS=(--examples --protocol --seed-lines 6); REPLAY=seeded ;;
    --models) WANT="$2"; shift ;;
    --left) LEFT="$2"; shift ;;
    *) echo "unknown argument $1" >&2; exit 64 ;;
  esac
  shift
done
# fast-typing, live-* and long-context are private real typing, not in the public repo.
KEEP=""; for f in $FILES; do [ -f "$f" ] && KEEP="$KEEP $f"; done; FILES="${KEEP# }"
[ -n "$FILES" ] || { echo "no eval files found" >&2; exit 1; }

if [ -z "${BIN:-}" ]; then
  (cd engine && cargo build --release --bins --features metal)
  BIN=engine/target/release/tt-span
fi

STAMP=$(date +%Y%m%d-%H%M%S)
OUT="${OUT:-bench/$STAMP}"
mkdir -p "$OUT"
if [ -e "$OUT/summary.tsv" ]; then
  echo "results already exist in $OUT, choose another OUT" >&2
  exit 1
fi
printf 'model\tleft_words\tprecision\trecall\tfalse_per_1k\tedits\tright\twrong\tfalse\tsecs\tdecide_median_us\tdecide_p95_us\tllm_score_median_us\tpeak_rss_mib\tfiles\treplay\n' > "$OUT/summary.tsv"
git log --oneline -1 > "$OUT/commit.txt"

for name in $WANT; do
  line=$(printf '%s\n' "${CATALOG[@]}" | grep "^$name|" || true)
  [ -n "$line" ] || { echo "unknown model $name" >&2; continue; }
  repo=$(echo "$line" | cut -d'|' -f2); file=$(echo "$line" | cut -d'|' -f3)
  path="$MODELS/$file"
  if [ ! -f "$path" ]; then
    echo "downloading $repo/$file"
    if ! curl -fsSL --retry 2 --connect-timeout 15 --speed-limit 100000 --speed-time 45 -o "$path.part" "https://huggingface.co/$repo/resolve/main/$file"; then
      echo "   FAILED download $name" >&2
      continue
    fi
    mv "$path.part" "$path"
  fi
  shasum -a 256 "$path" >> "$OUT/models.sha256"
  for L in $LEFT; do
    # KV cache: prefix (~1.5 tokens/word) + 2 banks of 16 short hypotheses
    export TT_N_CTX=$(( L * 2 + 768 ))
    export TT_MAX_PREFIX=$(( L * 2 ))
    log="$OUT/${name}__L${L}.txt"
    echo "== $name left=$L -> $log"
    if ! /usr/bin/time -l "$BIN" --model "$S/model.ttlm" --dicts "$S/dicts" --llm "$path" --gpu 99 \
        --modes full --tau 0.995 --left-words "$L" "${ARGS[@]}" $FILES > "$log" 2>&1; then
      echo "   FAILED (see $log)"; continue
    fi
    row=$(grep -E '^full ' "$log" | tail -1)
    p=$(echo "$row" | sed -E 's/.*precision= *([0-9.]+|n\/a).*/\1/')
    r=$(echo "$row" | sed -E 's/.*recall= *([0-9.]+|n\/a).*/\1/')
    f=$(echo "$row" | sed -E 's/.*false\/1k= *([0-9.]+|n\/a).*/\1/')
    e=$(echo "$row" | sed -E 's/.*edits=([0-9]+).*/\1/')
    rt=$(echo "$row" | sed -E 's/.* right=([0-9]+).*/\1/')
    w=$(echo "$row" | sed -E 's/.* wrong=([0-9]+).*/\1/')
    fa=$(echo "$row" | sed -E 's/.* false=([0-9]+).*/\1/')
    secs=$(echo "$row" | sed -E 's/.*secs=([0-9.]+).*/\1/')
    dm=$(grep -E 'span: decide \(flagged, total\)' "$log" | tail -1 | awk '{print $(NF-3)}')
    dp=$(grep -E 'span: decide \(flagged, total\)' "$log" | tail -1 | awk '{print $(NF-2)}')
    lm=$(grep -E 'span: llm score hypotheses' "$log" | tail -1 | awk '{print $(NF-3)}')
    rss=$(grep -E 'maximum resident set size' "$log" | awk '{printf "%d", $1/1048576}')
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
      "$name" "$L" "$p" "$r" "$f" "$e" "$rt" "$w" "$fa" "$secs" "$dm" "$dp" "$lm" "$rss" "$FILES" "$REPLAY" >> "$OUT/summary.tsv"
    tail -1 "$OUT/summary.tsv"
  done
done
echo
column -t -s $'\t' "$OUT/summary.tsv"
