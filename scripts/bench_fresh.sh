#!/bin/bash
# Replay on the Mac from the repo root. BASELINE may point to a compatible tt-span.
set -euo pipefail

data="${TRAILTYPE_DATA:-$HOME/Library/Application Support/Trailtype}"
bin=engine/target/release/tt-span
out=${OUT:-bench/fresh-typing}
mkdir -p "$out"
python3 scripts/fresh_controls.py > "$out/controls.tsv"
export TT_HUNSPELL_NGRAM=1
drafts=(eval/fresh-typing/{en,nl,de,mixed,burst}.tsv)
logs=$(mktemp -d "$out/run.XXXXXX")
echo "Raw results in $logs"

replay() {
    local exe=$1 name=$2
    shift 2
    echo "$name $exe $*"
    local log="$logs/$name.txt"
    caffeinate -i /usr/bin/time -l "$exe" --model "$data/model.ttlm" \
        --dicts "$data/dicts" --llm "$data/llm.gguf" --gpu 99 --modes full \
        --tau 0.995 --protocol --examples "$@" > "$log" 2>&1 || {
        tail -20 "$log"
        exit 1
    }
    grep -E '^full |^  protocol:|^  helper budget:|^    (WRONG|FALSE)|span: decide' "$log"
    grep -q '^full ' "$log"
}

replay "$bin" all --sweep "${drafts[@]}"
replay "$bin" clean "$out/controls.tsv"
for file in "${drafts[@]}"; do
    replay "$bin" "$(basename "$file" .tsv)" "$file"
done
replay "$bin" budget --return-ms 110 "${drafts[@]}"
if [[ -n "${BASELINE:-}" ]]; then
    replay "$BASELINE" baseline "${drafts[@]}"
    replay "$BASELINE" baseline-clean "$out/controls.tsv"
fi
replay "$bin" repeat "${drafts[@]}"
python3 scripts/summarize_span.py "$logs" > "$logs/summary.tsv"
cp "$logs/summary.tsv" "$out/summary.tsv"
