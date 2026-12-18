#!/usr/bin/env bash
# Build Trailtype for macOS.
#   ./build.sh                 helper (Rust engine, Metal) + Swift app -> dist/{trailtype,trailtype-brain}
#   ./build.sh model           also export the word-pair model and fetch the dictionaries
#   ./build.sh llm [1.7b|0.6b] also download the local LLM (Qwen3, GGUF, SHA-256 checked)
#   ./build.sh install-agent   start at login (LaunchAgent); ./build.sh uninstall-agent to stop
set -euo pipefail
cd "$(dirname "$0")"
ROOT=$(cd ../../.. && pwd)
SUPPORT="$HOME/Library/Application Support/Trailtype"

(cd "$ROOT/engine" && cargo build --release --features metal --bin trailtype-brain)
swift build -c release
mkdir -p dist
cp .build/release/trailtype dist/
cp "$ROOT/engine/target/release/trailtype-brain" dist/
cp "$ROOT/LICENSE" "$ROOT/THIRD_PARTY_NOTICES.md" dist/ && rm -rf dist/licenses && cp -R "$ROOT/licenses" dist/
codesign --force --sign - --identifier com.cogwal.trailtype dist/trailtype
codesign --force --sign - --identifier com.cogwal.trailtype.brain dist/trailtype-brain
echo "built: $(pwd)/dist/trailtype + trailtype-brain"

case "${1:-}" in
  model)
    mkdir -p "$SUPPORT/dicts"
    "$ROOT/scripts/fetch_data.sh" "$HOME/data/ud" "$SUPPORT/dicts"
    (cd "$ROOT/proto" && python3 -m trailtype.export --model "$SUPPORT/model.ttlm")
    ;;
  llm)
    case "${2:-1.7b}" in
      1.7b) URL=https://huggingface.co/Qwen/Qwen3-1.7B-GGUF/resolve/main/Qwen3-1.7B-Q8_0.gguf
            SHA=061b54daade076b5d3362dac252678d17da8c68f07560be70818cace6590cb1a ;;
      0.6b) URL=https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q8_0.gguf
            SHA=9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031 ;;
      *) echo "unknown model ${2}"; exit 64 ;;
    esac
    mkdir -p "$SUPPORT"
    curl -fL --progress-bar -C - -o "$SUPPORT/llm.gguf.part" "$URL"
    echo "$SHA  $SUPPORT/llm.gguf.part" | shasum -a 256 -c -
    mv "$SUPPORT/llm.gguf.part" "$SUPPORT/llm.gguf"
    echo "LLM installed: $SUPPORT/llm.gguf"
    ;;
  install-agent)
    BIN="$SUPPORT/bin/trailtype"
    mkdir -p "$(dirname "$BIN")" "$HOME/Library/Logs/Trailtype"
    cp dist/trailtype dist/trailtype-brain "$(dirname "$BIN")/"
    sed -e "s|__BIN__|$BIN|" -e "s|__HOME__|$HOME|" Resources/com.cogwal.trailtype.plist \
      > "$HOME/Library/LaunchAgents/com.cogwal.trailtype.plist"
    launchctl bootout "gui/$(id -u)/com.cogwal.trailtype" 2>/dev/null || true
    launchctl bootstrap "gui/$(id -u)" "$HOME/Library/LaunchAgents/com.cogwal.trailtype.plist"
    echo "agent installed; grant Accessibility to $BIN if macOS asks"
    ;;
  uninstall-agent)
    launchctl bootout "gui/$(id -u)/com.cogwal.trailtype" 2>/dev/null || true
    rm -f "$HOME/Library/LaunchAgents/com.cogwal.trailtype.plist"
    echo "agent removed"
    ;;
esac
