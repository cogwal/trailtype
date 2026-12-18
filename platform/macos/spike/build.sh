#!/usr/bin/env bash
# Build the spike.
#   ./build.sh            build ttspike + TrailtypeSpikeIM.app (into .build/release, ./dist)
#   ./build.sh install    also install the input method into ~/Library/Input Methods
# After install: System Settings › Keyboard › Input Sources › + › English › "Trailtype Spike".
set -euo pipefail
cd "$(dirname "$0")"

swift build -c release
BIN=.build/release

APP=dist/TrailtypeSpikeIM.app
rm -rf "$APP"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources"
cp "$BIN/TrailtypeSpikeIM" "$APP/Contents/MacOS/"
cp Resources/IM-Info.plist "$APP/Contents/Info.plist"
# 16x16 placeholder icon so the menu bar has something to show
sips -s format tiff -z 16 16 /System/Library/CoreServices/CoreTypes.bundle/Contents/Resources/GenericApplicationIcon.icns \
     --out "$APP/Contents/Resources/icon.tiff" >/dev/null 2>&1 || true
codesign --force --sign - "$APP"
cp "$BIN/ttspike" dist/
echo "built: dist/ttspike, $APP"

if [[ "${1:-}" == "install" ]]; then
  DEST="$HOME/Library/Input Methods"
  mkdir -p "$DEST"
  pkill -f TrailtypeSpikeIM || true
  rm -rf "$DEST/TrailtypeSpikeIM.app"
  cp -R "$APP" "$DEST/"
  echo "installed to $DEST. Add it under System Settings › Keyboard › Input Sources (may need log out/in the first time)."
fi
