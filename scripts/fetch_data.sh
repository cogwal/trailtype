#!/usr/bin/env bash
# Fetch the open corpora the prototype trains/evaluates on (Universal Dependencies).
# Everything stays local. Usage: scripts/fetch_data.sh [ud-dir, default ~/data/ud] [dicts-dir, default ~/data/dicts]
set -euo pipefail
DEST="${1:-$HOME/data/ud}"
mkdir -p "$DEST"
for r in UD_English-EWT UD_English-GUM UD_German-GSD UD_German-HDT UD_Dutch-Alpino UD_Dutch-LassySmall; do
  if [ ! -d "$DEST/$r" ]; then
    git clone -q --depth 1 "https://github.com/UniversalDependencies/$r" "$DEST/$r"
    echo "fetched $r"
  fi
done

# Spelling dictionaries (LibreOffice, Hunspell format) for the word check.
# Licences: en_US (BSD-style/MIT), de_DE_frami (GPLv2+/GPLv3/OASIS), nl_NL (OpenTaal, BSD/CC-BY).
DICTS="${2:-$HOME/data/dicts}"
mkdir -p "$DICTS"
for p in en/en_US de/de_DE_frami nl_NL/nl_NL; do
  for ext in aff dic; do
    f="$DICTS/$(basename "$p").$ext"
    [ -f "$f" ] || { curl -sSfL "https://raw.githubusercontent.com/LibreOffice/dictionaries/master/$p.$ext" -o "$f"; echo "fetched $(basename "$f")"; }
  done
done
