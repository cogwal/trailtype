# Trailtype

Trailtype is a local typing assistant for macOS. It checks words behind the
caret and repairs likely typing slips, including moved word boundaries.
Double-tap Right Option to undo a correction and block that pair in future.

The macOS build uses a Swift event tap and a separate Rust helper with
English, German and Dutch dictionaries, a keyboard model and a local
language model. A Windows preview (editor and system-wide Live mode) is in
`platform/windows`. This is a development build.
See the [macOS guide](platform/macos/app/README.md), [offline evaluation
guide](eval/README.md) and [current work and results](docs/NIGHT.md).

## Offline checks on a configured Mac

```bash
(cd platform/macos/app && ./build.sh && ./test.sh --pipe)
python3 scripts/check_span_pipe.py
```

These checks do not start the event tap. The pipe test uses the installed
local models and a temporary synthetic test trace.

## Python reference

```bash
scripts/fetch_data.sh                 # open corpora → ~/data/ud (not committed)
cd proto
python3 -m venv .venv && . .venv/bin/activate
pip install -e '.[dev]'
pytest -q                             # rule tests (first run builds the LM, ~20 s)
python -m trailtype.evaluate          # precision / recall / false fixes per 1k words
python -m trailtype.demo              # type sentences, see what it would fix
```

## License

Copyright (C) 2026 Sander Walstock.

Trailtype is free software: you can redistribute it and/or modify it under the
terms of the [GNU Affero General Public License, version 3](LICENSE). If you
ship Trailtype, or a product that includes it, you must keep the copyright
notices and publish your complete source code under the same licence.

Want to use Trailtype in a closed-source or commercial product without those
terms? Commercial licences are available: open an issue or contact the author
through GitHub.

Trailtype builds on llama.cpp, the Qwen3 model, Hunspell dictionaries,
wordfreq and Universal Dependencies. See
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for their licences and credits.
Contributions are welcome under the terms in [CONTRIBUTING.md](CONTRIBUTING.md).
