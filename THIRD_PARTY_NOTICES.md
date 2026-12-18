# Third-party notices

Trailtype's own code is licensed under the GNU Affero General Public License,
version 3 (see [LICENSE](LICENSE)). It builds on the work below, which keeps its
own licence. Full licence texts are in [licenses/](licenses/). Installers and
app bundles ship this file and that folder next to the program.

## Shipped with the app

| Component | Used for | Licence | Source |
|---|---|---|---|
| Qwen3 1.7B (GGUF, Q8_0), Alibaba Cloud / Qwen team | Local language model (`llm.gguf`) | Apache-2.0 ([text](licenses/Qwen3-LICENSE.txt)) | https://huggingface.co/Qwen/Qwen3-1.7B-GGUF |
| llama.cpp and ggml, the ggml authors | Runs the language model | MIT ([text](licenses/llama.cpp-MIT.txt)) | https://github.com/ggml-org/llama.cpp |
| llama-cpp-2, llama-cpp-sys-2 (Rust bindings) | Rust bindings for llama.cpp | MIT or Apache-2.0 | https://github.com/utilityai/llama-cpp-rs |
| spellbook, Michael Davis | Reads Hunspell dictionaries | MPL-2.0 ([text](licenses/MPL-2.0.txt)); unmodified, source at the link | https://github.com/helix-editor/spellbook |
| English dictionary `en_US` (SCOWL), Kevin Atkinson and others | Word check | SCOWL/Ispell permissive licence ([text](licenses/dict-en_US-README.txt)) | https://github.com/LibreOffice/dictionaries/tree/master/en |
| German dictionary `de_DE_frami`, Franz Michael Baumann and others | Word check | GPL-2.0 or GPL-3.0 or OASIS; used under GPL-3.0 ([text](licenses/GPL-3.0.txt), [readme](licenses/dict-de_DE_frami-README.txt)) | https://github.com/LibreOffice/dictionaries/tree/master/de |
| Dutch dictionary `nl_NL`, OpenTaal | Word check | BSD-3-Clause or CC BY 3.0; used under BSD-3-Clause ([text](licenses/dict-nl_NL-LICENSE.txt)) | https://github.com/OpenTaal/opentaal-hunspell |
| Rust crates: hashbrown, thiserror, enumflags2, pin-project-lite | Engine | MIT or Apache-2.0; used under Apache-2.0 ([text](licenses/Apache-2.0.txt)) | https://crates.io |
| Rust crates: tracing, tracing-core, Tokio contributors | Engine (via llama-cpp-2) | MIT ([text](licenses/MIT-tracing.txt)) | https://github.com/tokio-rs/tracing |
| Rust crate: foldhash, Orson Peters | Engine | Zlib ([text](licenses/Zlib-foldhash.txt)) | https://github.com/orlp/foldhash |
| Rust standard library | Engine | MIT or Apache-2.0; used under Apache-2.0 | https://github.com/rust-lang/rust |

Exact crate versions are in `engine/Cargo.lock`.

## The word model (`model.ttlm`)

`model.ttlm` is generated on your machine by `proto/trailtype/export.py`
(or bundled in the Windows installer). It holds word frequencies and word-pair
statistics derived from the data below, all of which allow commercial use. The
generated model is licensed **CC BY-SA 4.0** ([text](licenses/CC-BY-SA-4.0.txt)),
separately from the program.

* **wordfreq** by Robyn Speer, data under CC BY-SA 4.0
  (https://github.com/rspeer/wordfreq). wordfreq contains data from Google
  Books Ngrams (http://books.google.com/ngrams), the Leeds Internet Corpus,
  Wikipedia, ParaCrawl, OPUS OpenSubtitles 2018 (attribution: OpenSubtitles,
  http://www.opensubtitles.org/), and the SUBTLEX word lists by Marc Brysbaert
  et al. (SUBTLEX-US, -UK, -DE, -NL; freely available data,
  http://crr.ugent.be/programs-data/subtitle-frequencies).
* **Universal Dependencies** treebanks, CC BY-SA 4.0
  (https://universaldependencies.org/): UD_English-EWT, UD_German-GSD,
  UD_Dutch-Alpino and UD_Dutch-LassySmall (training sets).

UD_English-GUM (CC BY-NC-SA 4.0) and UD_German-HDT (text for academic use
only) are deliberately **not** used to train the shipped model.

## Development data in this repository (not shipped)

* `eval/fast-synth.tsv` and `eval/bench-lines.tsv` contain sentences from
  Universal Dependencies test sets (English EWT and GUM, German GSD, Dutch
  Alpino and LassySmall) with synthetic typing errors. They are not covered by
  the AGPL. They keep the licence of their source treebank: CC BY-SA 4.0, and
  CC BY-NC-SA 4.0 for the GUM sentences (non-commercial use only).
* All other evaluation files in `eval/` are original to this project.
* `scripts/fetch_data.sh` downloads the corpora and dictionaries from their
  publishers. They are not part of this repository.

## Build tools (not shipped)

Inno Setup (Windows installer), the Python packages in `proto/pyproject.toml`
and Rust build-time crates (proc-macro2, quote, syn, unicode-ident,
thiserror-impl, enumflags2_derive, tracing-attributes) are only used to build
or test Trailtype.
