# Roadmap

Trailtype fixes typos behind your cursor, on your own computer, with no lag
and nothing sent anywhere. That promise doesn't change. This is the plan to
get it on more machines, in more languages, and better at what it does.
Order within a stage is rough priority. Dates are deliberately left out.

## Now: first public release

- **macOS menu bar app** ([#1](https://github.com/cogwal/trailtype/issues/1)):
  on/off, pause, statistics, settings, about.
- **Windows tray app** with the same menu, settings and statistics.
- **Signed releases**: a notarized Mac app (DMG) and a signed Windows
  installer, so neither system warns about an unknown developer.
- **Smaller download**: fetch and verify the language model on first start
  instead of a 1.8 GB installer.
- **Automatic updates** on both platforms.

## Next: faster and better

- **Speed on Windows**: run the model on the GPU (Vulkan or DirectML) and
  trim the CPU path, so Windows gets every check the Mac has (model-ranked
  candidates and the end-of-line check) without adding lag.
- **Word boundaries and bursts**: "tot ype" → "to type", and several slips in
  a row.
- **Correction level** ([#2](https://github.com/cogwal/trailtype/issues/2)),
  steps 1 and 2: typos only, or typos plus light grammar.
- **Personal word list**: names and jargon Trailtype should leave alone,
  learned from what you undo, stored locally.

## Later: everywhere, in every language

- **Many more languages**: beyond English, with automatic language detection
  per sentence and mixed-language typing. Each language ships only when it
  meets the same quality bar as English.
- **Linux** support (IBus/Fcitx and Wayland/X11).
- **Rewrite level** (#2, step 3): rewrite sentences that make no grammatical
  sense, with undo for the whole line.
- **Learns your typing**: adapts to your own slips and keyboard, on your
  machine only.
- **A dedicated small model** trained for typo correction: faster on any CPU,
  a smaller download, and a step towards phones.
- **Wider app coverage**: input-method integration (Text Services Framework on
  Windows, an input method on macOS) for apps that hide their text today.

## Always

- Local only: the helper has no network access, and typed text is never stored.
- Every release is measured on public benchmarks in `eval/` and `bench/`:
  no lag on Space or Return, and no new false corrections on clean text.
