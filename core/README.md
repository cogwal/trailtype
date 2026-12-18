# trailtype-core (Rust)

The decoder as a dependency-free Rust library with a C ABI
(`include/trailtype.h`). Port of the Python reference in `proto/`; the golden
test checks both produce identical output.

```bash
# model + golden cases from the Python side (needs scripts/fetch_data.sh once)
cd proto && python -m trailtype.export --model ../core/data/model.ttlm --golden ../core/data/golden.tsv
cd ../core
cargo test --release                      # unit + golden (450 streams, identical to Python)
cargo run --release --bin tt-bench -- data/model.ttlm "I saw teh cat today ."
cc tests/c/smoke.c -Iinclude target/release/libtrailtype_core.a -lpthread -ldl -lm -o smoke && ./smoke
```

Current numbers (Linux x86, release): 0.05 ms/token, model load 0.5 s,
~220 MB RSS (candidate index and hash maps; to shrink with an FST later).

No networking, no file I/O except reading the model.
