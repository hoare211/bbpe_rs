# bbpe_rs

[![CI](https://github.com/hoare211/bbpe_rs/actions/workflows/quality.yml/badge.svg)](https://github.com/hoare211/bbpe_rs/actions/workflows/quality.yml)
[![PyPI](https://img.shields.io/pypi/v/bbpe_tokenizer.svg)](https://pypi.org/project/bbpe_tokenizer/)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)

A byte-level BPE tokenizer trainer and encoder written in Rust, with Python
bindings. It is built for corpora that do not fit in memory and for pipelines
that need a reproducible model artifact instead of a black box.

`bbpe_rs` trains a vocabulary from raw JSONL or plain text, exports tokenizers
at any smaller size without retraining, and encodes/decodes with a
deterministic Rust core. A model is a plain JSON file carrying its own
provenance (git commit, corpus statistics, pre-tokenizer pattern) and is
validated for self-consistency on load.

> **Status: 0.6.1 (pre-1.0).** The model format is stable; the public API may
> still change between minor releases.

中文说明见 [README.zh-CN.md](https://github.com/hoare211/bbpe_rs/blob/main/README.zh-CN.md)。

## Highlights

- **Streaming corpus reader** — JSONL or plain text is processed line by line,
  so corpus size is limited by disk, not by RAM.
- **Out-of-core training** — add `--sample-rate` to train on a random sample of
  a corpus much larger than memory, with an independent held-out split for
  acceptance checks.
- **Export without retraining** — train once at `K_max`, then `bbpe cut` to
  derive any smaller vocabulary with identical merge order.
- **Deterministic** — same corpus and parameters produce the same merges and
  token ids, independent of thread count.
- **Reproducible artifacts** — each model records the build commit, corpus
  counters, sampling parameters and pre-tokenizer pattern; `bbpe inspect`
  re-checks them and reports failures with a non-zero exit code.
- **Python bindings** — training and long encodes release the GIL, support
  `Ctrl+C`, `CancellationToken` and `timeout`.
- **TokenBuffer / DLPack** — consume large encoded outputs as a read-only
  contiguous buffer or transfer ownership to a CPU tensor without a Python list.
- **Rust core without `unsafe`** — FFI-specific `unsafe` is isolated in the
  Python binding layer.

## Quick start

Requirements: Rust 1.85+ (edition 2024). Python 3.9+ only for the bindings (Python 3.8 users: use 0.6.0).

```bash
git clone https://github.com/hoare211/bbpe_rs.git
cd bbpe_rs

# CLI only: does not pull in pyo3, builds faster
cargo build --release --no-default-features
```

Create a tiny corpus and train a vocabulary:

```bash
mkdir -p data output
for _ in $(seq 1 100); do
  printf '{"text": "hello world 你好世界"}\n{"text": "byte pair encoding merges frequent pairs"}\n{"text": "分词器需要足够多样的语料"}\n'
done > data/train.jsonl

./target/release/bbpe train \
    --input data/train.jsonl --format jsonl \
    --vocab 300 --output output/vocab.json

./target/release/bbpe inspect output/vocab.json
./target/release/bbpe encode --model output/vocab.json --text 'hello world'
./target/release/bbpe decode --model output/vocab.json --ids 104,101,108   # hel
```

`--vocab 300` means 256 base bytes plus 44 merges. The three repeated lines
above are only a smoke-test corpus; train on your own data for real use.

The same commands are available as standalone binaries (`train`, `inspect`,
`encode`, `decode`, …) and as `bbpe <subcommand>`. Run `bbpe --help` or
`bbpe <subcommand> --help` for all options (`bbpe --version` reports the program
version, not `format_version`).

### Large corpora

```bash
./target/release/bbpe train \
    --input data/large.jsonl --format jsonl \
    --vocab 100256 --output output/vocab_100k.json \
    --sample-rate 0.2 --heldout-rate 0.005 --heldout-out output/heldout.jsonl
```

Without `--sample-rate` (or with `--sample-rate 1`) the trainer runs an exact
full-corpus pass. A fractional `--sample-rate` draws a line-level random sample
and writes the held-out split separately.
Peak RSS is approximately `9.2 × training-corpus bytes`; the trainer performs a
memory pre-check and refuses to start with a suggested down-sampling command
instead of running into OOM.

### Python

```bash
pip install bbpe_tokenizer

# From a source checkout (Rust 1.85+ required):
pip install maturin
maturin develop --release        # or: pip install .
```

```python
from pathlib import Path
from bbpe_tokenizer import BBPETokenizer, BBPETrainer, TrainerConfig, JsonlFileReader

# Tiny sample corpus (replace with your own data for real training)
Path("data").mkdir(exist_ok=True)
Path("data/train.jsonl").write_text(
    '{"text": "hello world 你好世界"}\n' * 100, encoding="utf-8"
)

# Train
trainer = BBPETrainer(TrainerConfig(vocab_size=300))
trainer.train(JsonlFileReader.static_text("data/train.jsonl"))
Path("output").mkdir(exist_ok=True)
trainer.save("output/vocab.json")

# Encode / decode
tok = BBPETokenizer("output/vocab.json")
ids = tok.encode_ordinary("hello world")
print(ids, tok.decode(ids))
```

`torch` and `transformers` are optional and only needed for
`UTF8StrictLogitsProcessor`:

```bash
pip install "bbpe_tokenizer[logits]"
```

For large outputs, avoid materializing a Python `list[int]`:

```python
buf = tok.encode_ordinary_parallel_buffer(text, num_threads=8)
view = memoryview(buf)  # read-only, contiguous int32
```

`encode_ordinary_dlpack(text)` provides a one-shot CPU int32 handoff for
`torch.from_dlpack(...)`. NumPy is optional: `pip install "bbpe_tokenizer[numpy]"`.

### CLI

The default Python package does not install a `bbpe` command. Install the native
CLI together with the Python API through the `cli` extra:

```bash
pip install "bbpe_tokenizer[cli]"
```

Or install only the standalone native CLI (no Python API package, no `jinja2`):

```bash
pip install bbpe_tokenizer_cli
```

The installed `bbpe` executable is a native binary and does not start Python or
import the extension module at runtime. Upgrade the combination together with
`pip install --upgrade "bbpe_tokenizer[cli]"`; extras are not sticky, so include
`[cli]` on later upgrades. Remove both packages with
`pip uninstall bbpe_tokenizer bbpe_tokenizer_cli`. If a Cargo-built `bbpe` is
also on `PATH`, use `command -v bbpe` to confirm which one runs.

## Performance

Indicative numbers from a single 43 GB RAM machine with an SSD, Chinese
web text, 100K vocabulary. They are measurements, not guarantees.
On a separate 141 GiB RAM host with the default Chinese pattern (identical
token IDs), 0.6.1 improves `encode_ordinary` throughput over 0.6.0 by +8.0%
(150k model) to +8.9% (100k model) with 8 processes, and 50 MiB single-string
1-thread encoding by +11.5%; training throughput is unchanged from 0.6.0.
Custom regex patterns may segment differently after the `fancy-regex` 0.22
upgrade; see
[CHANGELOG.md](https://github.com/hoare211/bbpe_rs/blob/main/CHANGELOG.md).

| Workload | Throughput |
|---|---|
| Training (8.28 GB JSONL corpus) | ~3.7 MB/s |
| Corpus sampling | ~56 MB/s |
| Peak RSS during training | ≈ 9.2 × corpus bytes |

Run the bundled benchmark to measure your own hardware:

```bash
cargo run --release --bin bench -- data/corpus.jsonl 2256 2
```

## Model format

A model is a single JSON document (`format = "bbpe-rs-model"`,
`format_version = 1`) containing the byte vocabulary, the ordered merge list,
the pre-tokenizer pattern, special tokens and a `meta` block. Legacy v0 models
(without `format`/`pre_tokenizer_pattern`) can be migrated:

```bash
bbpe inspect --migrate legacy_tokenizer.json vocab_v1.json --pattern "<training pattern>"
```

## Project layout

```text
src/            Rust library, CLI dispatch and subcommands
python/         Python package (thin wrapper over the Rust extension)
tests/          Rust integration tests and pytest suites
bench/          large-corpus preparation and encoding benchmarks
examples/       small Rust probes
scripts/        shared quality gates and release tooling
docs/           usage manual (Chinese)
```

## Documentation

- [docs/使用说明.md](https://github.com/hoare211/bbpe_rs/blob/main/docs/%E4%BD%BF%E7%94%A8%E8%AF%B4%E6%98%8E.md) — full usage manual: CLI reference,
  Python API, model contract, troubleshooting (Chinese).
- [README.zh-CN.md](https://github.com/hoare211/bbpe_rs/blob/main/README.zh-CN.md) — Chinese README.
- [CHANGELOG.md](https://github.com/hoare211/bbpe_rs/blob/main/CHANGELOG.md) — release notes and interface migration notes.

## Publishing (maintainers)

Pushing an exact product tag such as `v0.6.1` triggers
[`.github/workflows/pypi.yml`](https://github.com/hoare211/bbpe_rs/blob/main/.github/workflows/pypi.yml). The workflow runs the
strict release gates, builds platform wheels and sdists for both the Python API
(`bbpe_tokenizer`) and the native CLI (`bbpe_tokenizer_cli`), installs and smoke
tests each CLI artifact, then publishes the CLI package first and the API
package last through Trusted Publishing. Before the first release, open
**Publishing** in the PyPI account sidebar and add pending publishers for both
`bbpe_tokenizer` and `bbpe_tokenizer_cli` with owner `hoare211`, repository
`bbpe_rs`, workflow `pypi.yml`, and environment `pypi`. Each first upload creates
its project. Create a GitHub environment named `pypi` as well; protection rules
can be added there later. The API package pins the matching CLI version through
its `cli` extra.

For local current-platform API and CLI wheels/sdists, run:

```bash
scripts/publish-pypi.sh --dry-run   # validate and build without uploading
scripts/publish-pypi.sh             # upload using PYPI_TOKEN from .env
```

The local script publishes the CLI package before the API package, checks
already-published files for the same version and refuses content mismatches, and
only uploads missing artifacts. Local publishing requires a clean worktree and an
exact `v<version>` tag at `HEAD`. Never move an already-published tag or reuse a
PyPI version. The local token must have upload permission for both packages, or
use separate credentials per package.

## Contributing

See [CONTRIBUTING.md](https://github.com/hoare211/bbpe_rs/blob/main/CONTRIBUTING.md). Security reports: [SECURITY.md](https://github.com/hoare211/bbpe_rs/blob/main/SECURITY.md).

## License

Licensed under either of

- Apache License, Version 2.0 ([LICENSE-APACHE](https://github.com/hoare211/bbpe_rs/blob/main/LICENSE-APACHE))
- MIT license ([LICENSE-MIT](https://github.com/hoare211/bbpe_rs/blob/main/LICENSE-MIT))

at your option. This is the usual Rust dual-license arrangement: you may pick
whichever license suits your project.

Unless you explicitly state otherwise, any contribution intentionally submitted
for inclusion in this work by you, as defined in the Apache-2.0 license, shall
be dual licensed as above, without any additional terms or conditions.
