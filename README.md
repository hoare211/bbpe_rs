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

> **Status: 0.6.0 (pre-1.0).** The model format is stable; the public API may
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

## Installation

| I want to use… | Install | What you get |
|---|---|---|
| Python only | `python -m pip install bbpe_tokenizer` | Python API, no CLI or Torch |
| CLI only | `python -m pip install bbpe_tokenizer_cli` | Native `bbpe` only; no Python API or runtime imports |
| Python and CLI | `python -m pip install "bbpe_tokenizer[cli]"` | Python API and the matching native `bbpe` |
| Rust library | `cargo add bbpe_rs` | Rust API, no PyO3 by default; see the [crate documentation](https://docs.rs/bbpe_rs/) |
| CLI via Cargo | `cargo install bbpe_rs --locked --bin bbpe` | Only `bbpe` on `PATH`, not generic names such as `cut` |

The pip packages require Python 3.8+ to install. Installing a matching wheel
requires no Rust toolchain; source builds use Rust 1.85+ (edition 2024).
The `full` release archive also ships the eight standalone subcommands, old
aliases and four advanced tools; the `v2` demo archive ships only `train` and
`inspect`. Benchmarks and probes are not alternative supported training APIs.
See [distribution details](https://github.com/hoare211/bbpe_rs/blob/main/docs/使用说明.md#3-安装与构建).

## Quick start

### CLI

After installing the native `bbpe` command, create a tiny corpus and train:

```bash
(
  set -euo pipefail
  work=$(mktemp -d)
  trap 'rm -rf "$work"' EXIT
  mkdir -p "$work/output"
  for _ in $(seq 1 100); do
    printf 'hello world 你好世界\nbyte pair encoding merges frequent pairs\n'
  done > "$work/train.txt"
  model="$work/output/vocab.json"

  bbpe train --input "$work/train.txt" --format text --vocab 300 --output "$model"
  bbpe inspect "$model" --validate-only
  bbpe encode --model "$model" --text '你好世界' --json |
    bbpe decode --model "$model" --ids-stdin --raw
  printf '\n'
)
```

The smoke-test corpus is deliberately small. Without special tokens,
`--vocab 300` requests up to 44 merges on top of 256 base bytes. To see the
available options, run `bbpe --help` or `bbpe train --help` (also
`bbpe help train`). For scripts, use `--json`; `decode --raw` preserves
whether the decoded text ends in a newline. `bbpe --version` reports the program
version, not the model's `format_version`. For a source checkout, build just the
unified command with `cargo build --release --locked --bin bbpe` and invoke
`./target/release/bbpe` instead.

### Large corpora

With your own input file `data/large.jsonl` (one `{"text": "..."}` object per line):

```bash
bbpe train \
    --input data/large.jsonl --format jsonl \
    --vocab 100256 --output output/vocab_100k.json \
    --sample-rate 0.2 --heldout-rate 0.005 --heldout-out output/heldout.jsonl
```

With neither sampling nor a held-out split, training uses the full corpus.
`--sample-rate` selects a random sample by line. With only `--heldout-rate`
and `--heldout-out`, all remaining lines are used for training. To use
`--max-bytes` or keep `--sample-out` without subsampling, pass `--sample-rate 1`.
The trainer estimates peak RSS as `9.2 × training-corpus bytes` and can reject
a job before training if the estimated memory exceeds the available budget.

### Python

After installing the Python package, run this standalone example:

```python
from pathlib import Path
from tempfile import TemporaryDirectory

from bbpe_tokenizer import BBPETokenizer, BBPETrainer, TextFileReader, TrainerConfig

with TemporaryDirectory() as tmp:
    root = Path(tmp)
    corpus = root / "train.txt"
    model = root / "vocab.json"
    corpus.write_text("hello world 你好世界\n" * 100, encoding="utf-8")

    trainer = BBPETrainer(TrainerConfig(vocab_size=300))
    trainer.train(TextFileReader(corpus))
    trainer.save(model)

    tok = BBPETokenizer(model)
    ids = tok.encode_ordinary("你好世界")
    assert tok.decode(ids) == "你好世界"
    print(ids)
```

This block creates its own corpus and output in a temporary directory. It does not
need the CLI, Torch, or a `PYTHONPATH` override. `BBPETokenizer` is also available
from `bbpe_tokenizer.bbpe_rs` for callers that prefer the extension module path.

In the same Python session, `tok` is still usable after the temporary model file
is removed. For large outputs, avoid materializing a Python `list[int]`:

```python
text = "你好世界\n" * 10_000
buf = tok.encode_ordinary_parallel_buffer(text, num_threads=2)
view = memoryview(buf)  # read-only, contiguous int32
```

`encode_ordinary_dlpack(text)` provides a one-shot CPU int32 handoff for
`torch.from_dlpack(...)`. NumPy is optional: `pip install "bbpe_tokenizer[numpy]"`.

Installing `bbpe_tokenizer[logits]` adds `torch` and `transformers` for the optional
`UTF8StrictLogitsProcessor`. Use a `BBTokenizer` wrapper, not the native
`BBPETokenizer`; the processor constrains UTF-8 byte continuations, not all
Unicode validity. See the [CPU example](https://github.com/hoare211/bbpe_rs/blob/main/docs/使用说明.md#82-高层-bbtokenizer).

### Install from source or upgrade

In a source checkout, use `python -m pip install .` for the API, or
`maturin develop --release` inside an active virtual environment with `maturin`
installed. To upgrade the combined pip install, keep the extra:
`python -m pip install --upgrade "bbpe_tokenizer[cli]"`. Remove both packages
with `python -m pip uninstall bbpe_tokenizer bbpe_tokenizer_cli`. If a Cargo-built
`bbpe` is also on `PATH`, use `command -v bbpe` to confirm which one runs.

## Performance

Indicative numbers from a single 43 GB RAM machine with an SSD, Chinese
web text, 100K vocabulary. They are measurements, not guarantees.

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
(without `format`/`pre_tokenizer_pattern`) can be migrated. Save the original
training regex in `training-pattern.txt` before running the migration:

```bash
bbpe inspect --migrate legacy_tokenizer.json vocab_v1.json --pattern "$(cat training-pattern.txt)"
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

- [Usage manual](https://github.com/hoare211/bbpe_rs/blob/main/docs/使用说明.md) — CLI reference,
  Python API, model contract, and troubleshooting (Chinese).
- [README.zh-CN.md](https://github.com/hoare211/bbpe_rs/blob/main/README.zh-CN.md) — Chinese README.

## Publishing (maintainers)

Pushing an exact product tag such as `v0.6.0` triggers
[`.github/workflows/pypi.yml`](.github/workflows/pypi.yml). The workflow runs the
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
