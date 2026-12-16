# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.5.5] - 2026-12-16

### Added

- Optional native `bbpe` CLI distributed as a separate PyPI package
  (`bbpe_tokenizer_cli`), installable through the `bbpe_tokenizer[cli]` extra.
- Release workflow now builds and smoke-tests CLI wheels and sdist across
  Linux, musllinux, macOS and Windows before publishing, with a publish guard
  that refuses conflicting artifacts for an already-published version.

## [0.5.4] - 2026-11-28

### Fixed

- Stabilize timing-sensitive cancellation and GIL-release regression tests so
  strict release gates validate behavior without depending on runner speed.

## [0.5.3] - 2026-11-28

### Fixed

- Limit prebuilt Windows wheels to x64; the `sonic-simd` dependency used by
  `sonic-rs` does not build for 32-bit x86 Windows.

## [0.5.2] - 2026-11-28

### Fixed

- Build the Python extension before strict PyPI release checks so the
  `python-base` and `inference-cpu` gates run against the current source.

## [0.5.1] - 2026-11-28

### Added

- PyPI publishing for `bbpe_tokenizer`, including platform wheels for
  supported CPython versions, an sdist and Trusted Publishing.
- Local `.env`-backed PyPI publishing script with a non-uploading dry-run mode.

## [0.5.0] - 2026-11-28

### Added

- Read-only `TokenBuffer` encoding APIs with `memoryview` and NumPy support.
- One-shot CPU int32 DLPack handoff through `DLPackTokens`.
- Cooperative inference executor with cancellation, fork initialization and
  bounded thread-pool reuse.
- Shared quality gates, version checks, wheel/sdist install smoke tests and
  unified build verification.
- Expanded regression coverage for cancellation, model export, decode safety,
  benchmark tooling and release policy.

### Fixed

- Atomic model export cancellation and final sweep export responsiveness.
- Negative decode IDs and oversized heuristic decode table allocation.
- Corpus input/output alias rejection and staged sample/held-out commits.
- Checkpoint rollback error reporting and inference cancellation boundaries.

## [0.1.0] - 2026-11-10

First public release.

### Added

- Rust library and `bbpe` CLI with subcommands `train`, `sweep`, `cut`,
  `sample`, `compare`, `inspect`, `encode`, `decode`.
- Byte-level BPE training over JSONL and plain-text corpora with a streaming,
  bounded-memory line reader.
- Sampling-based training for out-of-core corpora, with held-out split output
  and a pre-flight memory budget check.
- `cut`: derive any smaller vocabulary from a `K_max` model without retraining.
- Deterministic merges and token ids, independent of thread count.
- Model contract v1 (`format = "bbpe-rs-model"`, `format_version = 1`) with
  provenance metadata (git commit, corpus counters, sampling parameters,
  pre-tokenizer pattern) and on-load self-consistency validation.
- v0 → v1 model migration via `bbpe inspect --migrate`.
- Python package `bbpe_tokenizer` with `BBPETokenizer`, `BBPETrainer`,
  `TokenizerGlobalConfig`, `BBTokenizer`, corpus readers and
  `UTF8StrictLogitsProcessor` (optional, requires `torch` + `transformers`).
- GIL-released training and encoding, with `Ctrl+C`, `CancellationToken` and
  `timeout` support.
- Legacy command aliases (`train_vocab`, `sweep_vocab`, `cut_vocab`,
  `sample_corpus`, `inspect_model`, `compare_merges`); deprecated and slated
  for removal in a future major release.

### Known limitations

- Throughput figures are measured on Chinese web text; English- or
  code-heavy corpora should be re-benchmarked.
- Peak memory is modelled as `9.2 × corpus bytes`; for corpora far above the
  validated 8.28 GB, run a sampled pilot before a full job.
- `encode` accepts `&str` only (matching `tiktoken`); byte-level input is not
  exposed directly.
- CLI exit status is `0` when every corpus line is skipped; check the reported
  counters when a run produces a degenerate model.

[Unreleased]: https://github.com/hoare211/bbpe_rs/compare/v0.5.5...HEAD
[0.5.5]: https://github.com/hoare211/bbpe_rs/releases/tag/v0.5.5
[0.5.4]: https://github.com/hoare211/bbpe_rs/releases/tag/v0.5.4
[0.5.3]: https://github.com/hoare211/bbpe_rs/releases/tag/v0.5.3
[0.5.2]: https://github.com/hoare211/bbpe_rs/releases/tag/v0.5.2
[0.5.1]: https://github.com/hoare211/bbpe_rs/releases/tag/v0.5.1
[0.5.0]: https://github.com/hoare211/bbpe_rs/releases/tag/v0.5.0
[0.1.0]: https://github.com/hoare211/bbpe_rs/releases/tag/v0.1.0
