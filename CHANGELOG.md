# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.6.1] - 2026-12-25

This release speeds up BPE encoding (five default-on core optimizations plus
`fancy-regex` 0.22) and fixes review findings in the new lookup tables and
short-input Python paths. The model format remains `format_version = 1`, and
models trained with the default pre-tokenizer pattern have identical merges to
0.6.0.

### Interface compatibility and migration

- Minimum Python version is now 3.9 (`requires-python >=3.9`) following the PyO3
  0.30.1 upgrade. CPython 3.8 wheels are no longer published and CPython 3.8
  users should stay on 0.6.0. The PyPI `cli` extra continues to pin the matching
  `bbpe_tokenizer_cli` version.
- `fancy-regex` is upgraded from 0.18 to 0.22. The default Chinese pre-tokenizer
  pattern produces identical merges and token IDs on the tested corpora, but
  custom regex patterns can segment differently under 0.22, changing token IDs
  and offsets; pin `0.6.0` to reproduce results from the older regex engine.
- PyO3 moves to `0.30.1` for Python extension builds. Pure Rust users building
  with default features (`python-extension` off) are unaffected by PyO3.

### Changed — encoding

The five optimizations below are enabled by default and are verified on the
default Chinese pattern to produce the same token IDs as 0.6.0. Each keeps a
process-level A/B switch (`=A` selects the 0.6.0 behavior). Switches are
read once per process and are for diagnostics only; leave them unset in
production.

- **I3b** base byte-pair lookups use a 65,536-entry direct table instead of
  hashing `merges_fast` (`BBPE_VARIANT_I3B_BYTE_TABLE=A` for legacy hash lookup).
  The table is disabled automatically for models containing negative merge
  products.
- **S21 compact heap item** merge candidates use 16-byte (`4 x u32`) heap items
  instead of 24-byte items (`BBPE_VARIANT_S21_MERGE_ITEM=A` for legacy layout).
- **S21 short-chunk workspace** chunks of at most 64 bytes use a stack workspace
  instead of the thread-local heap workspace (`BBPE_VARIANT_S21_SHORT_CHUNK=A`).
- **S21 single-token direct-hit table** vocabulary entries of 3–64 bytes that
  pass load-time self-verification against reference BPE can be emitted
  directly. Table construction is bounded by total work and a process-wide
  concurrent worker budget; special tokens and unverified entries are excluded
  (`BBPE_VARIANT_S21_SINGLE_HIT=A` to disable the table).
- **S21 Python short-text path** short inputs below the interrupt-size threshold
  run synchronously on a borrowed `&str` instead of the worker executor
  (`BBPE_VARIANT_S21_PY_SHORT=A` for the legacy executor path).

Measured on the same host and compiler (`rustc 1.100.1`, Chinese web text,
default Chinese pattern, identical token IDs; measurements, not guarantees):

- `compare_engines` (8 processes, single-thread `encode_ordinary`, ~1.07 GB
  text, 3-round Latin-square medians): 150k model `63.25 -> 68.32 MB/s` (+8.01%),
  100k model `64.10 -> 69.81 MB/s` (+8.91%) versus 0.6.0.
- `bench_encode.py` (50 MiB single string): 1-thread `encode_ordinary`
  `10.75 -> 11.99 MB/s` (+11.5%); parallel encoding improves by +13.0% / +6.5% /
  +6.4% at 4 / 8 / 16 threads (`27.47 -> 31.05`, `42.17 -> 44.90`,
  `56.50 -> 60.10 MB/s`). Median P50 latency `0.0770 -> 0.0719 ms` (-6.6%), peak
  RSS essentially flat.
- Training on the default pattern is unchanged within run-to-run variance
  versus 0.6.0 (`48T -2.21%`, `8T +0.35%`, 1 GiB 8T `-0.03%` pure training time),
  and trained `vocab` / `merges` / `pre_tokenizer_pattern` match 0.6.0.

### Fixed

- Generic merge workspace reuse now clears the binary heap before loading a new
  chunk so stale candidates from an earlier chunk cannot leak into merges.
- Chunk-memo state is isolated correctly when switching models, and single-hit
  table construction enforces a process-shared concurrent worker limit
  (including the calling thread) together with a bounded total work budget.
- Models with negative merge products (possible when loaded with
  `validate=false`) disable the base byte-pair direct table and other
  ID-sign-dependent fast paths, keeping encoding identical to reference BPE.
- Short Python `encode` / `encode_ordinary` paths now run the process-ownership
  check before encoding, release the GIL during encoding, and preserve
  `allowed_special` resolution semantics.
- Benchmark-only maintenance: fixed benchmark dump side effects and allocation
  counter accounting under `bench-attribution`; `BBPE_S21_NO_MEMO=1` is available
  to disable the chunk memo for pure-merge microbenchmarks without changing
  output. Attribution counters/hooks remain behind `bench-attribution` and are
  not part of release wheels.

## [0.6.0] - 2026-12-24

This release combines a training and inference performance overhaul with a
public-interface pass. The model format (`format_version = 1`), merge order,
existing model files and existing public APIs are unchanged.

### Interface compatibility and migration

- `bbpe sweep` checks all export paths against the source model, held-out corpus,
  and each other before writing any model. Unrelated existing outputs may still
  be replaced. Training checks invalid requests before saving samples; a valid
  sample can still remain if the subsequent training phase fails.
- CLI single-value flags and positional arguments no longer use the last value
  when repeated. Remove surplus values from scripts, including mixed old and new
  sampling flag names. For budgeted analysis of the entire training stream, set
  `--sample-rate 1` or `sample_rate=1.0` explicitly; a positive held-out rate alone
  uses all remaining rows for training.
- `bbpe help <command>` and `<command> --help` explain individual commands;
  `bbpe --version` reports the program version, not the model format version.
  Use `decode --ids-stdin --raw` to pipe encoding JSON back to exact text.
- `vocab_size` still counts actual entries. Use `id_span` for the number of rows
  needed to index original token IDs, including special IDs preserved by cuts.
  `cut` and `sweep` still interpret `--vocab` and `--vocabs` as ordinary entries
  (`256 + merges`).
- `from bbpe_tokenizer import BBPETokenizer, Encoding` now works; the original
  extension import remains valid. For Rust, prefer checked encode methods and
  `encode_ordinary_batch_checked` when incomplete output is unacceptable.
  Trainer pre-tokenizer setters preserve a completed model and take effect on
  the next reset; use `with_pattern` or `rewrite_pattern` to edit a model copy.
- New Python dialogue configurations use `chat_template_version=2`: the default
  template and safe SFT encoding use the same turn layout. Checkpoints without a
  version retain v1 rendering and SFT behavior; custom Jinja templates remain
  separate from safe SFT encoding.

### Added

- Training completion state: a trainer now accumulates merges into a local working
  copy and commits to `state` only after every stage succeeds. `save()` /
  `save_with_options()` refuse an untrained, cancelled or failed trainer with the
  new `BbpeError::TrainingNotComplete`; `is_trained()` reflects completion rather
  than "merges non-empty", so a legitimately zero-merge model counts as trained and
  a cancelled run does not. A cancelled trainer can be retrained without `reset()`.
- `BbpeError::Cancelled` carries a `stage` field naming where cancellation was
  observed (`read/pretokenize`, `build_index`, `apply_merge`, `gc`, `select`, ...).
- Cancellation checkpoints inside the per-batch pre-tokenizer closure, `build_index`,
  `apply_merge`, `gc_arena`, `gc_freeze`, and the BPE initial-candidate / output scans.
- Capacity hardening: inverted-list node indices must stay strictly below the
  `u32::MAX` sentinel, `vocab_size` is validated against `i32::MAX` at construction
  and train entry, word weights use a checked `u64 -> i64` conversion, and global
  pair counts use checked add / sub that report the round and pair on failure.

### Changed — training

End-to-end training on the same 9.95 GB sample (150,000 merges, diagnostics off)
is **2.18× faster** at 48 threads (`2886.7 s → 1322.3 s`, −54.2%) and **1.86×
faster** at 8 threads (`3826.9 s → 2056.7 s`, −46.3%); the 1 GiB sample at 8
threads went from `432.3 s → 296.6 s` (−31.4%). All full-corpus models are
merge-for-merge identical to the 0.5.5 output. Peak RSS on the full 9.95 GB
sample increased by 4.3–4.9 GiB because the arena GC now defers rebuilds; on the
1 GiB sample it decreased by 1.41 GiB. The opt-in optimisations below are the
defaults; each measured number comes from its own single-variable A/B run.

- **T1a** initial byte-pair statistics use a 65,536-entry dense table for the three
  load passes (on high-uniqueness corpora this stage is −13%;
  legacy: `BBPE_VARIANT_T1A_DENSE=A`).
- **T1b** word-frequency buckets are scanned in place instead of first building a
  merged hash table: stage 1 (read + pre-tokenize + merge word freqs) dropped from
  314/312 s to 230/224 s (−27%) and peak RSS by 1.0 GiB
  (legacy: `BBPE_VARIANT_T1B_BUCKET=A`).
- **T3a** top-K heap refill replaces the root only when a candidate beats the worst
  retained entry and reserves `min(K, entries)` instead of `K + 1` (rebuild
  −39% to −48% at >K / <K; legacy: `BBPE_VARIANT_T3A_REFILL=A`). Note: exactly-`K`
  non-zero entries is a synthetic boundary where the legacy path is ~26% faster;
  real training with `K = 2M` never hits it.
- **T4** `gc_arena` hysteresis: a soft-watermark (85%) rebuild only runs when the
  shard's node count grew by at least `max(8192, last_rebuild_nodes / 8)` since the
  previous rebuild and the shard is not in cooldown; the 95% hard watermark still
  rebuilds unconditionally. After a rebuild whose stale-node ratio is below 5%, the
  cooldown grows as `8 << consecutive_low_yield` (capped at 512 merge rounds).
  `gc_freeze` and its adaptive interval are unchanged
  (legacy: `BBPE_VARIANT_T4_HYSTERESIS=A`). Wall clock −22.6% (3719.6 → 2879.5 s)
  on the 9.95 GB sample (8 threads/8 shards, 150k merges, 3 alternating pairs);
  peak RSS 89.61 → 94.87 GiB. The 95% watermark is a rebuild trigger, not a memory cap.
- **T2** `apply_merge` emits pair deltas only for the edges a merge actually changes
  (three removed, up to two added per match point) instead of every edge of the old
  and new word; overlapping matches attribute the shared window to the earlier match
  point. Inverted-list nodes are still pushed only for edges containing the new id
  (legacy: `BBPE_VARIANT_T2_LOCAL=A`). With T4 fixed on both sides: wall clock −17.7%
  (2867.8 → 2358.8 s), peak RSS unchanged.
- **T3b** the inject step sums per-shard deltas per pair into a table reused across
  rounds and updates `global_counts` / pushes the heap once per unique pair. Deltas
  are not dropped against `min_frequency`; termination reasons and the heap floor are
  unchanged (legacy: `BBPE_VARIANT_T3B_AGG=A`). With T4 and T2 fixed on both sides:
  wall clock −3.2% (2351.4 → 2276.2 s), heap pushes −57%, lazy heap rebuilds 23 → 10.
- T4, T2 and T3b were each measured as a same-binary A/B with the other
  optimisations held fixed; their percentages are **within-experiment** figures and
  must not be added. Those three runs used `BBPE_DIAG=1` on both sides; end-to-end
  figures above were measured with diagnostics unset.

### Changed — inference

- **I7** parallel pre-tokenization for eligible inputs: when the model uses the
  actual `DEFAULT_PATTERN`, the pool has more than one thread, and the text contains
  safe split points (newlines whose neighbours are Unicode whitespace), long text is
  split into segments and pre-tokenized and merged in parallel. Inputs without split
  points, custom patterns and single-thread pools use the whole-string path; any
  per-segment pre-tokenization error falls back to the whole-string path so reported
  byte offsets match serial encoding, cancellation is checked before and during the
  scan and after segments, and thread-pool budgets are respected
  (legacy: `BBPE_VARIANT_I7_PRETOK=A`). On a single 50 MiB string
  (`bench_encode.py`), 4/8/16 threads are +23.1% / +47.7% / +73.0% faster than
  0.5.5 and the parallel scaling ratio rises from 2.96× to 5.25×; single-thread and
  serial `encode_ordinary` throughput are unchanged within measurement noise
  (−0.5% to −2.0%).
- **I1** requests under 5000 bytes bypass chunk-job materialisation on both the
  full and ids-only parallel paths; `matcher_for` returns early for models without
  special tokens and empty allow-lists and intersects the smaller side
  (legacy: `BBPE_VARIANT_I1_DISPATCH=A`, `BBPE_VARIANT_I1_MATCHER=A`).
- **I3a** token offsets are derived from the surviving linked list instead of a
  per-byte offset array (legacy: `BBPE_VARIANT_I3A_OFFSETS=A`). Structural
  simplification; no measurable throughput change.
- **I4** the ids-only chunk memo keeps the **fixed 200,000 entries per thread**
  policy as the default. An opt-in alternative behind `BBPE_VARIANT_I4_EVICTION=B`
  uses a per-thread byte budget (`min(4 MiB, 32 MiB / threads)`) with two-generation
  eviction (young entries are promoted to the old generation on a second hit; a
  generation is cleared when it exceeds its budget). Measured on 1 GB held-out
  (8 threads, 3 alternating pairs): hit rate 58% → 67%, memo residency −80%, process
  peak RSS −31%, encode throughput −2.4%. It is not the default because of the stable
  throughput regression; choose it when memory matters more than throughput.

### Diagnostics and maintenance boundary (not model contract)

- `BBPE_DIAG` (any value, including empty) enables opt-in counters on the training
  hot path (cross-shard delta repeat ratio, `apply_merge` unchanged-edge and
  stale-hit ratios, pre-tokenizer lock-wait vs critical-section time), exposed through
  `TrainStats.diag_*` and `[diag/*]` log lines; `tokenizer::take_memo_stats()` and the
  Python getter `BBPETokenizer.memo_stats` report memo hit / miss / insert /
  dropped-when-full / approximate bytes. **Unset the variable for production**;
  `BBPE_DIAG=0` does not disable it.
- `BBPE_VARIANT_*` switches select legacy code paths for A/B comparison only. They
  are process-level, cached once per process, and are not persisted model or runtime
  configuration. The maintenance table is in the `src/bench_variant.rs` module docs.
  `describe()` prints the effective variant and is recorded in benchmark manifests.
  Legacy paths must not be re-enabled as defaults; remove one only after its A/B
  conclusion is archived.
- Added `BBPETrainer::set_observer`, `last_gc_profile`, `last_train_stats`,
  `trainer::{TrainObserver, RoundRecorder, GcProfile, TrainStats}`, the `bench_ab`
  binary and `scripts/ab_driver.py`. Release packaging (`scripts/release.sh`) does
  not ship `bench_ab` / `bench_attribution`.
- GC attribution classifies each round as freeze / arena-rebuild / arena-check-only
  **before** entering the branch and reports per-class wall time, rebuilt shard count,
  node/capacity deltas and the longest consecutive low-yield streak.
- Commit boundary reordered: `rebuild_merges_fast` → final cancellation check → state
  commit → "training complete".
- Training ID layout: with special tokens the target `vocab_size` must fit the
  model-load span budget; without them only `i32` representability is checked.
- `bench_binding_corpus.py` records raw per-batch latencies, P50/P99/MAD and memo
  stats. Python benchmarks must be built with `maturin develop --release`; the
  default `maturin develop` produces an unoptimized extension (~10× slower).

**API compatibility notes**: `BbpeError::Cancelled` gained a `stage` field.
Patterns using `Cancelled { .. }` keep compiling; exhaustive struct patterns must
add the field. `BBPETrainer::save*` now returns `TrainingNotComplete` for trainers
that have not completed a successful training run. Model format, sampling behaviour
and existing public APIs are unchanged.

### Fixed

- A/B variant switches in `bench_variant` shared a single `OnceLock` (a
  function-local `static`), so only the first switch read in a process took effect
  and the "legacy" paths for T3a / T1a / I3a were never actually exercised in the
  first A/B round. Each switch now has its own cache; regression tests run every
  switch in a child process and assert the default-environment variant set matches
  the documented defaults. Re-measured results (T3a −39% to −48% at >K / <K, T1a
  −13% on high-uniqueness corpora, I3a unchanged within noise) were re-measured
  with per-switch isolation. The earlier I1 dispatch figure (−4%) predates the fix but was the first
  switch read and therefore valid; re-measure before citing it as a standalone claim.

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

[Unreleased]: https://github.com/hoare211/bbpe_rs/compare/v0.6.1...HEAD
[0.6.1]: https://github.com/hoare211/bbpe_rs/releases/tag/v0.6.1
[0.6.0]: https://github.com/hoare211/bbpe_rs/releases/tag/v0.6.0
[0.5.5]: https://github.com/hoare211/bbpe_rs/releases/tag/v0.5.5
[0.5.4]: https://github.com/hoare211/bbpe_rs/releases/tag/v0.5.4
[0.5.3]: https://github.com/hoare211/bbpe_rs/releases/tag/v0.5.3
[0.5.2]: https://github.com/hoare211/bbpe_rs/releases/tag/v0.5.2
[0.5.1]: https://github.com/hoare211/bbpe_rs/releases/tag/v0.5.1
[0.5.0]: https://github.com/hoare211/bbpe_rs/releases/tag/v0.5.0
[0.1.0]: https://github.com/hoare211/bbpe_rs/releases/tag/v0.1.0
