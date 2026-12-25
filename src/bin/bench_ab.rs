// src/bin/bench_ab.rs
//
// 单变量 A/B 基准驱动（§13.3）。
//
// 用法：
//   bench_ab <experiment> <iterations> [warmup]
//   experiment ∈ i1_dispatch_full | i1_dispatch_ordinary | i1_matcher_empty |
//                i1_matcher_fixed | i1_matcher_alt | i1_matcher_concurrent |
//                t3a_refill_lt_k | t3a_refill_eq_k | t3a_refill_gt_k |
//                t3a_refill_gt_k_ties | train_end_to_end |
//                t1a_small | t1a_hotrepeat | t1a_highunique | t1a_allfrozen |
//                i3a_short_zh | i3a_long_zh | i3a_nocand | i3a_repeat | i3a_special |
//                i3a_long_parallel | i3a_ordinary_neg
//
// 变体由环境变量 BBPE_VARIANT_* 控制（见 src/bench_variant.rs），本程序只负责
// 运行固定负载并输出每次迭代的原值。交替配对、中位数、离散度由 scripts/ab_driver.py
// 计算，避免把统计逻辑和被测代码混在一起。
//
// 输出：每行一个 JSON 对象（手写序列化，避免引入依赖）：
//   {"experiment":..., "variant":"A|B", "variant_desc":..., "iter":0.., "cold":bool,
//    "wall_ms":..., "allocs":..., "alloc_bytes":..., "peak_rss_kb":..., "extra":{...}}
//
// wall_ms 与 allocs/alloc_bytes 使用同一测量窗口；包含被测 API 的输出构造，
// 不包含基准元数据、JSON 序列化或 dump I/O。heldout 的 wall_ms 是各批编码耗时之和。
// 分配计数是窗口内的 Rust 进程级请求次数与字节数，不是活跃内存或 CPython 分配次数。
// s21_ids_dump / s21_ids_dump_full 要求 BBPE_AB_IDS_OUT，每轮覆盖该文件；
// extra.dump_io_us 单列打开、写入及 flush 所用时间。
// 线程/分片固定：RAYON_NUM_THREADS 环境变量 + 显式 num_shards/num_threads 参数；
// CPU 绑定由外层 `taskset` 完成。

use bbpe_rs::tokenizer::BpeState;
use bbpe_rs::{BBPETokenizer, BBPETrainer, CorpusReader, RuntimeConfig, TrainerConfig};
use rayon::prelude::*;
use std::collections::HashSet;
use std::fs::File;
use std::io::{self, BufWriter, Write};
#[cfg(not(feature = "bench-attribution"))]
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

// ---------- 分配计数（仅本基准二进制，通过全局分配器钩子） ----------

#[cfg(feature = "bench-attribution")]
use bbpe_rs::bench_alloc::counts as alloc_counts;

#[cfg(not(feature = "bench-attribution"))]
static ALLOCS: AtomicU64 = AtomicU64::new(0);
#[cfg(not(feature = "bench-attribution"))]
static ALLOC_BYTES: AtomicU64 = AtomicU64::new(0);

#[cfg(not(feature = "bench-attribution"))]
fn alloc_counts() -> (u64, u64) {
    (
        ALLOCS.load(Ordering::Relaxed),
        ALLOC_BYTES.load(Ordering::Relaxed),
    )
}

#[cfg(not(feature = "bench-attribution"))]
#[global_allocator]
static COUNTING: CountingAlloc = CountingAlloc;

#[cfg(not(feature = "bench-attribution"))]
struct CountingAlloc;

#[cfg(not(feature = "bench-attribution"))]
unsafe impl std::alloc::GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, l: std::alloc::Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, Ordering::Relaxed);
        ALLOC_BYTES.fetch_add(l.size() as u64, Ordering::Relaxed);
        unsafe { std::alloc::System.alloc(l) }
    }
    unsafe fn alloc_zeroed(&self, l: std::alloc::Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, Ordering::Relaxed);
        ALLOC_BYTES.fetch_add(l.size() as u64, Ordering::Relaxed);
        unsafe { std::alloc::System.alloc_zeroed(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: std::alloc::Layout) {
        unsafe { std::alloc::System.dealloc(p, l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: std::alloc::Layout, n: usize) -> *mut u8 {
        ALLOCS.fetch_add(1, Ordering::Relaxed);
        ALLOC_BYTES.fetch_add(n as u64, Ordering::Relaxed);
        unsafe { std::alloc::System.realloc(p, l, n) }
    }
}

fn peak_rss_kb() -> u64 {
    if let Ok(status) = std::fs::read_to_string("/proc/self/status") {
        for line in status.lines() {
            if let Some(rest) = line.strip_prefix("VmHWM:") {
                return rest
                    .split_whitespace()
                    .next()
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(0);
            }
        }
    }
    0
}

// ---------- 固定语料与模型 ----------

fn temp_corpus(tag: &str, text: &str) -> std::path::PathBuf {
    let p = std::env::temp_dir().join(format!(
        "bbpe_ab_{}_{}_{}.txt",
        tag,
        std::process::id(),
        tag.len()
    ));
    std::fs::write(&p, text).unwrap();
    p
}

fn train_model(text: &str, vocab: usize, shards: usize, specials: usize, m: u32) -> BpeState {
    let p = temp_corpus("model", text);
    let mut cfg = TrainerConfig::new(vocab);
    cfg.min_frequency = m;
    if specials > 0 {
        cfg.special_tokens = (0..specials).map(|i| format!("<s{i}>")).collect();
    }
    let rt = RuntimeConfig {
        num_shards: shards,
        ..Default::default()
    };
    let mut t = BBPETrainer::new(cfg, Some(rt)).unwrap();
    let reader = CorpusReader::Text {
        filepath: p.to_string_lossy().into_owned(),
    };
    t.train(&reader).unwrap();
    let _ = std::fs::remove_file(&p);
    t.state
}

/// 中文 + 英文 + 代码混合段落，用于推理基准。
const ZH_PARA: &str = "人工智能是计算机科学的一个分支，它企图了解智能的实质，并生产出一种新的能以人类智能相似的方式做出反应的智能机器。The quick brown fox jumps over the lazy dog. 机器学习是人工智能的核心技术，深度学习是机器学习的重要分支。print(\"hello\")  // comment 1234567890 ";

fn text_of_bytes(target: usize) -> String {
    let mut s = String::new();
    while s.len() < target {
        s.push_str(ZH_PARA);
    }
    s
}

/// 从 {"text": "..."} 行中提取 text 字段（仅用于基准，处理常见转义）。
fn extract_text(line: &str) -> Option<String> {
    let key = "\"text\"";
    let i = line.find(key)?;
    let rest = &line[i + key.len()..];
    let rest = rest.trim_start();
    let rest = rest.strip_prefix(':')?.trim_start();
    let rest = rest.strip_prefix('"')?;
    let mut out = String::new();
    let mut chars = rest.chars();
    while let Some(c) = chars.next() {
        match c {
            '"' => break,
            '\\' => match chars.next() {
                Some('n') => out.push('\n'),
                Some('t') => out.push('\t'),
                Some('r') => out.push('\r'),
                Some('"') => out.push('"'),
                Some('\\') => out.push('\\'),
                Some('/') => out.push('/'),
                Some('u') => {
                    let hex: String = chars.by_ref().take(4).collect();
                    if let Ok(cp) = u32::from_str_radix(&hex, 16) {
                        if let Some(ch) = char::from_u32(cp) {
                            out.push(ch);
                        }
                    }
                }
                _ => {}
            },
            _ => out.push(c),
        }
    }
    Some(out)
}

/// 把 jsonl 语料按 `batch_bytes` 原始字节组批（与 `bench_binding_corpus.py` 同口径）。
fn load_heldout_batches(path: &str, batch_bytes: usize, max_bytes: usize) -> Vec<String> {
    let data = std::fs::read(path).unwrap();
    let data = &data[..data.len().min(max_bytes)];
    let mut batches: Vec<String> = Vec::new();
    let mut cur = String::new();
    let mut cur_raw = 0usize;
    for line in data.split(|&b| b == b'\n') {
        if line.is_empty() {
            continue;
        }
        let line = String::from_utf8_lossy(line);
        if let Some(t) = extract_text(&line) {
            cur.push_str(&t);
            cur.push('\n');
        }
        cur_raw += line.len() + 1;
        if cur_raw >= batch_bytes {
            batches.push(std::mem::take(&mut cur));
            cur_raw = 0;
        }
    }
    if !cur.is_empty() {
        batches.push(cur);
    }
    batches
}

fn heldout_env() -> (String, usize, usize) {
    (
        std::env::var("BBPE_AB_INPUT").expect("BBPE_AB_INPUT"),
        std::env::var("BBPE_AB_BATCH")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(4 << 20),
        std::env::var("BBPE_AB_MAX")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(64 << 20),
    )
}

/// §21 诊断计数：仅在 `BBPE_DIAG=1` 时非零；键名前缀 `d_`。
fn diag_extra(d: bbpe_rs::tokenizer::BpeDiagStats) -> Vec<(&'static str, u64)> {
    vec![
        ("d_chunks", d.chunks),
        ("d_chunk_bytes", d.chunk_bytes),
        ("d_short64", d.short64),
        ("d_init_pairs", d.init_pairs),
        ("d_byte_pairs", d.byte_pairs),
        ("d_init_hits", d.init_hits),
        ("d_nocand_chunks", d.nocand_chunks),
        ("d_nocand_bytes", d.nocand_bytes),
        ("d_heap_push", d.heap_push),
        ("d_heap_pop", d.heap_pop),
        ("d_stale_pop", d.stale_pop),
        ("d_merges", d.merges),
        ("d_out_tokens", d.out_tokens),
        ("d_pair_lookups", d.pair_lookups),
        ("d_single_hits", d.single_hits),
    ]
}

/// 构造**恰好** `target` 字节且不切断 UTF-8 字符的文本。
/// 先生成到 target+3 字节，再找 ≤ target 的最大 char 边界，不足部分用 ASCII 空格补齐。
fn text_of_bytes_char_safe(target: usize) -> String {
    let mut s = text_of_bytes(target + 4);
    let mut cut = target;
    while !s.is_char_boundary(cut) {
        cut -= 1;
    }
    s.truncate(cut);
    while s.len() < target {
        s.push(' ');
    }
    s
}

// ---------- 实验 ----------

struct ExpResult {
    measurement: Measurement,
    extra: Vec<(&'static str, u64)>,
    /// 单次请求或批次的编码延迟（微秒），供驱动计算 P50/P99。
    lat_us: Vec<f64>,
}

#[derive(Default)]
struct Measurement {
    elapsed: Duration,
    allocs: u64,
    alloc_bytes: u64,
}

impl Measurement {
    /// 只累计被测操作；计数来自当前构建实际使用的全局分配器。
    fn run<T>(&mut self, f: impl FnOnce() -> T) -> (T, Duration) {
        let (allocs, bytes) = alloc_counts();
        let start = Instant::now();
        let result = f();
        let elapsed = start.elapsed();
        let (after_allocs, after_bytes) = alloc_counts();
        self.elapsed += elapsed;
        self.allocs += after_allocs - allocs;
        self.alloc_bytes += after_bytes - bytes;
        (result, elapsed)
    }

    fn finish(self, extra: Vec<(&'static str, u64)>, lat_us: Vec<f64>) -> ExpResult {
        ExpResult {
            measurement: self,
            extra,
            lat_us,
        }
    }
}

fn throughput(bytes: usize, elapsed: Duration) -> u64 {
    if elapsed.is_zero() {
        0
    } else {
        (bytes as f64 / elapsed.as_secs_f64() / 1e6 * 100.0) as u64
    }
}

fn timed_short(reps: usize, mut f: impl FnMut(usize) -> usize) -> ExpResult {
    let mut lat = Vec::with_capacity(reps);
    let mut tokens = 0usize;
    let mut measurement = Measurement::default();
    measurement.run(|| {
        for i in 0..reps {
            let start = Instant::now();
            tokens += f(i);
            lat.push(start.elapsed().as_secs_f64() * 1e6);
        }
    });
    measurement.finish(vec![("tokens", tokens as u64), ("reps", reps as u64)], lat)
}

struct IdsDump {
    writer: BufWriter<File>,
    elapsed: Duration,
}

impl IdsDump {
    fn open() -> io::Result<Self> {
        let path = std::env::var_os("BBPE_AB_IDS_OUT").ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "转储模式要求设置 BBPE_AB_IDS_OUT",
            )
        })?;
        let start = Instant::now();
        let file = File::create(&path)
            .map_err(|e| io::Error::other(format!("打开转储目标 {path:?} 失败: {e}")))?;
        Ok(Self {
            writer: BufWriter::with_capacity(1 << 20, file),
            elapsed: start.elapsed(),
        })
    }

    fn write_batch(
        &mut self,
        write: impl FnOnce(&mut BufWriter<File>) -> io::Result<()>,
    ) -> io::Result<()> {
        let start = Instant::now();
        write(&mut self.writer)
            .and_then(|()| self.writer.write_all(&[0xFF; 4]))
            .map_err(|e| io::Error::other(format!("写入转储批次失败: {e}")))?;
        self.elapsed += start.elapsed();
        Ok(())
    }

    fn finish(mut self) -> io::Result<u64> {
        let start = Instant::now();
        self.writer
            .flush()
            .map_err(|e| io::Error::other(format!("刷新转储缓冲区失败: {e}")))?;
        self.elapsed += start.elapsed();
        Ok(self.elapsed.as_micros() as u64)
    }
}

fn run_full(tok: &BBPETokenizer, text: &str, allowed: &HashSet<&str>, threads: usize) -> usize {
    let e = tok
        .encode_parallel_checked(text, allowed, false, Some(threads))
        .unwrap();
    e.ids.len()
}

fn run_ordinary(tok: &BBPETokenizer, text: &str, threads: usize) -> usize {
    tok.encode_ordinary_parallel_checked(text, Some(threads))
        .unwrap()
        .len()
}

fn main() {
    if let Err(err) = run() {
        eprintln!("{err}");
        std::process::exit(1);
    }
}

fn run() -> io::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("用法: bench_ab <experiment> <iterations> [warmup]");
        std::process::exit(2);
    }
    let exp = args[1].as_str();
    // 单线程启动阶段设置；在训练、加载及变体开关首次缓存之前完成。
    unsafe {
        std::env::set_var("BBPE_NO_PROGRESS", "1");
        if exp == "s21_core_micro" {
            std::env::set_var("BBPE_S21_NO_MEMO", "1");
        }
    }
    let iters: usize = args[2].parse().unwrap();
    let warmup: usize = args.get(3).map(|s| s.parse().unwrap()).unwrap_or(2);
    let threads: usize = std::env::var("RAYON_NUM_THREADS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(8);
    let shards: usize = std::env::var("BBPE_AB_SHARDS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(8);
    let variant = if std::env::vars().any(|(k, v)| k.starts_with("BBPE_VARIANT_") && v == "A") {
        "A"
    } else {
        "B"
    };
    let desc = bbpe_rs::bench_variant::describe();

    // 预先构造模型/文本（不计时）
    let model_text = format!(
        "{}{}",
        ZH_PARA.repeat(400),
        "aaaa bbbb aaaaabbbbb\n".repeat(200)
    );
    let tok_has_special = {
        let st = train_model(&model_text, 256 + 300 + 3, shards, 3, 2);
        BBPETokenizer::from_state(st).unwrap()
    };
    let tok_no_special = {
        let st = train_model(&model_text, 256 + 300, shards, 0, 2);
        BBPETokenizer::from_state(st).unwrap()
    };

    let emit = |iter: usize, cold: bool, r: &ExpResult| {
        let mut extra = String::new();
        for (k, v) in &r.extra {
            if !extra.is_empty() {
                extra.push(',');
            }
            extra.push_str(&format!("\"{k}\":{v}"));
        }
        let lat: Vec<String> = r.lat_us.iter().map(|x| format!("{x:.2}")).collect();
        println!(
            "{{\"experiment\":\"{exp}\",\"variant\":\"{variant}\",\"variant_desc\":\"{desc}\",\"iter\":{iter},\"cold\":{cold},\"wall_ms\":{:.4},\"allocs\":{},\"alloc_bytes\":{},\"peak_rss_kb\":{},\"extra\":{{{extra}}},\"lat_us\":[{}]}}",
            r.measurement.elapsed.as_secs_f64() * 1e3,
            r.measurement.allocs,
            r.measurement.alloc_bytes,
            peak_rss_kb(),
            lat.join(",")
        );
    };

    macro_rules! timed {
        ($key:literal, $body:expr) => {{
            let mut measurement = Measurement::default();
            let (value, _) = measurement.run(|| $body);
            measurement.finish(vec![($key, value as u64)], Vec::new())
        }};
    }
    macro_rules! timed_short {
        ($reps:expr, $body:expr) => {
            timed_short($reps, |_| $body)
        };
    }

    let empty: HashSet<&str> = HashSet::new();
    let fixed: HashSet<&str> = ["<s0>"].into_iter().collect();
    let alt: HashSet<&str> = ["<s1>", "<s2>"].into_iter().collect();

    // 预热（不计入）
    for _ in 0..warmup {
        match exp {
            "i1_dispatch_full" => {
                run_full(
                    &tok_no_special,
                    &text_of_bytes_char_safe(120),
                    &empty,
                    threads,
                );
            }
            "i1_dispatch_ordinary" => {
                run_ordinary(&tok_no_special, &text_of_bytes_char_safe(120), threads);
            }
            "i1_matcher_empty" | "i1_matcher_fixed" | "i1_matcher_alt" => {
                run_full(
                    &tok_has_special,
                    &text_of_bytes_char_safe(200),
                    &empty,
                    threads,
                );
            }
            "i1_matcher_concurrent" => {}
            _ => {}
        }
    }

    for iter in 0..iters {
        let cold = iter == 0;
        let r = match exp {
            // ---- I1 分流：固定 matcher=B（当前），只切换分流 ----
            "i1_dispatch_full" => {
                let text = text_of_bytes_char_safe(120);
                timed_short!(2000, run_full(&tok_no_special, &text, &empty, threads))
            }
            "i1_dispatch_ordinary" => {
                let text = text_of_bytes_char_safe(120);
                timed_short!(2000, run_ordinary(&tok_no_special, &text, threads))
            }
            "i1_dispatch_full_4999" => {
                let text = text_of_bytes_char_safe(4999);
                timed_short!(400, run_full(&tok_no_special, &text, &empty, threads))
            }
            "i1_dispatch_full_5000" => {
                let text = text_of_bytes_char_safe(5000);
                timed_short!(400, run_full(&tok_no_special, &text, &empty, threads))
            }
            "i1_dispatch_full_5001" => {
                let text = text_of_bytes_char_safe(5001);
                timed_short!(400, run_full(&tok_no_special, &text, &empty, threads))
            }
            "i1_dispatch_full_long" => {
                let text = text_of_bytes_char_safe(2_000_000);
                timed!(
                    "tokens",
                    run_full(&tok_no_special, &text, &empty, threads) as u64
                )
            }
            // ---- I1 matcher：固定分流=B，只切换 matcher ----
            "i1_matcher_empty" => {
                let text = text_of_bytes_char_safe(200);
                timed_short!(2000, run_full(&tok_has_special, &text, &empty, threads))
            }
            // 模型**没有** special：B 的 matcher_for 在 is_empty() 处早退，省掉 Arc 克隆
            // 与整段 AhoCorasick 扫描；A 仍克隆 special_matcher（空自动机）并扫一遍。
            "i1_matcher_nospecial_model" => {
                let text = text_of_bytes_char_safe(2000);
                timed_short!(500, run_full(&tok_no_special, &text, &empty, threads))
            }
            "i1_matcher_fixed" => {
                let text = text_of_bytes_char_safe(200);
                timed_short!(2000, run_full(&tok_has_special, &text, &fixed, threads))
            }
            "i1_matcher_alt" => {
                let text = text_of_bytes_char_safe(200);
                timed_short(2000, |i| {
                    let h = if i % 2 == 0 { &fixed } else { &alt };
                    run_full(&tok_has_special, &text, h, threads)
                })
            }
            "i1_matcher_concurrent" => {
                let text = text_of_bytes_char_safe(400);
                let tok = &tok_has_special;
                let total = std::sync::atomic::AtomicU64::new(0);
                timed!(
                    "tokens",
                    std::thread::scope(|sc| {
                        let hs: Vec<HashSet<&str>> =
                            vec![fixed.clone(), alt.clone(), empty.clone(), fixed.clone()];
                        let text = &text;
                        let handles: Vec<_> = hs
                            .into_iter()
                            .map(|h| {
                                let total = &total;
                                sc.spawn(move || {
                                    let e = tok
                                        .encode_parallel_checked(text, &h, false, Some(threads))
                                        .unwrap();
                                    total.fetch_add(e.ids.len() as u64, Ordering::Relaxed);
                                })
                            })
                            .collect();
                        for h in handles {
                            let _ = h.join();
                        }
                        total.load(Ordering::Relaxed)
                    }) as u64
                )
            }
            // ---- T3a ----
            "t3a_refill_lt_k" | "t3a_refill_eq_k" | "t3a_refill_gt_k" | "t3a_refill_gt_k_ties" => {
                let (n, ties) = match exp {
                    "t3a_refill_lt_k" => (50_000usize, false),
                    "t3a_refill_eq_k" => (100_000, false),
                    "t3a_refill_gt_k" => (400_000, false),
                    _ => (400_000, true),
                };
                let counts = make_counts(n, ties);
                let k = 100_000usize;
                bbpe_rs::trainer::take_refill_stats();
                let r = timed!(
                    "nonzero",
                    bbpe_rs::trainer::bench_refill_heap(&counts, k) as u64
                );
                let st = bbpe_rs::trainer::take_refill_stats();
                let mut r = r;
                r.extra.push(("scanned", st.scanned));
                r.extra.push(("full_compares", st.compared_full));
                r.extra.push(("replaced", st.replaced));
                r.extra
                    .push(("collected_cap_peak", st.collected_cap_peak as u64));
                r
            }
            "train_end_to_end" | "train_end_to_end_large" => {
                let text = if exp == "train_end_to_end_large" {
                    // 高唯一率：每行唯一编号 ⟹ 大量 unique word / pair，pq 规模显著上升
                    (0..120_000)
                        .map(|i| format!("tok{i:07} w{i:07} x{i:07} y{i:07} z{i:07}\n"))
                        .collect::<String>()
                } else {
                    format!(
                        "{}{}",
                        ZH_PARA.repeat(3000),
                        "aaaa bbbb aaaaabbbbb\n".repeat(1000)
                    )
                };
                let p = temp_corpus("e2e", &text);
                let mut cfg = TrainerConfig::new(
                    256 + if exp == "train_end_to_end_large" {
                        3000
                    } else {
                        800
                    },
                );
                cfg.min_frequency = 2;
                let rt = RuntimeConfig {
                    num_shards: shards,
                    ..Default::default()
                };
                let mut t = BBPETrainer::new(cfg, Some(rt)).unwrap();
                let reader = CorpusReader::Text {
                    filepath: p.to_string_lossy().into_owned(),
                };
                let r = timed!("merges", {
                    t.train(&reader).unwrap();
                    t.state.merges.len() as u64
                });
                let _ = std::fs::remove_file(&p);
                let st = t.last_train_stats();
                let mut r = r;
                r.extra.push(("n_refill", st.n_refill));
                r.extra.push(("n_floor_refill", st.n_floor_refill));
                r.extra.push(("pq_max", st.pq_max as u64));
                r.extra.push(("refill_scanned", st.refill_scanned));
                r.extra
                    .push(("refill_full_compares", st.refill_full_compares));
                r.extra.push(("refill_replaced", st.refill_replaced));
                r
            }
            // ---- T1a ----
            "t1a_small" | "t1a_hotrepeat" | "t1a_highunique" | "t1a_allfrozen" => {
                let text = match exp {
                    "t1a_small" => ZH_PARA.repeat(200),
                    "t1a_hotrepeat" => "the quick brown fox\n".repeat(200_000),
                    "t1a_highunique" => (0..150_000)
                        .map(|i| format!("tok{i:07} w{i:07} x{i:07}\n"))
                        .collect(),
                    _ => (0..200_000)
                        .map(|i| format!("u{i:07}\n"))
                        .collect::<String>(),
                };
                let m = 2u32;
                let p = temp_corpus("t1a", &text);
                let mut cfg = TrainerConfig::new(256 + 200);
                cfg.min_frequency = m;
                let rt = RuntimeConfig {
                    num_shards: shards,
                    ..Default::default()
                };
                let mut t = BBPETrainer::new(cfg, Some(rt)).unwrap();
                let reader = CorpusReader::Text {
                    filepath: p.to_string_lossy().into_owned(),
                };
                let r = timed!("merges", {
                    t.train(&reader).unwrap();
                    t.state.merges.len() as u64
                });
                let _ = std::fs::remove_file(&p);
                r
            }
            // ---- I3a ----
            "i3a_short_zh" => {
                let text = "人工智能是计算机科学的一个分支".to_string();
                timed_short!(2000, run_full(&tok_no_special, &text, &empty, threads))
            }
            "i3a_long_zh" => {
                let text = text_of_bytes_char_safe(2_000_000);
                timed!(
                    "tokens",
                    run_full(&tok_no_special, &text, &empty, threads) as u64
                )
            }
            "i3a_nocand" => {
                let text = "z".repeat(2_000_000);
                timed!(
                    "tokens",
                    run_full(&tok_no_special, &text, &empty, threads) as u64
                )
            }
            "i3a_repeat" => {
                let text = "aaaa bbbb aaaaabbbbb ".repeat(80_000);
                timed!(
                    "tokens",
                    run_full(&tok_no_special, &text, &empty, threads) as u64
                )
            }
            "i3a_special" => {
                let text = format!(
                    "<s0>{}<s1>{}<s2>",
                    ZH_PARA.repeat(5000),
                    ZH_PARA.repeat(5000)
                );
                timed!(
                    "tokens",
                    run_full(
                        &tok_has_special,
                        &text,
                        &["<s0>", "<s1>", "<s2>"].into_iter().collect(),
                        threads
                    ) as u64
                )
            }
            "i3a_long_parallel" => {
                let text = text_of_bytes_char_safe(3_000_000);
                timed!(
                    "tokens",
                    run_full(&tok_no_special, &text, &empty, threads) as u64
                )
            }
            "i3a_ordinary_neg" => {
                let text = text_of_bytes_char_safe(2_000_000);
                timed!(
                    "tokens",
                    run_ordinary(&tok_no_special, &text, threads) as u64
                )
            }
            // I2 对照：与 bench_binding_corpus.py 同口径 —— 按行拼到 batch_bytes，
            // 用 encode_ordinary_parallel_checked 编码；输入文件由 BBPE_AB_INPUT 指定。
            "i2_heldout_ordinary"
            | "s21_heldout_ordinary"
            | "s21_ids_dump"
            | "s21_heldout_full"
            | "s21_ids_dump_full" => {
                let (path, batch_bytes, max_bytes) = heldout_env();
                // 预先解码成文本批（jsonl → text → '\n' 拼接），不计时。
                let batches = load_heldout_batches(&path, batch_bytes, max_bytes);
                let tok =
                    BBPETokenizer::load(&std::env::var("BBPE_AB_MODEL").expect("BBPE_AB_MODEL"))
                        .unwrap();
                let full = matches!(exp, "s21_heldout_full" | "s21_ids_dump_full");
                let mut dump = matches!(exp, "s21_ids_dump" | "s21_ids_dump_full")
                    .then(IdsDump::open)
                    .transpose()?;
                let total_text: usize = batches.iter().map(|b| b.len()).sum();
                let diag = std::env::var("BBPE_DIAG").as_deref() == Ok("1");
                bbpe_rs::tokenizer::take_bpe_diag_stats();
                bbpe_rs::tokenizer::take_memo_stats();
                let mut measurement = Measurement::default();
                let mut lat = Vec::with_capacity(batches.len());
                let mut tokens = 0usize;
                let mut chars = 0usize;
                for b in &batches {
                    let elapsed = if full {
                        // 完整 Encoding 的串行路径：计入 ids + tokens + offsets 构造。
                        let (e, elapsed) =
                            measurement.run(|| tok.encode_checked(b, &empty, false).unwrap());
                        if let Some(dump) = &mut dump {
                            dump.write_batch(|out| {
                                for ((id, t), o) in e.ids.iter().zip(&e.tokens).zip(&e.offsets) {
                                    out.write_all(&id.to_le_bytes())?;
                                    out.write_all(&(o.0 as u64).to_le_bytes())?;
                                    out.write_all(&(o.1 as u64).to_le_bytes())?;
                                    out.write_all(&(t.len() as u64).to_le_bytes())?;
                                    out.write_all(t.as_bytes())?;
                                }
                                Ok(())
                            })?;
                        }
                        tokens += e.ids.len();
                        chars += e.tokens.iter().map(|t| t.len()).sum::<usize>().min(1 << 30);
                        elapsed
                    } else {
                        let (ids, elapsed) = measurement.run(|| {
                            tok.encode_ordinary_parallel_checked(b, Some(threads))
                                .unwrap()
                        });
                        if let Some(dump) = &mut dump {
                            dump.write_batch(|out| {
                                for id in &ids {
                                    out.write_all(&id.to_le_bytes())?;
                                }
                                Ok(())
                            })?;
                        }
                        tokens += ids.len();
                        elapsed
                    };
                    lat.push(elapsed.as_secs_f64() * 1e6);
                }
                let mut extra = vec![
                    ("tokens", tokens as u64),
                    ("batches", batches.len() as u64),
                    ("text_bytes", total_text as u64),
                    (
                        "enc_mb_per_s_x100",
                        throughput(total_text, measurement.elapsed),
                    ),
                ];
                if full {
                    extra.push(("token_chars", chars as u64));
                }
                if diag {
                    let m = bbpe_rs::tokenizer::take_memo_stats();
                    extra.push(("memo_hits", m.hits));
                    extra.push(("memo_misses", m.misses));
                    extra.extend(diag_extra(bbpe_rs::tokenizer::take_bpe_diag_stats()));
                }
                if let Some(dump) = dump {
                    extra.push(("dump_io_us", dump.finish()?));
                }
                measurement.finish(extra, lat)
            }
            // §21：纯 BPE 核心微基准（预分词一次、复用同一批 chunk），排除
            // 预分词与并行调度，单线程串行执行，只看合并核心自身的差异。
            "s21_core_micro" => {
                let (path, batch_bytes, max_bytes) = heldout_env();
                let batches = load_heldout_batches(&path, batch_bytes, max_bytes);
                let tok =
                    BBPETokenizer::load(&std::env::var("BBPE_AB_MODEL").expect("BBPE_AB_MODEL"))
                        .unwrap();
                let mut chunks = Vec::new();
                for b in &batches {
                    tok.pre_tokenizer_ref()
                        .tokenize_with_checked(b, |bytes, off| chunks.push((bytes.to_vec(), off)))
                        .unwrap();
                }
                let chunk_bytes: usize = chunks.iter().map(|c| c.0.len()).sum();
                let diag = std::env::var("BBPE_DIAG").as_deref() == Ok("1");
                bbpe_rs::tokenizer::take_bpe_diag_stats();
                bbpe_rs::tokenizer::take_memo_stats();
                let mut measurement = Measurement::default();
                // memo 已在进程启动时关闭；计入输出 Vec 的创建和增长。
                let (out, _) = measurement.run(|| {
                    let mut out = Vec::with_capacity(chunks.len() * 4);
                    for (bytes, _) in &chunks {
                        tok.bpe_core_ordinary_pub(bytes, &mut out);
                    }
                    out
                });
                let mut extra = vec![
                    ("tokens", out.len() as u64),
                    ("chunks", chunks.len() as u64),
                    ("chunk_bytes", chunk_bytes as u64),
                    (
                        "memo_disabled",
                        u64::from(bbpe_rs::bench_variant::s21_memo_disabled()),
                    ),
                    (
                        "enc_mb_per_s_x100",
                        throughput(chunk_bytes, measurement.elapsed),
                    ),
                ];
                if diag {
                    let m = bbpe_rs::tokenizer::take_memo_stats();
                    extra.push(("memo_hits", m.hits));
                    extra.push(("memo_misses", m.misses));
                    extra.extend(diag_extra(bbpe_rs::tokenizer::take_bpe_diag_stats()));
                }
                measurement.finish(extra, Vec::new())
            }
            // 推理扩展性诊断：拆分 串行预分词 / 并行 BPE / 结果合并 三段。
            // 输入同 i2_heldout_ordinary（BBPE_AB_INPUT/BATCH/MAX/MODEL）。
            // §21：模型加载时间（含派生表构建；单 token 直命中表的自验证成本在此体现）。
            "s21_load" => {
                let path = std::env::var("BBPE_AB_MODEL").expect("BBPE_AB_MODEL");
                timed!(
                    "vocab",
                    BBPETokenizer::load(&path).unwrap().vocab_size() as u64
                )
            }
            "i_phase_split" => {
                let path = std::env::var("BBPE_AB_INPUT").expect("BBPE_AB_INPUT");
                let batch_bytes: usize = std::env::var("BBPE_AB_BATCH")
                    .ok()
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(4 << 20);
                let max_bytes: usize = std::env::var("BBPE_AB_MAX")
                    .ok()
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(64 << 20);
                let tok =
                    BBPETokenizer::load(&std::env::var("BBPE_AB_MODEL").expect("BBPE_AB_MODEL"))
                        .unwrap();
                let data = std::fs::read(&path).unwrap();
                let data = &data[..data.len().min(max_bytes)];
                let mut batches: Vec<String> = Vec::new();
                let mut cur = String::new();
                let mut cur_raw = 0usize;
                for line in data.split(|&b| b == b'\n') {
                    if line.is_empty() {
                        continue;
                    }
                    let line = String::from_utf8_lossy(line);
                    if let Some(t) = extract_text(&line) {
                        cur.push_str(&t);
                        cur.push('\n');
                    }
                    cur_raw += line.len() + 1;
                    if cur_raw >= batch_bytes {
                        batches.push(std::mem::take(&mut cur));
                        cur_raw = 0;
                    }
                }
                if !cur.is_empty() {
                    batches.push(cur);
                }
                let total_text: usize = batches.iter().map(|b| b.len()).sum();
                // 三段分别计时：预分词（主线程，收集 chunk）、BPE 并行、合并
                let mut t_pre = 0f64;
                let mut t_bpe = 0f64;
                let mut n_chunks = 0usize;
                let mut tokens = 0usize;
                let mut measurement = Measurement::default();
                let (_, wall) = measurement.run(|| {
                    for b in &batches {
                        // 1) 预分词
                        let t0 = Instant::now();
                        let mut chunks: Vec<(&[u8], usize)> = Vec::new();
                        tok.pre_tokenizer_ref()
                            .tokenize_with_checked(b, |bytes, off| {
                                chunks.push((bytes, off));
                            })
                            .unwrap();
                        t_pre += t0.elapsed().as_secs_f64();
                        n_chunks += chunks.len();
                        // 2) BPE 并行（fold/reduce，与 execute_ordinary_jobs 一致）
                        let t1 = Instant::now();
                        let ids: Vec<i32> = chunks
                            .par_iter()
                            .fold(Vec::new, |mut acc, &(bytes, _)| {
                                tok.bpe_core_ordinary_pub(bytes, &mut acc);
                                acc
                            })
                            .reduce(Vec::new, |mut a, b| {
                                a.extend(b);
                                a
                            });
                        t_bpe += t1.elapsed().as_secs_f64();
                        tokens += ids.len();
                    }
                });
                measurement.finish(
                    vec![
                        ("tokens", tokens as u64),
                        ("batches", batches.len() as u64),
                        ("chunks", n_chunks as u64),
                        ("text_bytes", total_text as u64),
                        ("pre_us", (t_pre * 1e6) as u64),
                        ("bpe_us", (t_bpe * 1e6) as u64),
                        ("wall_us", wall.as_micros() as u64),
                    ],
                    Vec::new(),
                )
            }
            other => {
                eprintln!("未知实验 {other:?}");
                std::process::exit(2);
            }
        };
        emit(iter, cold, &r);
    }
    Ok(())
}

/// 构造 n 个非零项的 pair 计数表；ties=true 时大量同频。
fn make_counts(n: usize, ties: bool) -> ahash::AHashMap<u64, u64> {
    let mut h = ahash::AHashMap::with_capacity(n);
    let mut x: u64 = 0x9E37_79B9_7F4A_7C15;
    for i in 0..n {
        x = x
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let cnt = if ties {
            1 + (x >> 60) // 只有 16 种频次 ⟹ 大量同频
        } else {
            1 + (x >> 40) // 广泛分布
        };
        let p0 = (i as u64) / 251;
        let p1 = (i as u64) % 251;
        h.insert((p0 << 32) | p1, cnt);
    }
    h
}
