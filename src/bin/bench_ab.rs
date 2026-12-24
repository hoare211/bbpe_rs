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
// 线程/分片固定：RAYON_NUM_THREADS 环境变量 + 显式 num_shards/num_threads 参数；
// CPU 绑定由外层 `taskset` 完成。

use bbpe_rs::tokenizer::BpeState;
use bbpe_rs::{BBPETokenizer, BBPETrainer, CorpusReader, RuntimeConfig, TrainerConfig};
use rayon::prelude::*;
use std::collections::HashSet;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

// ---------- 分配计数（仅本基准二进制，通过全局分配器钩子） ----------

static ALLOCS: AtomicU64 = AtomicU64::new(0);
static ALLOC_BYTES: AtomicU64 = AtomicU64::new(0);

#[global_allocator]
static COUNTING: CountingAlloc = CountingAlloc;

struct CountingAlloc;

unsafe impl std::alloc::GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, l: std::alloc::Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, Ordering::Relaxed);
        ALLOC_BYTES.fetch_add(l.size() as u64, Ordering::Relaxed);
        unsafe { std::alloc::System.alloc(l) }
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
    wall_ms: f64,
    extra: Vec<(&'static str, u64)>,
    /// 单次调用延迟（微秒）样本；仅短请求实验填充，供驱动计算 P50/P99。
    lat_us: Vec<f64>,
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
    // 进度条输出会污染 JSON 行；指示 indicatif 不绘制（隐藏式终端也会被识别）。
    // 单线程 main 起始处设置，无并发读取者（Rust 2024 要求 unsafe）。
    unsafe { std::env::set_var("BBPE_NO_PROGRESS", "1") };
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("用法: bench_ab <experiment> <iterations> [warmup]");
        std::process::exit(2);
    }
    let exp = args[1].as_str();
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
            r.wall_ms,
            ALLOCS.load(Ordering::Relaxed),
            ALLOC_BYTES.load(Ordering::Relaxed),
            peak_rss_kb(),
            lat.join(",")
        );
    };

    // 每个 iter 内部：重置计数 → 计时 → 产出
    macro_rules! timed {
        ($body:expr) => {{
            ALLOCS.store(0, Ordering::Relaxed);
            ALLOC_BYTES.store(0, Ordering::Relaxed);
            let t0 = Instant::now();
            let extra = $body;
            ExpResult {
                wall_ms: t0.elapsed().as_secs_f64() * 1e3,
                extra,
                lat_us: Vec::new(),
            }
        }};
    }
    /// 短请求：重复 `reps` 次，记录每次调用延迟；allocs 为 reps 总和。
    macro_rules! timed_short {
        ($reps:expr, $body:expr) => {{
            ALLOCS.store(0, Ordering::Relaxed);
            ALLOC_BYTES.store(0, Ordering::Relaxed);
            let mut lat = Vec::with_capacity($reps);
            let mut tokens = 0usize;
            let t0 = Instant::now();
            for _ in 0..$reps {
                let t1 = Instant::now();
                tokens += $body;
                lat.push(t1.elapsed().as_secs_f64() * 1e6);
            }
            ExpResult {
                wall_ms: t0.elapsed().as_secs_f64() * 1e3,
                extra: vec![("tokens", tokens as u64), ("reps", $reps as u64)],
                lat_us: lat,
            }
        }};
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
                timed!(vec![(
                    "tokens",
                    run_full(&tok_no_special, &text, &empty, threads) as u64
                )])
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
                ALLOCS.store(0, Ordering::Relaxed);
                ALLOC_BYTES.store(0, Ordering::Relaxed);
                let reps = 2000usize;
                let mut lat = Vec::with_capacity(reps);
                let mut tokens = 0usize;
                let t0 = Instant::now();
                for i in 0..reps {
                    let h = if i % 2 == 0 { &fixed } else { &alt };
                    let t1 = Instant::now();
                    tokens += run_full(&tok_has_special, &text, h, threads);
                    lat.push(t1.elapsed().as_secs_f64() * 1e6);
                }
                ExpResult {
                    wall_ms: t0.elapsed().as_secs_f64() * 1e3,
                    extra: vec![("tokens", tokens as u64), ("reps", reps as u64)],
                    lat_us: lat,
                }
            }
            "i1_matcher_concurrent" => {
                let text = text_of_bytes_char_safe(400);
                let tok = &tok_has_special;
                let total = std::sync::atomic::AtomicU64::new(0);
                timed!(vec![(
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
                )])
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
                let r = timed!(vec![(
                    "nonzero",
                    bbpe_rs::trainer::bench_refill_heap(&counts, k) as u64
                )]);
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
                let r = timed!(vec![("merges", {
                    t.train(&reader).unwrap();
                    t.state.merges.len() as u64
                })]);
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
                let r = timed!(vec![("merges", {
                    t.train(&reader).unwrap();
                    t.state.merges.len() as u64
                })]);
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
                timed!(vec![(
                    "tokens",
                    run_full(&tok_no_special, &text, &empty, threads) as u64
                )])
            }
            "i3a_nocand" => {
                let text = "z".repeat(2_000_000);
                timed!(vec![(
                    "tokens",
                    run_full(&tok_no_special, &text, &empty, threads) as u64
                )])
            }
            "i3a_repeat" => {
                let text = "aaaa bbbb aaaaabbbbb ".repeat(80_000);
                timed!(vec![(
                    "tokens",
                    run_full(&tok_no_special, &text, &empty, threads) as u64
                )])
            }
            "i3a_special" => {
                let text = format!(
                    "<s0>{}<s1>{}<s2>",
                    ZH_PARA.repeat(5000),
                    ZH_PARA.repeat(5000)
                );
                timed!(vec![(
                    "tokens",
                    run_full(
                        &tok_has_special,
                        &text,
                        &["<s0>", "<s1>", "<s2>"].into_iter().collect(),
                        threads
                    ) as u64
                )])
            }
            "i3a_long_parallel" => {
                let text = text_of_bytes_char_safe(3_000_000);
                timed!(vec![(
                    "tokens",
                    run_full(&tok_no_special, &text, &empty, threads) as u64
                )])
            }
            "i3a_ordinary_neg" => {
                let text = text_of_bytes_char_safe(2_000_000);
                timed!(vec![(
                    "tokens",
                    run_ordinary(&tok_no_special, &text, threads) as u64
                )])
            }
            // I2 对照：与 bench_binding_corpus.py 同口径 —— 按行拼到 batch_bytes，
            // 用 encode_ordinary_parallel_checked 编码；输入文件由 BBPE_AB_INPUT 指定。
            "i2_heldout_ordinary" => {
                let path = std::env::var("BBPE_AB_INPUT").expect("BBPE_AB_INPUT");
                let batch_bytes: usize = std::env::var("BBPE_AB_BATCH")
                    .ok()
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(4 << 20);
                let max_bytes: usize = std::env::var("BBPE_AB_MAX")
                    .ok()
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(64 << 20);
                let data = std::fs::read(&path).unwrap();
                let data = &data[..data.len().min(max_bytes)];
                // 预先解码成文本批（与 Python 一样：jsonl → text → '\n' 拼接），不计时
                let mut batches: Vec<String> = Vec::new();
                let mut cur = String::new();
                let mut cur_raw = 0usize;
                for line in data.split(|&b| b == b'\n') {
                    if line.is_empty() {
                        continue;
                    }
                    // 只取 {"text": ...} 字段；用简单 JSON 字符串解码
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
                let tok =
                    BBPETokenizer::load(&std::env::var("BBPE_AB_MODEL").expect("BBPE_AB_MODEL"))
                        .unwrap();
                let total_text: usize = batches.iter().map(|b| b.len()).sum();
                let mut lat = Vec::with_capacity(batches.len());
                let t0 = Instant::now();
                let mut tokens = 0usize;
                for b in &batches {
                    let t1 = Instant::now();
                    tokens += tok
                        .encode_ordinary_parallel_checked(b, Some(threads))
                        .unwrap()
                        .len();
                    lat.push(t1.elapsed().as_secs_f64() * 1e6);
                }
                let wall = t0.elapsed().as_secs_f64();
                ExpResult {
                    wall_ms: wall * 1e3,
                    extra: vec![
                        ("tokens", tokens as u64),
                        ("batches", batches.len() as u64),
                        ("text_bytes", total_text as u64),
                        (
                            "enc_mb_per_s_x100",
                            (total_text as f64 / wall / 1e6 * 100.0) as u64,
                        ),
                    ],
                    lat_us: lat,
                }
            }
            // 推理扩展性诊断：拆分 串行预分词 / 并行 BPE / 结果合并 三段。
            // 输入同 i2_heldout_ordinary（BBPE_AB_INPUT/BATCH/MAX/MODEL）。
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
                let t_all = Instant::now();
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
                let wall = t_all.elapsed().as_secs_f64();
                ExpResult {
                    wall_ms: wall * 1e3,
                    extra: vec![
                        ("tokens", tokens as u64),
                        ("batches", batches.len() as u64),
                        ("chunks", n_chunks as u64),
                        ("text_bytes", total_text as u64),
                        ("pre_us", (t_pre * 1e6) as u64),
                        ("bpe_us", (t_bpe * 1e6) as u64),
                        ("wall_us", (wall * 1e6) as u64),
                    ],
                    lat_us: Vec::new(),
                }
            }
            other => {
                eprintln!("未知实验 {other:?}");
                std::process::exit(2);
            }
        };
        emit(iter, cold, &r);
    }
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
