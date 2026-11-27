//! 绑定成本归因的引擎侧参考路径（阶段一）。
//!
//! 与 Python 扩展共用同一 `Cargo.lock`、release profile 与严格可取消核心方法，
//! 只少掉 PyO3 调用与结果物化。用 `--no-default-features` 构建，确保本可执行
//! 文件里不含 pyo3。
//!
//! 用法：
//!   cargo run --release --no-default-features --bin bench_attribution -- \
//!       --model M --text T --threads 8 --reps 3 [--json OUT]
//!
//! 计时口径与 `bench/binding_attribution/run_attribution.py` 对齐：
//! cold = 本进程首次调用；hot = 预热一次后 reps 次取最优。

use std::path::PathBuf;
use std::time::Instant;

use bbpe_rs::{BBPETokenizer, CancelToken};
use serde_json::json;

struct Args {
    model: PathBuf,
    text: PathBuf,
    threads: usize,
    reps: usize,
    calls: usize,
    json: Option<PathBuf>,
}

fn parse_args() -> Args {
    let mut model = None;
    let mut text = None;
    let mut threads = 1usize;
    let mut reps = 3usize;
    let mut calls = 1usize;
    let mut json = None;
    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        match flag.as_str() {
            "--model" => model = it.next().map(PathBuf::from),
            "--text" => text = it.next().map(PathBuf::from),
            "--threads" => threads = it.next().and_then(|v| v.parse().ok()).unwrap_or(1),
            "--reps" => reps = it.next().and_then(|v| v.parse().ok()).unwrap_or(3),
            "--calls" => calls = it.next().and_then(|v| v.parse().ok()).unwrap_or(1),
            "--json" => json = it.next().map(PathBuf::from),
            other => panic!("未知参数: {other}"),
        }
    }
    Args {
        model: model.expect("缺少 --model"),
        text: text.expect("缺少 --text"),
        threads: threads.max(1),
        reps: reps.max(1),
        calls: calls.max(1),
        json,
    }
}

fn main() {
    let args = parse_args();
    let raw = std::fs::read(&args.text).expect("读取文本失败");
    let bytes = raw.len();
    let text = String::from_utf8(raw).expect("文本不是合法 UTF-8");

    let loaded = Instant::now();
    let tok =
        BBPETokenizer::load(args.model.to_str().expect("模型路径非 UTF-8")).expect("模型加载失败");
    let load_s = loaded.elapsed().as_secs_f64();

    // 每次调用都使用独立的、未取消的令牌：与绑定“每次调用新建令牌”一致。
    // 短文本用 --calls 重复，避免单次计时被时钟粒度淹没。
    let encode = || {
        let t0 = Instant::now();
        let mut tokens = 0usize;
        for _ in 0..args.calls {
            let token = CancelToken::new();
            let ids = if args.threads <= 1 {
                tok.encode_ordinary_checked_cancel(&text, Some(&token))
            } else {
                tok.encode_ordinary_parallel_checked_cancel(&text, Some(args.threads), Some(&token))
            }
            .expect("编码失败");
            tokens = ids.len();
        }
        let dt = t0.elapsed().as_secs_f64();
        (dt, tokens)
    };

    let (cold_s, tokens) = encode();
    let mut hot_s = f64::MAX;
    for _ in 0..args.reps {
        hot_s = hot_s.min(encode().0);
    }

    // 等价性抽样：与 Python 侧逐 ID 比对前缀/后缀，避免只比 token 数。
    let token = CancelToken::new();
    let ids = if args.threads <= 1 {
        tok.encode_ordinary_checked_cancel(&text, Some(&token))
    } else {
        tok.encode_ordinary_parallel_checked_cancel(&text, Some(args.threads), Some(&token))
    }
    .expect("编码失败");
    let n = ids.len();
    let head: Vec<i32> = ids.iter().take(8).copied().collect();
    let tail: Vec<i32> = ids.iter().skip(n.saturating_sub(8)).copied().collect();
    let total_bytes = (bytes * args.calls) as f64;

    let report = json!({
        "impl": "rust",
        "cargo_features": "no-default-features",
        "threads": args.threads,
        "reps": args.reps,
        "calls": args.calls,
        "bytes": bytes,
        "tokens": tokens,
        "load_s": (load_s * 1e6).round() / 1e6,
        "cold_s": (cold_s * 1e6).round() / 1e6,
        "hot_s": (hot_s * 1e6).round() / 1e6,
        "cold_mb_s": (total_bytes / cold_s / 1e6 * 100.0).round() / 100.0,
        "hot_mb_s": (total_bytes / hot_s / 1e6 * 100.0).round() / 100.0,
        "head_ids": head,
        "tail_ids": tail,
    });
    let line = serde_json::to_string(&report).expect("序列化失败");
    println!("{line}");
    if let Some(path) = args.json {
        std::fs::write(path, format!("{line}\n")).expect("写 JSON 失败");
    }
}
