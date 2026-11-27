// tests/equiv_test.rs
//
// 等价性回归测试：保证所有内存/性能优化后，BPE 的 merges 序列与"黄金基准"逐条一致。
//
// 生成/更新 golden：
//   UPDATE_GOLDEN=1 cargo test --test equiv_test --release
// 常规验证：
//   cargo test --test equiv_test --release

use bbpe_rs::{BBPETrainer, CorpusReader, TrainerConfig};

/// 丰富的中英数标点混合文本，包含重复词以触发有意义的 merges 与 tie-break。
const BASE_TEXT: &str = concat!(
    "人工智能是计算机科学的一个分支，它企图了解智能的实质，并生产出一种新的",
    "能以人类智能相似的方式做出反应的智能机器。Python 是一种高级编程语言，",
    "以其简洁的语法和强大的生态系统而闻名。机器学习是人工智能的核心技术，",
    "深度学习是机器学习的重要分支。自然语言处理让计算机能够理解人类语言，",
    "大型语言模型在自然语言处理领域取得了巨大突破。The quick brown fox ",
    "jumps over the lazy dog. Machine learning models learn from large amounts ",
    "of data. Deep learning networks use multiple layers. 1234567890"
);

const REPEAT: usize = 300;
const TARGET_MERGES: usize = 80;
// GOLDEN_PATH 是**随仓库提交的黄金基准**，保持固定相对路径是合理的（它就是被比对的对象）
const GOLDEN_PATH: &str = "tests/golden_merges.txt";

/// m15：临时语料必须**进程唯一**。
///
/// 原实现把中间语料写在固定的 `tests/equiv_corpus_run.txt`，而并行 `cargo test`
/// （例如同时跑 debug 与 release、或用 nextest）会有多个进程同时读写并互相
/// `remove_file` ⟹ 训练中途文件消失，报出与等价性无关的 NotFound（典型 flaky）。
/// 这里改用「pid + 原子计数」的唯一名（track_a_test.rs / model_contract_test.rs
/// 已是此范式），并在结束时清理。
fn run_corpus_path() -> std::path::PathBuf {
    static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    std::env::temp_dir().join(format!(
        "bbpe_equiv_corpus_{}_{}.txt",
        std::process::id(),
        SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    ))
}

/// 训练并把 merges 导出为【确定性字符串】：按 new_id 升序，每行 `id <- p0 , p1`。
/// new_id 编码了合并先后顺序 (256 + i)，因此逐行对比即等价于对比合并序列。
fn train_and_dump() -> String {
    let run_corpus = run_corpus_path();
    let corpus = BASE_TEXT.repeat(REPEAT);
    std::fs::write(&run_corpus, &corpus).unwrap();

    let reader = CorpusReader::Text {
        filepath: run_corpus.to_string_lossy().into_owned(),
    };
    let config = TrainerConfig::new(256 + TARGET_MERGES);
    let mut trainer = BBPETrainer::new(config, None).unwrap();
    trainer.train(&reader).unwrap();

    // 清理临时语料
    let _ = std::fs::remove_file(&run_corpus);

    // 确定性导出：按 new_id 排序
    let mut merges: Vec<_> = trainer.state.merges.iter().collect();
    merges.sort_by_key(|e| *e.1);

    let mut out = String::new();
    for e in &merges {
        out.push_str(&format!("{} <- {} , {}\n", e.1, (e.0).0, (e.0).1));
    }

    // 同时导出 vocab 前缀校验（确保字节内容一致）
    out.push_str("--- vocab ---\n");
    let limit = 256 + TARGET_MERGES as i32;
    let mut vocab: Vec<_> = trainer
        .state
        .vocab
        .iter()
        .filter(|e| *e.0 >= 256 && *e.0 < limit)
        .collect();
    vocab.sort_by_key(|e| *e.0);
    for e in &vocab {
        out.push_str(&format!("{} = {:?}\n", e.0, e.1));
    }

    out
}

#[test]
fn test_equiv_golden() {
    let actual = train_and_dump();

    if std::env::var("UPDATE_GOLDEN").is_ok() {
        std::fs::write(GOLDEN_PATH, &actual).unwrap();
        eprintln!("golden 已写入 {}", GOLDEN_PATH);
        return;
    }

    let golden = std::fs::read_to_string(GOLDEN_PATH).unwrap_or_else(|_| {
        panic!(
            "golden 文件不存在：{}。\n请运行：\n  UPDATE_GOLDEN=1 cargo test --test equiv_test --release",
            GOLDEN_PATH
        )
    });

    assert_eq!(
        actual, golden,
        "merges/vocab 与 golden 不一致 —— 等价性被破坏！\n\
         若是有意修改基准，请用 UPDATE_GOLDEN=1 重新生成。"
    );
}

// =========================================================
// D07：差分测试 —— “一步采样训练”与“两步 sample + train”等价
// =========================================================
//
// 该性质是产品主流程的核心承诺（同一份样本、同一 seed）。它同时覆盖：
//   - `bbpe sample` 的暂存 + 提交（D02 后不再直接写目标文件）
//   - `bbpe train --sample-rate --sample-out` 的采样输出
//   - 两条路径的 merges/vocab 完全一致
fn unique_dir(tag: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "bbpe_equiv_{tag}_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn run_bbpe(args: &[&str]) -> std::process::Output {
    std::process::Command::new(env!("CARGO_BIN_EXE_bbpe"))
        .args(args)
        .output()
        .expect("运行 bbpe 失败")
}

#[test]
fn d07_two_step_sampling_matches_inprocess_sampling() {
    use bbpe_rs::tokenizer::BpeState;

    let dir = unique_dir("sampling");
    let corpus = dir.join("corpus.txt");
    {
        let mut text = String::new();
        for i in 0..4000 {
            text.push_str(&format!(
                "中文语言文字处理 序号{i} abcdef0123456789 字节级BPE 训练样本\n"
            ));
        }
        std::fs::write(&corpus, text).unwrap();
    }
    let sample_a = dir.join("sample_a.txt");
    let sample_b = dir.join("sample_b.txt");
    let model_a = dir.join("model_a.json");
    let model_b = dir.join("model_b.json");

    // 1) 两步走：独立 sample → 全量训练
    let out = run_bbpe(&[
        "sample",
        "--input",
        corpus.to_str().unwrap(),
        "--train-out",
        sample_a.to_str().unwrap(),
        "--rate",
        "0.5",
        "--seed",
        "42",
    ]);
    assert!(
        out.status.success(),
        "sample 失败: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let out = run_bbpe(&[
        "train",
        "--input",
        sample_a.to_str().unwrap(),
        "--format",
        "text",
        "--vocab",
        "400",
        "--output",
        model_a.to_str().unwrap(),
    ]);
    assert!(
        out.status.success(),
        "两步骤训练失败: {}",
        String::from_utf8_lossy(&out.stderr)
    );

    // 2) 一步走：train 内建采样
    let out = run_bbpe(&[
        "train",
        "--input",
        corpus.to_str().unwrap(),
        "--format",
        "text",
        "--vocab",
        "400",
        "--output",
        model_b.to_str().unwrap(),
        "--sample-rate",
        "0.5",
        "--sample-seed",
        "42",
        "--sample-out",
        sample_b.to_str().unwrap(),
    ]);
    assert!(
        out.status.success(),
        "一步采样训练失败: {}",
        String::from_utf8_lossy(&out.stderr)
    );

    // 同一 seed 的采样输出必须逐字节一致
    assert_eq!(
        std::fs::read(&sample_a).unwrap(),
        std::fs::read(&sample_b).unwrap(),
        "同一 seed 下 sample 与 train --sample-rate 的样本必须逐字节一致"
    );

    // 训练结果（merges/vocab）必须完全一致
    let a = BpeState::load(model_a.to_str().unwrap()).expect("加载 model_a");
    let b = BpeState::load(model_b.to_str().unwrap()).expect("加载 model_b");
    assert_eq!(a.vocab, b.vocab, "两条路径的 vocab 必须一致");
    assert_eq!(a.merges, b.merges, "两条路径的 merges 必须一致");
    assert!(a.merges.len() > 50, "测试语料应产生有意义的 merges");

    // 提交后不得残留暂存文件
    let leftovers: Vec<_> = std::fs::read_dir(&dir)
        .unwrap()
        .flatten()
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .filter(|n| n.starts_with(".bbpe.part."))
        .collect();
    assert!(leftovers.is_empty(), "残留暂存文件：{leftovers:?}");

    let _ = std::fs::remove_dir_all(dir);
}
