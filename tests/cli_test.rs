// tests/cli_test.rs
//
// 统一 CLI（`bbpe <子命令>`）的端到端冒烟，守护"三支柱"：
//
//   ① 单一入口：不传 `--sample-rate` 即全量精确训练（meta.sampling 缺省）；
//      传了就**真的采样**，且出身信息由程序据实写入（不靠人工转录）。
//   ② 单位统一：train / sweep / cut 三处的词表规模都是**普通词表**（256 + K）。
//   ③ 一次构建：所有子命令由同一个 `bbpe` 二进制提供。
//
// 说明：用 `env!("CARGO_BIN_EXE_bbpe")` 直接跑构建产物，不依赖 PATH。

use bbpe_rs::tokenizer::BpeState;
use std::collections::HashSet;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

fn bbpe() -> Command {
    Command::new(env!("CARGO_BIN_EXE_bbpe"))
}

fn tmpdir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("bbpe_cli_test_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).expect("建临时目录失败");
    d
}

/// 中英混合语料：行数与多样性都足够产生几百次合并
fn write_corpus(dir: &Path, lines: usize) -> PathBuf {
    let phrases = [
        "人工智能是计算机科学的一个分支",
        "机器学习需要大量高质量语料",
        "字节级 BPE 不依赖任何词典",
        "预分词 pattern 决定统计口径",
        "词表规模与压缩率的权衡",
        "held-out 评估必须与训练集互斥",
        "greedy prefix property 让选 K 免于重训",
        "deterministic training 是工程底线",
        "sampling rate 决定头部 pair 的精度",
        "fertility 越低说明 token 覆盖越差",
    ];
    let p = dir.join("corpus.jsonl");
    let mut s = String::new();
    // 用确定性伪随机（splitmix64 风格）拼句子，保证每次测试语料一致
    let mut x: u64 = 0x2545_F491_4F6C_DD1D;
    for i in 0..lines {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        let mut line = String::new();
        for j in 0..6 {
            line.push_str(phrases[(x.wrapping_add(j * 7) as usize) % phrases.len()]);
        }
        // 行尾加序号：保证每行内容唯一，从而可用"内容交集"验证训练/held-out 互斥
        // （真实语料允许重复行，那时互斥性是**按行位置**成立的，不能按内容比）
        s.push_str(&format!("{{\"text\": \"{line} #{i}\"}}\n"));
        x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    }
    std::fs::write(&p, s).expect("写语料失败");
    p
}

fn read_lines(p: &Path) -> Vec<String> {
    std::fs::read_to_string(p)
        .expect("读文件失败")
        .lines()
        .map(|l| l.to_string())
        .collect()
}

#[test]
fn cut_rejects_source_aliases_without_changing_model() {
    let dir = tmpdir("cut_aliases");
    let corpus = write_corpus(&dir, 900);
    let model = dir.join("model.json");
    let trained = bbpe()
        .args([
            "train",
            "--input",
            corpus.to_str().unwrap(),
            "--vocab",
            "520",
            "--output",
            model.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(trained.status.success());
    let original = std::fs::read(&model).unwrap();
    let mut aliases = vec![model.clone(), dir.join(".").join("model.json")];
    let hardlink = dir.join("hardlink.json");
    std::fs::hard_link(&model, &hardlink).unwrap();
    aliases.push(hardlink);
    #[cfg(unix)]
    {
        let symlink = dir.join("symlink.json");
        std::os::unix::fs::symlink(&model, &symlink).unwrap();
        aliases.push(symlink);
    }
    for alias in aliases {
        let out = bbpe()
            .args([
                "cut",
                "--model",
                model.to_str().unwrap(),
                "--output",
                alias.to_str().unwrap(),
                "--vocab",
                "300",
            ])
            .output()
            .unwrap();
        assert!(!out.status.success(), "不应允许覆盖源模型: {alias:?}");
        assert!(String::from_utf8_lossy(&out.stderr).contains("拒绝覆盖源模型"));
        assert_eq!(std::fs::read(&model).unwrap(), original);
        assert_eq!(std::fs::read(&alias).unwrap(), original);
    }
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn bench_ab_heldout_dump_and_measurement_windows() {
    let dir = tmpdir("bench_ab_heldout");
    let input = dir.join("input.jsonl");
    let output = dir.join("ids.bin");
    // 自生成临时模型，避免依赖未纳入 git 的根目录 tests_tokenizer.json（干净检出/CI 不存在）。
    let model_path = dir.join("model.json");
    let model_corpus = dir.join("model_corpus.txt");
    std::fs::write(
        &model_corpus,
        "zzzz zzzz hello world 你好世界 0123456789 abcdef\n".repeat(200),
    )
    .unwrap();
    let mut trainer = bbpe_rs::BBPETrainer::new(bbpe_rs::TrainerConfig::new(276), None).unwrap();
    trainer
        .train(&bbpe_rs::CorpusReader::Text {
            filepath: model_corpus.to_string_lossy().into_owned(),
        })
        .unwrap();
    trainer.save(model_path.to_str().unwrap()).unwrap();
    let model = model_path.to_str().unwrap();
    let text = "zzzz zzzz zzzz zzzz";
    std::fs::write(&input, format!("{{\"text\":\"{text}\"}}\n").repeat(2)).unwrap();
    std::fs::write(&output, b"OLD").unwrap();
    let bench = |experiment: &str, target: Option<&Path>| {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_bench_ab"));
        cmd.args([experiment, "2", "0"])
            .env("BBPE_AB_INPUT", &input)
            .env("BBPE_AB_MODEL", model)
            .env("BBPE_AB_BATCH", "1")
            .env("BBPE_AB_MAX", "4096")
            .env("BBPE_AB_SHARDS", "1")
            .env("RAYON_NUM_THREADS", "1")
            .env("BBPE_DIAG", "1")
            .env("BBPE_S21_NO_MEMO", "0")
            .env("BBPE_VARIANT_S21_SINGLE_HIT", "A");
        if let Some(target) = target {
            cmd.env("BBPE_AB_IDS_OUT", target);
        } else {
            cmd.env_remove("BBPE_AB_IDS_OUT");
        }
        cmd.output().unwrap()
    };
    let rows = |out: Output| -> Vec<serde_json::Value> {
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        let stdout = String::from_utf8(out.stdout).unwrap();
        let parsed: Vec<_> = stdout
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        assert_eq!(parsed.len(), 2);
        parsed
    };

    for experiment in [
        "i2_heldout_ordinary",
        "s21_heldout_ordinary",
        "s21_heldout_full",
    ] {
        for row in rows(bench(experiment, Some(&output))) {
            assert_eq!(row["extra"]["batches"], 2);
            assert!(row["extra"].get("dump_io_us").is_none());
            assert!(row["allocs"].as_u64().unwrap() > 0);
            assert!(row["alloc_bytes"].as_u64().unwrap() > 0);
            if experiment != "s21_heldout_full" {
                assert!(row["extra"]["memo_hits"].as_u64().unwrap() > 0);
                assert!(row["extra"]["memo_misses"].as_u64().unwrap() > 0);
            }
        }
        assert_eq!(std::fs::read(&output).unwrap(), b"OLD");
    }

    let tok = bbpe_rs::BBPETokenizer::load(model).unwrap();
    let encoded = tok
        .encode_checked(&format!("{text}\n"), &HashSet::new(), false)
        .unwrap();
    for (experiment, full) in [("s21_ids_dump", false), ("s21_ids_dump_full", true)] {
        let mut expected = Vec::new();
        for ((id, token), &(start, end)) in encoded
            .ids
            .iter()
            .zip(&encoded.tokens)
            .zip(&encoded.offsets)
        {
            expected.extend(id.to_le_bytes());
            if full {
                expected.extend((start as u64).to_le_bytes());
                expected.extend((end as u64).to_le_bytes());
                expected.extend((token.len() as u64).to_le_bytes());
                expected.extend(token.as_bytes());
            }
        }
        expected.extend([0xFF; 4]);
        for row in rows(bench(experiment, Some(&output))) {
            assert_eq!(row["extra"]["tokens"], encoded.ids.len() * 2);
            assert!(row["extra"]["dump_io_us"].is_u64());
            let latency = row["lat_us"].as_array().unwrap();
            assert_eq!(latency.len(), 2);
            let encode_ms = latency.iter().map(|v| v.as_f64().unwrap()).sum::<f64>() / 1000.0;
            assert!((row["wall_ms"].as_f64().unwrap() - encode_ms).abs() < 0.0001);
        }
        assert_eq!(std::fs::read(&output).unwrap(), expected.repeat(2));

        // 两个批次都装得进缓冲区：错误只能在显式末尾 flush 时被发现。
        #[cfg(target_os = "linux")]
        if Path::new("/dev/full").exists() {
            let failed = bench(experiment, Some(Path::new("/dev/full")));
            assert!(!failed.status.success());
            assert!(failed.stdout.is_empty());
            assert!(String::from_utf8_lossy(&failed.stderr).contains("刷新转储缓冲区失败"));
        }
    }

    let missing_target = bench("s21_ids_dump", None);
    assert!(!missing_target.status.success());
    assert!(missing_target.stdout.is_empty());
    assert!(String::from_utf8_lossy(&missing_target.stderr).contains("BBPE_AB_IDS_OUT"));

    for row in rows(bench("s21_core_micro", None)) {
        assert_eq!(row["extra"]["memo_disabled"], 1);
        assert_eq!(row["extra"]["memo_hits"], 0);
        assert_eq!(row["extra"]["memo_misses"], 0);
        assert!(row["allocs"].as_u64().unwrap() > 0);
        assert!(row["alloc_bytes"].as_u64().unwrap() > 0);
    }

    std::fs::write(&input, []).unwrap();
    for row in rows(bench("s21_heldout_ordinary", None)) {
        assert_eq!(row["wall_ms"], 0.0);
        assert_eq!(row["allocs"], 0);
        assert_eq!(row["alloc_bytes"], 0);
    }
    let _ = std::fs::remove_dir_all(dir);
}

/// ① 全量训练：不采样 ⟹ meta.sampling 必须缺省（"全量"要能一眼看出来）
#[test]
fn t1_full_training_writes_no_sampling_meta() {
    let dir = tmpdir("full");
    let corpus = write_corpus(&dir, 900);
    let model = dir.join("vocab.json");

    let out = bbpe()
        .args([
            "train",
            "--input",
            corpus.to_str().unwrap(),
            "--format",
            "jsonl",
            "--vocab",
            "520",
            "--output",
            model.to_str().unwrap(),
        ])
        .output()
        .expect("运行 train 失败");
    assert!(
        out.status.success(),
        "train 失败: {}",
        String::from_utf8_lossy(&out.stderr)
    );

    let st = BpeState::load(model.to_str().unwrap()).expect("加载模型失败");
    assert_eq!(st.vocab.len(), 520, "普通词表口径：--vocab 520 ⟹ 520 项");
    assert!(
        st.meta.as_ref().and_then(|m| m.sampling.clone()).is_none(),
        "全量训练不应写 sampling"
    );
    let c = st.meta.as_ref().unwrap().corpus.clone().unwrap();
    assert_eq!(c.reader, "jsonl:text");
    assert_eq!(c.total_lines, 900);

    let _ = std::fs::remove_dir_all(&dir);
}

/// ② 采样训练：出身信息由程序据实写入；训练集与 held-out 严格互斥
#[test]
fn t2_sampled_training_writes_exclusive_meta() {
    let dir = tmpdir("sampled");
    let corpus = write_corpus(&dir, 900);
    let model = dir.join("vocab_s.json");
    let sample = dir.join("sample.jsonl");
    let held = dir.join("heldout.jsonl");

    let out = bbpe()
        .args([
            "train",
            "--input",
            corpus.to_str().unwrap(),
            "--format",
            "jsonl",
            "--vocab",
            "520",
            "--output",
            model.to_str().unwrap(),
            "--sample-rate",
            "0.5",
            "--sample-seed",
            "42",
            "--heldout-rate",
            "0.05",
            "--heldout-seed",
            "43",
            "--heldout-out",
            held.to_str().unwrap(),
            "--sample-out",
            sample.to_str().unwrap(),
        ])
        .output()
        .expect("运行 train 失败");
    assert!(
        out.status.success(),
        "train(采样) 失败: {}",
        String::from_utf8_lossy(&out.stderr)
    );

    // 出身信息 = 事实，而非人工转录
    let st = BpeState::load(model.to_str().unwrap()).expect("加载模型失败");
    let s = st
        .meta
        .as_ref()
        .and_then(|m| m.sampling.clone())
        .expect("采样训练必须写 sampling");
    assert_eq!(s.rate, 0.5);
    assert_eq!(s.seed, 42);
    assert_eq!(s.heldout_rate, 0.05);
    assert_eq!(s.heldout_seed, 43);

    // 采样行数应显著少于全量，且 held-out 非空
    let train_lines = read_lines(&sample);
    let held_lines = read_lines(&held);
    assert!(
        train_lines.len() > 100 && train_lines.len() < 900,
        "采样行数异常: {}",
        train_lines.len()
    );
    assert!(!held_lines.is_empty(), "held-out 不应为空");

    // 互斥性（sample_lines 的既有保证，在 train 内建采样后仍必须成立）
    let train_set: HashSet<&String> = train_lines.iter().collect();
    assert!(
        held_lines.iter().all(|l| !train_set.contains(l)),
        "held-out 与训练集必须严格互斥"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

/// ③ 单位统一：cut 的 --vocab 与 train 同口径（普通词表），不再需要心算 256+K
#[test]
fn t3_cut_shares_unit_with_train() {
    let dir = tmpdir("cut");
    let corpus = write_corpus(&dir, 900);
    let model = dir.join("vocab.json");
    let cut = dir.join("vocab_300.json");

    let out = bbpe()
        .args([
            "train",
            "--input",
            corpus.to_str().unwrap(),
            "--vocab",
            "520",
            "--output",
            model.to_str().unwrap(),
        ])
        .output()
        .expect("运行 train 失败");
    assert!(out.status.success());
    let src = BpeState::load(model.to_str().unwrap()).unwrap();
    assert!(
        src.merges.len() >= 44,
        "源模型 merges 太少，无法验证截断: {}",
        src.merges.len()
    );

    let out = bbpe()
        .args([
            "cut",
            "--model",
            model.to_str().unwrap(),
            "--vocab",
            "300",
            "--output",
            cut.to_str().unwrap(),
        ])
        .output()
        .expect("运行 cut 失败");
    assert!(
        out.status.success(),
        "cut 失败: {}",
        String::from_utf8_lossy(&out.stderr)
    );

    let st = BpeState::load(cut.to_str().unwrap()).unwrap();
    assert_eq!(
        st.vocab.len(),
        300,
        "cut --vocab 300 ⟹ 词表 300 项（普通词表口径）"
    );
    assert_eq!(st.merges.len(), 44, "300 - 256 = 44 merges");
    // 出身信息必须继承
    assert!(st.meta.is_some(), "cut 应继承源模型的 meta");

    let _ = std::fs::remove_dir_all(&dir);
}

/// ④ sweep：普通词表口径 + `--export-at` 直接产出模型（免手算、免第二次命令）
#[test]
fn t4_sweep_uses_total_vocab_and_exports() {
    let dir = tmpdir("sweep");
    let corpus = write_corpus(&dir, 900);
    let model = dir.join("vocab.json");

    let out = bbpe()
        .args([
            "train",
            "--input",
            corpus.to_str().unwrap(),
            "--vocab",
            "520",
            "--output",
            model.to_str().unwrap(),
        ])
        .output()
        .expect("运行 train 失败");
    assert!(out.status.success());

    let out = bbpe()
        .args([
            "sweep",
            "--model",
            model.to_str().unwrap(),
            "--held-out",
            corpus.to_str().unwrap(),
            "--vocabs",
            "300,400,520",
            "--export-at",
            "300",
        ])
        .output()
        .expect("运行 sweep 失败");
    assert!(
        out.status.success(),
        "sweep 失败: {}",
        String::from_utf8_lossy(&out.stderr)
    );

    let exported = dir.join("vocab_300.json");
    assert!(exported.exists(), "--export-at 300 应产出 vocab_300.json");
    let st = BpeState::load(exported.to_str().unwrap()).unwrap();
    assert_eq!(st.vocab.len(), 300, "导出的模型也必须是普通词表口径");

    let _ = std::fs::remove_dir_all(&dir);
}

/// ⑤ 参数校验：held-out 组合非法时必须报错，而不是静默丢行
#[test]
fn t5_invalid_heldout_combo_errors() {
    let dir = tmpdir("badargs");
    let corpus = write_corpus(&dir, 100);

    let out = bbpe()
        .args([
            "train",
            "--input",
            corpus.to_str().unwrap(),
            "--vocab",
            "300",
            "--output",
            dir.join("m.json").to_str().unwrap(),
            "--heldout-rate",
            "0.05",
        ])
        .output()
        .expect("运行 train 失败");
    assert!(!out.status.success(), "缺 --heldout-out 时必须失败");
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.contains("heldout-out"), "错误信息应指明缺什么: {err}");

    let _ = std::fs::remove_dir_all(&dir);
}

/// ⑥ inspect --validate-only 的退出码契约（CI 用）：0 = 通过
#[test]
fn t6_inspect_validate_only_exit_code() {
    let dir = tmpdir("inspect");
    let corpus = write_corpus(&dir, 900);
    let model = dir.join("vocab.json");

    bbpe()
        .args([
            "train",
            "--input",
            corpus.to_str().unwrap(),
            "--vocab",
            "400",
            "--output",
            model.to_str().unwrap(),
        ])
        .output()
        .expect("运行 train 失败");

    let st = bbpe()
        .args(["inspect", model.to_str().unwrap(), "--validate-only"])
        .status()
        .expect("运行 inspect 失败");
    assert!(st.success(), "自洽性校验应通过（退出码 0）");

    let _ = std::fs::remove_dir_all(&dir);
}

/// ⑦ B2：CLI 的停止原因必须与模型自述的 `end_reason` 一致，不能反推。
///
/// 回归背景：`train` 曾用 `actual_merges >= target_merges` **反推**终止原因，
/// 而"提前终止"在 M2 之后有三种成因。于是语料合并空间耗尽
/// （`end_reason = no_more_pairs`）时，CLI 打印的是"min_frequency=2 才是终止
/// 原因"并给出**方向错误**的处置建议（下调 K / 增大样本；真实原因与 m 无关）。
/// 这与 A3 同类：两处描述同一件事，修了一处漏了兄弟。
#[test]
fn t7_inference_7_reads_real_end_reason() {
    let dir = tmpdir("endreason");
    // 低多样性语料（去重后仅 9 个词）⟹ 必然在目标词表之前耗尽合并空间。
    // 实测依据：同语料在 vocab=400 下 32 次合并后即 no_more_pairs。
    let corpus = dir.join("small.jsonl");
    let mut s = String::new();
    for _ in 0..300 {
        s.push_str("{\"text\": \"the quick brown fox jumps over the lazy dog\"}\n");
    }
    std::fs::write(&corpus, s).expect("写语料失败");
    let model = dir.join("vocab.json");

    let out = bbpe()
        .args([
            "train",
            "--input",
            corpus.to_str().unwrap(),
            "--format",
            "jsonl",
            "--vocab",
            "300",
            "--output",
            model.to_str().unwrap(),
        ])
        .output()
        .expect("运行 train 失败");
    assert!(
        out.status.success(),
        "train 失败: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout).to_string();

    // 前提：该语料的真实终止原因确实是 no_more_pairs
    let st = BpeState::load(model.to_str().unwrap()).expect("加载模型失败");
    let reason = st
        .meta
        .as_ref()
        .and_then(|m| m.train.as_ref())
        .map(|t| t.end_reason.clone())
        .expect("训练必须写 meta.train 段");
    assert_eq!(
        reason, "no_more_pairs",
        "本测试的前提：低多样性小语料应耗尽合并空间（否则换语料）"
    );

    // 判据不得把终止原因归给 min_frequency（与模型自述矛盾）
    assert!(
        !stdout.contains("min_frequency_terminated"),
        "no_more_pairs 时不得输出「min_frequency 才是终止原因」：\n{stdout}"
    );
    assert!(
        stdout.contains("no_more_pairs"),
        "CLI 应如实报出 end_reason：\n{stdout}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

/// ⑧ B2 的另一支：`min_frequency` 早停时，判据必须报 min_frequency。
///
/// 与 ⑦ 合成"三种成因各有自己的文案"的完整守护 —— 只测 ⑦ 的话，
/// 把三个分支合并成一句"反正都是 min_frequency"也能通过。
#[test]
fn t8_early_stop_reports_min_frequency() {
    let dir = tmpdir("endreason_mf");
    let corpus = dir.join("small.jsonl");
    let mut s = String::new();
    for _ in 0..300 {
        s.push_str("{\"text\": \"the quick brown fox jumps over the lazy dog\"}\n");
    }
    std::fs::write(&corpus, s).expect("写语料失败");
    let model = dir.join("vocab.json");

    // min_frequency 高于任何 pair 的频次 ⟹ 最高频 pair 也达不到阈值
    let out = bbpe()
        .args([
            "train",
            "--input",
            corpus.to_str().unwrap(),
            "--format",
            "jsonl",
            "--vocab",
            "300",
            "--min-frequency",
            "100000",
            "--output",
            model.to_str().unwrap(),
        ])
        .output()
        .expect("运行 train 失败");
    assert!(
        out.status.success(),
        "train 失败: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout).to_string();

    let st = BpeState::load(model.to_str().unwrap()).expect("加载模型失败");
    let reason = st
        .meta
        .as_ref()
        .and_then(|m| m.train.as_ref())
        .map(|t| t.end_reason.clone())
        .expect("训练必须写 meta.train 段");
    assert_eq!(
        reason, "min_frequency_terminated",
        "min_frequency 高于一切 pair 频次 ⟹ 必须是 min_frequency_terminated"
    );
    assert!(
        stdout.contains("min_frequency_terminated"),
        "min_frequency 早停时不得改报 no_more_pairs：\n{stdout}"
    );
    assert!(
        !stdout.contains("no_more_pairs"),
        "本分支不应出现 no_more_pairs 文案：\n{stdout}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

fn run_json(output: Output) -> serde_json::Value {
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).expect("stdout 必须只有 JSON")
}

fn train_fixture(dir: &Path, vocab: &str) -> (PathBuf, PathBuf) {
    let corpus = dir.join("corpus.txt");
    let model = dir.join("m.json");
    std::fs::write(&corpus, "ab ab hello world\n".repeat(100)).unwrap();
    let report = run_json(
        bbpe()
            .args([
                "train",
                "--input",
                corpus.to_str().unwrap(),
                "--format",
                "text",
                "--vocab",
                vocab,
                "--output",
                model.to_str().unwrap(),
                "--json",
            ])
            .output()
            .unwrap(),
    );
    assert_eq!(report["corpus"]["total_lines"], 100);
    assert_eq!(report["sampling"], serde_json::Value::Null);
    assert!(report["peak_rss_bytes"].as_u64().is_some());
    (corpus, model)
}

#[test]
fn ux24_train_preflights_and_preserves_only_committed_samples() {
    let dir = tmpdir("ux_preflight");
    let (corpus, model) = train_fixture(&dir, "280");
    let model_old = std::fs::read(&model).unwrap();
    let sample = dir.join("sample.txt");
    std::fs::write(&sample, "OLD").unwrap();
    let s = sample.to_str().unwrap();
    let execute = |extra: &[&str]| {
        bbpe()
            .args([
                "train",
                "--input",
                corpus.to_str().unwrap(),
                "--output",
                model.to_str().unwrap(),
                "--vocab",
                "280",
            ])
            .args(extra)
            .output()
            .unwrap()
    };
    for (args, diagnostic) in [
        (
            &["--format", "typo", "--sample-rate", "1", "--sample-out", s][..],
            "--format",
        ),
        (
            &[
                "--format",
                "text",
                "--pattern",
                "[",
                "--sample-rate",
                "1",
                "--sample-out",
                s,
            ][..],
            "pattern",
        ),
        (&["--sample-out", s][..], "--sample-rate 1"),
        (
            &["--max-bytes", "18446744073709551615"][..],
            "--sample-rate 1",
        ),
        (
            &["--max-bytes", "0", "--sample-rate", "1", "--sample-out", s][..],
            "--max-bytes",
        ),
        (
            &["--sample-rate", "0", "--sample-out", s][..],
            "--sample-rate",
        ),
        (
            &["--heldout-rate", "1", "--heldout-out", s][..],
            "--heldout-rate",
        ),
        (
            &[
                "--sample-rate",
                "1",
                "--sampling-rate",
                "0.5",
                "--sample-out",
                s,
            ][..],
            "--sampling-rate",
        ),
    ] {
        let out = execute(args);
        assert!(!out.status.success(), "unexpected success: {args:?}");
        let err = String::from_utf8_lossy(&out.stderr);
        assert!(err.contains(diagnostic), "{args:?}: {err}");
        assert_eq!(std::fs::read(&sample).unwrap(), b"OLD");
        assert_eq!(std::fs::read(&model).unwrap(), model_old);
    }
    // Syntactically valid JSONL mode on a text corpus fails in the trainer,
    // after a successful physical-line sample has been committed.
    let failed = execute(&["--sample-rate", "1", "--sample-out", s, "--max-bytes", "1"]);
    assert!(!failed.status.success());
    let err = String::from_utf8_lossy(&failed.stderr);
    assert!(err.contains("已提交并保留采样输出"), "{err}");
    assert!(err.contains("--format text"), "应保留格式误选提示: {err}");
    assert_eq!(
        std::fs::read_to_string(&sample).unwrap(),
        "ab ab hello world\n"
    );
    assert_eq!(std::fs::read(&model).unwrap(), model_old);

    let report = run_json(execute(&[
        "--format",
        "text",
        "--sample-rate",
        "1",
        "--sample-out",
        s,
        "--max-bytes",
        "1",
        "--json",
    ]));
    assert_eq!(report["corpus"]["total_lines"], 1);
    assert_eq!(report["sampling"]["rate"], 1.0);
    let held = dir.join("held.txt");
    let report = run_json(execute(&[
        "--format",
        "text",
        "--heldout-rate",
        "0.2",
        "--heldout-out",
        held.to_str().unwrap(),
        "--sample-out",
        s,
        "--json",
    ]));
    assert_eq!(report["sampling"]["rate"], 1.0);
    let (train, held) = (read_lines(&sample), read_lines(&held));
    assert!(!held.is_empty());
    assert_eq!(train.len() + held.len(), 100);
    assert_eq!(report["corpus"]["total_lines"], train.len());
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn ur24_train_rejects_conflicting_output_plans_before_writes() {
    let dir = tmpdir("ur24_outputs");
    std::fs::write(dir.join("corpus.txt"), "ab ab hello world\n".repeat(100)).unwrap();
    std::fs::write(dir.join("old.txt"), b"OLD").unwrap();
    std::fs::write(dir.join("parent-file"), b"KEEP").unwrap();
    std::fs::create_dir(dir.join("existing-dir")).unwrap();
    #[cfg(unix)]
    std::os::unix::fs::symlink("existing-dir", dir.join("alias-dir")).unwrap();
    let entries = || -> HashSet<_> {
        std::fs::read_dir(&dir)
            .unwrap()
            .map(|e| e.unwrap().file_name())
            .collect()
    };
    let before = entries();
    let check = |output, heldout, diagnostic| {
        let out = bbpe()
            .current_dir(&dir)
            .args([
                "train",
                "--input",
                "corpus.txt",
                "--format",
                "text",
                "--vocab",
                "280",
                "--sample-rate",
                "1",
                "--sample-out",
                "old.txt",
                "--heldout-rate",
                "0.2",
                "--output",
                output,
                "--heldout-out",
                heldout,
            ])
            .output()
            .unwrap();
        assert!(!out.status.success(), "{output:?}, {heldout:?}: {out:?}");
        let err = String::from_utf8_lossy(&out.stderr);
        assert!(err.contains(diagnostic), "{output:?}, {heldout:?}: {err}");
        assert_eq!(entries(), before, "无效请求不能创建新目录或文件");
        assert_eq!(std::fs::read(dir.join("old.txt")).unwrap(), b"OLD");
        assert_eq!(std::fs::read(dir.join("parent-file")).unwrap(), b"KEEP");
    };
    check("m.json", "m.json/held.txt", "祖先关系");
    check("missing/../m.json", "m.json/held.txt", "祖先关系");
    check("m.json/held.txt", "m.json", "祖先关系");
    check("model-x/", "held.txt", "--output");
    check("m.json", "existing-dir", "是目录");
    check("m.json", "parent-file/held.txt", "不是目录");
    #[cfg(unix)]
    check("m.json", "missing/../parent-file/../held.txt", "不是目录");
    #[cfg(unix)]
    check(
        "alias-dir/m.json",
        "existing-dir/m.json/held.txt",
        "祖先关系",
    );
    #[cfg(windows)]
    check("M.json", "m.json/held.txt", "祖先关系");
    check("m.json", "./old.txt", "同一个输出文件");
    check("m.json", "", "--heldout-out");
    #[cfg(unix)]
    {
        check("future", "future/../held.txt", "需要用作目录");
        check("future", "future/sub/../../held.txt", "需要用作目录");
        check("future/sub/../../m.json", "future", "需要用作目录");
        check("future/sub/../../future", "held.txt", "需要用作目录");
    }
    std::fs::remove_dir_all(dir).unwrap();
}

#[cfg(unix)]
#[test]
fn fur24_01_sample_rejects_backtracked_directory_conflicts_before_writes() {
    let dir = tmpdir("fur24_sample_conflicts");
    let corpus = b"ab ab hello world\n".repeat(100);
    std::fs::write(dir.join("corpus.txt"), &corpus).unwrap();
    std::fs::write(dir.join("old.txt"), b"OLD").unwrap();
    let entries = || -> HashSet<_> {
        std::fs::read_dir(&dir)
            .unwrap()
            .map(|e| e.unwrap().file_name())
            .collect()
    };
    let before = entries();
    for (train, held) in [
        ("future/../old.txt", "future"),
        ("future", "future/sub/../../old.txt"),
    ] {
        let out = bbpe()
            .current_dir(&dir)
            .args([
                "sample",
                "--input",
                "corpus.txt",
                "--rate",
                "1",
                "--heldout-rate",
                "0.2",
                "--train-out",
                train,
                "--heldout-out",
                held,
            ])
            .output()
            .unwrap();
        assert!(!out.status.success(), "{train:?}, {held:?}: {out:?}");
        assert_eq!(entries(), before, "无效请求不能创建新目录或文件");
        assert_eq!(std::fs::read(dir.join("old.txt")).unwrap(), b"OLD");
        assert_eq!(std::fs::read(dir.join("corpus.txt")).unwrap(), corpus);
        let err = String::from_utf8_lossy(&out.stderr);
        assert!(
            err.contains("--train-out")
                && err.contains("--heldout-out")
                && err.contains("需要用作目录"),
            "{train:?}, {held:?}: {err}"
        );
    }
    std::fs::remove_dir_all(dir).unwrap();
}

#[cfg(unix)]
#[test]
fn fur24_01_sample_allows_existing_directories_and_resolves_symlink_before_dotdot() {
    let dir = tmpdir("fur24_sample_legal_dotdot");
    std::fs::write(dir.join("corpus.txt"), "ab ab hello world\n".repeat(100)).unwrap();
    std::fs::create_dir(dir.join("existing-dir")).unwrap();
    std::fs::create_dir_all(dir.join("real/inner")).unwrap();
    std::os::unix::fs::symlink("real/inner", dir.join("alias-dir")).unwrap();
    let out = bbpe()
        .current_dir(&dir)
        .args([
            "sample",
            "--input",
            "corpus.txt",
            "--rate",
            "1",
            "--heldout-rate",
            "0.2",
            "--train-out",
            "existing-dir/../sample.txt",
            "--heldout-out",
            "alias-dir/../sample.txt",
        ])
        .output()
        .unwrap();
    assert!(out.status.success(), "{:?}", out);
    let train = read_lines(&dir.join("sample.txt"));
    let held = read_lines(&dir.join("real/sample.txt"));
    assert!(!train.is_empty() && !held.is_empty());
    assert_eq!(train.len() + held.len(), 100);
    assert!(dir.join("alias-dir").is_symlink());
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn fur24_03_sample_rejects_heldout_path_at_zero_rate_before_writes() {
    let dir = tmpdir("fur24_sample_zero_heldout");
    let fixtures = [
        ("corpus.txt", &b"ab ab hello world\n"[..]),
        ("train.txt", &b"OLD TRAIN"[..]),
        ("held.txt", &b"OLD HELD"[..]),
    ];
    for (path, bytes) in fixtures {
        std::fs::write(dir.join(path), bytes).unwrap();
    }
    let entries = || -> HashSet<_> {
        std::fs::read_dir(&dir)
            .unwrap()
            .map(|e| e.unwrap().file_name())
            .collect()
    };
    let before = entries();
    let sample = |extra: &[&str]| {
        bbpe()
            .current_dir(&dir)
            .args([
                "sample",
                "--input",
                "corpus.txt",
                "--train-out",
                "train.txt",
                "--heldout-out",
                "held.txt",
                "--rate",
                "0",
                "--json",
            ])
            .args(extra)
            .output()
            .unwrap()
    };
    for extra in [&[][..], &["--heldout-rate", "0"][..]] {
        let out = sample(extra);
        assert!(!out.status.success(), "{extra:?}: {out:?}");
        let err = String::from_utf8_lossy(&out.stderr);
        assert!(
            err.contains("--heldout-rate") && err.contains("--heldout-out"),
            "{err}"
        );
        assert_eq!(entries(), before);
        for (path, bytes) in fixtures {
            assert_eq!(std::fs::read(dir.join(path)).unwrap(), bytes);
        }
    }
    let out = sample(&["--heldout-rate", "0.2", "--max-bytes", "0"]);
    assert!(out.status.success(), "{out:?}");
    let report: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(report["total_lines"], 0);
    assert_eq!(report["total_bytes"], 0);
    assert_eq!(entries(), before);
    assert_eq!(
        std::fs::read(dir.join("corpus.txt")).unwrap(),
        fixtures[0].1
    );
    assert!(std::fs::read(dir.join("train.txt")).unwrap().is_empty());
    assert!(std::fs::read(dir.join("held.txt")).unwrap().is_empty());
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn ux24_sweep_preflights_every_output_and_orders_effective_vocab() {
    let dir = tmpdir("ux_sweep");
    let (corpus, model) = train_fixture(&dir, "260");
    let m = model.to_str().unwrap();
    let source_model = std::fs::read(&model).unwrap();
    let corpus_bytes = std::fs::read(&corpus).unwrap();
    let collision = dir.join("m_259.json");
    let first = dir.join("m_257.json");
    let sweep = |held: &Path, extra: &[&str]| {
        bbpe()
            .args([
                "sweep",
                "--model",
                m,
                "--held-out",
                held.to_str().unwrap(),
                "--format",
                "text",
            ])
            .args(extra)
            .output()
            .unwrap()
    };
    std::fs::write(&collision, &corpus_bytes).unwrap();
    let bad = sweep(&collision, &["--vocabs", "257", "--export-at", "257,259"]);
    assert!(!bad.status.success());
    let err = String::from_utf8_lossy(&bad.stderr);
    assert!(
        err.contains("--held-out") && err.matches(collision.to_str().unwrap()).count() >= 2,
        "{err}"
    );
    assert_eq!(std::fs::read(&collision).unwrap(), corpus_bytes);
    std::fs::remove_file(&collision).unwrap();
    std::fs::hard_link(&corpus, &collision).unwrap();
    let bad = sweep(&corpus, &["--vocabs", "257", "--export-at", "257,259"]);
    assert!(!bad.status.success());
    let err = String::from_utf8_lossy(&bad.stderr);
    assert!(
        err.contains(corpus.to_str().unwrap()) && err.contains(collision.to_str().unwrap()),
        "{err}"
    );
    assert_eq!(std::fs::read(&collision).unwrap(), corpus_bytes);
    std::fs::remove_file(&collision).unwrap();
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(&corpus, &collision).unwrap();
        let bad = sweep(&corpus, &["--vocabs", "257", "--export-at", "257,259"]);
        assert!(!bad.status.success());
        assert!(collision.is_symlink());
        std::fs::remove_file(&collision).unwrap();
    }
    std::fs::hard_link(&model, &collision).unwrap();
    let bad = sweep(&corpus, &["--vocabs", "257", "--export-at", "257,259"]);
    assert!(!bad.status.success());
    let err = String::from_utf8_lossy(&bad.stderr);
    assert!(err.contains("--model") && err.contains(m), "{err}");
    assert_eq!(std::fs::read(&collision).unwrap(), source_model);
    std::fs::remove_file(&collision).unwrap();
    std::fs::create_dir(&collision).unwrap();
    let bad = sweep(&corpus, &["--vocabs", "257", "--export-at", "257,259"]);
    assert!(!bad.status.success());
    let err = String::from_utf8_lossy(&bad.stderr);
    assert!(err.contains("--export-at") && err.contains("目录"), "{err}");
    assert!(!first.exists(), "末档确定无效时不得导出首档");
    assert!(collision.is_dir());
    std::fs::remove_dir(&collision).unwrap();
    assert!(!sweep(&corpus, &["--export-at", "259,259"]).status.success());
    assert!(
        !sweep(&corpus, &["--max-bytes", "0", "--export-at", "257"])
            .status
            .success()
    );
    assert!(!first.exists() && !collision.exists());
    assert_eq!(std::fs::read(&model).unwrap(), source_model);
    assert_eq!(std::fs::read(&corpus).unwrap(), corpus_bytes);

    let report = run_json(sweep(
        &corpus,
        &[
            "--vocabs",
            "260,257,999,257,259",
            "--max-bytes",
            "1",
            "--json",
        ],
    ));
    let rows = report["results"].as_array().unwrap();
    assert_eq!(rows.len(), 3);
    assert_eq!(rows[0]["ordinary_vocab_size"], 257);
    assert_eq!(rows[1]["ordinary_vocab_size"], 259);
    assert_eq!(rows[2]["ordinary_vocab_size"], 260);
    assert_eq!(
        rows[0]["requested_vocab_sizes"],
        serde_json::json!([257, 257])
    );
    assert_eq!(
        rows[2]["requested_vocab_sizes"],
        serde_json::json!([260, 999])
    );
    assert_eq!(rows[0]["bytes"], "ab ab hello world".len());
    assert_eq!(rows[0]["relative_improvement_pct"], 0.0);
    assert!(rows[0]["marginal_improvement_pct_per_1k_merges"].is_null());
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn ur24_version_matches_for_all_independent_commands() {
    let expected = format!("bbpe {}\n", env!("CARGO_PKG_VERSION"));
    for (subcommand, binary) in [
        ("train", env!("CARGO_BIN_EXE_train")),
        ("sample", env!("CARGO_BIN_EXE_sample")),
        ("cut", env!("CARGO_BIN_EXE_cut")),
        ("sweep", env!("CARGO_BIN_EXE_sweep")),
        ("compare", env!("CARGO_BIN_EXE_compare")),
        ("inspect", env!("CARGO_BIN_EXE_inspect")),
        ("encode", env!("CARGO_BIN_EXE_encode")),
        ("decode", env!("CARGO_BIN_EXE_decode")),
    ] {
        for flag in ["--version", "-V"] {
            for out in [
                bbpe().arg(flag).output().unwrap(),
                bbpe().args([subcommand, flag]).output().unwrap(),
                Command::new(binary).arg(flag).output().unwrap(),
            ] {
                assert!(
                    out.status.success() && out.stderr.is_empty(),
                    "{subcommand} {flag}: {out:?}"
                );
                assert_eq!(out.stdout, expected.as_bytes());
            }
        }
    }
}

#[test]
fn ur24_typed_values_do_not_swallow_options() {
    let dir = tmpdir("ur24_values");
    let (_, model) = train_fixture(&dir, "260");
    let execute = |args: &[&str]| bbpe().current_dir(&dir).args(args).output().unwrap();
    let train = [
        "train",
        "--input",
        "corpus.txt",
        "--format",
        "text",
        "--vocab",
        "260",
        "--output",
    ];
    for flag in ["--json", "--help", "--version", "--sampling-seed", ""] {
        let out = execute(&[train.as_slice(), &[flag]].concat());
        let err = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.code(), Some(1));
        assert!(err.contains("--output 缺少参数 FILE"), "{err}");
        if !flag.is_empty() {
            assert!(err.contains(&format!("./{flag}")), "{err}");
            assert!(!dir.join(flag).exists());
        }
    }
    let literal = execute(&[train.as_slice(), &["./--json", "--json"]].concat());
    assert_eq!(run_json(literal)["output"], "./--json");
    assert!(dir.join("--json").is_file());
    for (args, expected) in [
        (&["train", "--vocab", "--json"][..], "--vocab 缺少参数"),
        (
            &["train", "--sample-rate", "-0.5", "--input", "corpus.txt"][..],
            "实际 -0.5",
        ),
        (
            &["inspect", "--migrate", "m.json", "--pattern", "(?s).+"][..],
            "--migrate 缺少参数 OUT",
        ),
        (
            &["inspect", "", "--validate-only"][..],
            "模型文件路径不能为空",
        ),
        (
            &["compare", "--a", "--b", "m.json"][..],
            "--a 缺少参数 MODEL",
        ),
        (
            &["decode", "--model", "m.json", "--ids", "--raw"][..],
            "--ids 缺少参数 IDS",
        ),
        (
            &["decode", "--model", "m.json", "--ids", "-1", "--raw"][..],
            "-1",
        ),
    ] {
        let out = execute(args);
        assert_eq!(out.status.code(), Some(1));
        let err = String::from_utf8_lossy(&out.stderr);
        assert!(
            err.contains(expected) && !err.contains("-1 不是合法整数"),
            "{err}"
        );
    }
    assert!(model.is_file());
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn ux24_help_duplicates_and_library_errors_do_not_exit_host() {
    let version = bbpe().arg("--version").output().unwrap();
    assert!(version.status.success());
    assert_eq!(
        String::from_utf8(version.stdout).unwrap(),
        format!("bbpe {}\n", env!("CARGO_PKG_VERSION"))
    );
    for command in [
        "train", "sample", "cut", "sweep", "compare", "inspect", "encode", "decode",
    ] {
        let direct = bbpe().args([command, "--help"]).output().unwrap();
        assert!(direct.status.success() && direct.stderr.is_empty());
        let help = bbpe().args(["help", command]).output().unwrap();
        assert!(help.status.success() && help.stderr.is_empty());
        assert_eq!(direct.stdout, help.stdout);
        assert!(String::from_utf8_lossy(&help.stdout).contains(&format!("用法: bbpe {command}")));
    }
    assert_eq!(bbpe().output().unwrap().status.code(), Some(2));
    for (args, needle) in [
        (
            &[
                "encode", "--model", "missing", "--text", "a", "--text", "b", "--json",
            ][..],
            "--text",
        ),
        (
            &["inspect", "missing", "model", "--validate-only"][..],
            "多余位置参数",
        ),
        (
            &[
                "inspect",
                "--migrate",
                "missing",
                "target",
                "--validate-only",
                "--pattern",
                "(?s).+",
            ][..],
            "互斥",
        ),
    ] {
        let out = bbpe().args(args).output().unwrap();
        assert!(!out.status.success());
        assert!(
            String::from_utf8_lossy(&out.stderr).contains(needle),
            "{out:?}"
        );
    }
    let no_command = bbpe_rs::cli::run(&[]).unwrap_err();
    assert!(no_command.is::<bbpe_rs::cli::dispatch::MissingCommand>());
    let dir = tmpdir("ux_no_exit");
    let model = dir.join("invalid.json");
    let invalid = serde_json::json!({"vocab": {}, "merges": {}, "added_tokens": {}, "pre_tokenizer_pattern": "(?s).+"});
    std::fs::write(&model, serde_json::to_vec(&invalid).unwrap()).unwrap();
    assert!(
        bbpe_rs::cli::run(&[
            "inspect".into(),
            model.to_str().unwrap().into(),
            "--validate-only".into()
        ])
        .is_err()
    );
    assert_eq!(
        bbpe()
            .args(["inspect", model.to_str().unwrap(), "--validate-only"])
            .output()
            .unwrap()
            .status
            .code(),
        Some(1)
    );
    std::fs::remove_dir_all(dir).unwrap();
}

#[cfg(unix)]
#[test]
fn ur24_decode_propagates_broken_output() {
    use std::os::fd::OwnedFd;
    use std::os::unix::net::UnixStream;

    let dir = tmpdir("ur24_stdout");
    let (_, model) = train_fixture(&dir, "260");
    for mode in ["--raw", "--json"] {
        let command = || {
            let mut cmd = bbpe();
            cmd.args([
                "decode",
                "--model",
                model.to_str().unwrap(),
                "--ids",
                "97",
                mode,
            ]);
            cmd
        };
        let check = |output: Output| {
            assert_eq!(output.status.code(), Some(1), "{output:?}");
            let err = String::from_utf8_lossy(&output.stderr);
            assert!(
                err.contains("写入 stdout 失败") && !err.contains("panicked"),
                "{err}"
            );
        };
        #[cfg(target_os = "linux")]
        check(
            command()
                .stdout(
                    std::fs::File::options()
                        .write(true)
                        .open("/dev/full")
                        .unwrap(),
                )
                .output()
                .unwrap(),
        );
        // A connected Unix stream with the peer already closed produces EPIPE
        // deterministically, without racing a second process reading a pipe.
        let (writer, reader) = UnixStream::pair().unwrap();
        drop(reader);
        check(command().stdout(OwnedFd::from(writer)).output().unwrap());
    }
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn ux24_machine_output_and_decode_pipeline() {
    let dir = tmpdir("ux_pipeline");
    let (corpus, model) = train_fixture(&dir, "260");
    let m = model.to_str().unwrap();
    let report = run_json(
        bbpe()
            .args(["inspect", m, "--validate-only", "--json"])
            .output()
            .unwrap(),
    );
    assert_eq!(report["valid"], true);
    assert_eq!(report["ordinary_vocab_size"], 260);
    assert_eq!(report["target_vocab_size"], 260);
    assert_eq!(report["id_span"], 260);

    let sample = dir.join("sample.txt");
    let report = run_json(
        bbpe()
            .args([
                "sample",
                "--input",
                corpus.to_str().unwrap(),
                "--train-out",
                sample.to_str().unwrap(),
                "--rate",
                "1",
                "--max-bytes",
                "1",
                "--json",
            ])
            .output()
            .unwrap(),
    );
    assert_eq!(report["total_bytes"], "ab ab hello world\n".len());
    assert_eq!(report["train_lines"], 1);
    let cut = dir.join("cut.json");
    let report = run_json(
        bbpe()
            .args([
                "cut",
                "--model",
                m,
                "--output",
                cut.to_str().unwrap(),
                "--vocab",
                "257",
                "--json",
            ])
            .output()
            .unwrap(),
    );
    assert_eq!(report["ordinary_vocab_size"], 257);
    assert_eq!(report["target_vocab_size"], 260);
    let report = run_json(
        bbpe()
            .args(["compare", "--a", m, "--b", cut.to_str().unwrap(), "--json"])
            .output()
            .unwrap(),
    );
    assert_eq!(report["merge_sequences_equal"], false);
    assert_eq!(report["first_divergence_index_base"], 0);

    let decode = |input: &[u8]| {
        let mut child = bbpe()
            .args(["decode", "--model", m, "--ids-stdin", "--raw"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        child.stdin.take().unwrap().write_all(input).unwrap();
        child.wait_with_output().unwrap()
    };
    for text in ["", "中文\n第二行", "--help", "hello\n"] {
        let encoded = bbpe()
            .args(["encode", "--model", m, "--text", text, "--json"])
            .output()
            .unwrap();
        assert!(encoded.status.success(), "{encoded:?}");
        let decoded = decode(&encoded.stdout);
        assert!(decoded.status.success(), "{decoded:?}");
        assert_eq!(decoded.stdout, text.as_bytes());
    }
    let invalid = decode(br#"{"ids":[-5]}"#);
    assert!(!invalid.status.success() && invalid.stdout.is_empty());
    let default = bbpe()
        .args(["decode", "--model", m, "--ids", "97"])
        .output()
        .unwrap();
    assert!(default.status.success());
    assert_eq!(default.stdout, b"a\n");
    let empty = bbpe()
        .args(["decode", "--model", m, "--ids", "", "--raw"])
        .output()
        .unwrap();
    assert!(empty.status.success() && empty.stdout.is_empty());
    std::fs::remove_dir_all(dir).unwrap();
}
