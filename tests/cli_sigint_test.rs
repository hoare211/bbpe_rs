//! R6-1：CLI 的 SIGINT 优雅取消。
//!
//! 原生二进制默认 SIGINT 直接终止进程，`TempFileGuard::drop` 不会运行。
//! 注册 handler 后信号变成 `CancelToken`，core 检查点返回 `Err(Cancelled)`，
//! CLI 正常展开栈：进度条 abandon、临时文件由 RAII 清理、原始语料不动。
//!
//! 用 `CARGO_BIN_EXE_bbpe` 让 Cargo 自动构建被测二进制；用系统的 `kill`
//! 命令发信号，避免为此引入 libc/nix 直接依赖。

use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime};

static SEQ: AtomicU64 = AtomicU64::new(0);

#[cfg(unix)]
#[test]
fn fur24_human_output_returns_io_errors_without_panicking() {
    use std::os::fd::OwnedFd;
    use std::os::unix::net::UnixStream;

    let dir = tmp_dir();
    let model = dir.join("model.json");
    let corpus = dir.join("corpus.txt");
    let output = dir.join("trained.json");
    fs::write(&corpus, "ab ab hello world\n".repeat(8)).unwrap();
    let vocab: std::collections::BTreeMap<String, Vec<u8>> = (0u16..256)
        .map(|id| (id.to_string(), vec![id as u8]))
        .collect();
    let model_data = serde_json::json!({
        "vocab": vocab, "merges": {}, "pre_tokenizer_pattern": "(?s).+"
    });
    fs::write(&model, serde_json::to_vec(&model_data).unwrap()).unwrap();
    let model_arg = model.to_str().unwrap();
    let cases: &[&[&str]] = &[
        &["encode", "--model", model_arg, "--text", "abc"],
        &["inspect", model_arg, "--validate-only"],
        &[
            "train",
            "--input",
            corpus.to_str().unwrap(),
            "--format",
            "text",
            "--vocab",
            "260",
            "--output",
            output.to_str().unwrap(),
        ],
    ];
    for &args in cases {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_bbpe"));
        cmd.args(args);
        let check = |out: std::process::Output| {
            let stderr = String::from_utf8_lossy(&out.stderr);
            assert_eq!(out.status.code(), Some(1), "{args:?}: {stderr}");
            assert!(
                stderr.contains("写入 stdout 失败") && !stderr.contains("panicked"),
                "{stderr}"
            );
        };
        #[cfg(target_os = "linux")]
        check(
            cmd.stdout(fs::File::options().write(true).open("/dev/full").unwrap())
                .output()
                .unwrap(),
        );
        // Closing the peer before launching the child makes the broken pipe deterministic.
        let (writer, peer) = UnixStream::pair().unwrap();
        drop(peer);
        check(cmd.stdout(OwnedFd::from(writer)).output().unwrap());
    }
    assert!(!output.exists());

    let (writer, peer) = UnixStream::pair().unwrap();
    drop(peer);
    let out = Command::new(env!("CARGO_BIN_EXE_bbpe"))
        .args(["decode", "--model", model_arg, "--ids", "97"])
        .stderr(OwnedFd::from(writer))
        .output()
        .unwrap();
    // Both the statistics and final error diagnostics target the broken stderr.
    assert_eq!(out.status.code(), Some(1));
    assert!(out.stdout.is_empty());
    fs::remove_dir_all(dir).unwrap();
}

fn tmp_dir() -> PathBuf {
    let n = SEQ.fetch_add(1, Ordering::Relaxed);
    let p = std::env::temp_dir().join(format!(
        "bbpe_cli_sigint_{}_{}_{}",
        std::process::id(),
        SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .unwrap()
            .as_nanos(),
        n
    ));
    fs::create_dir_all(&p).unwrap();
    p
}

#[test]
fn sample_and_sweep_ctrl_c_clean_up_outputs() {
    for command in ["sample", "sweep"] {
        let dir = tmp_dir();
        let corpus = dir.join("corpus.txt");
        let model = dir.join("model.json");
        fs::write(
            &corpus,
            "a quick brown fox jumps over the lazy dog\n".repeat(200),
        )
        .unwrap();
        if command == "sweep" {
            let trained = Command::new(env!("CARGO_BIN_EXE_bbpe"))
                .args([
                    "train",
                    "--input",
                    corpus.to_str().unwrap(),
                    "--format",
                    "text",
                    "--vocab",
                    "270",
                    "--output",
                    model.to_str().unwrap(),
                ])
                .output()
                .unwrap();
            assert!(
                trained.status.success(),
                "{}",
                String::from_utf8_lossy(&trained.stderr)
            );
        }
        let mut f = std::io::BufWriter::new(fs::File::create(&corpus).unwrap());
        for i in 0..800_000 {
            writeln!(
                f,
                "sample sweep cancellation text line {i} abcdefghijklmnopqrstuvwxyz"
            )
            .unwrap();
        }
        drop(f);
        let train = dir.join("sample.txt");
        let held = dir.join("held.txt");
        fs::write(&train, b"old sample").unwrap();
        fs::write(&held, b"old heldout").unwrap();
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_bbpe"));
        if command == "sample" {
            cmd.args([
                "sample",
                "--input",
                corpus.to_str().unwrap(),
                "--train-out",
                train.to_str().unwrap(),
                "--heldout-out",
                held.to_str().unwrap(),
                "--heldout-rate",
                "0.1",
            ]);
        } else {
            cmd.args([
                "sweep",
                "--model",
                model.to_str().unwrap(),
                "--held-out",
                corpus.to_str().unwrap(),
                "--format",
                "text",
                "--vocabs",
                "270",
                "--export-at",
                "260",
            ]);
        }
        let mut child = cmd
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let sweep_prefix = format!("bbpe_sweep_{}_", child.id());
        let deadline = std::time::Instant::now() + Duration::from_secs(30);
        let mut observed = Vec::new();
        while std::time::Instant::now() < deadline {
            let root = if command == "sample" {
                dir.clone()
            } else {
                std::env::temp_dir()
            };
            observed = fs::read_dir(root)
                .unwrap()
                .flatten()
                .filter(|e| {
                    let name = e.file_name().to_string_lossy().into_owned();
                    if command == "sample" {
                        name.starts_with(".bbpe.part.")
                    } else {
                        name.starts_with(&sweep_prefix)
                    }
                })
                .map(|e| e.path())
                .collect();
            if !observed.is_empty() || child.try_wait().unwrap().is_some() {
                break;
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        if observed.is_empty() {
            let _ = child.kill();
            let out = child.wait_with_output().unwrap();
            panic!(
                "{command}: 未观察到暂存文件: {}",
                String::from_utf8_lossy(&out.stderr)
            );
        }
        let started = std::time::Instant::now();
        assert!(
            Command::new("kill")
                .args(["-INT", &child.id().to_string()])
                .status()
                .unwrap()
                .success()
        );
        while child.try_wait().unwrap().is_none() {
            if started.elapsed() > Duration::from_secs(10) {
                let _ = child.kill();
                let _ = child.wait();
                panic!("{command}: 取消未及时生效");
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        let out = child.wait_with_output().unwrap();
        assert!(!out.status.success());
        assert!(
            String::from_utf8_lossy(&out.stderr).contains("取消"),
            "{command}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(
            observed.iter().all(|p| !p.exists()),
            "{command}: 暂存文件残留 {observed:?}"
        );
        assert!(
            !fs::read_dir(&dir)
                .unwrap()
                .flatten()
                .any(|e| e.file_name().to_string_lossy().starts_with(".bbpe.part."))
        );
        assert_eq!(fs::read(train).unwrap(), b"old sample");
        assert_eq!(fs::read(held).unwrap(), b"old heldout");
        assert!(!dir.join("model_260.json").exists());
        let _ = fs::remove_dir_all(dir);
    }
}

#[cfg(unix)]
#[test]
fn sweep_ctrl_c_before_last_export_commit_does_not_publish() {
    use bbpe_rs::tokenizer::{BpeState, ModelMeta};

    let dir = tmp_dir();
    let corpus = dir.join("corpus.txt");
    let model = dir.join("model.json");
    let exports = dir.join("exports");
    fs::create_dir(&exports).unwrap();
    fs::write(&corpus, "hello world\n".repeat(200)).unwrap();
    let trained = Command::new(env!("CARGO_BIN_EXE_bbpe"))
        .args([
            "train",
            "--input",
            corpus.to_str().unwrap(),
            "--format",
            "text",
            "--vocab",
            "270",
            "--output",
            model.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(trained.status.success(), "{:?}", trained);
    let mut state = BpeState::load(model.to_str().unwrap()).unwrap();
    state.meta = Some(ModelMeta {
        created_at: Some("x".repeat(16 * 1024 * 1024)),
        ..Default::default()
    });
    state.save(model.to_str().unwrap()).unwrap();
    let original = fs::read(&model).unwrap();
    let mut child = Command::new(env!("CARGO_BIN_EXE_bbpe"))
        .args([
            "sweep",
            "--model",
            model.to_str().unwrap(),
            "--held-out",
            corpus.to_str().unwrap(),
            "--format",
            "text",
            "--vocabs",
            "260",
            "--export-at",
            "260",
            "--export-dir",
            exports.to_str().unwrap(),
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let deadline = std::time::Instant::now() + Duration::from_secs(30);
    let staging = loop {
        let staging = fs::read_dir(&exports).unwrap().flatten().find(|entry| {
            entry
                .file_name()
                .to_string_lossy()
                .starts_with(".bbpe.part.")
        });
        if let Some(entry) = staging {
            break entry.path();
        }
        if child.try_wait().unwrap().is_some() || std::time::Instant::now() >= deadline {
            let _ = child.kill();
            let output = child.wait_with_output().unwrap();
            panic!("未捕获最后一次导出暂存阶段: {output:?}");
        }
        std::thread::sleep(Duration::from_millis(1));
    };
    assert!(
        Command::new("kill")
            .args(["-INT", &child.id().to_string()])
            .status()
            .unwrap()
            .success()
    );
    let deadline = std::time::Instant::now() + Duration::from_secs(30);
    while child.try_wait().unwrap().is_none() {
        if std::time::Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            panic!("导出期间取消未及时返回");
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    let output = child.wait_with_output().unwrap();
    assert!(!output.status.success(), "{output:?}");
    assert!(
        String::from_utf8_lossy(&output.stderr).contains("取消"),
        "{output:?}"
    );
    assert!(
        !String::from_utf8_lossy(&output.stdout)
            .contains(exports.join("model_260.json").to_str().unwrap())
    );
    assert!(!staging.exists());
    assert_eq!(fs::read(&model).unwrap(), original);
    let exported = exports.join("model_260.json");
    assert!(!exported.exists());
    assert!(String::from_utf8_lossy(&output.stderr).contains("已提交 0/1"));
    fs::remove_dir_all(dir).unwrap();
}

fn sample_temp_files() -> std::collections::HashSet<PathBuf> {
    let mut out = std::collections::HashSet::new();
    let Ok(entries) = fs::read_dir(std::env::temp_dir()) else {
        return out;
    };
    for e in entries.flatten() {
        let name = e.file_name().to_string_lossy().into_owned();
        if name.starts_with("bbpe_train_sample_") {
            out.insert(e.path());
        }
    }
    out
}

#[test]
fn cli_ctrl_c_cancels_during_sampling() {
    let dir = tmp_dir();
    let corpus = dir.join("corpus.txt");
    let model = dir.join("model.json");
    {
        let mut f = fs::File::create(&corpus).unwrap();
        for i in 0..800_000 {
            writeln!(
                f,
                "中文分词训练样本 序号{i} abcdef0123456789 语言文字处理 字节级BPE"
            )
            .unwrap();
        }
    }

    let before = sample_temp_files();
    let child = Command::new(env!("CARGO_BIN_EXE_bbpe"))
        .args([
            "train",
            "--input",
            corpus.to_str().unwrap(),
            "--format",
            "text",
            "--vocab",
            "2000",
            "--output",
            model.to_str().unwrap(),
            "--sample-rate",
            "0.5",
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("启动 bbpe train 失败");

    // 等采样临时文件出现 ⟹ 已进入采样预读阶段
    let deadline = std::time::Instant::now() + Duration::from_secs(30);
    let mut appeared = false;
    while std::time::Instant::now() < deadline {
        if !sample_temp_files().is_subset(&before) {
            appeared = true;
            break;
        }
        std::thread::sleep(Duration::from_millis(2));
    }
    assert!(appeared, "未观察到采样临时文件，无法定位采样阶段");

    let t0 = std::time::Instant::now();
    let status = Command::new("kill")
        .args(["-INT", &child.id().to_string()])
        .status()
        .expect("无法发送 SIGINT");
    assert!(status.success(), "kill -INT 失败");

    let out = child.wait_with_output().expect("等待子进程失败");
    let combined = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(!out.status.success(), "取消后应非零退出：{combined}");
    assert!(
        combined.contains("Ctrl+C") || combined.contains("取消"),
        "缺少取消信息：{combined}"
    );
    assert!(!model.exists(), "取消后不能产出模型");
    assert!(Path::new(&corpus).exists(), "原始语料不得被删除");
    assert!(
        t0.elapsed() < Duration::from_secs(10),
        "采样阶段取消未及时生效"
    );

    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    while std::time::Instant::now() < deadline {
        if sample_temp_files().is_subset(&before) {
            break;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    assert!(
        sample_temp_files().is_subset(&before),
        "临时采样文件残留：{:?}",
        sample_temp_files().difference(&before).collect::<Vec<_>>()
    );

    let _ = fs::remove_dir_all(dir);
}

#[test]
fn cli_ctrl_c_leaves_no_partial_model() {
    let dir = tmp_dir();
    let corpus = dir.join("corpus.txt");
    let model = dir.join("model.json");

    // 每行唯一，避免词表过小导致训练瞬间结束；总量约 40MB，训练足以持续数秒
    {
        let mut f = fs::File::create(&corpus).unwrap();
        for i in 0..500_000 {
            writeln!(
                f,
                "中文分词训练样本 序号{i} abcdef0123456789 语言文字处理 字节级BPE"
            )
            .unwrap();
        }
    }

    let bin = env!("CARGO_BIN_EXE_bbpe");
    let child = Command::new(bin)
        .args([
            "train",
            "--input",
            corpus.to_str().unwrap(),
            "--format",
            "text",
            "--vocab",
            "2000",
            "--output",
            model.to_str().unwrap(),
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("启动 bbpe train 失败");

    // 等训练真正进入 Rust 主循环
    std::thread::sleep(Duration::from_secs(2));
    let status = Command::new("kill")
        .args(["-INT", &child.id().to_string()])
        .status()
        .expect("无法发送 SIGINT");
    assert!(status.success(), "kill -INT 失败");

    let out = child.wait_with_output().expect("等待子进程失败");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    let combined = format!("{stdout}{stderr}");

    assert!(
        !out.status.success(),
        "取消后 CLI 应以非零码退出；输出：{combined}"
    );
    assert!(
        combined.contains("Ctrl+C") || combined.contains("取消"),
        "缺少明确的取消信息：{combined}"
    );
    assert!(
        !model.exists(),
        "取消后不能产出半截模型（train_inner 不得写 meta/save）"
    );
    assert!(
        Path::new(&corpus).exists(),
        "R4-1 铁律：取消/失败分支绝不能删除原始语料"
    );

    let _ = fs::remove_dir_all(dir);
}

/// D02：`--sample-out` / `--heldout-out` 在提交前（采样阶段取消）不得改动目标。
///
/// 这两条是用户可见产物：此前的 CLI 直接 `File::create` 写最终路径，取消会留下
/// 半截样本。现在先写同目录独占暂存，训练成功后才 rename 提交。
#[test]
fn cli_ctrl_c_during_sampling_leaves_explicit_outputs_untouched() {
    let dir = tmp_dir();
    let corpus = dir.join("corpus.txt");
    let sample_out = dir.join("sample.jsonl");
    let heldout_out = dir.join("heldout.jsonl");
    let model = dir.join("model.json");
    fs::write(&sample_out, b"old sample").unwrap();
    fs::write(&heldout_out, b"old heldout").unwrap();

    {
        let mut f = fs::File::create(&corpus).unwrap();
        for i in 0..800_000 {
            writeln!(
                f,
                "中文分词训练样本 序号{i} abcdef0123456789 语言文字处理 字节级BPE"
            )
            .unwrap();
        }
    }

    let child = Command::new(env!("CARGO_BIN_EXE_bbpe"))
        .args([
            "train",
            "--input",
            corpus.to_str().unwrap(),
            "--format",
            "text",
            "--vocab",
            "2000",
            "--output",
            model.to_str().unwrap(),
            "--sample-rate",
            "0.5",
            "--sample-out",
            sample_out.to_str().unwrap(),
            "--heldout-rate",
            "0.01",
            "--heldout-out",
            heldout_out.to_str().unwrap(),
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("启动 bbpe train 失败");

    // 暂存文件出现在目标目录 ⟹ 已进入采样阶段（此时目标文件必须仍是旧内容）
    let deadline = std::time::Instant::now() + Duration::from_secs(30);
    let mut appeared = false;
    while std::time::Instant::now() < deadline {
        let staged = fs::read_dir(&dir)
            .unwrap()
            .flatten()
            .any(|e| e.file_name().to_string_lossy().starts_with(".bbpe.part."));
        if staged {
            appeared = true;
            break;
        }
        std::thread::sleep(Duration::from_millis(2));
    }
    assert!(appeared, "未观察到采样暂存文件，无法定位采样阶段");
    assert_eq!(fs::read(&sample_out).unwrap(), b"old sample");
    assert_eq!(fs::read(&heldout_out).unwrap(), b"old heldout");

    let status = Command::new("kill")
        .args(["-INT", &child.id().to_string()])
        .status()
        .expect("无法发送 SIGINT");
    assert!(status.success(), "kill -INT 失败");

    let out = child.wait_with_output().expect("等待子进程失败");
    let combined = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(!out.status.success(), "取消后应非零退出：{combined}");
    assert_eq!(
        fs::read(&sample_out).unwrap(),
        b"old sample",
        "取消后 --sample-out 必须逐字节不变"
    );
    assert_eq!(
        fs::read(&heldout_out).unwrap(),
        b"old heldout",
        "取消后 --heldout-out 必须逐字节不变"
    );
    assert!(!model.exists(), "取消后不能产出模型");

    // 暂存文件由 RAII 守卫清理
    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    loop {
        let leftovers: Vec<_> = fs::read_dir(&dir)
            .unwrap()
            .flatten()
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .filter(|n| n.starts_with(".bbpe.part."))
            .collect();
        if leftovers.is_empty() || std::time::Instant::now() >= deadline {
            assert!(leftovers.is_empty(), "残留暂存文件：{leftovers:?}");
            break;
        }
        std::thread::sleep(Duration::from_millis(20));
    }

    let _ = fs::remove_dir_all(dir);
}
