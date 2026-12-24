// src/cli/util.rs
//
// 命令行公共工具：单位换算、内存预算、数值解析、人类可读输出。
//
// ⚠️ **单位换算是本项目的历史坑**：sweep 曾以 merges 数 K 为单位，而 train/cut
//    以普通词表（256+K）为单位，同一份"100000"在两个工具里含义不同，文档被迫写了
//    三处警告。现统一为**普通词表**口径，且换算只允许经过本文件的 `vocab_to_k`。

use std::io::{self, Write};
use std::path::{Component, Path, PathBuf};

pub type CliResult = Result<(), Box<dyn std::error::Error>>;

// (选项名、值占位符、帮助描述)。用同一份定义检查参数次数和生成帮助。
type OptionSpec = (&'static str, &'static str, &'static str);
const LEGACY: OptionSpec = ("--allow-legacy-pattern", "", "允许旧模型回退到默认正则");
const JSON: OptionSpec = ("--json", "", "stdout 输出单个 JSON 对象");
const MODEL: OptionSpec = ("--model", "FILE", "模型文件（必填）");
const FORMAT: OptionSpec = (
    "--format",
    "FORMAT",
    "语料格式：jsonl（默认，使用 text 字段）或 text",
);
const HELD_OUT: OptionSpec = (
    "--heldout-out",
    "FILE",
    "保留 held-out 语料；需要正 --heldout-rate",
);
const HELD_SEED: OptionSpec = ("--heldout-seed", "N", "held-out 随机种子，默认 43");

fn command_spec(command: &str) -> Option<(&'static str, &'static str, &'static [OptionSpec])> {
    Some(match command {
        "train" => (
            "--input FILE [选项]",
            "bbpe train --input corpus.txt --format text --vocab 300 --output model.json",
            &[
                ("--input", "FILE", "训练语料（必填）"),
                (
                    "--output",
                    "FILE",
                    "模型输出，默认 output/vocab.json；成功后替换已有文件",
                ),
                FORMAT,
                ("--vocab", "N", "目标普通词表（256 + merges），默认 100256"),
                ("--min-frequency", "N", "合并最小频次，默认 2"),
                ("--pattern", "REGEX", "预分词正则，默认使用内置正则"),
                (
                    "--sample-rate",
                    "R",
                    "训练采样率 (0,1]；旧名 --sampling-rate",
                ),
                (
                    "--sample-seed",
                    "N",
                    "训练采样种子，默认 42；旧名 --sampling-seed",
                ),
                (
                    "--heldout-rate",
                    "R",
                    "held-out 比率 [0,1)，默认 0；正比率需输出，省略训练率时训练剩余行",
                ),
                HELD_SEED,
                HELD_OUT,
                (
                    "--sample-out",
                    "FILE",
                    "保留训练样本；需启用采样，成功后替换已有文件",
                ),
                (
                    "--max-bytes",
                    "N",
                    "需启用采样；正物理字节预算（默认不限），允许最后一整行越界",
                ),
                JSON,
            ],
        ),
        "sample" => (
            "--input FILE --train-out FILE [选项]",
            "bbpe sample --input corpus.jsonl --train-out sample.jsonl --rate 0.2",
            &[
                ("--input", "FILE", "源语料（必填）"),
                (
                    "--train-out",
                    "FILE",
                    "训练样本输出（必填）；成功后替换已有文件",
                ),
                ("--rate", "R", "训练采样率 [0,1]，默认 0.2"),
                ("--seed", "N", "训练采样种子，默认 42"),
                (
                    "--heldout-rate",
                    "R",
                    "held-out 比率 [0,1]，默认 0；正比率需输出",
                ),
                (
                    "--heldout-out",
                    "FILE",
                    "保留 held-out 语料；需要正 --heldout-rate，成功后替换已有文件",
                ),
                HELD_SEED,
                (
                    "--max-bytes",
                    "N",
                    "物理字节预算（默认不限），允许最后一整行越界；0 不读取",
                ),
                JSON,
            ],
        ),
        "sweep" => (
            "--model FILE --held-out FILE [选项]",
            "bbpe sweep --model model.json --held-out dev.txt --format text --vocabs 257,260",
            &[
                MODEL,
                ("--held-out", "FILE", "评估语料（必填）"),
                FORMAT,
                (
                    "--vocabs",
                    "N,...",
                    "候选普通词表；默认 8448,16640,33024,49408,65792,98560,131328,150256",
                ),
                (
                    "--export-at",
                    "N,...",
                    "导出这些普通词表；不可与输入冲突，其他已有目标会被替换",
                ),
                ("--export-dir", "DIR", "导出目录，默认源模型目录"),
                (
                    "--max-bytes",
                    "N",
                    "解析后文本 UTF-8 字节预算，默认 50 MiB；允许最后一行越界，0 无效",
                ),
                LEGACY,
                JSON,
            ],
        ),
        "cut" => (
            "--model FILE --output FILE --vocab N [选项]",
            "bbpe cut --model model.json --output small.json --vocab 257",
            &[
                MODEL,
                (
                    "--output",
                    "FILE",
                    "输出模型（必填）；不得与源模型同文件，其他已有目标会被替换",
                ),
                (
                    "--vocab",
                    "N",
                    "目标普通词表（256 + merges，必填）；不足时按源模型最大规模导出",
                ),
                LEGACY,
                JSON,
            ],
        ),
        "inspect" => (
            "MODEL [--validate-only] [--allow-legacy-pattern] [--json]\n      bbpe inspect --migrate IN OUT --pattern REGEX",
            "bbpe inspect model.json --validate-only",
            &[
                ("--validate-only", "", "只校验，0 为通过，1 为失败"),
                LEGACY,
                JSON,
                (
                    "--migrate",
                    "IN OUT",
                    "迁移旧模型或修复空 pattern，与检查选项互斥；成功后替换非输入目标",
                ),
                (
                    "--pattern",
                    "REGEX",
                    "仅迁移时必填，提供模型训练时使用的非空正则",
                ),
            ],
        ),
        "compare" => (
            "--a MODEL --b MODEL [选项]",
            "bbpe compare --a model.json --b small.json --at 10,100",
            &[
                ("--a", "MODEL", "模型 A（必填）"),
                ("--b", "MODEL", "模型 B（必填）"),
                (
                    "--at",
                    "N,...",
                    "按合并次数（不含基础字节）比较前 N 项；默认 1000,10000,50000,100000,150000",
                ),
                LEGACY,
                JSON,
            ],
        ),
        "encode" => (
            "--model FILE (--text TEXT | --file FILE) [选项]",
            "bbpe encode --model model.json --text '你好' --json",
            &[
                MODEL,
                ("--text", "TEXT", "待编码文本，可为空"),
                ("--file", "FILE", "待编码的 UTF-8 文件"),
                (
                    "--allowed-special",
                    "LIST",
                    "逗号分隔的 special 白名单；all 放行全部",
                ),
                (
                    "--all-special",
                    "",
                    "放行全部 special；默认一律按普通文本编码",
                ),
                LEGACY,
                JSON,
            ],
        ),
        "decode" => (
            "--model FILE (--ids IDS | --ids-stdin) [--json | --raw]",
            "bbpe encode --model model.json --text '你好' --json | bbpe decode --model model.json --ids-stdin --raw",
            &[
                MODEL,
                ("--ids", "IDS", "逗号或空格分隔的整数，可为空"),
                (
                    "--ids-stdin",
                    "",
                    "从 stdin 读取含 ids 数组的 encode JSON 对象",
                ),
                ("--raw", "", "原样输出解码文本，不补行末换行（默认补换行）"),
                LEGACY,
                JSON,
            ],
        ),
        _ => return None,
    })
}

pub(super) fn is_version_flag(flag: &str) -> bool {
    matches!(flag, "-V" | "--version")
}

pub(super) fn write_version() -> io::Result<()> {
    write_stdout(concat!("bbpe ", env!("CARGO_PKG_VERSION")).as_bytes(), true)
}

pub(super) fn command_help(command: &str) -> Option<String> {
    use std::fmt::Write as _;
    let (usage, example, options) = command_spec(command)?;
    let mut text = format!("用法: bbpe {command} {usage}\n\n选项:\n");
    for (flag, values, description) in options {
        writeln!(&mut text, "  {flag} {values}\t{description}").unwrap();
    }
    writeln!(
        &mut text,
        "  -h, --help\t显示此帮助\n  -V, --version\t查询程序版本\n\n示例: {example}"
    )
    .unwrap();
    Some(text)
}

fn canonical_flag<'a>(command: &str, flag: &'a str) -> &'a str {
    match (command, flag) {
        ("train", "--sampling-rate") => "--sample-rate",
        ("train", "--sampling-seed") => "--sample-seed",
        _ => flag,
    }
}

/// Check arity/duplicates before parsing values, or handle help/version.
pub(super) fn check_args(
    command: &str,
    args: &[String],
) -> Result<bool, Box<dyn std::error::Error>> {
    if matches!(args, [flag] if is_version_flag(flag)) {
        write_version()?;
        return Ok(true);
    }
    let (_, example, options) = command_spec(command).expect("known command");
    let fail = |msg: String| -> Box<dyn std::error::Error> {
        format!("{msg}\n示例: {example}\n更多用法: bbpe {command} --help").into()
    };
    let is_option = |value: &str| {
        matches!(value, "-h" | "--help")
            || is_version_flag(value)
            || options
                .iter()
                .any(|(flag, _, _)| *flag == canonical_flag(command, value))
    };
    let mut it = args.iter().map(String::as_str);
    let mut seen = std::collections::HashMap::new();
    let mut positional = false;
    while let Some(flag) = it.next() {
        if matches!(flag, "-h" | "--help") {
            write_stdout(command_help(command).unwrap().as_bytes(), false)?;
            return Ok(true);
        }
        if command == "inspect" && !flag.starts_with('-') {
            if flag.is_empty() {
                return Err(fail("模型文件路径不能为空".into()));
            }
            if positional {
                return Err(fail(format!("多余位置参数 {flag:?}；只接受一个模型文件")));
            }
            positional = true;
            continue;
        }
        let canonical = canonical_flag(command, flag);
        let (_, values, _) = options
            .iter()
            .find(|(f, _, _)| *f == canonical)
            .ok_or_else(|| fail(format!("未知参数: {flag}")))?;
        if let Some(previous) = seen.insert(canonical, flag) {
            return Err(fail(format!(
                "参数 {flag} 重复（已指定 {previous}）；单值参数只能指定一次"
            )));
        }
        for value_name in values.split_whitespace() {
            let value = it
                .next()
                .ok_or_else(|| fail(format!("{flag} 需要参数 {value_name}")))?;
            // Paths and numbers must not swallow options. Free text and
            // regexes still accept literal option spellings (`--text --help`).
            let path = matches!(value_name, "FILE" | "DIR" | "MODEL" | "IN" | "OUT");
            let number = matches!(value_name, "N" | "R" | "N,..." | "IDS");
            if (path || number && value_name != "IDS") && value.is_empty() {
                return Err(fail(format!("{flag} 缺少参数 {value_name}；值不能为空")));
            }
            if (path || number || value_name == "FORMAT") && is_option(value) {
                let literal = if path {
                    format!("；字面文件名请写 ./{value}")
                } else {
                    String::new()
                };
                return Err(fail(format!(
                    "{flag} 缺少参数 {value_name}；收到选项 {value}{literal}"
                )));
            }
        }
    }
    Ok(false)
}

/// 初始化 tracing（只生效一次）。
///
/// 此前 **整个 CLI 从未初始化 subscriber**：只有 `bench` / `run_real_data` 与
/// Python 绑定做了初始化，于是 `trainer.rs` 里的阶段耗时、进度、GC 统计等
/// `info!` 在 `bbpe train` 下全部被丢弃 —— 既看不到训练进度，也拿不到性能分解，
/// `RUST_LOG` 环境变量同样无效。
///
/// 级别取 `RUST_LOG`（默认 warn，避免刷屏），输出到 stderr 以免污染 stdout
/// 的重定向产物（如 `bbpe encode` 的 id 列表）。
pub fn init_tracing_once() {
    use std::sync::Once;
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        let raw = std::env::var("RUST_LOG")
            .unwrap_or_default()
            .to_ascii_lowercase();
        let level = if raw.contains("trace") {
            tracing::Level::TRACE
        } else if raw.contains("debug") {
            tracing::Level::DEBUG
        } else if raw.contains("info") {
            tracing::Level::INFO
        } else if raw.contains("error") {
            tracing::Level::ERROR
        } else {
            tracing::Level::WARN
        };
        let _ = tracing_subscriber::fmt()
            .with_max_level(level)
            .with_target(false)
            .with_writer(std::io::stderr)
            .try_init();
    });
}

/// R6-1：CLI 的进程级 SIGINT → 取消令牌。
///
/// 原生 Rust 二进制的 SIGINT 默认直接终止进程，`TempFileGuard::drop` 不会
/// 运行 ⟹ 采样临时文件残留、进度条卡住。注册 handler 把信号变成
/// `CancelToken`，core 检查点返回 `Err(Cancelled)`，CLI 得以正常展开栈、
/// 由 RAII 清理临时文件后再退出。
///
/// `ctrlc::set_handler` 一个进程只能装一次，故用 `OnceLock` 缓存令牌；
/// 同一进程多次调用（分发器连续执行命令）共享同一个令牌。
pub fn sigint_cancel_token() -> std::sync::Arc<crate::cancel::CancelToken> {
    use std::sync::{Arc, OnceLock};

    static TOKEN: OnceLock<Arc<crate::cancel::CancelToken>> = OnceLock::new();
    TOKEN
        .get_or_init(|| {
            let token = Arc::new(crate::cancel::CancelToken::new());
            let t = token.clone();
            if let Err(e) = ctrlc::set_handler(move || {
                t.cancel(crate::cancel::CancelReason::Signal);
            }) {
                let _ = write_text_line(
                    format_args!("警告：无法注册 SIGINT handler（Ctrl+C 将直接终止进程）: {e}"),
                    true,
                );
            }
            token
        })
        .clone()
}

/// 基础字节词表大小（byte-level BPE 的 0–255）
pub const BASE_VOCAB: usize = 256;

/// 经验内存系数：全内存精确训练的峰值 RSS ≈ `PEAK_MEM_FACTOR × 语料字节数`
pub const PEAK_MEM_FACTOR: f64 = 9.2;

/// 普通词表 → merges 数 K。**唯一**的换算入口。
pub fn vocab_to_k(vocab: usize) -> usize {
    vocab.saturating_sub(BASE_VOCAB)
}

/// merges 数 K → 普通词表
pub fn k_to_vocab(k: usize) -> usize {
    k + BASE_VOCAB
}

/// 启发式：看起来像"merges 数"的整千数字。
/// 普通词表口径下 `256 + K` 几乎不可能是整千（100256 / 150256 …），
/// 故整千值基本可以判定为用户沿用了旧的 K 口径 ⟹ 给一次提示即可。
pub fn looks_like_k(v: usize) -> bool {
    v >= 1000 && v % 1000 == 0
}

fn parse_peak_rss_bytes(status: &str) -> Option<u64> {
    let line = status.lines().find(|line| line.starts_with("VmHWM:"))?;
    let mut fields = line.split_whitespace().skip(1);
    let kib = fields.next()?.parse::<u64>().ok()?;
    (fields.next()? == "kB").then(|| kib.saturating_mul(1024))
}

/// 峰值 RSS（字节），读 /proc/self/status 的 VmHWM；不可用时返回 0。
pub fn peak_rss_bytes() -> u64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| parse_peak_rss_bytes(&s))
        .unwrap_or(0)
}

pub(super) fn bytes_to_gib(bytes: u64) -> f64 {
    bytes as f64 / (1_u64 << 30) as f64
}

/// 兼容旧的十进制 GB 读取方法；报告优先使用字节字段。
pub fn peak_rss_gb() -> f64 {
    peak_rss_bytes() as f64 / 1_000_000_000.0
}

/// 宿主机可用内存（字节），优先读取 MemAvailable，旧内核回退 MemTotal。
fn meminfo_bytes() -> Option<u64> {
    let parse_kb = |rest: &str| {
        rest.split_whitespace()
            .next()
            .and_then(|v| v.parse::<u64>().ok())
            .map(|kb| kb * 1024)
    };
    let s = std::fs::read_to_string("/proc/meminfo").ok()?;
    let mut avail: Option<u64> = None;
    let mut total: Option<u64> = None;
    for line in s.lines() {
        if let Some(rest) = line.strip_prefix("MemAvailable:") {
            avail = parse_kb(rest);
        } else if let Some(rest) = line.strip_prefix("MemTotal:") {
            total = parse_kb(rest);
        }
    }
    avail.or(total)
}

fn cgroup_available_bytes_with(mut read: impl FnMut(&str) -> Option<String>) -> Option<u64> {
    const UNLIMITED_FLOOR: u64 = 1 << 60;
    let mut available: Option<u64> = None;
    for (limit_path, usage_path) in [
        ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory.current"),
        (
            "/sys/fs/cgroup/memory/memory.limit_in_bytes",
            "/sys/fs/cgroup/memory/memory.usage_in_bytes",
        ),
    ] {
        let remaining = (|| {
            let limit = read(limit_path)?.trim().parse::<u64>().ok()?;
            // v2 的 max 无法解析为数字；v1 的无限额哨兵接近 2^63。
            if limit >= UNLIMITED_FLOOR {
                return None;
            }
            let used = read(usage_path)?.trim().parse::<u64>().ok()?;
            Some(limit.saturating_sub(used))
        })();
        if let Some(remaining) = remaining {
            available = Some(available.map_or(remaining, |old| old.min(remaining)));
        }
    }
    available
}

/// 把「宿主机读数 / cgroup 剩余额度」合成有效可用内存（纯函数）。
/// 用量缺失或无有限限额时，cgroup 读数为 None，回退宿主机读数而非总限额。
/// 容器场景必须取较小值，否则按宿主机内存判定会在 cgroup OOM 时误放行。
pub fn effective_available_bytes(meminfo: Option<u64>, cgroup: Option<u64>) -> Option<u64> {
    match (meminfo, cgroup) {
        (Some(host), Some(cgroup)) => Some(host.min(cgroup)),
        (Some(host), None) => Some(host),
        (None, Some(cgroup)) => Some(cgroup),
        (None, None) => None,
    }
}

pub fn available_ram_bytes() -> Option<u64> {
    effective_available_bytes(
        meminfo_bytes(),
        cgroup_available_bytes_with(|path| std::fs::read_to_string(path).ok()),
    )
}

/// R4-1：OOM 预检判定（**纯函数**，阈值可注入）。
///
/// 原判定内联在 `cli/train.rs` 里、依赖 `/proc/meminfo` 实测，测试内无法
/// 稳定触发“超预算”分支（总不能真把机器内存吃满）。抽出后：
/// - 调用方传入实测的 `avail_bytes`（`None` = 读不到 MemAvailable，不拦）；
/// - 单测可注入任意阈值确定性覆盖边界（含恰好相等不拦）。
///
/// 语义不变：`train_bytes × PEAK_MEM_FACTOR > avail` 即超预算。该分支的
/// 铁律是**绝不删除任何输入文件**（R4-1 P0 的教训）。
pub fn exceeds_memory_budget(train_bytes: u64, avail_bytes: Option<u64>) -> bool {
    match avail_bytes {
        Some(avail) => train_bytes as f64 * PEAK_MEM_FACTOR > avail as f64,
        None => false,
    }
}

/// 人类可读字节数
pub fn human_bytes(b: u64) -> String {
    const U: [&str; 5] = ["B", "KiB", "MiB", "GiB", "TiB"];
    let mut v = b as f64;
    let mut i = 0;
    while v >= 1024.0 && i < U.len() - 1 {
        v /= 1024.0;
        i += 1;
    }
    if i == 0 {
        format!("{b} B")
    } else {
        format!("{v:.2} {}", U[i])
    }
}

/// 输出文件自动建目录
pub fn ensure_parent(path: &str) -> std::io::Result<()> {
    if let Some(dir) = std::path::Path::new(path).parent() {
        if !dir.as_os_str().is_empty() {
            std::fs::create_dir_all(dir)?;
        }
    }
    Ok(())
}

/// 文件身份 `(dev, ino)`（Unix）。非 Unix 平台返回 `None`，退化为路径比较。
#[cfg(unix)]
fn file_identity(m: &std::fs::Metadata) -> Option<(u64, u64)> {
    use std::os::unix::fs::MetadataExt;
    Some((m.dev(), m.ino()))
}

#[cfg(not(unix))]
fn file_identity(_m: &std::fs::Metadata) -> Option<(u64, u64)> {
    None
}

/// 判断两个路径是否指向同一个文件（R4-22 + 2026-11-20 评审 R04）。
///
/// **两级判定**：
/// 1. 两个路径都已存在 ⟹ 比较文件身份 `(dev, ino)`。这一级能识别
///    **硬链接**（两个不同名字指向同一 inode）与符号链接，而路径比较完全看不出来。
///    原实现只比路径，`ln corpus.jsonl out.jsonl` 之后 `--sample-out out.jsonl`
///    仍会被放行，`File::create` 随即截断原始语料所在的 inode。
/// 2. 任一不存在（例如输出尚未创建）⟹ 退化为规范化路径比较（`canonicalize`
///    解 symlink / `..`，失败时用 `absolute`）。
///
/// 仍不覆盖的形态：输出不存在、且其父目录将在**检查之后**被换成指向输入的符号
/// 链接（TOCTOU）。本函数的定位是"拦住绝大多数误用"，不是对抗并发攻击者；
/// 落盘侧另有独占暂存 + rename 兜底。
pub fn same_path(a: &str, b: &str) -> bool {
    if let (Ok(ma), Ok(mb)) = (std::fs::metadata(a), std::fs::metadata(b)) {
        if let (Some(ia), Some(ib)) = (file_identity(&ma), file_identity(&mb)) {
            return ia == ib;
        }
    }
    path_has_prefix(
        &normalize_path(Path::new(a), |_| {}),
        &normalize_path(Path::new(b), |_| {}),
        true,
    )
}

// Resolve existing prefixes before processing `..`, so a symlinked directory
// names the same target as its real path even if the final output doesn't exist.
fn normalize_path(path: &Path, mut visit_parent: impl FnMut(&Path)) -> PathBuf {
    let absolute = std::path::absolute(path).unwrap_or_else(|_| path.to_owned());
    let mut resolved = PathBuf::new();
    let mut components = absolute.components().peekable();
    while let Some(component) = components.next() {
        match component {
            Component::ParentDir => {
                resolved.pop();
            }
            Component::CurDir => {}
            Component::Prefix(prefix) => resolved.push(prefix.as_os_str()),
            other => {
                resolved.push(other.as_os_str());
                if let Ok(canonical) = std::fs::canonicalize(&resolved) {
                    resolved = canonical;
                }
                if components.peek().is_some() {
                    visit_parent(&resolved);
                }
            }
        }
    }
    resolved
}

fn path_has_prefix(path: &Path, prefix: &Path, exact: bool) -> bool {
    let mut components = path.components();
    for part in prefix.components() {
        let Some(other) = components.next() else {
            return false;
        };
        if part != other
            && !(cfg!(windows) && part.as_os_str().eq_ignore_ascii_case(other.as_os_str()))
        {
            return false;
        }
    }
    !exact || components.next().is_none()
}

/// Preflight a batch of planned file outputs without creating directories or
/// files. Input aliases and run-time failures still belong to the caller.
pub(crate) fn validate_output_paths(outputs: &[(&str, &str)]) -> Result<(), String> {
    struct OutputPath<'a> {
        flag: &'a str,
        raw: &'a str,
        normalized: PathBuf,
        required_dirs: Vec<PathBuf>,
        identity: Option<(u64, u64)>,
    }
    let needs_directory =
        |file: &Path, dirs: &[PathBuf]| dirs.iter().any(|dir| path_has_prefix(dir, file, true));
    let mut checked: Vec<OutputPath<'_>> = Vec::with_capacity(outputs.len());
    for &(flag, raw) in outputs {
        let path = Path::new(raw);
        // Path components discard trailing separators and `.`; inspect the
        // original spelling before using them to check the file target.
        let tail = raw.rsplit(std::path::is_separator).next();
        if matches!(tail, Some("" | "." | "..")) || path.file_name().is_none() {
            return Err(format!(
                "{flag} 输出路径 {raw:?} 必须是文件，不能是目录或空路径"
            ));
        }
        if raw.contains('\0') {
            return Err(format!("{flag} 输出路径 {raw:?} 包含 NUL 字符"));
        }
        let mut blocked_parent = None;
        let mut required_dirs = Vec::new();
        let normalized = normalize_path(path, |parent| {
            // The raw path still traverses directories later removed by `..`.
            required_dirs.push(parent.to_owned());
            if blocked_parent.is_none()
                && std::fs::metadata(parent)
                    .or_else(|_| std::fs::symlink_metadata(parent))
                    .is_ok_and(|m| !m.is_dir())
            {
                blocked_parent = Some(parent.to_owned());
            }
        });
        if let Some(parent) = blocked_parent {
            return Err(format!(
                "{flag} 输出路径 {raw:?} 的父路径 {} 不是目录",
                parent.display()
            ));
        }
        let metadata = std::fs::metadata(&normalized).ok();
        if metadata.as_ref().is_some_and(|m| m.is_dir()) {
            return Err(format!("{flag} 输出路径 {raw:?} 是目录，必须指定文件"));
        }
        if needs_directory(&normalized, &required_dirs) {
            return Err(format!(
                "{flag} {raw:?} 的输出路径冲突：同一路径既是输出文件又需要用作目录"
            ));
        }
        let identity = metadata.as_ref().and_then(file_identity);
        for other in &checked {
            let OutputPath {
                flag: other_flag,
                raw: other_raw,
                normalized: other_path,
                required_dirs: other_dirs,
                identity: other_identity,
            } = other;
            if (identity.is_some() && identity == *other_identity)
                || path_has_prefix(&normalized, other_path, true)
            {
                return Err(format!(
                    "{flag} {raw:?} 与 {other_flag} {other_raw:?} 指向同一个输出文件"
                ));
            }
            if path_has_prefix(&normalized, other_path, false)
                || path_has_prefix(other_path, &normalized, false)
            {
                return Err(format!(
                    "{flag} {raw:?} 与 {other_flag} {other_raw:?} 的输出路径存在祖先关系，不能同时作为文件"
                ));
            }
            if needs_directory(&normalized, other_dirs)
                || needs_directory(other_path, &required_dirs)
            {
                return Err(format!(
                    "{flag} {raw:?} 与 {other_flag} {other_raw:?} 的输出路径冲突：其中一个输出文件需要用作目录"
                ));
            }
        }
        checked.push(OutputPath {
            flag,
            raw,
            normalized,
            required_dirs,
            identity,
        });
    }
    Ok(())
}

/// 解析逗号分隔的数值列表（`--vocabs 8448,16640` / `--at 1000,10000`）
pub fn parse_num_list<T>(s: &str, flag: &str) -> Result<Vec<T>, String>
where
    T: std::str::FromStr,
    T::Err: std::fmt::Display,
{
    let out = s
        .split(',')
        .map(|x| x.trim())
        .filter(|x| !x.is_empty())
        .map(|x| {
            x.parse::<T>()
                .map_err(|e| format!("{flag}: {e}（值 {x:?}）"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    if out.is_empty() {
        return Err(format!("{flag}: 列表为空"));
    }
    Ok(out)
}

/// 临时文件的 RAII 守卫：离开作用域时（**含 `?` 提前返回**）自动删除。
///
/// n2 / n3：`cli/train` 的临时采样语料与 `cli/sweep` 的临时截断模型，此前只在
/// **正常结束**的路径上被删除；训练失败、参数非法等任何 `?` 提前返回都会把它们
/// 遗留在 `/tmp`（采样语料在真实语料下可达 GB 级）。改为守卫后清理不再依赖
/// 人工枚举退出路径。
pub struct TempFileGuard(Option<std::path::PathBuf>);

impl TempFileGuard {
    pub fn new(p: std::path::PathBuf) -> Self {
        Self(Some(p))
    }
    /// 放弃自动删除，把路径交还给调用方（例如"保留采样语料"的场景）
    pub fn keep(mut self) -> std::path::PathBuf {
        self.0.take().expect("TempFileGuard 只能 keep 一次")
    }
    pub fn path(&self) -> Option<&std::path::PathBuf> {
        self.0.as_ref()
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        if let Some(p) = self.0.take() {
            let _ = std::fs::remove_file(p);
        }
    }
}

/// 构造本进程专属的临时文件路径（调用方负责清理）
pub fn temp_path(prefix: &str, suffix: &str) -> std::path::PathBuf {
    std::env::temp_dir().join(format!(
        "{prefix}_{}_{}{suffix}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    ))
}

fn write_output(mut writer: impl Write, bytes: &[u8], newline: bool) -> io::Result<()> {
    writer.write_all(bytes)?;
    if newline {
        writer.write_all(b"\n")?;
    }
    writer.flush()
}

pub(super) fn write_stdout(bytes: &[u8], newline: bool) -> io::Result<()> {
    write_output(io::stdout().lock(), bytes, newline)
        .map_err(|err| io::Error::new(err.kind(), format!("写入 stdout 失败：{err}")))
}

/// Write one human-readable line, including its newline, without panicking on I/O errors.
#[doc(hidden)] // Also shared by the thin executable entry points.
pub fn write_text_line(args: std::fmt::Arguments<'_>, stderr: bool) -> io::Result<()> {
    fn write_line(mut writer: impl Write, args: std::fmt::Arguments<'_>) -> io::Result<()> {
        writeln!(writer, "{args}")?;
        writer.flush()
    }

    let (stream, result) = if stderr {
        ("stderr", write_line(io::stderr().lock(), args))
    } else {
        ("stdout", write_line(io::stdout().lock(), args))
    };
    result.map_err(|err| io::Error::new(err.kind(), format!("写入 {stream} 失败：{err}")))
}

macro_rules! stdoutln {
    () => { $crate::cli::util::write_text_line(format_args!(""), false) };
    ($($arg:tt)*) => { $crate::cli::util::write_text_line(format_args!($($arg)*), false) };
}
pub(super) use stdoutln;

macro_rules! stderrln {
    ($($arg:tt)*) => { $crate::cli::util::write_text_line(format_args!($($arg)*), true) };
}
pub(super) use stderrln;

pub(super) fn write_json(value: &serde_json::Value) -> CliResult {
    write_stdout(&serde_json::to_vec(value)?, true)?;
    Ok(())
}

/// 刷新并关闭 BufWriter（把 IO 错误显式暴露出来，而不是靠 drop 静默吞掉）
pub fn flush<W: Write>(w: &mut W) -> std::io::Result<()> {
    w.flush()
}

/// 逐文件提交暂存输出（D02/D07）。
///
/// 每个文件都是「同目录独占暂存 + flush/fsync + rename」，单个文件的提交是
/// 原子的；多个文件之间**不是**联合事务：第 N 个 rename 失败时，前 N-1 个
/// 已生效。错误信息明确给出部分提交状态，剩余暂存文件由调用方的 RAII 守卫
/// 清理。恢复方式：重新运行采样，并成对重跑训练，不要把新旧采样文件混用。
///
/// 抽到 `util` 是因为 CLI 的 `train`（内建采样）与 `sample`（独立采样）都必须
/// 遵守同一提交语义；此前两处各自实现会导致边界再次分叉。
pub fn commit_staged_outputs(
    outputs: &mut Vec<(std::path::PathBuf, std::path::PathBuf)>,
) -> CliResult {
    for (idx, (target, staging)) in outputs.iter().enumerate() {
        if let Err(e) = std::fs::rename(staging, target) {
            return Err(format!(
                "提交采样输出失败（{}: {}）；已提交 {}/{} 个文件，其余暂存文件将清理。\
                 部分提交的新旧采样文件不要混用：请重新运行采样，并成对重跑训练",
                target.display(),
                e,
                idx,
                outputs.len()
            )
            .into());
        }
    }
    outputs.clear();
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stdout_writer_propagates_final_flush_error_without_adding_newline() {
        struct FlushFails(Vec<u8>);
        impl Write for FlushFails {
            fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
                self.0.write(buf)
            }

            fn flush(&mut self) -> io::Result<()> {
                Err(io::ErrorKind::BrokenPipe.into())
            }
        }

        let mut writer = FlushFails(Vec::new());
        let err = write_output(&mut writer, b"a", false).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::BrokenPipe);
        assert_eq!(writer.0, b"a");
    }

    #[test]
    fn output_directory_spelling_is_rejected_even_when_missing() {
        for target in [
            "",
            ".",
            "..",
            "not-a-directory-yet/",
            "not-a-directory-yet/.",
            "not-a-directory-yet/..",
        ] {
            let error = validate_output_paths(&[("--output", target)]).unwrap_err();
            assert!(
                error.contains("--output") && error.contains("必须是文件"),
                "{error}"
            );
        }
        #[cfg(windows)]
        assert!(validate_output_paths(&[("--output", "not-a-directory-yet\\")]).is_err());
    }

    #[test]
    fn r6_1_available_ram_fallback_four_cases() {
        // 容器场景：cgroup 限额小于宿主机读数时必须取较小值
        assert_eq!(effective_available_bytes(Some(100), Some(40)), Some(40));
        assert_eq!(effective_available_bytes(Some(100), None), Some(100));
        assert_eq!(effective_available_bytes(None, Some(40)), Some(40));
        assert_eq!(effective_available_bytes(None, None), None);
        // cgroup 比宿主宽松时仍取宿主值
        assert_eq!(effective_available_bytes(Some(30), Some(40)), Some(30));
        // 本机实际读数必须可用（三层回退至少命中一层）
        assert!(available_ram_bytes().is_some());
    }

    #[test]
    fn cgroup_remaining_memory_v1_v2() {
        let gib = 1u64 << 30;
        for (limit_path, usage_path) in [
            ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory.current"),
            (
                "/sys/fs/cgroup/memory/memory.limit_in_bytes",
                "/sys/fs/cgroup/memory/memory.usage_in_bytes",
            ),
        ] {
            for (limit, usage, expected) in [
                (
                    (8 * gib).to_string(),
                    Some((6 * gib).to_string()),
                    Some(2 * gib),
                ),
                ("8".into(), Some("8".into()), Some(0)),
                ("8".into(), Some("9".into()), Some(0)),
                ("8".into(), None, None),
                ("8".into(), Some("invalid".into()), None),
                ("max".into(), Some("1".into()), None),
                (u64::MAX.to_string(), Some("1".into()), None),
            ] {
                let remaining = cgroup_available_bytes_with(|path| {
                    if path == limit_path {
                        Some(format!("{limit}\n"))
                    } else if path == usage_path {
                        usage.clone()
                    } else {
                        None
                    }
                });
                assert_eq!(remaining, expected);
                assert_eq!(
                    effective_available_bytes(Some(64 * gib), remaining),
                    Some(expected.unwrap_or(64 * gib))
                );
                if expected == Some(2 * gib) {
                    assert_eq!(effective_available_bytes(Some(gib), remaining), Some(gib));
                    assert!(exceeds_memory_budget(gib, remaining));
                    assert!(!exceeds_memory_budget(gib, Some(64 * gib)));
                }
            }
        }
        assert_eq!(cgroup_available_bytes_with(|_| None), None);
    }

    #[test]
    fn unit_conversion_matches_train_sweep_cut() {
        assert_eq!(vocab_to_k(100_256), 100_000);
        assert_eq!(k_to_vocab(100_000), 100_256);
        // 防御：普通词表小于 256 时饱和到 0，不允许下溢把 usize 打爆
        assert_eq!(vocab_to_k(0), 0);
        assert_eq!(vocab_to_k(256), 0);
    }

    // 旧 sweep 用 merges 数（K 口径）：整千取值应被识别为"可能是旧口径"。
    #[test]
    fn round_thousands_flagged_as_legacy_k() {
        // 旧 sweep 用 merges 数，典型取值都是整千 ⟹ 应触发提示
        assert!(looks_like_k(100_000));
        assert!(looks_like_k(150_000));
        assert!(looks_like_k(8_000));
        // 普通词表口径下 256+K 几乎不可能是整千
        assert!(!looks_like_k(100_256));
        assert!(!looks_like_k(150_256));
        assert!(!looks_like_k(8_448));
    }

    #[test]
    fn numeric_list_parsing() {
        assert_eq!(
            parse_num_list::<usize>("8448, 16640,100256", "--vocabs").unwrap(),
            vec![8448, 16640, 100256]
        );
        assert!(parse_num_list::<usize>("", "--vocabs").is_err());
        assert!(parse_num_list::<usize>("100,abc", "--vocabs").is_err());
    }

    #[test]
    fn human_readable_bytes() {
        assert_eq!(human_bytes(512), "512 B");
        assert_eq!(human_bytes(1024), "1.00 KiB");
        assert_eq!(human_bytes(50 << 20), "50.00 MiB");
        assert_eq!(human_bytes(1 << 30), "1.00 GiB");
    }

    #[test]
    fn peak_rss_uses_kernel_kib_then_reports_gib() {
        let rss = parse_peak_rss_bytes("VmRSS: 10 kB\nVmHWM: 1048576 kB\n").unwrap();
        assert_eq!(rss, 1 << 30);
        assert_eq!(bytes_to_gib(rss), 1.0);
        assert_eq!(parse_peak_rss_bytes("VmHWM: 8 MB\n"), None);
    }

    // R4-1：预检判定抽为纯函数后，阈值可注入 ⟹ 边界可确定性覆盖。
    #[test]
    fn r4_1_oom_precheck_boundaries() {
        // 读不到 MemAvailable ⟹ 不拦（保持旧行为：无法估算时不误报）
        assert!(!exceeds_memory_budget(u64::MAX, None));
        // 1 GB 语料 × 9.2 ≈ 9.2 GB > 1 GB 可用 ⟹ 超预算
        assert!(exceeds_memory_budget(1 << 30, Some(1 << 30)));
        // 充裕内存 ⟹ 不拦
        assert!(!exceeds_memory_budget(1 << 20, Some(1 << 30)));
        // 阈值两侧（×9.2 ≈ 9.2 MB）：明确裕量，不依赖浮点精确相等
        // （PEAK_MEM_FACTOR=9.2 无法用 f64 精确表示，恰好相等的断言会脆）
        let train = 1_000_000u64;
        assert!(!exceeds_memory_budget(train, Some(20_000_000)));
        assert!(exceeds_memory_budget(train, Some(9_000_000)));
        // 空语料 ⟹ 永不拦
        assert!(!exceeds_memory_budget(0, Some(0)));
    }

    fn unique_dir(tag: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "bbpe_commit_{tag}_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn d02_commits_all_targets_and_clears_staging() {
        let dir = unique_dir("ok");
        let t1 = dir.join("sample.jsonl");
        let t2 = dir.join("held.jsonl");
        let s1 = dir.join(".bbpe.part.a");
        let s2 = dir.join(".bbpe.part.b");
        std::fs::write(&s1, b"one").unwrap();
        std::fs::write(&s2, b"two").unwrap();
        let mut outputs = vec![(t1.clone(), s1.clone()), (t2.clone(), s2.clone())];

        commit_staged_outputs(&mut outputs).unwrap();

        assert_eq!(std::fs::read(&t1).unwrap(), b"one");
        assert_eq!(std::fs::read(&t2).unwrap(), b"two");
        assert!(!s1.exists() && !s2.exists(), "提交后不得残留暂存文件");
        assert!(outputs.is_empty(), "成功提交后待提交列表必须清空");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn d02_partial_commit_is_reported_and_first_target_survives() {
        let dir = unique_dir("partial");
        let t1 = dir.join("sample.jsonl");
        let t2 = dir.join("blocked");
        let s1 = dir.join(".bbpe.part.a");
        let s2 = dir.join(".bbpe.part.b");
        // 目标是非空目录：rename 文件到它会失败（模拟第二个提交失败）
        std::fs::create_dir_all(&t2).unwrap();
        std::fs::write(t2.join("child"), b"x").unwrap();
        std::fs::write(&s1, b"one").unwrap();
        std::fs::write(&s2, b"two").unwrap();
        let mut outputs = vec![(t1.clone(), s1), (t2, s2.clone())];

        let err = commit_staged_outputs(&mut outputs).unwrap_err().to_string();

        assert!(err.contains("已提交 1/2"), "必须报告部分提交：{err}");
        assert!(err.contains("不要混用"), "必须给出恢复提示：{err}");
        assert_eq!(
            std::fs::read(&t1).unwrap(),
            b"one",
            "第一个文件已提交是既定边界"
        );
        assert!(s2.exists(), "失败的暂存文件留给 RAII 守卫清理");
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
