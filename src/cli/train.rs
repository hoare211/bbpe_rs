// src/cli/train.rs
//
// 统一训练入口（三支柱 · 支柱一）。**一个命令覆盖两种语料规模**：
//
//   bbpe train --input full.jsonl --vocab 100256           # 不采样 ⟹ 全量精确训练
//   bbpe train --input big.jsonl  --vocab 150256 \
//       --sample-rate 0.20 --heldout-rate 0.005 --heldout-out heldout.jsonl
//                                                          # ⟹ 流式采样 + 训练
//
// 相比旧的 `sample_corpus | train_vocab` 两步走，这里解决三个问题：
//
//   1. **出身信息是事实而非转录**：旧流程要求用户把 sample_corpus 的参数手工抄进
//      `train_vocab --sampling-rate/--seed`，抄错则模型 meta 与实际不符（G1 可追溯失效）。
//      现在采样与训练在同一进程内完成，`meta.sampling` 由程序据实写入。
//   2. **采样不再是"另一条路"**：只是多了几个参数，语料规模这个连续量不该让用户
//      在两个产品之间做选择。
//   3. **OOM 预检代替崩溃**：按 `PEAK_MEM_FACTOR` 估算峰值内存，超预算时给出
//      可直接复制的降采样命令，而不是让进程被 OOM killer 干掉。
//
// 采样语义完全复用 `sampling::sample_lines`（互斥性 / 嵌套性 / held-out 与 rate 无关
// 三条保证由 tests/track_a_test.rs 常驻守护），本文件只做编排与上报。

use super::util::{
    CliResult, PEAK_MEM_FACTOR, TempFileGuard, available_ram_bytes, bytes_to_gib,
    commit_staged_outputs, ensure_parent, exceeds_memory_budget, human_bytes, peak_rss_bytes,
    same_path, temp_path, validate_output_paths,
};
use crate::reader::{CorpusReader, CorpusStats};
use crate::sampling::SampleParams;
use crate::tokenizer::{BpeState, SamplingMeta, create_staging_file};
use crate::{BBPETrainer, TrainerConfig};
use std::fs::File;
use std::io::{BufReader, BufWriter, Write};
use std::sync::Arc;
use std::time::Instant;

struct Args {
    input: String,
    output: String,
    format: String,
    /// 普通词表大小（= 256 + merges 数），与其它工具同口径
    vocab: usize,
    min_frequency: u32,
    sample_rate: Option<f64>,
    sample_seed: u64,
    heldout_rate: f64,
    heldout_seed: u64,
    heldout_out: Option<String>,
    /// 保留采样语料（默认写临时文件并在结束后删除）
    sample_out: Option<String>,
    max_bytes: Option<u64>,
    json: bool,
    /// 自定义预分词正则（默认用 DEFAULT_PATTERN）。用于"同正则对照"实验：
    /// 传入 GPT-2 的 pattern 即可与 HuggingFace tokenizers 做逐条对齐比较。
    pattern: Option<String>,
}

impl Default for Args {
    fn default() -> Self {
        Self {
            input: String::new(),
            output: String::from("output/vocab.json"),
            format: String::from("jsonl"),
            vocab: 100_256,
            min_frequency: 2,
            sample_rate: None,
            sample_seed: 42,
            heldout_rate: 0.0,
            heldout_seed: 43,
            heldout_out: None,
            sample_out: None,
            max_bytes: None,
            json: false,
            pattern: None,
        }
    }
}

fn parse(args: Vec<String>) -> Result<Args, String> {
    let mut a = Args::default();
    let mut it = args.into_iter();
    while let Some(k) = it.next() {
        let mut v = |flag: &str| it.next().ok_or(format!("{flag} 需要参数"));
        match k.as_str() {
            "--input" => a.input = v("--input")?,
            "--output" => a.output = v("--output")?,
            "--format" => a.format = v("--format")?,
            "--pattern" => a.pattern = Some(v("--pattern")?),
            "--vocab" => a.vocab = v("--vocab")?.parse().map_err(|e| format!("--vocab: {e}"))?,
            "--min-frequency" => {
                a.min_frequency = v("--min-frequency")?
                    .parse()
                    .map_err(|e| format!("--min-frequency: {e}"))?
            }
            "--sample-rate" => {
                a.sample_rate = Some(
                    v("--sample-rate")?
                        .parse()
                        .map_err(|e| format!("--sample-rate: {e}"))?,
                )
            }
            "--sample-seed" => {
                a.sample_seed = v("--sample-seed")?
                    .parse()
                    .map_err(|e| format!("--sample-seed: {e}"))?
            }
            // 旧名兼容：v7 时代的 --sampling-rate 只写 meta、不真采样，是历史坑；
            // 现在同名参数会**真的采样**，出身信息因而才是事实（不再是人工转录）。
            "--sampling-rate" => {
                super::util::stderrln!(
                    "⚠️  --sampling-rate 已更名为 --sample-rate（且现在会真的采样）"
                )
                .map_err(|e| e.to_string())?;
                a.sample_rate = Some(
                    v("--sampling-rate")?
                        .parse()
                        .map_err(|e| format!("--sampling-rate: {e}"))?,
                )
            }
            "--sampling-seed" => {
                super::util::stderrln!("⚠️  --sampling-seed 已更名为 --sample-seed")
                    .map_err(|e| e.to_string())?;
                a.sample_seed = v("--sampling-seed")?
                    .parse()
                    .map_err(|e| format!("--sampling-seed: {e}"))?
            }
            "--heldout-rate" => {
                a.heldout_rate = v("--heldout-rate")?
                    .parse()
                    .map_err(|e| format!("--heldout-rate: {e}"))?
            }
            "--heldout-seed" => {
                a.heldout_seed = v("--heldout-seed")?
                    .parse()
                    .map_err(|e| format!("--heldout-seed: {e}"))?
            }
            "--heldout-out" => a.heldout_out = Some(v("--heldout-out")?),
            "--sample-out" => a.sample_out = Some(v("--sample-out")?),
            "--max-bytes" => {
                a.max_bytes = Some(
                    v("--max-bytes")?
                        .parse()
                        .map_err(|e| format!("--max-bytes: {e}"))?,
                )
            }
            "--json" => a.json = true,
            other => return Err(format!("未知参数: {other}")),
        }
    }
    if a.input.is_empty() {
        return Err("必须提供 --input".into());
    }
    if a.vocab <= 256 {
        return Err("--vocab 是普通词表大小（256 基础字节 + merges 数），必须 > 256".into());
    }
    if let Some(r) = a.sample_rate {
        if !(r > 0.0 && r <= 1.0) {
            return Err(format!("--sample-rate 必须在 (0,1]，实际 {r}"));
        }
    }
    if !(0.0..1.0).contains(&a.heldout_rate) {
        return Err(format!(
            "--heldout-rate 必须在 [0,1)，实际 {}（1 会耗尽全部行，无法保留训练集）",
            a.heldout_rate
        ));
    }
    if a.pattern.as_deref().is_some_and(str::is_empty) {
        return Err("--pattern 不能为空".into());
    }
    if !matches!(a.format.as_str(), "jsonl" | "text") {
        return Err(format!("未知 --format: {}（支持 jsonl | text）", a.format));
    }
    if a.max_bytes == Some(0) {
        return Err(
            "--max-bytes 必须 > 0；0 会产生空训练语料（独立 sample 命令可用 0 表示不读取）".into(),
        );
    }
    let sampling_requested = a.sample_rate.is_some() || a.heldout_rate > 0.0;
    if !sampling_requested && (a.sample_out.is_some() || a.max_bytes.is_some()) {
        return Err("--sample-out/--max-bytes 只有启用采样时有效；请提供 --sample-rate 1（或正 --heldout-rate）".into());
    }
    if a.heldout_rate > 0.0 && a.heldout_out.is_none() {
        return Err(
            "--heldout-rate > 0 时必须同时提供 --heldout-out（否则命中行会被静默丢弃）".into(),
        );
    }
    if a.heldout_rate == 0.0 && a.heldout_out.is_some() {
        return Err(
            "提供了 --heldout-out 但 --heldout-rate = 0：held-out 文件将为空，请补 --heldout-rate"
                .into(),
        );
    }
    let mut outputs = vec![("--output", a.output.as_str())];
    if let Some(path) = a.sample_out.as_deref() {
        outputs.push(("--sample-out", path));
    }
    if let Some(path) = a.heldout_out.as_deref() {
        outputs.push(("--heldout-out", path));
    }
    for &(flag, path) in &outputs {
        if same_path(&a.input, path) {
            return Err(format!(
                "--input {:?} 与 {flag} {path:?} 指向同一个文件：拒绝覆盖原始语料",
                a.input
            ));
        }
    }
    validate_output_paths(&outputs)?;
    Ok(a)
}

pub fn run(args: Vec<String>) -> CliResult {
    if super::util::check_args("train", &args)? {
        return Ok(());
    }
    super::util::init_tracing_once();
    let a = parse(args)?;
    let mut config = TrainerConfig::new(a.vocab);
    config.min_frequency = a.min_frequency;
    if let Some(pat) = &a.pattern {
        // 在任何采样/写入前编译正则；语料中特定的覆盖间隙在训练时报告。
        config.pre_tokenizer_pattern = pat.clone();
    }

    let mut trainer =
        BBPETrainer::new(config, None).map_err(|e| -> Box<dyn std::error::Error> {
            match e {
                crate::BbpeError::RegexError(_) => format!("--pattern: {e}").into(),
                _ => e.into(),
            }
        })?;
    ensure_parent(&a.output)?;
    macro_rules! progress {
        ($($arg:tt)*) => {
            super::util::write_text_line(format_args!($($arg)*), a.json)
        };
    }

    let sampling = a.sample_rate.is_some() || a.heldout_rate > 0.0;
    let rate = a.sample_rate.unwrap_or(1.0);
    let corpus_bytes = std::fs::metadata(&a.input).map(|m| m.len()).unwrap_or(0);

    progress!("== bbpe train（统一训练入口） ==")?;
    progress!(
        "  语料: {} [{}] | {}{}",
        a.input,
        a.format,
        human_bytes(corpus_bytes),
        if sampling {
            format!(" | 采样率 {:.2}%", rate * 100.0)
        } else {
            " | 全量精确训练（不采样）".to_string()
        }
    )?;
    progress!(
        "  目标普通词表 {}（= 256 基础 + {} merges）| min_frequency {}",
        a.vocab,
        a.vocab - 256,
        a.min_frequency
    )?;

    // R6-1：SIGINT 令牌提前到采样之前 —— 采样预读同样是分钟级的长任务，
    // 必须能在这一阶段就停下（sample_lines_cancel 每 4096 行检查一次）。
    let cancel = crate::cli::util::sigint_cancel_token();

    // n2：临时采样语料交给 RAII 守卫 —— 训练失败 / 参数非法 / Ctrl+C 取消
    // 等任何提前返回都会自动清理。守卫必须在**文件创建之后立即**建立：
    // 若等采样成功再建，采样中途被取消时文件已存在却无人清理
    // （R6-1 发布验收在 CLI 采样阶段踩到过这个泄漏）。
    let mut _sample_guard: Option<TempFileGuard> = None;

    // ---------- 阶段 1：采样（可选）----------
    // 采样在**物理行**层面进行（与 sample_corpus 完全一致的语义），
    // 训练仍在采样产出的文件上跑 ⟹ 与"两步走"逐字节等价，只是不必落两步命令。
    //
    // D02 发布语义：`--sample-out` / `--heldout-out` 是用户可见产物，先写同目录
    // 独占暂存文件，**采样完整成功后**再逐文件 rename 提交；采样中途取消/失败
    // 不会改动目标文件。默认临时样本仍直接写临时路径并由 RAII 守卫清理。
    // 两个输出分别提交：第二次 rename 失败时第一次已生效（部分提交边界已公开）。
    let mut staged_outputs: Vec<(std::path::PathBuf, std::path::PathBuf)> = Vec::new();
    let mut _staging_guards: Vec<TempFileGuard> = Vec::new();

    let train_corpus = if sampling {
        let target = match &a.sample_out {
            Some(p) => {
                ensure_parent(p)?;
                std::path::PathBuf::from(p)
            }
            None => temp_path("bbpe_train_sample", ".jsonl"),
        };
        let is_temp = a.sample_out.is_none();

        let fin = File::open(&a.input)?;
        let mut reader = BufReader::with_capacity(1 << 20, fin);
        let (train_file, train_read_path) = if is_temp {
            let f = File::create(&target)?;
            // 文件一旦创建就交给守卫：采样中途的取消 / IO 错误都必须清理它
            _sample_guard = Some(TempFileGuard::new(target.clone()));
            (f, target.clone())
        } else {
            let (f, staging) = create_staging_file(target.to_string_lossy().as_ref())?;
            _staging_guards.push(TempFileGuard::new(staging.clone()));
            // 采样写暂存文件；提交（rename）后训练读**目标路径**。
            // 若这里返回 staging，提交后它已不存在，训练会 ENOENT。
            let train_path = target.clone();
            staged_outputs.push((target, staging));
            (f, train_path)
        };
        let mut train_w = BufWriter::with_capacity(1 << 20, train_file);
        let mut held_w = match &a.heldout_out {
            Some(p) => {
                ensure_parent(p)?;
                let (f, staging) = create_staging_file(p)?;
                _staging_guards.push(TempFileGuard::new(staging.clone()));
                staged_outputs.push((std::path::PathBuf::from(p), staging));
                Some(BufWriter::with_capacity(1 << 20, f))
            }
            None => None,
        };

        let s = crate::sampling::sample_lines_cancel(
            &mut reader,
            &mut train_w,
            held_w.as_mut(),
            SampleParams {
                rate,
                seed: a.sample_seed,
                heldout_rate: a.heldout_rate,
                heldout_seed: a.heldout_seed,
                max_bytes: a.max_bytes.unwrap_or(u64::MAX),
            },
            Some(cancel.as_ref()),
        )
        .map_err(|e| {
            if e.kind() == std::io::ErrorKind::Interrupted {
                "采样已被 Ctrl+C 取消；暂存文件已清理，原始语料与目标文件未做任何改动".to_string()
            } else {
                e.to_string()
            }
        })?;
        // flush + fsync 把内核缓冲区落盘，再进入提交阶段。
        train_w.flush()?;
        train_w.get_ref().sync_all()?;
        drop(train_w);
        if let Some(w) = held_w.as_mut() {
            w.flush()?;
            w.get_ref().sync_all()?;
        }
        drop(held_w);

        progress!(
            "  采样: 总 {} 行 ⟹ 训练 {} 行（{}，实际率 {:.2}%，seed={}）",
            s.total_lines,
            s.train_lines,
            human_bytes(s.train_bytes),
            s.train_bytes as f64 / s.total_bytes.max(1) as f64 * 100.0,
            a.sample_seed
        )?;
        if let Some(p) = &a.heldout_out {
            progress!(
                "  held-out: {} | {} 行（{}，与训练集互斥，seed={}）",
                p,
                s.held_lines,
                human_bytes(s.held_bytes),
                a.heldout_seed
            )?;
        } else {
            progress!("  held-out: 未启用（--heldout-rate = 0）")?;
        }
        if is_temp {
            progress!("  采样语料: 临时文件（训练结束后自动删除；加 --sample-out 可保留）")?;
        }
        train_read_path.to_string_lossy().to_string()
    } else {
        a.input.clone()
    };

    // D02：采样一旦**完整成功**就提交（逐文件原子替换）。
    // 两类保证同时成立：
    //   ① 采样阶段取消/失败：目标文件逐字节不变（暂存文件被清理）；
    //   ② 采样成功后的训练失败/取消：已提交的完整样本保留 —— 用户显式要求
    //      保留的采样语料是采样阶段的产物，不应因后续阶段失败而丢失。
    let committed_paths = staged_outputs
        .iter()
        .map(|(target, _)| target.display().to_string())
        .collect::<Vec<_>>();
    commit_staged_outputs(&mut staged_outputs)?;
    let committed = if committed_paths.is_empty() {
        String::new()
    } else {
        format!("；已提交并保留采样输出: {}", committed_paths.join(", "))
    };

    // 守卫已在文件创建时绑定（见阶段 1 内），这里只需确认它活到函数结束。

    // ---------- 阶段 2：内存预检 ----------
    // 与其让 OOM killer 在半小时后干掉进程，不如在开工前把话说清楚。
    //
    // R4-1（P0）：预检失败**绝不能删除任何输入文件**。原实现在返回错误前
    // `remove_file(&train_corpus)`：不采样时 train_corpus 就是**用户原始语料**，
    // 于是"语料装不进内存"这一条错误提示的代价是原始数据被删；
    // 即使用 --sample-out 显式保留样本，也会因 is_temp=false、守卫为空同样被删。
    // 临时采样文件的清理已由 _sample_guard（RAII）负责，此处无需也不得删文件。
    let train_bytes = std::fs::metadata(&train_corpus)
        .map(|m| m.len())
        .unwrap_or(0);
    let estimate = train_bytes as f64 * PEAK_MEM_FACTOR;
    // R4-1：判定抽为纯函数（阈值可注入，单测确定性覆盖边界）；
    // 行为不变：读不到 MemAvailable 时不拦。
    let avail_opt = available_ram_bytes();
    if exceeds_memory_budget(train_bytes, avail_opt) {
        let avail = avail_opt.unwrap_or(0);
        let suggest =
            ((avail as f64 * 0.8 / PEAK_MEM_FACTOR) / corpus_bytes.max(1) as f64).clamp(0.01, 1.0);
        return Err(format!(
            "语料装不进内存：训练语料 {} × {PEAK_MEM_FACTOR} ≈ {}，可用内存约 {}。\n\
             原始输入文件**未做任何改动**；建议加降采样重跑（其余参数不变）：\n\
               bbpe train --input {} --vocab {} \\\n\
                   --sample-rate {:.3} --sample-seed {} --heldout-rate 0.005 \\\n\
                   --heldout-out heldout.jsonl{committed}",
            human_bytes(train_bytes),
            human_bytes(estimate as u64),
            human_bytes(avail),
            a.input,
            a.vocab,
            suggest,
            a.sample_seed,
        )
        .into());
    }

    // ---------- 阶段 3：训练 ----------
    let reader = match a.format.as_str() {
        "jsonl" => CorpusReader::JsonlStaticText {
            filepath: train_corpus.clone(),
        },
        "text" => CorpusReader::Text {
            filepath: train_corpus.clone(),
        },
        // n2：清理已由 _sample_guard 负责，此处无需显式删除
        other => return Err(format!("未知 --format: {other}（支持 jsonl | text）").into()),
    };

    let t0 = Instant::now();
    let stats = Arc::new(CorpusStats::default());
    // R6-1：SIGINT 变成取消令牌后，Err(Cancelled) 会正常展开调用栈，
    // _sample_guard 的 Drop 得以清理临时采样文件；原始语料始终不改动。
    // 令牌在采样阶段之前创建，这里复用同一个实例。
    match trainer.train_with_cancel(&reader, Some(stats.clone()), Some(cancel.as_ref())) {
        Ok(()) => {}
        Err(crate::error::BbpeError::Cancelled { merges_done, .. }) => {
            return Err(format!(
                "训练已被 Ctrl+C 取消（已完成 {merges_done} 次合并）；\
                 临时采样文件已清理，原始语料未做任何改动{committed}"
            )
            .into());
        }
        Err(e) if committed.is_empty() => return Err(e.into()),
        Err(e) => return Err(format!("训练失败：{e}{committed}").into()),
    }

    // 出身信息（G1）：采样参数**由程序据实写入**，不再依赖人工转录。
    // 未采样时 meta.sampling 保持缺省 ⟹ "全量训练"与"采样训练"在模型上一眼可辨。
    //
    // A5：profile 一并在此写入（此前只有 Python 绑定写、CLI 不写、inspect 不展示
    // ⟹ 三方不齐，该字段事实上没有契约价值）。CLI 与 Python 绑定都是核心剖面，
    // 故统一标 "v2"（ADR-1：剖面仅为元信息，不代表格式差异）。
    trainer.state.meta_mut().profile = Some("v2".to_string());
    if sampling {
        trainer.state.meta_mut().sampling = Some(SamplingMeta {
            rate,
            seed: a.sample_seed,
            heldout_rate: a.heldout_rate,
            heldout_seed: a.heldout_seed,
        });
    }
    trainer
        .save(&a.output)
        .map_err(|e| format!("保存模型失败：{e}{committed}"))?;
    let secs = t0.elapsed().as_secs_f64();

    let (total_lines, total_bytes, skipped_lines, replacement_chars) = stats.snapshot();
    // 回读模型：校验 save/load 往返并读取最终规模与停止原因。
    let state = BpeState::load(&a.output)
        .map_err(|e| format!("重新加载已保存模型 {:?} 失败：{e}{committed}", a.output))?;
    let actual_merges = state.actual_merges();
    let target_merges = a.vocab - 256;
    let end_reason = state
        .meta
        .as_ref()
        .and_then(|m| m.train.as_ref())
        .map(|t| t.end_reason.as_str());
    let rss = peak_rss_bytes();

    if a.json {
        let value = serde_json::json!({
            "output": a.output,
            "target_vocab_size": a.vocab,
            "ordinary_vocab_size": state.ordinary_vocab_size(),
            "vocab_size": state.vocab_size(),
            "special_token_count": state.special_token_count(),
            "actual_merges": actual_merges,
            "id_span": state.id_span(),
            "end_reason": end_reason,
            "elapsed_seconds": secs,
            "peak_rss_bytes": rss,
            "corpus": state.meta.as_ref().and_then(|m| m.corpus.as_ref()),
            "sampling": state.meta.as_ref().and_then(|m| m.sampling.as_ref()),
            "sample_out": a.sample_out,
            "heldout_out": a.heldout_out,
        });
        super::util::write_json(&value)?;
    }
    progress!(
        "  训练语料: {total_lines} 行 | {} | skipped_lines {skipped_lines} | replacement_chars {replacement_chars}",
        human_bytes(total_bytes)
    )?;
    progress!(
        "  实际普通词表 {}（含 {actual_merges} merges），目标 {}（{target_merges} merges）",
        256 + actual_merges,
        a.vocab
    )?;
    match end_reason {
        Some("vocab_size_reached") => progress!(
            "  停止原因：已达目标词表（vocab_size_reached）；如需更多合并，请提高 --vocab。"
        )?,
        Some("min_frequency_terminated") => progress!(
            "  停止原因：最优 pair 低于 min_frequency={}（min_frequency_terminated）；可降低阈值或增加样本。",
            a.min_frequency
        )?,
        Some("no_more_pairs") => progress!(
            "  停止原因：语料已无可合并 pair（no_more_pairs）；需要更多样的语料，降低阈值无效。"
        )?,
        other => {
            progress!("  未记录可识别的停止原因（{other:?}）；请用 bbpe inspect 检查 meta.train。")?
        }
    }
    progress!("  耗时 {secs:.1}s | 峰值 RSS {:.2} GiB", bytes_to_gib(rss))?;
    progress!("  模型已保存: {}", a.output)?;
    if let Some(p) = &a.heldout_out {
        progress!(
            "  下一步: bbpe sweep --model {} --held-out {} --format {} --vocabs 8448,16640,33024,65792,100256",
            a.output,
            p,
            a.format
        )?;
    }

    // n2：临时采样语料的清理交给 _sample_guard（作用域结束时自动执行）
    Ok(())
}
