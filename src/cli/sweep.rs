// src/cli/sweep.rs
//
// 词表规模扫描：一次训练，评估全部候选规模 —— **用数据选 vocab_size，而不是拍脑袋**。
//
// 原理：BPE 的贪心前缀性质 ⟹ **前 k 次合并 == 普通词表 256+k 训练所得的合并序列**（严格成立）。
//       而本项目 `new_id = 256 + i` 把合并次序编码进了 id ⟹ 直接按 id 截断即得前 k 次合并的词表。
//       ⟹ 只需以 K_max 训一次，即可离线评估 K ≤ K_max 的全部取值，零额外训练成本。
//
// 单位（三支柱 · 支柱二）：`--vocabs` 与 `--export-at` 一律是**普通词表大小**（256 + K），
//       与 `train --vocab` / `cut --vocab` 完全同口径。旧的"merges 数"口径已废弃，
//       表格里 K 与普通词表**两列都打印**，不再需要心算。
//
// 产出：bytes/token（越高越好）随规模的曲线 + 边际收益，用于定位拐点；
//       `--export-at` 可直接吐出对应模型，省掉"看表 → 手算 256+K → 敲 cut"这一步。

use super::cut::cut_loaded_cancel;
use super::util::{
    CliResult, TempFileGuard, ensure_parent, human_bytes, looks_like_k, parse_num_list, same_path,
    temp_path, vocab_to_k,
};
use super::util::{stderrln, stdoutln};
use crate::BBPETokenizer;
use crate::reader::CorpusReader;
use crate::tokenizer::LoadOptions;

pub const DEFAULT_VOCABS: [usize; 8] = [
    8_448, 16_640, 33_024, 49_408, 65_792, 98_560, 131_328, 150_256,
];

pub fn run(args: Vec<String>) -> CliResult {
    if super::util::check_args("sweep", &args)? {
        return Ok(());
    }
    let mut model = String::new();
    let mut held_out = String::new();
    let mut format = String::from("jsonl");
    let mut vocabs: Vec<usize> = DEFAULT_VOCABS.to_vec();
    let mut export_at: Vec<usize> = Vec::new();
    let mut export_dir: Option<String> = None;
    let mut max_bytes: u64 = 50 << 20;
    let mut allow_legacy = false;
    let mut json = false;

    let mut it = args.into_iter();
    while let Some(k) = it.next() {
        let mut v = |flag: &str| it.next().ok_or(format!("{flag} 需要参数"));
        match k.as_str() {
            "--model" => model = v("--model")?,
            "--held-out" => held_out = v("--held-out")?,
            "--format" => format = v("--format")?,
            "--vocabs" => vocabs = parse_num_list(&v("--vocabs")?, "--vocabs")?,
            "--export-at" => export_at = parse_num_list(&v("--export-at")?, "--export-at")?,
            "--export-dir" => export_dir = Some(v("--export-dir")?),
            "--max-bytes" => {
                max_bytes = v("--max-bytes")?
                    .parse()
                    .map_err(|e| format!("--max-bytes: {e}"))?
            }
            "--allow-legacy-pattern" => allow_legacy = true,
            "--json" => json = true,
            other => return Err(format!("未知参数: {other}").into()),
        }
    }
    if model.is_empty() || held_out.is_empty() {
        return Err("必须提供 --model 与 --held-out".into());
    }
    if max_bytes == 0 {
        return Err("--max-bytes 必须 > 0（单位：解析后文本的 UTF-8 字节）".into());
    }
    let reader = match format.as_str() {
        "jsonl" => CorpusReader::JsonlStaticText {
            filepath: held_out.clone(),
        },
        "text" => CorpusReader::Text {
            filepath: held_out.clone(),
        },
        other => return Err(format!("未知 --format: {other}（支持 jsonl | text）").into()),
    };
    for &v in vocabs.iter().chain(export_at.iter()) {
        if v <= 256 {
            return Err(format!("普通词表必须 > 256（256 基础字节 + merges 数），实际 {v}").into());
        }
    }
    let dir = export_dir.unwrap_or_else(|| {
        std::path::Path::new(&model)
            .parent()
            .map(|p| p.to_string_lossy().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| ".".to_string())
    });
    let stem = std::path::Path::new(&model)
        .file_stem()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_else(|| "model".to_string());
    let output_path = |v| {
        std::path::Path::new(&dir)
            .join(format!("{stem}_{v}.json"))
            .to_string_lossy()
            .into_owned()
    };
    let mut targets: Vec<(usize, String)> = Vec::with_capacity(export_at.len());
    for &v in &export_at {
        let path = output_path(v);
        for (flag, input) in [("--model", &model), ("--held-out", &held_out)] {
            if same_path(input, &path) {
                return Err(format!(
                    "导出目标 {path:?} 与 {flag} 输入 {input:?} 指向同一个文件，拒绝覆盖输入"
                )
                .into());
            }
        }
        targets.push((v, path));
    }
    let planned: Vec<_> = targets
        .iter()
        .map(|(_, path)| ("--export-at", path.as_str()))
        .collect();
    super::util::validate_output_paths(&planned)?;
    for &v in vocabs.iter().chain(export_at.iter()) {
        if looks_like_k(v) {
            stderrln!(
                "⚠️  本命令用普通词表口径：{v} 看起来像 merges 数 K；若你指的是 K={v}，请写 {}",
                v.saturating_add(256)
            )?;
        }
    }

    let cancel = super::util::sigint_cancel_token();
    let check_cancel = || -> CliResult {
        if cancel.is_cancelled() {
            return Err("sweep 被取消（Ctrl+C）".into());
        }
        Ok(())
    };

    // 载入 K_max 模型（只需一次）
    let full = BBPETokenizer::load_with_options(
        &model,
        LoadOptions {
            allow_legacy,
            validate: true,
        },
    )?;
    let total_available = full.actual_merges();
    let mut by_k = std::collections::BTreeMap::<usize, Vec<usize>>::new();
    for &v in &vocabs {
        by_k.entry(vocab_to_k(v).min(total_available))
            .or_default()
            .push(v);
    }
    if !json {
        stdoutln!("== bbpe sweep ==")?;
        stdoutln!(
            "  模型: {model} | 可用 merges {total_available}，最大普通词表 {}，原始训练目标（含 special）{}",
            full.ordinary_vocab_size(),
            full.target_vocab_size()
                .map_or_else(|| "未记录".into(), |n| n.to_string()),
        )?;
        stdoutln!(
            "  held-out: {held_out} [{format}] | 解析文本字节预算 {}（最后一整行可越界）",
            human_bytes(max_bytes)
        )?;
        stdoutln!(
            "  按实际 merges 升序，重复或钳制到同一规模的请求只测一次；相对提升以最小实际规模为基准。"
        )?;
        stdoutln!(
            "{:>10} {:>10} {:>10} {:>10} {:>10} {:>10} {:>12} {:>12}  请求普通词表",
            "普通词表",
            "实际项数",
            "special",
            "ID 跨度",
            "K",
            "bytes/tok",
            "相对最小提升",
            "边际(每+1K)"
        )?;
    }

    // n3：临时截断模型交给 RAII 守卫 —— 原实现只在循环结束后删除，
    // 而 `st.save(...)?` / `--format` 非法等提前返回会把文件遗留在 /tmp。
    let tmp = TempFileGuard::new(temp_path("bbpe_sweep", ".json"));
    let tmp_str = tmp
        .path()
        .expect("TempFileGuard 刚创建必然有路径")
        .to_string_lossy()
        .to_string();

    let mut first_bpt = None;
    let mut previous: Option<(usize, f64)> = None;
    let mut results = Vec::new();

    for (k, requested) in by_k {
        check_cancel()?;
        let mut st = full.state().clone();
        // All requested values are > 256; cut_loaded clamps to 0 merges if needed.
        cut_loaded_cancel(&mut st, &tmp_str, requested[0], Some(&cancel))?;
        let tok = BBPETokenizer::load(&tmp_str)?;

        let mut bytes: u64 = 0;
        let mut tokens: u64 = 0;
        // R4-7：held-out 读取也走严格迭代器（IO 错误不再被当 EOF，否则
        // bytes/token 会按截断语料计算，静默失真）
        for line in reader.iter_lines_checked(None)? {
            check_cancel()?;
            let line = line?;
            bytes += line.len() as u64;
            tokens += tok
                .encode_ordinary_checked_cancel(&line, Some(&cancel))?
                .len() as u64;
            if bytes >= max_bytes {
                break;
            }
        }
        check_cancel()?;
        if bytes == 0 || tokens == 0 {
            return Err("held-out 必须包含可严格编码的非空文本".into());
        }
        let bpt = bytes as f64 / tokens as f64;
        let baseline = *first_bpt.get_or_insert(bpt);
        let rel = (bpt - baseline) / baseline * 100.0;
        let marginal = previous.map(|(prev_k, prev_bpt)| {
            (bpt - prev_bpt) / prev_bpt * 100.0 / ((k - prev_k) as f64 / 1000.0)
        });
        if json {
            results.push(serde_json::json!({
                "requested_vocab_sizes": requested,
                "ordinary_vocab_size": st.ordinary_vocab_size(),
                "vocab_size": st.vocab_size(),
                "actual_merges": k,
                "special_token_count": st.special_token_count(),
                "id_span": st.id_span(),
                "target_vocab_size": st.target_vocab_size(),
                "bytes": bytes,
                "tokens": tokens,
                "bytes_per_token": bpt,
                "relative_improvement_pct": rel,
                "marginal_improvement_pct_per_1k_merges": marginal,
            }));
        } else {
            let marginal = marginal.map_or_else(|| "—".to_owned(), |m| format!("{m:.3}%"));
            stdoutln!(
                "{:>10} {:>10} {:>10} {:>10} {k:>10} {bpt:>10.4} {rel:>11.2}% {marginal:>12}  {requested:?}",
                st.ordinary_vocab_size(),
                st.vocab_size(),
                st.special_token_count(),
                st.id_span(),
            )?;
        }
        previous = Some((k, bpt));
    }
    let mut exports = Vec::new();
    if !targets.is_empty() {
        let mut planned = targets.into_iter();
        export_sequence(&export_at, &cancel, |v| {
            let (_, path) = planned.next().expect("one preflighted path per request");
            ensure_parent(&path)?;
            let mut st = full.state().clone();
            let k = super::cut::cut_loaded_cancel(&mut st, &path, v, Some(&cancel))?;
            if json {
                exports.push(serde_json::json!({
                    "requested_vocab_size": v,
                    "ordinary_vocab_size": st.ordinary_vocab_size(),
                    "actual_merges": k,
                    "vocab_size": st.vocab_size(),
                    "special_token_count": st.special_token_count(),
                    "id_span": st.id_span(),
                    "target_vocab_size": st.target_vocab_size(),
                    "path": path,
                }));
                Ok(None)
            } else {
                Ok(Some(format!(
                    "  导出: 请求普通词表 {v} → 实际普通词表 {}（{k} merges），实际 {} 项、special {}、ID 跨度 {} → {path}",
                    st.ordinary_vocab_size(),
                    st.vocab_size(),
                    st.special_token_count(),
                    st.id_span()
                )))
            }
        })?;
    } else {
        check_cancel()?;
        if !json {
            stdoutln!(
                "  bytes/token 越高，同一文本所需 token 越少；边际衡量每增加 1000 merges 的相对收益。"
            )?;
            stdoutln!(
                "  加 --export-at N 可导出选定规模，或用 bbpe cut --model <模型> --vocab N --output <路径>。"
            )?;
        }
    }
    if json {
        let value = serde_json::json!({
            "model": model,
            "held_out": held_out,
            "max_bytes": max_bytes,
            "budget_unit": "parsed_text_utf8_bytes",
            "results": results,
            "exports": exports,
        });
        super::util::write_json(&value)?;
    }
    Ok(())
}

fn export_sequence(
    targets: &[usize],
    cancel: &crate::cancel::CancelToken,
    mut export: impl FnMut(usize) -> Result<Option<String>, Box<dyn std::error::Error>>,
) -> CliResult {
    for (committed, &target) in targets.iter().enumerate() {
        if cancel.is_cancelled() {
            return Err(format!(
                "sweep 被取消（Ctrl+C）；已提交 {committed}/{} 个导出文件，已提交文件保留",
                targets.len()
            )
            .into());
        }
        let summary = export(target).map_err(|error| -> Box<dyn std::error::Error> {
            format!(
                "sweep 导出停止：{error}；已提交 {committed}/{} 个导出文件，已提交文件保留",
                targets.len()
            )
            .into()
        })?;
        if let Some(summary) = summary {
            stdoutln!("{summary}").map_err(|error| {
                format!(
                    "sweep 导出停止：{error}；已提交 {}/{} 个导出文件，已提交文件保留",
                    committed + 1,
                    targets.len()
                )
            })?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cancel::{CancelReason, CancelToken};
    use crate::tokenizer::BpeState;

    #[test]
    fn export_commit_boundary_partial_and_final_cancel() {
        for total in [1, 2] {
            let dir = super::super::util::temp_path("bbpe_export_boundary", "");
            std::fs::create_dir(&dir).unwrap();
            let output = dir.join("committed.json");
            let mut state = BpeState {
                vocab: (0..256).map(|id| (id, vec![id as u8])).collect(),
                merges: Default::default(),
                merges_fast: Default::default(),
                special_tokens: Default::default(),
                pre_tokenizer_pattern: "(?s).+".to_owned(),
                max_chunk_bytes: crate::pre_tokenizer::DEFAULT_MAX_CHUNK_BYTES,
                meta: None,
                format_version: None,
                format: None,
                legacy_pattern_fallback: false,
            };
            let cancel = CancelToken::new();
            let mut committed = Vec::new();
            let result = export_sequence(&vec![260; total], &cancel, |target| {
                super::super::cut::cut_loaded_cancel(
                    &mut state,
                    output.to_str().unwrap(),
                    target,
                    Some(&cancel),
                )?;
                committed.push(target);
                cancel.cancel(CancelReason::User);
                Ok(None)
            });
            assert_eq!(committed, vec![260]);
            assert!(BpeState::load(output.to_str().unwrap()).is_ok());
            assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1);
            std::fs::remove_dir_all(dir).unwrap();
            if total == 1 {
                assert!(result.is_ok());
            } else {
                let message = result.unwrap_err().to_string();
                assert!(message.contains("取消"));
                assert!(message.contains("已提交 1/2"));
            }
        }
    }

    #[test]
    fn export_commit_boundary_preserves_io_error() {
        let cancel = CancelToken::new();
        let result = export_sequence(&[260, 261], &cancel, |_| {
            cancel.cancel(CancelReason::User);
            Err(std::io::Error::other("rename failed").into())
        });
        let message = result.unwrap_err().to_string();
        assert!(message.contains("rename failed"));
        assert!(message.contains("已提交 0/2"));
    }
}
