// src/cli/inspect.rs
//
// 模型体检与迁移（`bbpe inspect`）。模型契约工具，**与发布形态无关**。
//
// 三种模式：
//   1) bbpe inspect <model> [--allow-legacy-pattern]
//        打印出身与规格摘要，并执行 V1–V7 自洽性校验
//   2) bbpe inspect <model> --validate-only [--allow-legacy-pattern]
//        只校验，退出码 0 = 通过 / 1 = 失败（供 CI 用）
//   3) bbpe inspect --migrate <in> <out> --pattern <regex>
//        v0 → v1：补写 pre_tokenizer_pattern 与 format_version
//
// ⚠️ migrate 的 pattern **必须由用户显式指定**——猜 pattern 只是把 Q2
//    "静默 fallback" 这个错误换个地方犯，故缺 --pattern 直接报错。

use super::util::{CliResult, ensure_parent, same_path};
use super::util::{stderrln, stdoutln};
// A4：不再导入 MODEL_FORMAT —— inspect 必须显示**文件里真实声明的** format，
// 而不是这个常量，否则无论文件内容如何都会打印出 `bbpe-rs-model`。
use crate::tokenizer::{BpeState, FORMAT_VERSION, LoadOptions};

fn opt<T: std::fmt::Display>(v: &Option<T>) -> String {
    match v {
        Some(v) => v.to_string(),
        None => "未记录".to_string(),
    }
}

/// pattern 通常很长（多行 (?x) 写法），只显示单行摘要
fn brief_pattern(p: &str) -> String {
    let one_line: String = p.chars().take(80).collect();
    let collapsed = one_line.replace('\n', " ");
    if p.chars().count() > 80 {
        format!("{collapsed} …（共 {} 字符）", p.chars().count())
    } else {
        collapsed
    }
}

fn print_summary(path: &str, st: &BpeState) -> std::io::Result<()> {
    stdoutln!("== bbpe inspect（模型契约 v1） ==")?;
    stdoutln!("  文件: {path}")?;
    // A4：显示**文件里真实声明的** format / format_version，而不是常量。
    // 原实现打印的是 `MODEL_FORMAT` 常量，于是无论文件是否声明 format，
    // 输出都是 `bbpe-rs-model` —— v0 旧模型被展示成"格式正确"，
    // 契约诊断工具在契约字段上误报，比不诊断更糟。
    match (&st.format, &st.format_version) {
        (Some(f), Some(v)) => {
            stdoutln!("  format: {f} | format_version: {v}（本程序支持 {FORMAT_VERSION}）")?
        }
        (Some(f), None) => stdoutln!(
            "  format: {f} | format_version: **缺失**（v1 起两者必须同时存在 —— 半新半旧，疑为损坏或手工编辑）"
        )?,
        (None, Some(v)) => stdoutln!(
            "  format: **缺失** | format_version: {v}（v1 起两者必须同时存在 —— 半新半旧，疑为损坏或手工编辑）"
        )?,
        (None, None) => stdoutln!(
            "  format: **缺失** | format_version: **缺失**（v0 旧格式，建议用 --migrate 迁移）"
        )?,
    }
    stdoutln!(
        "  普通词表 {} 项 | 实际词表 {} 项 | merges {} | special tokens {} | ID 跨度 {} 行",
        st.ordinary_vocab_size(),
        st.vocab_size(),
        st.actual_merges(),
        st.special_token_count(),
        st.id_span(),
    )?;
    stdoutln!(
        "  pre_tokenizer_pattern: {}",
        brief_pattern(&st.pre_tokenizer_pattern)
    )?;

    let mut specials: Vec<_> = st.special_tokens.iter().collect();
    specials.sort_by_key(|(_, id)| **id);
    if specials.is_empty() {
        stdoutln!("  special tokens: 无")?;
    } else {
        stdoutln!("  special tokens: {} 个", specials.len())?;
        for (text, id) in specials.iter().take(16) {
            stdoutln!("      {id} -> {text}")?;
        }
        if specials.len() > 16 {
            stdoutln!("      …（其余 {} 个略）", specials.len() - 16)?;
        }
    }

    stdoutln!("  meta:")?;
    match &st.meta {
        None => stdoutln!("      （无 meta 块，可能是 --no-meta 产出或 v0 旧模型）")?,
        Some(m) => {
            stdoutln!("      created_at:      {}", opt(&m.created_at))?;
            stdoutln!("      bbpe_rs_version: {}", opt(&m.bbpe_rs_version))?;
            stdoutln!("      git_commit:      {}", opt(&m.git_commit))?;
            // A5：profile 是 §7.1 的正式字段，此前 Python 绑定会写、CLI 不写、
            // 且 inspect 从不展示 ⟹ 三方不齐使该字段事实上没有契约价值。
            stdoutln!("      profile:         {}", opt(&m.profile))?;
            match &m.corpus {
                Some(c) => stdoutln!(
                    "      corpus:          reader={} lines={} bytes={} skipped={} replacement={}",
                    c.reader,
                    c.total_lines,
                    c.total_bytes,
                    c.skipped_lines,
                    c.replacement_chars
                )?,
                None => stdoutln!("      corpus:          未记录")?,
            }
            match &m.sampling {
                Some(s) => stdoutln!(
                    "      sampling:        rate={} seed={} heldout_rate={} heldout_seed={}（采样训练）",
                    s.rate,
                    s.seed,
                    s.heldout_rate,
                    s.heldout_seed
                )?,
                None => stdoutln!("      sampling:        未记录（全量训练，未采样）")?,
            }
            match &m.train {
                // m6：截断产出的模型必须显示"从哪个规模来、现在实际多大"，
                // 否则只看 vocab_size 会误判模型规模。
                Some(t) => stdoutln!(
                    "      train:           vocab_size={} min_frequency={} actual_merges={} end_reason={} max_chunk_bytes={}{}",
                    t.vocab_size,
                    t.min_frequency,
                    t.actual_merges,
                    t.end_reason,
                    t.max_chunk_bytes,
                    match t.truncated_from {
                        Some(src) =>
                            format!(" [截断自 vocab_size={src}，实际规模以 actual_merges 为准]"),
                        None => String::new(),
                    }
                )?,
                None => stdoutln!("      train:           未记录")?,
            }
            match &m.eval {
                Some(e) => stdoutln!(
                    "      eval:            held_out_bytes={} fertility_at_k={} 档",
                    opt(&e.held_out_bytes),
                    e.fertility_at_k.as_ref().map(|m| m.len()).unwrap_or(0)
                )?,
                None => stdoutln!("      eval:            未记录")?,
            }
        }
    }
    Ok(())
}

pub fn run(args: Vec<String>) -> CliResult {
    if super::util::check_args("inspect", &args)? {
        return Ok(());
    }
    let mut model = String::new();
    let mut migration = None;
    let mut pattern: Option<String> = None;
    let mut validate_only = false;
    let mut allow_legacy = false;
    let mut json = false;

    let mut it = args.into_iter();
    while let Some(k) = it.next() {
        match k.as_str() {
            "--migrate" => {
                migration = Some((
                    it.next().ok_or("--migrate 需要 <in>")?,
                    it.next().ok_or("--migrate 需要 <out>")?,
                ));
            }
            "--pattern" => pattern = Some(it.next().ok_or("--pattern 需要参数")?),
            "--validate-only" => validate_only = true,
            "--allow-legacy-pattern" => allow_legacy = true,
            "--json" => json = true,
            other if other.starts_with('-') => return Err(format!("未知参数: {other}").into()),
            other => model = other.to_string(),
        }
    }

    // ================= 模式 3：迁移 =================
    if let Some((mig_in, mig_out)) = migration {
        if !model.is_empty() || validate_only || allow_legacy || json {
            return Err(
                "--migrate 与普通检查互斥；用法: bbpe inspect --migrate IN OUT --pattern REGEX"
                    .into(),
            );
        }
        let pat = pattern
            .ok_or("migrate 必须显式提供 --pattern <训练时使用的正则>：旧模型没有记录它，猜不得")?;
        if pat.is_empty() {
            return Err("migrate 的 --pattern 不能为空：空正则无法覆盖任何非空输入".into());
        }

        // 迁移对象本身就是"待修的模型"⟹ 加载时关闭校验，修完再校验并报告
        let mut st = BpeState::load_with_options(
            &mig_in,
            LoadOptions {
                allow_legacy: true,
                validate: false,
            },
        )?;
        if same_path(&mig_in, &mig_out) {
            return Err("migrate 输入与输出不能是同一路径或硬链接；禁止原地迁移".into());
        }
        super::util::validate_output_paths(&[("--migrate OUT", &mig_out)])?;
        st.pre_tokenizer_pattern = pat.clone();
        if let Err(e) = st.validate() {
            return Err(format!("迁移后校验失败，未写出目标文件: {e}").into());
        }
        ensure_parent(&mig_out)?;
        st.save(&mig_out)?;

        stdoutln!("== bbpe inspect --migrate（v0 → v1） ==")?;
        stdoutln!(
            "  输入: {mig_in}（原 format_version={}）",
            opt(&st.format_version)
        )?;
        stdoutln!("  输出: {mig_out}（format_version={FORMAT_VERSION}）")?;
        stdoutln!("  写入 pre_tokenizer_pattern: {}", brief_pattern(&pat))?;
        stdoutln!("  meta: 原样保留（若有）")?;
        stdoutln!("  迁移后 V1–V7 自洽性校验通过")?;
        return Ok(());
    }

    // ================= 模式 1 / 2：查看 / 校验 =================
    if pattern.is_some() {
        return Err(
            "--pattern 仅用于 --migrate；用法: bbpe inspect --migrate IN OUT --pattern REGEX"
                .into(),
        );
    }
    if model.is_empty() {
        return Err(
            "用法: bbpe inspect <model> [--validate-only] [--allow-legacy-pattern]\n      \
             bbpe inspect --migrate <in> <out> --pattern <regex>"
                .into(),
        );
    }

    // 诊断工具：即便模型缺 pre_tokenizer_pattern（v0）也先给出摘要（规模/出身），
    // 再报告契约违规并 exit 1 —— 用户应能先"看见"模型再决定怎么处置
    let mut missing_pattern = false;
    let st = if allow_legacy {
        BpeState::load_with_options(
            &model,
            LoadOptions {
                allow_legacy: true,
                validate: false,
            },
        )?
    } else {
        match BpeState::load_with_options(
            &model,
            LoadOptions {
                allow_legacy: false,
                validate: false,
            },
        ) {
            Ok(st) => st,
            Err(crate::BbpeError::MissingPreTokenizerPattern) => {
                missing_pattern = true;
                let msg = "⚠️  模型缺少 pre_tokenizer_pattern（v0 旧格式）：以下信息以 DEFAULT_PATTERN 回退展示，仅供诊断";
                if json {
                    stderrln!("{msg}")?;
                } else {
                    stdoutln!("{msg}")?;
                }
                BpeState::load_with_options(
                    &model,
                    LoadOptions {
                        allow_legacy: true,
                        validate: false,
                    },
                )?
            }
            Err(e) => return Err(e.into()),
        }
    };

    let validation = st.validate();
    let validation_error = if missing_pattern {
        Some("缺少 pre_tokenizer_pattern（v0 旧格式）；用 --migrate 迁移或加 --allow-legacy-pattern 显式回退".to_owned())
    } else {
        validation.err().map(|e| e.to_string())
    };
    if json {
        let value = serde_json::json!({
            "model": model,
            "valid": validation_error.is_none(),
            "validation_error": validation_error,
            "format": st.format,
            "format_version": st.format_version,
            "pre_tokenizer_pattern": st.pre_tokenizer_pattern,
            "max_chunk_bytes": st.max_chunk_bytes,
            "legacy_pattern_fallback": st.legacy_pattern_fallback,
            "ordinary_vocab_size": st.ordinary_vocab_size(),
            "vocab_size": st.vocab_size(),
            "special_token_count": st.special_token_count(),
            "actual_merges": st.actual_merges(),
            "id_span": st.id_span(),
            "target_vocab_size": st.target_vocab_size(),
            "meta": st.meta,
        });
        super::util::write_json(&value)?;
    } else {
        if !validate_only {
            print_summary(&model, &st)?;
        }
        if validation_error.is_none() {
            if validate_only {
                stdoutln!("✅ {model}: V1–V7 自洽性校验通过")?;
            } else {
                stdoutln!("  ✅ V1–V7 自洽性校验通过")?;
            }
        }
    }
    if let Some(error) = validation_error {
        return Err(format!("{model}: {error}").into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn migration_rejects_alias_and_preserves_invalid_destination() {
        let dir = super::super::util::temp_path("inspect_migration", "");
        std::fs::create_dir(&dir).unwrap();
        let source = dir.join("legacy.json");
        let target = dir.join("existing.json");
        let vocab: std::collections::BTreeMap<String, Vec<u8>> = (0u16..256)
            .map(|id| (id.to_string(), vec![id as u8]))
            .collect();
        let model = serde_json::json!({"vocab": vocab, "merges": {}, "added_tokens": {}});
        std::fs::write(&source, serde_json::to_vec(&model).unwrap()).unwrap();
        std::fs::write(&target, b"preserve me").unwrap();
        let args = |output: &std::path::Path, pattern: &str| {
            vec![
                "--migrate".into(),
                source.to_str().unwrap().into(),
                output.to_str().unwrap().into(),
                "--pattern".into(),
                pattern.into(),
            ]
        };
        for pattern in ["", "["] {
            let error = run(args(&target, pattern)).unwrap_err().to_string();
            if pattern.is_empty() {
                assert!(error.contains("--pattern 不能为空"), "{error}");
            }
            assert_eq!(std::fs::read(&target).unwrap(), b"preserve me");
        }
        assert!(run(args(&source, "(?s).+")).is_err());
        #[cfg(unix)]
        {
            let alias = dir.join("hardlink.json");
            std::fs::hard_link(&source, &alias).unwrap();
            assert!(run(args(&alias, "(?s).+")).is_err());
        }
        run(args(&target, "(?s).+")).unwrap();
        BpeState::load(target.to_str().unwrap()).unwrap();

        // Older versions could write a v1 file with an explicitly empty pattern.
        let mut old_v1: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&target).unwrap()).unwrap();
        old_v1["pre_tokenizer_pattern"] = "".into();
        let original = serde_json::to_vec(&old_v1).unwrap();
        std::fs::write(&source, &original).unwrap();
        let error = run(vec![
            source.to_str().unwrap().into(),
            "--validate-only".into(),
            "--allow-legacy-pattern".into(),
        ])
        .unwrap_err()
        .to_string();
        assert!(
            error.contains("V4") && error.contains("--migrate"),
            "{error}"
        );
        run(args(&target, "(?s).+")).unwrap();
        let repaired = BpeState::load(target.to_str().unwrap()).unwrap();
        assert_eq!(repaired.pre_tokenizer_pattern, "(?s).+");
        assert_eq!(std::fs::read(&source).unwrap(), original);
        std::fs::remove_dir_all(dir).unwrap();
    }
}
