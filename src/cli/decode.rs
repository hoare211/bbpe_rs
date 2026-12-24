// src/cli/decode.rs
//
// 用已训练模型把 id 序列解码回文本（`bbpe decode`）—— `bbpe encode` 的逆操作。
//
// 与 encode 合起来闭合"训练产物 → 使用"的工具链闭环（2026-10-12 评审 C2）。
// 默认只把解码文本写到 stdout（管道友好），统计信息走 stderr ⟹
// `bbpe decode --model M --ids 1,2,3 > out.txt` 得到的就是纯文本。

use super::util::stderrln;
use super::util::{CliResult, write_json, write_stdout};
use crate::tokenizer::{BBPETokenizer, LoadOptions};

pub fn run(args: Vec<String>) -> CliResult {
    if super::util::check_args("decode", &args)? {
        return Ok(());
    }
    let mut model = String::new();
    let mut ids_arg: Option<String> = None;
    let mut json = false;
    let mut raw = false;
    let mut stdin = false;
    let mut allow_legacy = false;

    let mut it = args.into_iter();
    while let Some(k) = it.next() {
        let mut v = |flag: &str| it.next().ok_or(format!("{flag} 需要参数"));
        match k.as_str() {
            "--model" => model = v("--model")?,
            "--ids" => ids_arg = Some(v("--ids")?),
            "--json" => json = true,
            "--raw" => raw = true,
            "--ids-stdin" => stdin = true,
            "--allow-legacy-pattern" => allow_legacy = true,
            other => return Err(format!("未知参数: {other}").into()),
        }
    }
    if model.is_empty() {
        return Err("必须提供 --model".into());
    }
    if json && raw {
        return Err("--raw 与 --json 互斥".into());
    }
    let ids = match (ids_arg, stdin) {
        (Some(arg), false) => arg
            .split([',', ' ', '\n', '\t'])
            .filter(|s| !s.is_empty())
            .map(|part| {
                part.parse::<i32>()
                    .map_err(|e| format!("--ids: {part:?} 不是合法整数: {e}"))
            })
            .collect::<Result<Vec<_>, _>>()?,
        (None, true) => {
            #[derive(serde::Deserialize)]
            struct Encoded {
                ids: Vec<i32>,
            }
            let encoded: Encoded = serde_json::from_reader(std::io::stdin().lock())
                .map_err(|e| format!("--ids-stdin 需要含整数 ids 数组的 JSON 对象: {e}"))?;
            encoded.ids
        }
        (Some(_), true) => return Err("--ids 与 --ids-stdin 互斥".into()),
        (None, false) => return Err("必须提供 --ids 或 --ids-stdin".into()),
    };

    let tok = BBPETokenizer::load_with_options(
        &model,
        LoadOptions {
            allow_legacy,
            validate: true,
        },
    )?;

    let text = tok.decode(&ids)?;

    if json {
        let value = serde_json::json!({ "text": text, "n_tokens": ids.len() });
        write_json(&value)?;
    } else if raw {
        write_stdout(text.as_bytes(), false)?;
    } else {
        stderrln!(
            "bbpe decode: {} ids ⟹ {} 字节（词表 {} 项）",
            ids.len(),
            text.len(),
            tok.state().vocab.len()
        )?;
        // 默认只在末尾缺换行时补一个；需要逐字节写出请使用 --raw。
        write_stdout(text.as_bytes(), !text.ends_with('\n'))?;
    }
    Ok(())
}
