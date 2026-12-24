// src/bin/sample_corpus.rs —— **过渡别名**，已并入统一入口 `bbpe sample`
// 注意：日常训练不再需要单独采样，`bbpe train --sample-rate ...` 已内建采样。
fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if !matches!(args.as_slice(), [flag] if flag == "-h" || flag == "--help") {
        let _ = bbpe_rs::cli::util::write_text_line(
            format_args!("⚠️  sample_corpus 已并入统一入口：请改用 `bbpe sample ...`（参数不变）"),
            true,
        );
    }
    if let Err(e) = bbpe_rs::cli::sample::run(args) {
        let _ = bbpe_rs::cli::util::write_text_line(format_args!("❌ {e}"), true);
        std::process::exit(1);
    }
}
