// src/bin/compare_merges.rs —— **过渡别名**，已并入统一入口 `bbpe compare`（参数不变）
fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if !matches!(args.as_slice(), [flag] if flag == "-h" || flag == "--help") {
        let _ = bbpe_rs::cli::util::write_text_line(
            format_args!(
                "⚠️  compare_merges 已并入统一入口：请改用 `bbpe compare ...`（参数不变）"
            ),
            true,
        );
    }
    if let Err(e) = bbpe_rs::cli::compare::run(args) {
        let _ = bbpe_rs::cli::util::write_text_line(format_args!("❌ {e}"), true);
        std::process::exit(1);
    }
}
