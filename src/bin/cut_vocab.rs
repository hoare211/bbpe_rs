// src/bin/cut_vocab.rs —— **过渡别名**，已并入统一入口 `bbpe cut`
// `--vocab` 按普通词表项数计，参数不变。
fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if !matches!(args.as_slice(), [flag] if flag == "-h" || flag == "--help") {
        let _ = bbpe_rs::cli::util::write_text_line(
            format_args!("⚠️  cut_vocab 已并入统一入口：请改用 `bbpe cut ...`（参数不变）"),
            true,
        );
    }
    if let Err(e) = bbpe_rs::cli::cut::run(args) {
        let _ = bbpe_rs::cli::util::write_text_line(format_args!("❌ {e}"), true);
        std::process::exit(1);
    }
}
