// src/bin/compare.rs —— 等价于 `bbpe compare ...`
fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if let Err(e) = bbpe_rs::cli::compare::run(args) {
        let _ = bbpe_rs::cli::util::write_text_line(format_args!("❌ {e}"), true);
        std::process::exit(1);
    }
}
