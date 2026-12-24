// src/bin/encode.rs —— 等价于 `bbpe encode ...`
fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if let Err(e) = bbpe_rs::cli::encode::run(args) {
        let _ = bbpe_rs::cli::util::write_text_line(format_args!("❌ {e}"), true);
        std::process::exit(1);
    }
}
