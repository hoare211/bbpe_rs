// src/bin/bbpe.rs —— 统一入口：`bbpe <子命令> [参数]`
fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if let Err(e) = bbpe_rs::cli::dispatch::run(&args) {
        let _ = bbpe_rs::cli::util::write_text_line(format_args!("❌ {e}"), true);
        let code = if e
            .downcast_ref::<bbpe_rs::cli::dispatch::MissingCommand>()
            .is_some()
        {
            2
        } else {
            1
        };
        std::process::exit(code);
    }
}
