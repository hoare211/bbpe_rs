//! Decode diagnostics. Usage: cargo run --release --example decode_phase_split -- <model> <text_file> [repeat]
use std::hint::black_box;
use std::time::Instant;

use bbpe_rs::BBPETokenizer;

fn median(values: &mut [f64]) -> f64 {
    values.sort_by(f64::total_cmp);
    let mid = values.len() / 2;
    if values.len() % 2 == 0 {
        (values[mid - 1] + values[mid]) / 2.0
    } else {
        values[mid]
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    if !(3..=4).contains(&args.len()) {
        return Err("usage: decode_phase_split <model> <text_file> [positive repeat]".into());
    }
    let repeat: usize = args.get(3).map(|s| s.parse()).transpose()?.unwrap_or(5);
    if repeat == 0 {
        return Err("repeat must be positive".into());
    }
    let tok = BBPETokenizer::load(&args[1])?;
    let text = std::fs::read_to_string(&args[2])?;
    let ids = tok.encode_ordinary_checked(&text)?;
    if ids.is_empty() {
        return Err("input must contain at least one token".into());
    }
    let raw = text.len();
    let max_id = ids.iter().copied().max().unwrap();
    if !(0..(1 << 20)).contains(&max_id) || ids.iter().any(|&id| id < 0) {
        return Err("diagnostic flat table requires nonnegative ids below 1M".into());
    }
    let build = || {
        let mut table = vec![None; max_id as usize + 1];
        for (&id, bytes) in &tok.state().vocab {
            if id >= 0 && id <= max_id {
                table[id as usize] = Some(bytes.as_slice());
            }
        }
        table
    };
    let table = build();
    let names = [
        "production (includes setup)",
        "legacy hash+lossy",
        "hash bytes only",
        "hash+reserve bytes only",
        "flat+reserve (setup excluded)",
        "flat+UTF8 (setup excluded)",
        "flat+UTF8 (setup included)",
    ];
    let run = |mode: usize| -> Vec<u8> {
        if mode == 0 {
            return tok.decode(black_box(&ids)).expect("decode").into_bytes();
        }
        let local;
        let selected = if mode == 6 {
            let actual_max = black_box(&ids).iter().copied().max().unwrap();
            assert_eq!(actual_max, max_id);
            local = build();
            &local
        } else {
            &table
        };
        let mut bytes = if mode >= 3 {
            Vec::with_capacity(raw)
        } else {
            Vec::new()
        };
        for &id in black_box(&ids) {
            let token = if mode >= 4 {
                selected[id as usize].expect("id")
            } else {
                tok.state().vocab.get(&id).expect("id").as_slice()
            };
            bytes.extend_from_slice(token);
        }
        match mode {
            1 => String::from_utf8_lossy(&bytes).into_owned().into_bytes(),
            5 | 6 => String::from_utf8(bytes).expect("UTF-8").into_bytes(),
            _ => bytes,
        }
    };
    let mut samples = vec![Vec::new(); names.len()];
    for mode in 0..names.len() {
        assert_eq!(run(mode), text.as_bytes());
    }
    for round in 0..repeat {
        for offset in 0..names.len() {
            let mode = (round + offset) % names.len();
            let start = Instant::now();
            let result = black_box(run(mode));
            samples[mode].push(start.elapsed().as_secs_f64());
            assert_eq!(result, text.as_bytes());
        }
    }
    println!(
        "text {:.3} MB | tokens {} | repeats {}",
        raw as f64 / 1e6,
        ids.len(),
        repeat
    );
    for (name, values) in names.iter().zip(&mut samples) {
        let elapsed = median(values);
        println!(
            "{name:32} {:8.3} ms | {:8.2} MB/s",
            elapsed * 1e3,
            raw as f64 / elapsed / 1e6
        );
    }
    Ok(())
}
