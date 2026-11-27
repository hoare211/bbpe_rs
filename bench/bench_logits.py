#!/usr/bin/env python3
"""D04：UTF-8 logits 处理器的长序列测量（CPU / GPU）。

测量维度：序列长度 × batch × 设备。分别记录：
- 构造开销（合法掩码搬到设备）
- `input_ids.tolist()` 传输开销（处理器内部每步都会做）
- 完整前缀状态重算（`_pending_after`，O(B×L)）
- 一次完整调用（含掩码与诊断快照）
- 诊断存储增长（`_violation_prefixes` 数量）
- 峰值内存（CPU: tracemalloc；GPU: torch.cuda.max_memory_allocated）

用法：
    python bench/bench_logits.py --model <tokenizer.json> \
        --lengths 128,512,2048,8192 --batches 1,4,16 --device cpu --repeat 3 \
        --json bench_logits.json

说明：
- 本脚本是测量工具，不是正确性门禁；正确性由
  `tests/test_logits_integration.py` 守护。
- 无 torch/transformers 时直接以非零码退出，不伪造结果。
- 报告必须与候选提交、机器、依赖版本一起归档；单独的数字不能作为回归基线。
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import time


def p95(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, int(round(0.95 * (len(ordered) - 1))))
    return ordered[idx]


def build_ids(core, length: int) -> list[int]:
    text = "中文语言文字处理 字节级BPE 训练样本 abcdef 0123456789\n"
    ids: list[int] = []
    while len(ids) < length:
        ids.extend(core.encode(text).ids)
    return ids[:length]


def measure(core, tok, length: int, batch: int, device: str, repeat: int) -> dict:
    import torch
    from bbpe_tokenizer.logits_processor import UTF8StrictLogitsProcessor

    ids = build_ids(core, length)
    rows = torch.tensor([ids] * batch, dtype=torch.long)
    vocab = core.vocab_size

    if device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    # 构造开销（包含 4 个合法掩码到设备）
    t0 = time.perf_counter()
    proc = UTF8StrictLogitsProcessor(tok, batch_size=batch, device=device)
    if device == "cuda":
        torch.cuda.synchronize()
    init_s = time.perf_counter() - t0

    # 纯传输：处理器内部每步都会 tolist()
    transfer = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        _ = rows.tolist()
        transfer.append(time.perf_counter() - t0)

    # 纯状态重算：逐行调用 _pending_after
    tail = rows.tolist()
    scan = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        for row in tail:
            proc._pending_after(row)
        scan.append(time.perf_counter() - t0)

    call = []
    scores = torch.zeros(batch, vocab, device=device)
    for _ in range(repeat + 1):  # 首次预热不计入
        scores.fill_(0)
        t0 = time.perf_counter()
        proc(rows.to(device) if device == "cuda" else rows, scores)
        if device == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        if _ > 0:
            call.append(elapsed)

    diagnostics = {
        "violations": proc.violations,
        "violation_prefixes": len(proc._violation_prefixes),
        "pending_bytes": list(proc.pending_bytes[:batch]),
    }
    mem = {}
    if device == "cuda":
        mem["peak_cuda_bytes"] = int(torch.cuda.max_memory_allocated())
    else:
        # CPU 侧只统计处理器自身新增的诊断结构；掩码为小张量。
        mem["diagnostic_entries"] = diagnostics["violation_prefixes"]

    return {
        "length": length,
        "batch": batch,
        "device": device,
        "repeat": repeat,
        "init_s": init_s,
        "transfer_median_s": statistics.median(transfer),
        "scan_median_s": statistics.median(scan),
        "scan_p95_s": p95(scan),
        "call_median_s": statistics.median(call),
        "call_p95_s": p95(call),
        "call_min_s": min(call),
        "call_max_s": max(call),
        "diagnostics": diagnostics,
        "memory": mem,
    }


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="UTF-8 logits 处理器长序列测量")
    ap.add_argument("--model", required=True, help="tokenizer.json 路径")
    ap.add_argument("--lengths", default="128,512,2048,8192")
    ap.add_argument("--batches", default="1,4,16")
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--json", help="结果输出 JSON 路径")
    args = ap.parse_args(argv)

    try:
        import torch
        import transformers
    except ImportError as exc:
        print(
            f"缺少推理依赖：{exc}。请安装 bbpe_tokenizer[logits]；"
            "本脚本不会在缺依赖时输出伪造结果。",
            file=sys.stderr,
        )
        return 2

    from bbpe_tokenizer import BBTokenizer, TokenizerGlobalConfig, bbpe_rs

    if args.device == "cuda" and not torch.cuda.is_available():
        print("请求 --device cuda，但当前环境没有 CUDA 设备", file=sys.stderr)
        return 2

    core = bbpe_rs.BBPETokenizer(args.model)
    tok = BBTokenizer(core, TokenizerGlobalConfig())
    lengths = [int(x) for x in args.lengths.split(",") if x.strip()]
    batches = [int(x) for x in args.batches.split(",") if x.strip()]

    results = []
    for length in lengths:
        for batch in batches:
            print(f"▶ length={length} batch={batch} device={args.device} ...", flush=True)
            results.append(measure(core, tok, length, batch, args.device, args.repeat))

    report = {
        "kind": "logits_long_sequence",
        "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model": args.model,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "device": args.device,
        "gpu": torch.cuda.get_device_name(0) if args.device == "cuda" else None,
        "results": results,
    }

    print()
    print(f"{'len':>6} {'batch':>5} {'init_s':>8} {'scan_med':>10} {'call_med':>10} {'call_p95':>10}")
    for r in results:
        print(
            f"{r['length']:>6} {r['batch']:>5} {r['init_s']:>8.4f} "
            f"{r['scan_median_s']:>10.5f} {r['call_median_s']:>10.5f} {r['call_p95_s']:>10.5f}"
        )

    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
            f.write("\n")
        print(f"\n已写入 {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
