#!/usr/bin/env python3
"""单进程测量子任务：只跑一条路径，输出一行 JSON。

由 `run_attribution.py` 以独立进程调用，保证 cold 口径真实（每进程首调用）。
"""

from __future__ import annotations

import argparse
import json
import sys
import time


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--text", required=True)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--calls", type=int, default=1)
    ap.add_argument(
        "--path", required=True, choices=["pylist", "pycount", "convert", "pybuffer"]
    )
    args = ap.parse_args()

    sys.path.insert(0, args.site)
    from pathlib import Path
    from bbpe_tokenizer import bbpe_rs

    if not Path(bbpe_rs.__file__).resolve().is_relative_to(Path(args.site).resolve()):
        raise RuntimeError(f"扩展来源不属于指定 site: {bbpe_rs.__file__} != {args.site}")
    BBPETokenizer = bbpe_rs.BBPETokenizer

    with open(args.text, encoding="utf-8") as f:
        text = f.read()
    nbytes = len(text.encode("utf-8"))
    tok = BBPETokenizer(args.model)
    threads = None if args.threads <= 1 else args.threads

    if args.path == "convert":
        # 编码在计时外只做一次；随后只重复测量“缓存 ID → list”的物化。
        cached = tok._bench_cache_ids(text, num_threads=threads)
        tokens = len(cached)

        def materialize():
            t0 = time.perf_counter()
            ids = None
            for _ in range(args.calls):
                ids = cached.to_list()
            return time.perf_counter() - t0, ids

        materialize()  # 预热
        best, head, tail = float("inf"), [], []
        for _ in range(args.reps):
            dt, ids = materialize()
            if dt < best:
                best = dt
                head, tail = list(ids[:8]), list(ids[-8:])
            del ids
        print(json.dumps({
            "tokens": tokens,
            "head_ids": head,
            "tail_ids": tail,
            "cold_s": None,
            "hot_s": best,
            "bytes": nbytes,
            "calls": 1,
        }))
        return

    def run_once():
        t0 = time.perf_counter()
        if args.path == "pylist":
            if threads is None:
                ids = tok.encode_ordinary(text)
            else:
                ids = tok.encode_ordinary_parallel(text, num_threads=threads)
        elif args.path == "pybuffer":
            ids = tok._bench_encode_buffer(text, num_threads=threads)
        else:
            n = tok._bench_encode_count(text, num_threads=threads)
            return time.perf_counter() - t0, n, None
        return time.perf_counter() - t0, len(ids), ids

    cold, tokens, ids = _repeat(run_once, args.calls)
    head, tail = _head_tail(ids)
    best = float("inf")
    for _ in range(args.reps):
        dt, tokens2, ids2 = _repeat(run_once, args.calls)
        tokens = tokens2
        if dt < best:
            best = dt
            head, tail = _head_tail(ids2)

    print(json.dumps({
        "tokens": tokens,
        "head_ids": head,
        "tail_ids": tail,
        "cold_s": cold,
        "hot_s": best,
        "bytes": nbytes,
        "calls": args.calls,
    }))


def _head_tail(obj, n: int = 8):
    """对 list 与 TokenBuffer 通用的首尾抽样（不假设切片支持）。"""
    if obj is None:
        return [], []
    ln = len(obj)
    head = [obj[i] for i in range(min(n, ln))]
    tail = [obj[i] for i in range(max(0, ln - n), ln)]
    return head, tail


def _repeat(run_once, calls: int):
    t0 = time.perf_counter()
    tokens, ids = 0, None
    for _ in range(calls):
        _, tokens, ids = run_once()
    return time.perf_counter() - t0, tokens, ids


if __name__ == "__main__":
    main()
