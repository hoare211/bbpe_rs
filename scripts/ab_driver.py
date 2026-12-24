#!/usr/bin/env python3
"""单变量 A/B 交替配对驱动。

用法：
  python3 scripts/ab_driver.py <experiment> [--pairs 5] [--iters 10] [--threads 8]
                               [--shards 8] [--variant-env NAME] [--out results.json]

每对：以 AB 或 BA 顺序（交替）各启动一次 bench_ab（独立进程），每个进程产出
`--iters` 条样本（第 0 条 cold=true 单列）。汇总：
  - 热样本 wall_ms 的中位数 / MAD（离散度）
  - A vs B 中位数比值与配对差的 Wilcoxon 符号秩近似（配对数少时只报符号计数）
  - P50 / P99 单次调用延迟（若实验提供 lat_us）
  - 峰值 RSS、分配次数/字节
  - "实际命中分支"：由 variant_desc 与 extra 推断

输出 JSON 到 --out（默认 tmp/ab_<experiment>_<timestamp>.json），并打印人读摘要。
"""

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BIN = ROOT / "target" / "release" / "bench_ab"

VARIANT_ENV = {
    "i1_dispatch": "BBPE_VARIANT_I1_DISPATCH",
    "i1_matcher": "BBPE_VARIANT_I1_MATCHER",
    "t3a_refill": "BBPE_VARIANT_T3A_REFILL",
    "t1a_dense": "BBPE_VARIANT_T1A_DENSE",
    "i3a_offsets": "BBPE_VARIANT_I3A_OFFSETS",
}

EXPERIMENT_VARIANT = {
    "i1_dispatch_full": "i1_dispatch",
    "i1_dispatch_ordinary": "i1_dispatch",
    "i1_dispatch_full_4999": "i1_dispatch",
    "i1_dispatch_full_5000": "i1_dispatch",
    "i1_dispatch_full_5001": "i1_dispatch",
    "i1_dispatch_full_long": "i1_dispatch",
    "i1_matcher_empty": "i1_matcher",
    "i1_matcher_fixed": "i1_matcher",
    "i1_matcher_alt": "i1_matcher",
    "i1_matcher_concurrent": "i1_matcher",
    "i1_matcher_nospecial_model": "i1_matcher",
    "t3a_refill_lt_k": "t3a_refill",
    "t3a_refill_eq_k": "t3a_refill",
    "t3a_refill_gt_k": "t3a_refill",
    "t3a_refill_gt_k_ties": "t3a_refill",
    "train_end_to_end": "t3a_refill",
    "train_end_to_end_large": "t3a_refill",
    "t1a_small": "t1a_dense",
    "t1a_hotrepeat": "t1a_dense",
    "t1a_highunique": "t1a_dense",
    "t1a_allfrozen": "t1a_dense",
    "i3a_short_zh": "i3a_offsets",
    "i3a_long_zh": "i3a_offsets",
    "i3a_nocand": "i3a_offsets",
    "i3a_repeat": "i3a_offsets",
    "i3a_special": "i3a_offsets",
    "i3a_long_parallel": "i3a_offsets",
    "i3a_ordinary_neg": "i3a_offsets",
}


def run_once(exp, iters, warmup, variant, env_name, threads, shards):
    env = dict(os.environ)
    env["RAYON_NUM_THREADS"] = str(threads)
    env["BBPE_AB_SHARDS"] = str(shards)
    # 清掉所有 variant 变量，只设置目标项
    for v in VARIANT_ENV.values():
        env.pop(v, None)
    if variant == "A":
        env[env_name] = "A"
    cmd = [str(BIN), exp, str(iters), str(warmup)]
    out = subprocess.run(cmd, env=env, capture_output=True, text=True, check=True)
    rows = [json.loads(l) for l in out.stdout.splitlines() if l.strip()]
    for r in rows:
        assert r["variant"] == variant, (r["variant"], variant)
    return rows


def summarize(rows):
    hot = [r for r in rows if not r["cold"]]
    cold = [r for r in rows if r["cold"]]
    wall = [r["wall_ms"] for r in hot]
    lat = [x for r in rows for x in r.get("lat_us", [])]
    s = {
        "n_hot": len(wall),
        "wall_ms_median": statistics.median(wall) if wall else None,
        "wall_ms_mad": (
            statistics.median([abs(w - statistics.median(wall)) for w in wall]) if wall else None
        ),
        "wall_ms_min": min(wall) if wall else None,
        "wall_ms_max": max(wall) if wall else None,
        "cold_wall_ms": cold[0]["wall_ms"] if cold else None,
        "peak_rss_kb": max(r["peak_rss_kb"] for r in rows) if rows else None,
        "allocs_per_iter": statistics.median([r["allocs"] for r in hot]) if hot else None,
        "alloc_bytes_per_iter": statistics.median([r["alloc_bytes"] for r in hot]) if hot else None,
        "raw_wall_ms": wall,
    }
    if lat:
        lat_sorted = sorted(lat)
        s["lat_us_p50"] = statistics.median(lat_sorted)
        s["lat_us_p99"] = lat_sorted[int(len(lat_sorted) * 0.99)]
        s["lat_us_n"] = len(lat_sorted)
    extra = {}
    for r in hot[:1]:
        extra = r.get("extra", {})
    s["extra"] = extra
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("experiment")
    ap.add_argument("--pairs", type=int, default=5)
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--shards", type=int, default=8)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    exp = a.experiment
    if exp not in EXPERIMENT_VARIANT:
        sys.exit(f"未知实验 {exp}")
    env_name = VARIANT_ENV[EXPERIMENT_VARIANT[exp]]

    results = {"experiment": exp, "variant_env": env_name, "threads": a.threads,
               "shards": a.shards, "pairs": a.pairs, "iters": a.iters,
               "started": time.strftime("%Y-%m-%dT%H:%M:%S"), "runs": []}
    for pair in range(a.pairs):
        order = ["A", "B"] if pair % 2 == 0 else ["B", "A"]
        for v in order:
            rows = run_once(exp, a.iters, a.warmup, v, env_name, a.threads, a.shards)
            s = summarize(rows)
            s["pair"] = pair
            s["order"] = "".join(order)
            s["variant"] = v
            s["variant_desc"] = rows[0]["variant_desc"]
            results["runs"].append(s)
            print(f"[pair {pair} {s['order']}] {v}: med {s['wall_ms_median']:.3f} ms  "
                  f"mad {s['wall_ms_mad']:.3f}  cold {s['cold_wall_ms']:.3f}  "
                  f"rss {s['peak_rss_kb']/1024:.1f}MB  allocs {s['allocs_per_iter']:.0f}"
                  + (f"  p50 {s['lat_us_p50']:.1f}us p99 {s['lat_us_p99']:.1f}us" if "lat_us_p50" in s else ""),
                  flush=True)

    # 配对汇总
    A = [r for r in results["runs"] if r["variant"] == "A"]
    B = [r for r in results["runs"] if r["variant"] == "B"]
    by_pair = {}
    for r in results["runs"]:
        by_pair.setdefault(r["pair"], {})[r["variant"]] = r
    pairs = []
    for p, d in sorted(by_pair.items()):
        if "A" in d and "B" in d:
            diff = d["B"]["wall_ms_median"] - d["A"]["wall_ms_median"]
            pairs.append({"pair": p, "A": d["A"]["wall_ms_median"], "B": d["B"]["wall_ms_median"],
                          "B_minus_A": diff,
                          "ratio_B_over_A": d["B"]["wall_ms_median"] / d["A"]["wall_ms_median"]})
    def agg(rs, key):
        vals = [r[key] for r in rs if r.get(key) is not None]
        return {"median": statistics.median(vals) if vals else None,
                "min": min(vals) if vals else None, "max": max(vals) if vals else None}
    summary = {
        "A_wall_ms": agg(A, "wall_ms_median"),
        "B_wall_ms": agg(B, "wall_ms_median"),
        "A_mad": agg(A, "wall_ms_mad"),
        "B_mad": agg(B, "wall_ms_mad"),
        "A_rss_kb": agg(A, "peak_rss_kb"),
        "B_rss_kb": agg(B, "peak_rss_kb"),
        "A_allocs": agg(A, "allocs_per_iter"),
        "B_allocs": agg(B, "allocs_per_iter"),
        "pairs": pairs,
        "B_faster_pairs": sum(1 for p in pairs if p["B_minus_A"] < 0),
        "B_slower_pairs": sum(1 for p in pairs if p["B_minus_A"] > 0),
    }
    for k in ("lat_us_p50", "lat_us_p99"):
        if A and k in A[0]:
            summary[f"A_{k}"] = agg(A, k)
            summary[f"B_{k}"] = agg(B, k)
    results["summary"] = summary

    out = a.out or str(ROOT / "tmp" / f"ab_{exp}_{int(time.time())}.json")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(results, ensure_ascii=False, indent=1))
    print("\n== summary ==")
    print(f"A wall median-of-medians {summary['A_wall_ms']['median']:.4f} ms  "
          f"B {summary['B_wall_ms']['median']:.4f} ms  "
          f"(B/A {summary['B_wall_ms']['median']/summary['A_wall_ms']['median']:.4f})")
    print(f"配对：B 更快 {summary['B_faster_pairs']} / B 更慢 {summary['B_slower_pairs']} / 共 {len(pairs)}")
    if "lat_us_p99" in A[0]:
        print(f"P99 A {summary['A_lat_us_p99']['median']:.1f}us  B {summary['B_lat_us_p99']['median']:.1f}us")
    print(f"raw → {out}")


if __name__ == "__main__":
    main()
