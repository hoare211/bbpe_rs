#!/usr/bin/env python3
"""阶段一：Python 绑定成本的同条件归因。

设计约束：
- 引擎侧与绑定侧使用同一提交、同一 Cargo.lock、同一 release profile；
- 引擎侧用 `--no-default-features` 构建，避免把 pyo3 混进“引擎”样本；
- 绑定侧另建两套产物：正式 wheel（无实验特性）与归因 wheel（bench-attribution）；
- 先校验 token 数与首尾 ID 等价，再允许比较性能；
- 每个样本独立进程，cold = 首调用，hot = 预热后 reps 次取最优；
- 交替执行顺序，降低单向漂移；只报中位数与配对比值，不拿单次最优当结论。

用法：
  python bench/binding_attribution/run_attribution.py \
      --repo . --workdir /tmp/bbpe-attribution --pairs 5 --reps 3

产物：
  <workdir>/manifest.json          输入与构建元数据
  <workdir>/results/raw.jsonl      每条样本一行
  <workdir>/results/summary.json   中位数与配对比值
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent

CASES = [
    ("long", 1, 1),
    ("long", 8, 1),
    ("mid", 1, 1),
    ("mid", 8, 1),
    ("small", 1, 1),
    ("short32", 1, 2000),
    ("short1k", 1, 2000),
    ("short5k", 1, 2000),
]
PATHS = ["rust", "pylist", "pycount", "pybuffer", "convert"]
ATTR_FEATURE = "bench-attribution"


def run(cmd: list[str], **kw) -> subprocess.CompletedProcess:
    # 清掉外部 PYTHONPATH：测量必须导入安装目录里的扩展，而不是源码树。
    kw.setdefault("env", dict(os.environ, PYTHONPATH=""))
    proc = subprocess.run(cmd, capture_output=True, text=True, **kw)
    if proc.returncode != 0:
        raise RuntimeError(f"命令失败: {cmd}\n{proc.stdout}\n{proc.stderr}")
    return proc


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def cut_prefix(src: Path, dst: Path, limit: int) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with src.open("rb") as f, dst.open("wb") as o:
        while n < limit:
            line = f.readline()
            if not line:
                break
            o.write(line)
            n += len(line)


def cut_chars(src: Path, dst: Path, limit: int) -> None:
    text = src.read_text(encoding="utf-8")
    dst.write_text(text[:limit], encoding="utf-8")


def prepare(workdir: Path, repo: Path) -> dict:
    source = repo / "bench/200G规模语料/runs/20261122T013611Z/reencode/compare_text.txt"
    if not source.is_file():
        source = repo / "bench/200G规模语料/data/train_sample_3.5pct_seed42.jsonl"
    if not source.is_file():
        raise SystemExit(f"找不到基准语料: {source}")
    model = repo / "bench/200G规模语料/runs/20261122T013611Z/models/vocab_150256_100256.json"
    if not model.is_file():
        raise SystemExit(f"找不到模型: {model}")

    data = workdir / "data"
    data.mkdir(parents=True, exist_ok=True)
    spec = {
        "long": (52 * 1024 * 1024, cut_prefix),
        "mid": (2 * 1024 * 1024, cut_prefix),
        "small": (512 * 1024, cut_prefix),
        "short5k": (5000, cut_chars),
        "short1k": (1000, cut_chars),
        "short32": (32, cut_chars),
    }
    texts = {}
    for name, (limit, fn) in spec.items():
        dst = data / f"{name}.txt"
        if not dst.is_file():
            fn(source, dst, limit)
        texts[name] = {
            "path": str(dst),
            "bytes": dst.stat().st_size,
            "sha256": sha256(dst),
        }
    return {
        "source": str(source),
        "source_sha256": sha256(source),
        "model": str(model),
        "model_sha256": sha256(model),
        "texts": texts,
    }


def build(repo: Path, workdir: Path, maturin: str, interpreter: str) -> dict:
    dist = workdir / "dist"
    # 两次构建的 wheel 文件名完全相同（同版本同 abi），必须分目录存放：
    # 改文件名会让安装器拒绝（wheel 文件名需带合法版本段）。
    attr_dir = dist / "attr"
    rel_dir = dist / "release"
    for d in (attr_dir, rel_dir):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)

    run(
        [
            maturin, "build", "--release", "--locked", "-i", interpreter, "-o", str(attr_dir),
            "--features", ATTR_FEATURE,
        ],
        cwd=repo,
    )
    attr = sorted(attr_dir.glob("*.whl"))[-1]
    attr_target = workdir / "site-attr"
    if attr_target.exists():
        shutil.rmtree(attr_target)
    install(wheel=attr, target=attr_target)

    run(
        [maturin, "build", "--release", "--locked", "-i", interpreter, "-o", str(rel_dir)],
        cwd=repo,
    )
    release = sorted(rel_dir.glob("*.whl"))[-1]
    rel_target = workdir / "site-release"
    if rel_target.exists():
        shutil.rmtree(rel_target)
    install(wheel=release, target=rel_target)

    engine = repo / "target/release/bench_attribution"
    run(
        [
            "cargo", "build", "--release", "--locked", "--no-default-features",
            "--bin", "bench_attribution",
        ],
        cwd=repo,
    )
    commit = run(["git", "rev-parse", "HEAD"], cwd=repo).stdout.strip()
    return {
        "commit": commit,
        "dirty": bool(run(["git", "status", "--porcelain"], cwd=repo).stdout.strip()),
        "engine_bin": str(engine),
        "wheel_attr": attr.name,
        "wheel_release": release.name,
        "site_attr": str(attr_target),
        "site_release": str(rel_target),
    }


def install(wheel: Path, target: Path) -> None:
    uv = shutil.which("uv")
    if uv:
        run([uv, "pip", "install", "--no-deps", "--target", str(target), str(wheel)])
        return
    # 无 uv 时退回解包（仍是 wheel 内文件，但未经安装器记录，需在报告中注明）。
    import zipfile

    target.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(wheel) as zf:
        zf.extractall(target)


def smoke(site: str, expect: list[str]) -> None:
    code = (
        "import json,sys; sys.path.insert(0, %r);"
        "from bbpe_tokenizer import bbpe_rs as m;"
        "print(json.dumps({'features': m.EXPERIMENTAL_FEATURES, "
        "'has_count': hasattr(m.BBPETokenizer, '_bench_encode_count'), "
        "'has_buffer': hasattr(m.BBPETokenizer, '_bench_encode_buffer')}))"
    ) % site
    data = json.loads(run([sys.executable, "-c", code]).stdout)
    if data["features"] != expect:
        raise SystemExit(f"实验元数据不符: {site} -> {data['features']} != {expect}")
    if expect and not (data["has_count"] and data["has_buffer"]):
        raise SystemExit("归因/缓冲区入口缺失")


def one_sample(args, path: str, case: str, threads: int, calls: int, model: str, text: str, *, site: str):
    reps = 1 if args.reps == 1 else args.reps
    if path == "rust":
        cmd = [
            args.engine_bin, "--model", model, "--text", text,
            "--threads", str(threads), "--reps", str(reps),
            "--calls", str(calls),
        ]
        data = json.loads(run(cmd).stdout)
        return {
            "tokens": data["tokens"],
            "head_ids": data["head_ids"],
            "tail_ids": data["tail_ids"],
            "cold_s": data["cold_s"],
            "hot_s": data["hot_s"],
            "bytes": data["bytes"],
            "calls": 1,
        }
    cmd = [
        sys.executable, str(HERE / "_child.py"),
        "--site", site, "--model", model, "--text", text,
        "--threads", str(threads), "--reps", str(reps),
        "--calls", str(calls), "--path", path,
    ]
    return json.loads(run(cmd).stdout)


def collect(args, meta: dict) -> list[dict]:
    rows = []
    model = meta["model"]
    env = dict(os.environ, PYTHONPATH="")
    for pair in range(args.pairs):
        order = PATHS if pair % 2 == 0 else list(reversed(PATHS))
        for case, threads, calls in CASES:
            text = meta["texts"][case]["path"]
            for path in order:
                res = one_sample(args, path, case, threads, calls, model, text, site=args.site_attr)
                res.update({
                    "case": case,
                    "threads": threads,
                    "calls": calls,
                    "path": path,
                    "pair": pair,
                    "ts": round(time.time(), 3),
                })
                rows.append(res)
                print(
                    f"[{pair}] {case:8} t={threads} {path:8} "
                    f"hot={res['hot_s']:.4f}s tokens={res['tokens']}",
                    flush=True,
                )
    return rows


def verify(rows: list[dict]) -> None:
    problems = []
    for case, threads, _ in CASES:
        group = [r for r in rows if r["case"] == case and r["threads"] == threads]
        ref = next((r for r in group if r["path"] == "rust"), None)
        if ref is None:
            problems.append(f"{case}/t{threads}: 缺少 rust 样本")
            continue
        for r in group:
            if r["tokens"] != ref["tokens"]:
                problems.append(f"{case}/t{threads}/{r['path']}: token 数 {r['tokens']} != {ref['tokens']}")
            if r["head_ids"] and r["head_ids"] != ref["head_ids"]:
                problems.append(f"{case}/t{threads}/{r['path']}: head 不一致")
            if r["tail_ids"] and r["tail_ids"] != ref["tail_ids"]:
                problems.append(f"{case}/t{threads}/{r['path']}: tail 不一致")
    if problems:
        raise SystemExit("等价校验失败:\n" + "\n".join(problems[:20]))


def summarize(rows: list[dict]) -> dict:
    summary = {}
    for case, threads, _ in CASES:
        key = f"{case}/t{threads}"
        entry = {}
        for path in PATHS:
            vals = [
                r["hot_s"] for r in rows
                if r["case"] == case and r["threads"] == threads and r["path"] == path
            ]
            colds = [
                r["cold_s"] for r in rows
                if r["case"] == case and r["threads"] == threads
                and r["path"] == path and r.get("cold_s")
            ]
            entry[path] = {
                "hot_median_s": round(statistics.median(vals), 6),
                "hot_min_s": round(min(vals), 6),
                "hot_max_s": round(max(vals), 6),
                "cold_median_s": round(statistics.median(colds), 6) if colds else None,
                "n": len(vals),
            }
        # 配对比值：同一 pair 内比较，避免跨轮漂移。
        ratios = {}
        for path in ("pylist", "pycount", "pybuffer", "convert"):
            per_pair = []
            for pair in {r["pair"] for r in rows}:
                base = [
                    r["hot_s"] for r in rows
                    if r["case"] == case and r["threads"] == threads
                    and r["path"] == "rust" and r["pair"] == pair
                ]
                other = [
                    r["hot_s"] for r in rows
                    if r["case"] == case and r["threads"] == threads
                    and r["path"] == path and r["pair"] == pair
                ]
                if base and other and base[0] > 0:
                    per_pair.append(100 * (other[0] / base[0] - 1))
            ratios[path] = {
                "median_pct": round(statistics.median(per_pair), 2) if per_pair else None,
                "min_pct": round(min(per_pair), 2) if per_pair else None,
                "max_pct": round(max(per_pair), 2) if per_pair else None,
            }
        entry["vs_rust_pct"] = ratios
        summary[key] = entry
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=str(HERE.parents[1]))
    ap.add_argument("--workdir", default="/tmp/bbpe-attribution")
    ap.add_argument("--pairs", type=int, default=5)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--maturin", default=str(HERE.parents[1] / ".venv-bench/bin/maturin"))
    ap.add_argument("--interpreter", default=sys.executable)
    ap.add_argument("--skip-build", action="store_true")
    ap.add_argument("--skip-release-check", action="store_true")
    args = ap.parse_args()

    repo = Path(args.repo).resolve()
    workdir = Path(args.workdir).resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    results = workdir / "results"
    results.mkdir(exist_ok=True)

    meta = prepare(workdir, repo)
    if not args.skip_build:
        meta.update(build(repo, workdir, args.maturin, args.interpreter))
    else:
        meta.update({
            "engine_bin": str(repo / "target/release/bench_attribution"),
            "site_attr": str(workdir / "site-attr"),
            "site_release": str(workdir / "site-release"),
        })
    args.site_attr = meta["site_attr"]
    args.engine_bin = meta["engine_bin"]

    smoke(args.site_attr, [ATTR_FEATURE])
    smoke(meta["site_release"], [])

    meta["environment"] = {
        "python": platform.python_version(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    (workdir / "manifest.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    if not args.skip_release_check:
        # 正式构建与归因构建的 pylist 必须在噪声内：feature 只加方法，不该改热路径。
        case_text = meta["texts"]["mid"]["path"]
        release = one_sample(args, "pylist", "mid", 1, 1, meta["model"], case_text,
                             site=meta["site_release"])
        attribution = one_sample(args, "pylist", "mid", 1, 1, meta["model"], case_text,
                                 site=args.site_attr)
        for key in ("tokens", "head_ids", "tail_ids", "bytes"):
            if release[key] != attribution[key]:
                raise SystemExit(f"release/attribution 结果不一致: {key}")
        print(f"release-wheel pylist mid/t1: {release['hot_s']:.4f}s; "
              f"attribution: {attribution['hot_s']:.4f}s; "
              f"ratio: {attribution['hot_s'] / release['hot_s']:.4f}")

    rows = collect(args, meta)
    verify(rows)
    (results / "raw.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8"
    )
    summary = summarize(rows)
    (results / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
