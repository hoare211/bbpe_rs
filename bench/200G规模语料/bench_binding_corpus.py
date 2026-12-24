#!/usr/bin/env python3
"""在 200G 级语料上回归最新 Python binding 的编码吞吐与内存。

与 `bench_encode.py`（把 50MB 拼成一条长文本）不同，本脚本按**流式行批**消费
jsonl 语料：每读满 `--batch-bytes` 就编码一次并立刻丢弃 ids，因此

- 峰值内存与语料总量无关，只与批大小和单批结果规模有关；
- 计时含 JSON 解析、UTF-8 解码与批拼接，贴近真实数据生产管线；
- 分别记录 `read_seconds` 与 `encode_seconds`，避免在 HDD 上把 I/O 等待
  误读成编码性能差异。

三条路径共享同一批文本、同一线程预算：

- `list`：`encode_ordinary_parallel`
- `buffer`：`encode_ordinary_parallel_buffer`（只读连续 int32）
- `dlpack`：`encode_ordinary_parallel_dlpack` + `torch.from_dlpack`（独占交接）

用法：
  python bench_binding_corpus.py --input train.jsonl --model M \\
      --path list --max-bytes 2000000000 --threads 16 --output r.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import statistics
import sys
import threading
import time
from pathlib import Path


def _memo_diag(tok) -> dict | None:
    """读取并清零 tokenizer 的 memo 诊断计数（累计值）。

    不能用 hasattr 探测：getter 是读取并清零，hasattr 会先触发一次读取并丢弃。
    旧绑定没有该 getter 时返回 None。
    """
    try:
        hits, misses, inserts, drops_full, owner_resets, approx_bytes = tok.memo_stats
    except AttributeError:
        return None
    except Exception as e:  # 诊断失败不应打断基准
        return {"error": str(e)}
    lookups = hits + misses
    return {
        "hits": hits,
        "misses": misses,
        "lookups": lookups,
        "hit_ratio": round(hits / lookups, 4) if lookups else None,
        "inserts": inserts,
        "drops_full": drops_full,
        "owner_resets": owner_resets,
        "approx_bytes": approx_bytes,
        "approx_mb": round(approx_bytes / 2**20, 2),
    }


def rss_mb() -> float:
    try:
        with open("/proc/self/status", encoding="ascii") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return float(line.split()[1]) / 1024.0
    except OSError:
        pass
    return 0.0


class RssSampler(threading.Thread):
    """后台采样 RSS，用于发现长时间运行的内存增长（峰值本身看不出来）。"""

    def __init__(self, interval: float) -> None:
        super().__init__(daemon=True)
        self.interval = interval
        self.samples: list[tuple[float, float]] = []
        # 不能叫 `_stop`：Thread 内部已有同名方法，会覆盖并导致 join 崩。
        self._halt = threading.Event()
        self.started = time.monotonic()

    def run(self) -> None:
        while not self._halt.wait(self.interval):
            self.samples.append((time.monotonic() - self.started, rss_mb()))

    def stop(self) -> None:
        self._halt.set()
        self.join(timeout=5)


def load_binding(preferred: str | None):
    import importlib

    for name in ([preferred] if preferred else ["bbpe_tokenizer.bbpe_rs", "bbpe_rs"]):
        try:
            return importlib.import_module(name)
        except ImportError:
            continue
    raise SystemExit("无法导入 bbpe_rs 绑定；请先安装正式 wheel 或设置 PYTHONPATH")


def make_encoder(tok, path: str, threads: int):
    """区分无框架产出/回收与 CPU 可写 Tensor 消费；返回 token 数。"""
    if path == "list":
        def enc(text: str) -> int:
            return len(tok.encode_ordinary_parallel(text, num_threads=threads))
        return enc, lambda value: value
    if path == "buffer":
        def enc(text: str) -> int:
            return len(tok.encode_ordinary_parallel_buffer(text, num_threads=threads))
        return enc, lambda value: value
    if path == "dlpack_export_drop":
        def enc(text: str) -> int:
            obj = tok.encode_ordinary_parallel_dlpack(text, num_threads=threads)
            size = len(obj)
            capsule = obj.__dlpack__(max_version=(1, 0))
            del capsule
            assert obj._release_count() == 1
            return size
        return enc, lambda value: value
    if path in ("list_torch", "buffer_torch", "dlpack"):
        import torch

        torch.set_num_threads(1)
        if path == "list_torch":
            def enc(text: str) -> int:
                ids = tok.encode_ordinary_parallel(text, num_threads=threads)
                return torch.tensor(ids, dtype=torch.int32).numel()
            return enc, lambda value: value
        if path == "buffer_torch":
            def enc(text: str) -> int:
                ids = tok.encode_ordinary_parallel_buffer(text, num_threads=threads)
                return torch.frombuffer(bytearray(ids), dtype=torch.int32).numel()
            return enc, lambda value: value

        def enc(text: str) -> int:
            return int(torch.from_dlpack(
                tok.encode_ordinary_parallel_dlpack(text, num_threads=threads)
            ).numel())
        return enc, lambda value: value
    raise SystemExit(f"未知 path: {path}")


def iter_batches(path: str, start: int, max_bytes: int, batch_bytes: int, limit_lines: int | None):
    """按原始字节预算流式产出 (原始字节数, 拼接文本, 有效/坏行计数)。

    以字节预算而非行数控制规模：200G 语料行长方差大，按行数切会让不同路径
    看到不同文本量。
    """
    counts = {"lines": 0, "bad_json": 0, "no_text": 0, "empty": 0}
    consumed = 0
    buf: list[str] = []
    buf_text_bytes = 0
    buf_raw_bytes = 0
    with open(path, "rb") as f:
        if start:
            f.seek(start)
            f.readline()  # 对齐到下一行行首
        while True:
            if max_bytes and consumed >= max_bytes:
                break
            line = f.readline()
            if not line:
                break
            consumed += len(line)
            counts["lines"] += 1
            stripped = line.strip()
            if not stripped:
                counts["empty"] += 1
                continue
            try:
                text = json.loads(stripped).get("text")
            except (json.JSONDecodeError, UnicodeDecodeError):
                counts["bad_json"] += 1
                continue
            if not isinstance(text, str):
                counts["no_text"] += 1
                continue
            if limit_lines is not None and counts["lines"] > limit_lines:
                break
            buf.append(text)
            buf_raw_bytes += len(line)
            buf_text_bytes += len(text)
            if buf_raw_bytes >= batch_bytes:
                yield buf_raw_bytes, "\n".join(buf), counts
                buf = []
                buf_raw_bytes = 0
    if buf:
        yield buf_raw_bytes, "\n".join(buf), counts


def sha256_head(path: str, size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read(size))
    return h.hexdigest()[:16]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--path", required=True,
                    choices=["list", "buffer", "dlpack_export_drop", "list_torch", "buffer_torch", "dlpack"])
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--max-bytes", type=int, default=2_000_000_000,
                    help="原始语料字节预算；0 表示读到文件尾")
    ap.add_argument("--start-offset", type=int, default=0)
    ap.add_argument("--batch-bytes", type=int, default=4 << 20)
    ap.add_argument("--warmup-bytes", type=int, default=256 << 20)
    ap.add_argument("--drop-cache", action="store_true",
                    help="测前对被读区间执行 fadvise(DONTNEED)，避免后跑的路径吃到页缓存"
                         "而虚高；顺序读大文件时各路径起点应一致")
    ap.add_argument("--verify-batches", type=int, default=8,
                    help="抽样 decode 回环校验的批次数；0 关闭")
    ap.add_argument("--rss-interval", type=float, default=0.5)
    ap.add_argument("--module", default=None)
    ap.add_argument("--output", default=None)
    args = ap.parse_args()

    stages = {"before_binding_mb": rss_mb()}
    binding = load_binding(args.module)
    stages["after_binding_mb"] = rss_mb()
    tok = binding.BBPETokenizer(args.model)
    stages["after_model_mb"] = rss_mb()
    enc, _ = make_encoder(tok, args.path, args.threads)
    stages["after_consumer_setup_mb"] = rss_mb()
    if args.path in ("list", "buffer", "dlpack_export_drop"):
        assert "torch" not in sys.modules and "numpy" not in sys.modules

    sampler = RssSampler(args.rss_interval)
    sampler.start()

    if args.drop_cache:
        # 只丢弃本次要读的区间；对 307GB 文件全量丢弃代价太大。
        with open(args.input, "rb") as f:
            end = 0 if not args.max_bytes else args.start_offset + args.max_bytes
            os.posix_fadvise(f.fileno(), args.start_offset, max(0, end - args.start_offset),
                             os.POSIX_FADV_DONTNEED)

    # 预热：把该字节区间的页缓存读热，避免第一条路径冷盘、后续路径热盘的偏差。
    warm = 0
    with open(args.input, "rb") as f:
        f.seek(args.start_offset)
        while warm < args.warmup_bytes:
            block = f.read(1 << 20)
            if not block:
                break
            warm += len(block)

    total_raw = total_text = total_tokens = 0
    parse_seconds = encode_seconds = 0.0
    batch_bytes_list: list[int] = []
    batch_tokens_list: list[int] = []
    batch_times: list[float] = []
    progress: list[dict] = []
    verify = {"checked": 0, "failed": 0, "failures": []}
    started = time.monotonic()

    batches = iter_batches(args.input, args.start_offset, args.max_bytes, args.batch_bytes, None)
    index = 0
    while True:
        t_first = time.monotonic()
        try:
            raw_bytes, text, counts = next(batches)
        except StopIteration:
            break
        t_parsed = time.monotonic()
        text_bytes = len(text.encode("utf-8"))
        t0 = time.monotonic()
        ntok = enc(text)
        t1 = time.monotonic()
        # 分开记账：解析含磁盘读、JSON 解码与批拼接，编码只含 binding 调用。
        parse_seconds += (t_parsed - t_first) + (t0 - t_parsed)
        encode_seconds += t1 - t0
        batch_times.append(t1 - t0)
        batch_bytes_list.append(text_bytes)
        batch_tokens_list.append(ntok)
        total_raw += raw_bytes
        total_text += text_bytes
        total_tokens += ntok

        if args.verify_batches and index < args.verify_batches:
            ids = tok.encode_ordinary_parallel(text, num_threads=args.threads)
            ok = tok.decode(ids) == text
            verify["checked"] += 1
            if not ok:
                verify["failed"] += 1
                verify["failures"].append({"batch": index, "bytes": text_bytes})

        if total_raw and total_raw // (1 << 30) != (total_raw - raw_bytes) // (1 << 30):
            elapsed = time.monotonic() - started
            progress.append({
                "raw_gb": round(total_raw / 1e9, 3),
                "elapsed_s": round(elapsed, 1),
                "rss_mb": round(rss_mb(), 1),
            })
            print(f"  [{args.path}] {total_raw/1e9:7.2f} GB | {elapsed:7.1f}s | "
                  f"{total_raw/elapsed/1e6:6.2f} MB/s | RSS {rss_mb():.0f} MB",
                  file=sys.stderr, flush=True)
        index += 1

    elapsed = time.monotonic() - started
    sampler.stop()
    rss_series = [value for _, value in sampler.samples]
    peak = max([*rss_series, rss_mb()]) if rss_series else rss_mb()
    # 前半段/后半段均值之比：明显大于 1 才提示随进度增长。
    half = len(rss_series) // 2 or 1
    growth = (statistics.fmean(rss_series[half:]) / statistics.fmean(rss_series[:half])
              if len(rss_series) > 3 and statistics.fmean(rss_series[:half]) else 1.0)

    report = {
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
            "binding": binding.__file__,
            "binding_version": getattr(binding, "__version__", None),
            "experimental": list(getattr(binding, "EXPERIMENTAL_FEATURES", [])),
        },
        "inputs": {
            "corpus": str(Path(args.input).resolve()),
            "corpus_bytes": os.path.getsize(args.input),
            "corpus_head_sha256_16": sha256_head(args.input),
            "model": str(Path(args.model).resolve()),
            "model_sha256_16": sha256_head(args.model, 1 << 16),
            "start_offset": args.start_offset,
            "max_bytes": args.max_bytes,
        },
        "config": {
            "path": args.path,
            "threads": args.threads,
            "batch_bytes": args.batch_bytes,
            "warmup_bytes": args.warmup_bytes,
        },
        "result": {
            "raw_bytes": total_raw,
            "text_bytes": total_text,
            "tokens": total_tokens,
            "elapsed_s": round(elapsed, 3),
            "parse_s": round(parse_seconds, 3),
            "encode_s": round(encode_seconds, 3),
            "mb_per_s_raw": round(total_raw / elapsed / 1e6, 3),
            "mb_per_s_text": round(total_text / elapsed / 1e6, 3),
            "tokens_per_s": round(total_tokens / elapsed, 1),
            "bytes_per_token": round(total_text / total_tokens, 4) if total_tokens else None,
            "encode_mb_per_s": round(total_text / encode_seconds / 1e6, 3) if encode_seconds else None,
            "batch_median_ms": round(statistics.median(batch_times) * 1e3, 2) if batch_times else None,
            "batch_p99_ms": round(
                sorted(batch_times)[min(len(batch_times) - 1, int(len(batch_times) * 0.99))] * 1e3, 2
            ) if batch_times else None,
            "batches": len(batch_times),
            "batch_p50_ms": round(statistics.median(batch_times) * 1e3, 2) if batch_times else None,
            "batch_max_ms": round(max(batch_times) * 1e3, 2) if batch_times else None,
            "batch_mad_ms": (
                round(statistics.median([abs(t - statistics.median(batch_times)) for t in batch_times]) * 1e3, 2)
                if batch_times else None
            ),
            "text_bytes_per_batch_median": statistics.median(batch_bytes_list) if batch_bytes_list else None,
            "tokens_per_batch_median": statistics.median(batch_tokens_list) if batch_tokens_list else None,
        },
        # I2/I4 诊断：批延迟原始样本与 memo 统计（仅 BBPE_DIAG=1 时非零）
        "diag": {
            "batch_times_s": [round(t, 6) for t in batch_times],
            # 注意：getter 是"读取并清零"，不能用 hasattr 探测（hasattr 会触发一次读取并丢弃）。
            "memo": _memo_diag(tok),
        },
        "memory": {
            "stages_mb": stages,
            "torch_imported": "torch" in sys.modules,
            "numpy_imported": "numpy" in sys.modules,
            "peak_rss_mb": round(peak, 1),
            "second_half_over_first_half": round(growth, 3),
            "samples": [[round(t, 2), round(v, 1)] for t, v in sampler.samples][::4],
        },
        "verification": verify,
        "progress": progress,
    }
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    r = report["result"]
    print(f"{args.path:7s} threads={args.threads:<2d} | {r['raw_bytes']/1e9:6.2f} GB | "
          f"{r['elapsed_s']:7.1f}s | {r['mb_per_s_raw']:6.2f} MB/s | "
          f"{r['tokens_per_s']/1e6:6.2f} M tok/s | peak {report['memory']['peak_rss_mb']:.0f} MB | "
          f"rt {verify['checked']-verify['failed']}/{verify['checked']}")
    return 0 if verify["failed"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
