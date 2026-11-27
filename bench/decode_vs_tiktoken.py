#!/usr/bin/env python3
"""bbpe 与 tiktoken 的 decode 吞吐对照。

同一进程、同一文本、交替顺序执行，逐轮取中位数；每次计时都校验
`decode(encode(t)) == t`，避免把错误结果当成速度。

用法：
    python bench/decode_vs_tiktoken.py <model.json> <text_file> \
        [--sizes 200000,2000000,10000000] [--rounds 7] \
        [--tiktoken cl100k_base] [--site /path/to/site-packages] [--json out.json]

    # 只测 bbpe，不加载 tiktoken
    python bench/decode_vs_tiktoken.py output/vocab_150256.json heldout.txt --tiktoken none

说明：
- `--sizes` 是 **UTF-8 字节前缀**，不是字符数；每行报告的是截断后实际字节数。
- `--site` 用于未安装的 wheel（把目录插入 `sys.path`），省略则用当前环境。
- 只测量解码；编码速度用 `bench/200G规模语料/compare_engines.py`。
- 绝对吞吐随机器状态漂移（同配置不同时刻可差 20%+），**只比同一批次内的比值**；
  报告需与提交、机器、依赖版本一起归档。
- 两家 tokenizer 词表不同，同一文本的 token 数不同：`ns/token` 会显示 bbpe 每
  token 更慢，而 `MB/s` 更高，两者的差异来自每个 token 覆盖的字节数。
"""
from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import time


def prefix_by_bytes(raw: bytes, limit: int) -> str:
    """取 raw 的前 limit 个字节，回退到完整 UTF-8 字符边界。"""
    if limit >= len(raw):
        return raw.decode("utf-8")
    cut = limit
    while cut > 0:
        try:
            return raw[:cut].decode("utf-8")
        except UnicodeDecodeError:
            cut -= 1
    return ""


def parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="bbpe vs tiktoken decode 吞吐对照（同批次交替计时）",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("model", help="bbpe 模型 JSON 路径")
    p.add_argument("text", help="UTF-8 文本文件")
    p.add_argument(
        "--sizes",
        default="200000,2000000,10000000",
        help="逗号分隔的字节前缀；超过文件大小的项会被替换为整份文件",
    )
    p.add_argument("--rounds", type=int, default=7, help="每项的计时轮数（取中位数）")
    p.add_argument(
        "--tiktoken",
        default="cl100k_base",
        help="tiktoken 编码名；'none' 表示只测 bbpe",
    )
    p.add_argument("--site", default=None, help="额外插入 sys.path 的 wheel 安装目录")
    p.add_argument("--json", default=None, help="把结果写入 JSON（附环境信息）")
    args = p.parse_args(argv)
    if args.rounds < 1:
        p.error("--rounds 必须 >= 1")
    try:
        args.size_list = sorted({int(s) for s in args.sizes.split(",") if s.strip()})
    except ValueError:
        p.error("--sizes 必须是逗号分隔的整数")
    if not args.size_list or args.size_list[0] <= 0:
        p.error("--sizes 必须包含正整数")
    return args


def load_bbpe(site: str | None):
    if site:
        sys.path.insert(0, site)
    try:
        from bbpe_tokenizer import bbpe_rs
    except (ImportError, AttributeError) as err:
        sys.exit(
            f"无法导入可用的 bbpe_rs 扩展（{err}）：安装 wheel，"
            "或用 --site 指向 wheel 安装目录（源码树里的旧 .so 不算）"
        )

    if not hasattr(bbpe_rs, "BBPETokenizer"):
        sys.exit(f"{bbpe_rs!r} 不是可用的 bbpe_rs 扩展；请安装 wheel 或用 --site")
    return bbpe_rs


def load_tiktoken(name: str):
    """返回 (模块, 编码对象)；name 为 none 时返回 (None, None)。"""
    if name.lower() == "none":
        return None, None
    try:
        import tiktoken
    except ImportError:
        sys.exit("未安装 tiktoken；用 --tiktoken none 可只测 bbpe")
    return tiktoken, tiktoken.get_encoding(name)


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    bbpe_rs = load_bbpe(args.site)
    tik_mod, tik = load_tiktoken(args.tiktoken)

    raw_all = open(args.text, "rb").read()
    try:
        raw_all.decode("utf-8")
    except UnicodeDecodeError as err:
        sys.exit(f"{args.text} 不是合法 UTF-8：{err}")
    tok = bbpe_rs.BBPETokenizer(args.model)

    engines = [("bbpe", tok.encode_ordinary, tok.decode)]
    if tik is not None:
        engines.append(("tiktoken", tik.encode_ordinary, tik.decode))

    total = len(raw_all)
    sizes = [min(s, total) for s in args.size_list]
    if any(s > total for s in args.size_list):
        print(f"注意：有 --sizes 超过文件大小，按 {total} 字节整份测量", file=sys.stderr)

    print("extension :", bbpe_rs.__file__)
    print("python    :", platform.python_version())
    if tik is not None:
        print("tiktoken  :", getattr(tik_mod, "__version__", "?"), args.tiktoken)
    print(f"text      : {args.text} ({total} bytes) | rounds {args.rounds}")

    results = []
    for size in dict.fromkeys(sizes):
        text = prefix_by_bytes(raw_all, size)
        raw = len(text.encode())
        if raw == 0:
            continue
        prepared = []
        for name, encode, decode in engines:
            ids = encode(text)
            if decode(ids) != text:
                raise SystemExit(f"{name} 的 decode(encode(t)) 与原文不一致，测量终止")
            prepared.append((name, ids, decode))

        timings = {name: [] for name, _, _ in prepared}
        for r in range(args.rounds):
            order = prepared if r % 2 == 0 else prepared[::-1]
            for name, ids, decode in order:
                t0 = time.perf_counter()
                out = decode(ids)
                timings[name].append(time.perf_counter() - t0)
                if out != text:
                    raise SystemExit(f"{name} 在第 {r + 1} 轮返回了错误结果")

        row = {"bytes": raw, "engines": {}}
        print(f"\n{raw} bytes ({raw / 1e6:.2f} MB)")
        print(f"  {'impl':9} | {'MB/s':>8} | {'median ms':>9} | {'ns/token':>8} | tokens")
        for name, ids, _ in prepared:
            samples = timings[name]
            med = statistics.median(samples)
            entry = {
                "mb_per_s": raw / med / 1e6,
                "median_s": med,
                "min_s": min(samples),
                "max_s": max(samples),
                "ns_per_token": med / len(ids) * 1e9,
                "tokens": len(ids),
                "bytes_per_token": raw / len(ids),
            }
            row["engines"][name] = entry
            print(
                f"  {name:9} | {entry['mb_per_s']:8.2f} | {med * 1e3:9.2f} | "
                f"{entry['ns_per_token']:8.1f} | {len(ids)}"
            )
        if "bbpe" in row["engines"] and "tiktoken" in row["engines"]:
            ratio = row["engines"]["tiktoken"]["median_s"] / row["engines"]["bbpe"]["median_s"]
            row["bbpe_over_tiktoken_throughput"] = ratio
            print(f"  {'ratio':9} | bbpe/tiktoken 吞吐 = {ratio:.2f}x")
            print(
                f"  {'note':9} | token 数比 bbpe/tiktoken = "
                f"{row['engines']['bbpe']['tokens'] / row['engines']['tiktoken']['tokens']:.3f}x"
            )
        results.append(row)

    if args.json:
        payload = {
            "model": args.model,
            "text": args.text,
            "text_bytes": total,
            "rounds": args.rounds,
            "tiktoken": args.tiktoken,
            "extension": bbpe_rs.__file__,
            "python": platform.python_version(),
            "results": results,
        }
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        print(f"\nJSON 写入 {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
