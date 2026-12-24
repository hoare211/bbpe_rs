#!/usr/bin/env python3
"""安装产物冒烟验收（D03/D06）。

在**源码树之外**验证 wheel 安装后的包能独立完成最小闭环：
导入来源、训练、保存、加载、编解码、checkpoint 往返、配置优先级，
以及基础包不会因缺失 torch/transformers 而不可用。

本脚本由 `scripts/check.sh artifacts` 在隔离 venv 中调用，也可手工执行：
    <venv>/bin/python tests/installed_artifact_smoke.py --expect-prefix <venv>
    <venv>/bin/python tests/installed_artifact_smoke.py --cli ./target/release/bbpe

退出码 0 = 全部通过；非 0 = 存在失败。输出逐项 PASS/FAIL，便于归档。
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import subprocess
import sys
import tempfile
from pathlib import Path

FAILS: list[str] = []


def check(name: str, fn) -> None:
    try:
        detail = fn()
    except BaseException as exc:  # noqa: BLE001 - 冒烟脚本需要把所有失败转成报告
        FAILS.append(f"{name}: {type(exc).__name__}: {exc}")
        print(f"FAIL {name}: {type(exc).__name__}: {exc}")
        return
    print(f"PASS {name}{(' | ' + detail) if detail else ''}")


def under(path: str | os.PathLike[bytes] | os.PathLike[str], prefix: str) -> bool:
    return os.path.realpath(os.fspath(path)).startswith(os.path.realpath(prefix) + os.sep)


def validate_release_features(module: object) -> str:
    """要求真实产物显式导出空 list[str]；Python -O 下同样拒绝不安全产物。"""
    try:
        enabled = getattr(module, "EXPERIMENTAL_FEATURES")
    except AttributeError as exc:
        raise RuntimeError("发布产物缺少 EXPERIMENTAL_FEATURES 元数据") from exc
    if not isinstance(enabled, list) or any(not isinstance(item, str) for item in enabled):
        raise TypeError("EXPERIMENTAL_FEATURES 必须为 list[str]")
    if enabled:
        raise RuntimeError(
            "发布产物不得携带实验特性（会关闭推理取消检查点）：" + ", ".join(enabled)
        )
    return "无实验特性"


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--expect-prefix", help="要求包与扩展都安装在该前缀下（隔离 venv）")
    ap.add_argument("--expect-version", help="要求 __version__ 等于该值")
    ap.add_argument("--cli", help="可选：CLI 可执行文件路径，验证跨端截断、校验及编解码")
    args = ap.parse_args(argv)

    print("== 安装产物冒烟 ==")
    print(f"python: {sys.version.split()[0]} | platform: {platform.platform()}")
    print(f"cwd: {os.getcwd()}")

    # torch 隔离性必须在 import 之前判断（惰性导入不应拉入可选栈）。
    check("optional-deps-not-imported", lambda: _assert_no_optional())

    import bbpe_tokenizer
    from bbpe_tokenizer import (
        BBPETrainer,
        BBPETokenizer,
        BBTokenizer,
        Encoding,
        TextFileReader,
        TokenizerGlobalConfig,
        TrainerConfig,
        __version__,
    )

    check("package-origin", lambda: _assert_origin(bbpe_tokenizer.__file__, args.expect_prefix))
    check("version", lambda: _assert_version(__version__, args.expect_version))

    from bbpe_tokenizer import bbpe_rs

    check("no-experimental-features", lambda: validate_release_features(bbpe_rs))

    tmp = tempfile.TemporaryDirectory(prefix="bbpe_artifact_smoke_")
    root = Path(tmp.name)

    def quickstart_examples():
        repo = Path(__file__).resolve().parents[1]
        for path in ("README.md", "README.zh-CN.md", "docs/使用说明.md"):
            source = (repo / path).read_text(encoding="utf-8")
            snippet = re.search(r"^```python\n(.*?)^```$", source, re.MULTILINE | re.DOTALL)
            assert snippet, f"{path} 缺少 Python 示例"
            result = subprocess.run(
                [sys.executable, "-I", "-c", snippet.group(1)],
                cwd=root, capture_output=True, text=True, timeout=60,
            )
            assert result.returncode == 0, f"{path}: {result.stderr[-1200:]}"
        return "三个入门示例独立执行"

    if args.expect_prefix:
        check("installed-quickstart-examples", quickstart_examples)
    corpus = root / "corpus.txt"
    corpus.write_text(
        "".join(
            f"字节级 BPE 训练样本 序号{i} abcdef0123456789 中文语言文字处理\n"
            for i in range(2000)
        ),
        encoding="utf-8",
    )
    model = root / "tokenizer.json"

    def train_and_save():
        t = BBPETrainer(TrainerConfig(400).with_special_tokens(["<|im_end|>"]))
        t.train(TextFileReader(str(corpus)))
        assert t.is_trained()
        t.save(str(model))
        return f"model={model.stat().st_size}B"

    check("train-save", train_and_save)

    def raw_roundtrip():
        assert BBPETokenizer is bbpe_rs.BBPETokenizer
        assert Encoding is bbpe_rs.Encoding
        core = BBPETokenizer(model)
        text = "中文 abc 0123"
        encoding = core.encode(text)
        assert isinstance(encoding, Encoding)
        assert core.decode(encoding.ids) == text
        assert encoding.offsets[0][0] == 0
        assert encoding.offsets[-1][1] == len(text.encode("utf-8"))
        return f"ids={len(encoding.ids)}"

    check("rust-encode-decode", raw_roundtrip)

    ckpt = root / "checkpoint"

    def checkpoint_roundtrip():
        from bbpe_tokenizer import bbpe_rs

        core = bbpe_rs.BBPETokenizer(str(model))
        tok = BBTokenizer(core, TokenizerGlobalConfig())
        tok.config.model_max_length = 4096
        tok.save_pretrained(str(ckpt))
        assert (ckpt / "tokenizer.json").exists()
        assert (ckpt / "tokenizer_config.json").exists()
        reloaded = BBTokenizer.from_pretrained(str(ckpt))
        assert reloaded.config.model_max_length == 4096
        text = "checkpoint 往返 <|im_end|>"
        assert reloaded.encode(text, allowed_special=["all"]).ids == tok.encode(
            text, allowed_special=["all"]
        ).ids
        snapshot = json.loads((ckpt / "tokenizer.json").read_text(encoding="utf-8"))
        assert "_bbpe_config" in snapshot, "checkpoint 必须内嵌 _bbpe_config"
        return "embedded config ok"

    check("checkpoint-roundtrip", checkpoint_roundtrip)

    def embedded_config_wins():
        # 内嵌配置是权威快照：删除外部配置后仍应保留修改过的值。
        (ckpt / "tokenizer_config.json").unlink()
        reloaded = BBTokenizer.from_pretrained(str(ckpt))
        assert reloaded.config.model_max_length == 4096, "外部配置缺失时必须以 _bbpe_config 为准"
        return "external config removed, embedded still authoritative"

    check("embedded-config-priority", embedded_config_wins)

    def dlpack_contract():
        import bbpe_tokenizer as package
        from bbpe_tokenizer import bbpe_rs
        assert not any(name.startswith('_bench_dlpack') for name in dir(bbpe_rs))
        tokenizer = BBTokenizer.from_pretrained(str(ckpt))
        for result in (tokenizer.encode_ordinary_dlpack('smoke'),
                       tokenizer.encode_ordinary_parallel_dlpack('smoke', num_threads=2)):
            assert isinstance(result, package.DLPackTokens)
            assert len(result) > 0 and result.__dlpack_device__() == (1, 0)
            capsule = result.__dlpack__(max_version=(1, 0))
            del capsule
            assert result._release_count() == 1
            try:
                result.__dlpack__()
            except BufferError:
                pass
            else:
                raise AssertionError('repeated export accepted')
        return 'protocol object, no test hooks, single consumption'

    check("dlpack-contract", dlpack_contract)

    if args.cli:
        cli = Path(args.cli).resolve()

        def invoke(*argv: str):
            out = subprocess.run(
                [str(cli), *argv], cwd=root, capture_output=True, text=True, timeout=60,
            )
            assert out.returncode == 0, f"退出码 {out.returncode}: {out.stderr[-500:]}"
            return out.stdout

        def cli_cut_inspect_encode():
            cut = root / "cut.json"
            invoke("cut", "--model", str(model), "--output", str(cut), "--vocab", "257")
            info = json.loads(invoke("inspect", str(cut), "--validate-only", "--json"))
            assert info["valid"]
            assert info["target_vocab_size"] == 400
            assert info["actual_merges"] == 1 and info["ordinary_vocab_size"] == 257
            assert info["special_token_count"] == 1 and info["vocab_size"] == 258
            core = BBPETokenizer(cut)
            assert core.vocab_size == info["vocab_size"]
            assert core.id_span == info["id_span"] == 400
            text = "多行中文\n测试"
            expected = core.encode(text)
            actual = json.loads(invoke("encode", "--model", str(cut), "--text", text, "--json"))
            assert actual["ids"] == expected.ids and actual["offsets"] == [list(o) for o in expected.offsets]
            assert core.decode(actual["ids"]) == text
            return "257 普通项 + 1 special，保留 400 行 ID 跨度"

        check("python-train-cli-cut-inspect-encode", cli_cut_inspect_encode)

        def sampling_contract():
            py_sample, cli_sample = root / "py-sample.txt", root / "cli-sample.txt"
            cli_model = root / "cli-sampled.json"
            cli_args = (
                "train", "--input", str(corpus), "--output", str(cli_model),
                "--format", "text", "--vocab", "280", "--max-bytes", "1",
                "--sample-out", str(cli_sample), "--json",
            )
            py_sample.write_bytes(b"OLD")
            cli_sample.write_bytes(b"OLD")
            trainer = BBPETrainer(TrainerConfig(280))
            try:
                trainer.train(TextFileReader(corpus), max_bytes=1, sample_out=py_sample)
            except ValueError as exc:
                assert "sample_rate" in str(exc), str(exc)
            else:
                raise AssertionError("Python 无采样率时未拒绝孤立采样选项")
            invalid = subprocess.run(
                [str(cli), *cli_args], cwd=root, capture_output=True, text=True, timeout=60,
            )
            assert invalid.returncode != 0 and "--sample-rate" in invalid.stderr
            assert py_sample.read_bytes() == cli_sample.read_bytes() == b"OLD"
            assert not cli_model.exists()
            trainer.train(TextFileReader(corpus), sample_rate=1.0, max_bytes=1, sample_out=py_sample)
            summary = json.loads(invoke(*cli_args, "--sample-rate", "1"))
            assert summary["corpus"]["total_lines"] == 1
            with corpus.open("rb") as stream:
                assert py_sample.read_bytes() == cli_sample.read_bytes() == stream.readline()
            return "拒绝孤立采样选项，显式采样时两端均保留第一整行"

        check("python-cli-sampling-contract", sampling_contract)

    tmp.cleanup()

    if FAILS:
        print(f"\n❌ 安装产物冒烟失败 {len(FAILS)} 项")
        for f in FAILS:
            print(f"  - {f}")
        return 1
    print("\n✅ 安装产物冒烟全部通过")
    return 0


def _assert_no_optional() -> str:
    forbidden = [m for m in ("torch", "transformers") if m in sys.modules]
    assert not forbidden, f"基础导入不应拉入可选依赖: {forbidden}"
    return "no torch/transformers"


def _assert_origin(pkg_file: str, prefix: str | None) -> str:
    assert "$" not in pkg_file
    if prefix:
        assert under(pkg_file, prefix), f"包来源不在安装前缀内: {pkg_file} (prefix={prefix})"
    assert "/python/bbpe_tokenizer/" not in pkg_file.replace(os.sep, "/"), (
        f"导入到了源码树而不是安装产物: {pkg_file}"
    )
    return pkg_file


def _assert_version(actual: str, expected: str | None) -> str:
    assert actual and actual != "0.0.0+unknown", "无法确定安装包版本"
    if expected:
        assert actual == expected, f"版本不一致: installed={actual}, expected={expected}"
    return actual


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
