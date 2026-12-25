#!/usr/bin/env python3
"""CLI 发行包安装产物冒烟验收。

验证原生 `bbpe` CLI wheel / 安装环境：
- wheel 只包含统一入口 `bbpe`，无 API 扩展、无其他别名/工具、无 Rust SBOM；
- 干净环境可独立运行，退出码与最小训练/校验/编解码闭环正确；
- 仅安装 CLI 包时不会引入 `bbpe_tokenizer` Python API。

可由 `scripts/check.sh artifacts`、本地发布脚本和 CI 各平台冒烟调用。
退出码 0 = 全部通过；非 0 = 存在失败。
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

FAILS: list[str] = []
ALIAS_NAMES = (
    "train",
    "sample",
    "sweep",
    "cut",
    "inspect",
    "compare",
    "encode",
    "decode",
    "train_vocab",
    "sample_corpus",
    "sweep_vocab",
    "cut_vocab",
    "inspect_model",
    "compare_merges",
    "bench",
    "bbpe_jsonl_bench",
    "run_real_data",
    "freeze_probe",
    "bench_attribution",
)


def check(name: str, fn) -> None:
    try:
        detail = fn()
    except BaseException as exc:  # noqa: BLE001 - 冒烟脚本需要把所有失败转成报告
        FAILS.append(f"{name}: {type(exc).__name__}: {exc}")
        print(f"FAIL {name}: {type(exc).__name__}: {exc}")
        return
    print(f"PASS {name}{(' | ' + detail) if detail else ''}")


def run_bin(
    binary: Path, args: list[str], cwd: Path, timeout: int = 120, *, stdin: str | None = None
) -> subprocess.CompletedProcess:
    return subprocess.run(
        [str(binary), *args],
        cwd=cwd,
        input=stdin,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        check=False,
    )


def inspect_wheel(wheel: Path, expected_version: str | None) -> str:
    with zipfile.ZipFile(wheel) as archive:
        names = archive.namelist()
        scripts = [n for n in names if ".data/scripts/" in n]
        basenames = [Path(n).name for n in scripts]
        assert len(scripts) == 1, f"wheel 必须只包含一个可执行文件，实际={basenames}"
        assert basenames[0] in {"bbpe", "bbpe.exe"}, f"意外入口: {basenames[0]}"
        assert not any(
            n.startswith("bbpe_tokenizer/") or n.endswith((".so", ".pyd", ".dll", ".dylib"))
            for n in names
        ), f"CLI wheel 不应包含 Python 扩展/模块: {names}"
        assert not any("sboms/" in n for n in names), "CLI wheel 不应携带 Rust SBOM"
        metadata_names = [n for n in names if n.endswith(".dist-info/METADATA")]
        wheel_names = [n for n in names if n.endswith(".dist-info/WHEEL")]
        assert len(metadata_names) == 1 and len(wheel_names) == 1, "wheel 元数据不完整"
        metadata = archive.read(metadata_names[0]).decode("utf-8")
        fields: dict[str, list[str]] = {}
        for line in metadata.splitlines():
            if not line or line.startswith(" ") or ":" not in line:
                continue
            key, value = line.split(":", 1)
            fields.setdefault(key, []).append(value.strip())
        assert fields.get("Name") == ["bbpe_tokenizer_cli"], f"包名异常: {fields.get('Name')}"
        version = (fields.get("Version") or [""])[0]
        if expected_version:
            assert version == expected_version, f"版本异常: {version} != {expected_version}"
        assert not fields.get("Requires-Dist"), f"CLI 包不应有依赖: {fields.get('Requires-Dist')}"
        assert fields.get("Requires-Python") == [">=3.9"], fields.get("Requires-Python")
        wheel_meta = archive.read(wheel_names[0]).decode("utf-8")
        assert "Root-Is-Purelib: false" in wheel_meta, wheel_meta
        tags = [line.split(":", 1)[1].strip() for line in wheel_meta.splitlines() if line.startswith("Tag:")]
        assert tags and all(tag.startswith("py3-none-") for tag in tags), f"wheel tag 异常: {tags}"
    return f"version={version} scripts={basenames}"


def locate_binary(prefix: Path | None, explicit: str | None) -> Path | None:
    if explicit:
        binary = Path(explicit)
    elif prefix is not None:
        if os.name == "nt":
            binary = prefix / "Scripts" / "bbpe.exe"
        else:
            binary = prefix / "bin" / "bbpe"
    else:
        return None
    assert binary.is_file(), f"可执行文件不存在: {binary}"
    if prefix is not None:
        real_prefix = os.path.realpath(prefix) + os.sep
        assert os.path.realpath(binary).startswith(real_prefix), (
            f"可执行文件不在安装前缀内: {binary} (prefix={prefix})"
        )
    return binary


def extract_wheel_binary(wheel: Path, destination: Path) -> Path:
    with zipfile.ZipFile(wheel) as archive:
        scripts = [n for n in archive.namelist() if ".data/scripts/" in n]
        assert len(scripts) == 1, f"wheel 必须只包含一个可执行文件: {scripts}"
        out = destination / Path(scripts[0]).name
        out.write_bytes(archive.read(scripts[0]))
        os.chmod(out, 0o755)
    return out


def check_install_isolation(prefix: Path, expected_version: str | None) -> str:
    assert os.path.realpath(sys.prefix) == os.path.realpath(prefix), (
        f"冒烟脚本必须使用目标 venv 的 Python: sys.prefix={sys.prefix}, prefix={prefix}"
    )
    dist_version = importlib.metadata.version("bbpe_tokenizer_cli")
    if expected_version:
        assert dist_version == expected_version, f"dist 版本异常: {dist_version}"
    requires = importlib.metadata.requires("bbpe_tokenizer_cli") or []
    assert not requires, f"CLI 包不应声明依赖: {requires}"
    scripts_dir = prefix / ("Scripts" if os.name == "nt" else "bin")
    forbidden = []
    for name in ALIAS_NAMES:
        for candidate in (name, f"{name}.exe"):
            if (scripts_dir / candidate).exists():
                forbidden.append(candidate)
    assert not forbidden, f"安装了意外命令: {forbidden}"
    return f"dist={dist_version}"


def main(argv: list[str]) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except (OSError, ValueError):
                pass
    parser = argparse.ArgumentParser()
    parser.add_argument("--expect-prefix", help="CLI 安装所在隔离 venv 前缀")
    parser.add_argument("--expect-version", help="期望的产品版本")
    parser.add_argument("--bin", help="直接指定 bbpe 可执行文件（容器/独立冒烟）")
    parser.add_argument("--wheel", help="可选：校验 CLI wheel 内容")
    args = parser.parse_args(argv)

    print("== CLI 安装产物冒烟 ==")
    print(f"python: {sys.version.split()[0]} | platform: {os.name}")
    prefix = Path(args.expect_prefix) if args.expect_prefix else None

    if args.wheel:
        check("wheel-contents", lambda: inspect_wheel(Path(args.wheel), args.expect_version))
    if prefix and sys.executable:
        check("install-isolation", lambda: check_install_isolation(prefix, args.expect_version))

    tmp_obj = tempfile.TemporaryDirectory(prefix="bbpe_cli_smoke_")
    with tmp_obj as tmp_name:
        root = Path(tmp_name)
        binary: Path | None = None

        def resolve_binary():
            nonlocal binary
            binary = locate_binary(prefix, args.bin)
            if binary is None and args.wheel:
                binary = extract_wheel_binary(Path(args.wheel), root)
            assert binary is not None, "需要 --bin、--expect-prefix 或 --wheel"
            return str(binary)

        check("binary-present", resolve_binary)
        if binary is None:
            print(f"\n❌ CLI 冒烟失败 {len(FAILS)} 项")
            for failure in FAILS:
                print(f"  - {failure}")
            return 1
        assert binary is not None
        binary = binary.resolve()

        if prefix:
            def api_not_installed():
                proc = subprocess.run(
                    [sys.executable, "-I", "-c", "import bbpe_tokenizer"],
                    cwd=root,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                assert proc.returncode != 0, "仅安装 CLI 时不应能 import bbpe_tokenizer"
                return "api absent"

            check("api-not-installed", api_not_installed)

        def help_ok():
            proc = run_bin(binary, ["--help"], root)
            assert proc.returncode == 0, f"exit={proc.returncode} stderr={proc.stderr[-300:]}"
            assert "train" in proc.stdout and "sweep" in proc.stdout, proc.stdout[:300]
            return "help exit 0"

        check("help", help_ok)

        def subcommand_help():
            before = set(root.iterdir())
            for name in ("train", "sample", "inspect", "encode", "decode", "compare", "cut", "sweep"):
                direct = run_bin(binary, [name, "--help"], root)
                short = run_bin(binary, [name, "-h"], root)
                routed = run_bin(binary, ["help", name], root)
                for proc in (direct, short, routed):
                    assert proc.returncode == 0 and not proc.stderr, (name, proc.stderr)
                    assert f"bbpe {name}" in proc.stdout, (name, proc.stdout)
                assert direct.stdout == short.stdout == routed.stdout, name
            assert set(root.iterdir()) == before, "帮助命令不得写文件"
            return "8 个子命令帮助一致"

        check("subcommand-help", subcommand_help)

        def program_version():
            proc = run_bin(binary, ["--version"], root)
            assert proc.returncode == 0 and not proc.stderr, proc.stderr
            name, version = proc.stdout.split()
            assert name == "bbpe" and version[0].isdigit(), proc.stdout
            if args.expect_version:
                assert version == args.expect_version, proc.stdout
            return version

        check("program-version", program_version)

        def noargs_exit_2():
            proc = run_bin(binary, [], root)
            assert proc.returncode == 2, f"exit={proc.returncode}"
            assert proc.stderr or proc.stdout, "无参数应有用法输出"
            return "exit 2"

        check("noargs-exit-2", noargs_exit_2)

        def unknown_exit_1():
            proc = run_bin(binary, ["definitely-not-a-command"], root)
            assert proc.returncode == 1, f"exit={proc.returncode}"
            return "exit 1"

        check("unknown-command", unknown_exit_1)

        corpus = root / "corpus.txt"
        corpus.write_text(
            "hello world 你好世界\n" * 100
            + "byte level bpe tokenizer test abc 123\n" * 100,
            encoding="utf-8",
        )
        model = root / "vocab.json"

        def train_model():
            proc = run_bin(
                binary,
                ["train", "--format", "text", "--input", str(corpus),
                 "--vocab", "270", "--output", str(model)],
                root,
            )
            assert proc.returncode == 0, f"exit={proc.returncode} stderr={proc.stderr[-500:]}"
            assert model.is_file() and model.stat().st_size > 0, "模型未写出"
            return f"model={model.stat().st_size}B"

        check("train", train_model)

        if model.is_file():
            def validate_model():
                proc = run_bin(binary, ["inspect", str(model), "--validate-only"], root)
                assert proc.returncode == 0, f"exit={proc.returncode} stderr={proc.stderr[-500:]}"
                return "validate-only exit 0"

            check("inspect-validate", validate_model)

            def roundtrip():
                enc = run_bin(
                    binary,
                    ["encode", "--model", str(model), "--text", "hello world", "--json"],
                    root,
                )
                assert enc.returncode == 0, f"encode exit={enc.returncode} stderr={enc.stderr[-500:]}"
                data = json.loads(enc.stdout.strip())
                ids = data["ids"]
                assert ids and data["tokens"], data
                dec = run_bin(
                    binary,
                    ["decode", "--model", str(model), "--ids", ",".join(map(str, ids))],
                    root,
                )
                assert dec.returncode == 0, f"decode exit={dec.returncode} stderr={dec.stderr[-500:]}"
                assert dec.stdout.strip() == "hello world", dec.stdout
                return f"ids={ids}"

            check("encode-decode-roundtrip", roundtrip)

            def raw_pipeline():
                for text in ("", "中文\n下一行"):
                    enc = run_bin(
                        binary, ["encode", "--model", str(model), "--text", text, "--json"], root
                    )
                    assert enc.returncode == 0, enc.stderr
                    dec = run_bin(
                        binary, ["decode", "--model", str(model), "--ids-stdin", "--raw"],
                        root, stdin=enc.stdout,
                    )
                    assert dec.returncode == 0 and dec.stdout == text, (dec.stdout, dec.stderr)
                bad = run_bin(
                    binary, ["decode", "--model", str(model), "--ids-stdin", "--raw"],
                    root, stdin='{"ids":[123456789]}',
                )
                assert bad.returncode != 0 and not bad.stdout, (bad.stdout, bad.stderr)
                return "空串、多行 UTF-8、未知 ID"

            check("encode-json-decode-stdin", raw_pipeline)

    if FAILS:
        print(f"\n❌ CLI 安装产物冒烟失败 {len(FAILS)} 项")
        for failure in FAILS:
            print(f"  - {failure}")
        return 1
    print("\n✅ CLI 安装产物冒烟全部通过")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
