#!/usr/bin/env python3
"""统一版本口径检查（D06）。

以 Cargo 产品版本为唯一基准，校验：
  1. `Cargo.toml` 的 `[package].version`
  2. `pyproject.toml` 的 `[project].version`
  3. `packaging/cli/pyproject.toml` 的 `[project].version`
  4. 根 `pyproject.toml` 的 `cli` extra 精确绑定 `bbpe_tokenizer_cli==<version>`
  5. `packaging/cli/legal/LICENSE-*` 与仓库根许可证副本保持同步
  6. 可选：显式期望版本（`--expect`，通常来自发布命令或 tag）
  7. 可选：HEAD 上存在精确产品 tag `v<version>`（`--require-tag`）
  8. 可选：工作区干净（`--require-clean`）

同时输出模型格式版本（`src/tokenizer.rs` 的 `FORMAT_VERSION`），用于在报告中
明确区分 **产品版本** 与 **模型格式版本**——二者不是同一个东西：
文档文件名里的 `v2` 是历史实验代号，不是 `format_version`。

退出码：0 = 一致；1 = 存在不一致或要求未满足；2 = 用法/读取错误。

用法：
    python3 scripts/check_version.py
    python3 scripts/check_version.py --json
    python3 scripts/check_version.py --expect 0.5.0 --require-clean --require-tag
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PRODUCT_TAG = re.compile(r"^v(\d+)\.(\d+)\.(\d+)$")


def read_cargo_version(path: Path) -> str:
    text = path.read_text(encoding="utf-8")
    # 只读 [package] 段，避免把依赖版本误当产品版本。
    section = None
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            section = stripped
            continue
        if section == "[package]":
            m = re.match(r'^version\s*=\s*"([^"]+)"', stripped)
            if m:
                return m.group(1)
    raise ValueError("Cargo.toml 的 [package] 段缺少 version")


def read_pyproject_version(path: Path) -> str:
    text = path.read_text(encoding="utf-8")
    section = None
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            section = stripped
            continue
        if section == "[project]":
            m = re.match(r'^version\s*=\s*"([^"]+)"', stripped)
            if m:
                return m.group(1)
    raise ValueError(f"{path.name} 的 [project] 段缺少 version")


def read_pyproject_name(path: Path) -> str:
    text = path.read_text(encoding="utf-8")
    section = None
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            section = stripped
            continue
        if section == "[project]":
            m = re.match(r'^name\s*=\s*"([^"]+)"', stripped)
            if m:
                return m.group(1)
    raise ValueError(f"{path.name} 的 [project] 段缺少 name")


def read_cli_extra_pin(path: Path) -> str:
    """读取根 pyproject `[project.optional-dependencies].cli` 的精确绑定版本。"""
    text = path.read_text(encoding="utf-8")
    section = None
    lines: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            if section == "[project.optional-dependencies]":
                break
            section = stripped
            continue
        if section == "[project.optional-dependencies]":
            lines.append(line)
    block = "\n".join(lines)
    m = re.search(r"(?ms)^cli\s*=\s*\[(.*?)\]", block)
    if not m:
        raise ValueError("pyproject.toml 的 [project.optional-dependencies] 段缺少 cli")
    entries = [
        a or b
        for a, b in re.findall(r'"([^"]+)"|\'([^\']+)\'', m.group(1))
    ]
    if len(entries) != 1:
        raise ValueError(
            f"pyproject.toml 的 cli extra 必须且只能有一项精确绑定，实际={entries}"
        )
    dep = entries[0]
    pin = re.match(r"^bbpe_tokenizer_cli==([0-9][0-9A-Za-z.+!-]*)$", dep)
    if not pin:
        raise ValueError(
            f"pyproject.toml 的 cli extra 必须精确绑定 "
            f"bbpe_tokenizer_cli==<version>，实际={dep!r}"
        )
    return pin.group(1)


def license_copies_in_sync(root: Path) -> tuple[bool, list[str]]:
    problems: list[str] = []
    for name in ("LICENSE-APACHE", "LICENSE-MIT"):
        source = root / name
        copy = root / "packaging" / "cli" / "legal" / name
        try:
            source_bytes = source.read_bytes()
        except OSError as exc:
            problems.append(f"读取根许可证 {name} 失败：{exc}")
            continue
        try:
            copy_bytes = copy.read_bytes()
        except OSError as exc:
            problems.append(f"读取 CLI 许可证副本 packaging/cli/legal/{name} 失败：{exc}")
            continue
        if source_bytes != copy_bytes:
            problems.append(f"许可证副本不一致：packaging/cli/legal/{name} 与根 {name} 不同")
    return not problems, problems


def read_format_version(path: Path) -> int:
    m = re.search(r"^pub const FORMAT_VERSION: u32 = (\d+);", path.read_text(encoding="utf-8"), re.M)
    if not m:
        raise ValueError("src/tokenizer.rs 缺少 FORMAT_VERSION 常量")
    return int(m.group(1))


def git(*args: str) -> str:
    try:
        out = subprocess.run(
            ["git", *args],
            cwd=ROOT,
            check=False,
            capture_output=True,
            text=True,
        )
    except OSError:
        return ""
    return out.stdout.strip() if out.returncode == 0 else ""


def collect(expect: str | None) -> dict:
    problems: list[str] = []
    cli_pyproject = ROOT / "packaging" / "cli" / "pyproject.toml"
    try:
        cargo = read_cargo_version(ROOT / "Cargo.toml")
    except (OSError, ValueError) as exc:
        cargo = None
        problems.append(f"读取 Cargo 版本失败：{exc}")
    try:
        pyproject = read_pyproject_version(ROOT / "pyproject.toml")
    except (OSError, ValueError) as exc:
        pyproject = None
        problems.append(f"读取 pyproject 版本失败：{exc}")
    try:
        cli_name = read_pyproject_name(cli_pyproject)
        cli_version = read_pyproject_version(cli_pyproject)
        if cli_name != "bbpe_tokenizer_cli":
            problems.append(
                f"CLI 包名不一致：packaging/cli/pyproject.toml={cli_name}，期望=bbpe_tokenizer_cli"
            )
    except (OSError, ValueError) as exc:
        cli_version = None
        problems.append(f"读取 CLI pyproject 版本失败：{exc}")
    try:
        cli_extra_pin = read_cli_extra_pin(ROOT / "pyproject.toml")
    except (OSError, ValueError) as exc:
        cli_extra_pin = None
        problems.append(f"读取 cli extra 失败：{exc}")
    license_ok, license_problems = license_copies_in_sync(ROOT)
    problems.extend(license_problems)
    try:
        format_version = read_format_version(ROOT / "src" / "tokenizer.rs")
    except (OSError, ValueError) as exc:
        format_version = None
        problems.append(f"读取模型格式版本失败：{exc}")

    versions = (
        ("Cargo.toml", cargo),
        ("pyproject.toml", pyproject),
        ("packaging/cli/pyproject.toml", cli_version),
    )
    if cargo and pyproject and cargo != pyproject:
        problems.append(f"版本不一致：Cargo.toml={cargo}，pyproject.toml={pyproject}")
    if cargo and cli_version and cargo != cli_version:
        problems.append(
            f"版本不一致：Cargo.toml={cargo}，packaging/cli/pyproject.toml={cli_version}"
        )
    if pyproject and cli_version and pyproject != cli_version:
        problems.append(
            f"版本不一致：pyproject.toml={pyproject}，packaging/cli/pyproject.toml={cli_version}"
        )
    if cargo and cli_extra_pin and cargo != cli_extra_pin:
        problems.append(
            f"CLI extra 绑定版本不一致：cli={cli_extra_pin}，期望={cargo}"
        )
    if expect:
        for label, value in versions:
            if value and value != expect:
                problems.append(f"版本不一致：{label}={value}，期望={expect}")
        if cli_extra_pin and cli_extra_pin != expect:
            problems.append(
                f"CLI extra 绑定版本不一致：cli={cli_extra_pin}，期望={expect}"
            )

    head = git("rev-parse", "HEAD")
    dirty = bool(git("status", "--porcelain"))
    tags_at_head = [t for t in git("tag", "--points-at", "HEAD").splitlines() if t]
    product_tags = [t for t in tags_at_head if PRODUCT_TAG.match(t)]
    expected_tag = f"v{expect or cargo}" if (expect or cargo) else None
    exact_tag_present = bool(expected_tag and expected_tag in product_tags)

    return {
        "cargo_version": cargo,
        "pyproject_version": pyproject,
        "cli_package_version": cli_version,
        "cli_extra_pin": cli_extra_pin,
        "cli_license_files_in_sync": license_ok,
        "model_format_version": format_version,
        "model_format": "bbpe-rs-model",
        "git_head": head or None,
        "git_dirty": dirty,
        "tags_at_head": tags_at_head,
        "product_tags_at_head": product_tags,
        "expected_tag": expected_tag,
        "exact_tag_at_head": exact_tag_present,
        "problems": problems,
    }


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="检查产品版本与模型格式版本口径")
    ap.add_argument("--expect", help="期望的产品版本（不带 v 前缀）")
    ap.add_argument("--require-clean", action="store_true", help="工作区必须干净")
    ap.add_argument("--require-tag", action="store_true", help="HEAD 必须有精确产品 tag v<version>")
    ap.add_argument("--json", action="store_true", help="输出 JSON")
    args = ap.parse_args(argv)

    expect = args.expect
    if expect and expect.startswith("v"):
        expect = expect[1:]

    data = collect(expect)
    problems = data["problems"]

    if args.require_clean and data["git_dirty"]:
        problems.append("工作区不干净：正式发布要求干净检出")
    if args.require_tag and not data["exact_tag_at_head"]:
        problems.append(
            f"HEAD 缺少精确产品 tag {data['expected_tag']}"
            f"（现有产品 tag: {data['product_tags_at_head'] or '无'}）"
        )
    data["ok"] = not problems

    if args.json:
        json.dump(data, sys.stdout, ensure_ascii=False, indent=2)
        sys.stdout.write("\n")
    else:
        print("== 版本口径检查 ==")
        print(f"  产品版本（Cargo）    : {data['cargo_version']}")
        print(f"  产品版本（pyproject）: {data['pyproject_version']}")
        print(f"  产品版本（CLI 包）   : {data['cli_package_version']}")
        print(f"  cli extra 绑定       : {data['cli_extra_pin']}")
        print(f"  许可证副本同步       : {data['cli_license_files_in_sync']}")
        print(f"  模型格式             : {data['model_format']} / format_version={data['model_format_version']}")
        print(f"  HEAD                 : {data['git_head']} (dirty={data['git_dirty']})")
        print(f"  HEAD 产品 tag        : {data['product_tags_at_head'] or '无'}")
        if problems:
            print("  结论: ❌ 不一致")
            for p in problems:
                print(f"    - {p}")
        else:
            print("  结论: ✅ 一致")

    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
