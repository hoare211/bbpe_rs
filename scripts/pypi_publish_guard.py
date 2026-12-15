#!/usr/bin/env python3
"""PyPI 分阶段发布前的同版本制品一致性守卫。

PyPI 不允许覆盖同版本已上传文件；双发行包分阶段发布时允许“补发未上传文件”，
但不允许同一版本重复触发时上传内容不同的同名制品。

本脚本查询 PyPI JSON API 中目标版本已存在的文件名与 SHA-256：
- 本地文件不存在于远端：列为待上传；
- 远端已存在且 SHA-256 相同：视为已发布一致，可由上传器跳过；
- 远端已存在但 SHA-256 不同：失败退出，拒绝静默覆盖/混用内容。

退出码：0 = 可继续发布；1 = 发现内容冲突或读取/网络错误；2 = 用法错误。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def local_artifacts(dist: Path) -> dict[str, Path]:
    if not dist.is_dir():
        raise ValueError(f"制品目录不存在: {dist}")
    files = sorted(
        p for p in dist.iterdir()
        if p.is_file() and (p.suffix == ".whl" or p.name.endswith(".tar.gz"))
    )
    if not files:
        raise ValueError(f"制品目录中没有 wheel/sdist: {dist}")
    return {p.name: p for p in files}


def fetch_published_files(
    package: str,
    version: str,
    index_url: str = "https://pypi.org/pypi",
    timeout: float = 30.0,
) -> dict[str, str]:
    url = (
        f"{index_url.rstrip('/')}/{urllib.parse.quote(package)}/"
        f"{urllib.parse.quote(version)}/json"
    )
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "bbpe-release-guard/1"},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return {}
        raise RuntimeError(f"查询 PyPI 失败 HTTP {exc.code}: {url}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"查询 PyPI 失败: {url}: {exc.reason}") from exc
    published: dict[str, str] = {}
    for item in payload.get("urls", []):
        filename = item.get("filename")
        digest = (item.get("digests") or {}).get("sha256")
        if filename and digest:
            published[filename] = digest.lower()
    return published


def inspect_release(
    package: str,
    version: str,
    dist: Path,
    index_url: str = "https://pypi.org/pypi",
) -> dict:
    local = local_artifacts(dist)
    published = fetch_published_files(package, version, index_url)
    missing: list[str] = []
    identical: list[str] = []
    conflicts: list[str] = []
    for filename, path in local.items():
        digest = sha256_file(path)
        if filename not in published:
            missing.append(filename)
        elif published[filename] != digest:
            conflicts.append(
                f"{filename}: 远端 sha256={published[filename]}, 本地 sha256={digest}"
            )
        else:
            identical.append(filename)
    return {
        "package": package,
        "version": version,
        "missing": missing,
        "identical": identical,
        "conflicts": conflicts,
        "remote_extra": sorted(set(published) - set(local)),
    }


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="校验 PyPI 同版本已存在制品内容一致性")
    parser.add_argument("--package", required=True, help="PyPI 包名")
    parser.add_argument("--version", required=True, help="目标版本")
    parser.add_argument("--dist", required=True, type=Path, help="本地制品目录")
    parser.add_argument(
        "--index-url",
        default="https://pypi.org/pypi",
        help="PyPI JSON API 根地址（测试可指向本地服务）",
    )
    parser.add_argument(
        "--new-list",
        type=Path,
        help="可选：把尚未上传的文件名逐行写入该文件（供本地发布器跳过已存在文件）",
    )
    parser.add_argument("--json", action="store_true", help="以 JSON 输出检查结果")
    args = parser.parse_args(argv)

    try:
        result = inspect_release(args.package, args.version, args.dist, args.index_url)
    except (OSError, ValueError, RuntimeError, json.JSONDecodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    if args.new_list:
        args.new_list.write_text(
            "".join(f"{name}\n" for name in result["missing"]),
            encoding="utf-8",
        )

    if args.json:
        json.dump(result, sys.stdout, ensure_ascii=False, indent=2)
        sys.stdout.write("\n")
    else:
        print(f"package={result['package']} version={result['version']}")
        for label, key in (
            ("待上传", "missing"),
            ("已存在且一致", "identical"),
            ("远端额外文件", "remote_extra"),
        ):
            files = result[key]
            print(f"{label}: {len(files)}")
            for name in files:
                print(f"  - {name}")
        if result["conflicts"]:
            print("内容冲突：", file=sys.stderr)
            for line in result["conflicts"]:
                print(f"  - {line}", file=sys.stderr)

    if result["conflicts"]:
        print(
            "ERROR: 同版本已存在内容不同的制品；禁止覆盖或混用，请升级版本后重新发布",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
