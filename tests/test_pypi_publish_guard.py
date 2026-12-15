"""PyPI 同版本发布一致性守卫测试（本地 HTTP 服务，不访问公网）。"""

from __future__ import annotations

import contextlib
import hashlib
import http.server
import json
import subprocess
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GUARD = ROOT / "scripts" / "pypi_publish_guard.py"


@contextlib.contextmanager
def fake_pypi(routes: dict[str, tuple[int, dict]]):
    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            status, payload = routes.get(self.path, (404, {}))
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):  # silence test output
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def make_dist(tmp_path: Path, files: dict[str, bytes]) -> Path:
    dist = tmp_path / "dist"
    dist.mkdir()
    for name, content in files.items():
        (dist / name).write_bytes(content)
    return dist


def run_guard(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(GUARD), *args],
        capture_output=True,
        text=True,
        check=False,
    )


def test_guard_allows_unpublished_version(tmp_path):
    dist = make_dist(tmp_path, {
        "bbpe_tokenizer_cli-0.5.4-py3-none-manylinux_2_17_x86_64.whl": b"wheel",
        "bbpe_tokenizer_cli-0.5.4.tar.gz": b"sdist",
    })
    with fake_pypi({}) as base:
        new_list = tmp_path / "new.txt"
        proc = run_guard(
            "--package", "bbpe_tokenizer_cli", "--version", "0.5.4",
            "--dist", str(dist), "--index-url", base, "--new-list", str(new_list),
        )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert sorted(new_list.read_text().splitlines()) == [
        "bbpe_tokenizer_cli-0.5.4-py3-none-manylinux_2_17_x86_64.whl",
        "bbpe_tokenizer_cli-0.5.4.tar.gz",
    ]


def test_guard_skips_identical_and_lists_only_missing(tmp_path):
    wheel = "bbpe_tokenizer_cli-0.5.4-py3-none-manylinux_2_17_x86_64.whl"
    sdist = "bbpe_tokenizer_cli-0.5.4.tar.gz"
    dist = make_dist(tmp_path, {wheel: b"wheel", sdist: b"sdist"})
    digest = hashlib.sha256(b"wheel").hexdigest()
    route = {
        "/bbpe_tokenizer_cli/0.5.4/json": (
            200,
            {"urls": [{"filename": wheel, "digests": {"sha256": digest}}]},
        )
    }
    with fake_pypi(route) as base:
        new_list = tmp_path / "new.txt"
        proc = run_guard(
            "--package", "bbpe_tokenizer_cli", "--version", "0.5.4",
            "--dist", str(dist), "--index-url", base,
            "--new-list", str(new_list), "--json",
        )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    data = json.loads(proc.stdout)
    assert data["identical"] == [wheel]
    assert data["missing"] == [sdist]
    assert data["conflicts"] == []
    assert new_list.read_text().splitlines() == [sdist]


def test_guard_rejects_existing_file_with_different_content(tmp_path):
    wheel = "bbpe_tokenizer_cli-0.5.4-py3-none-manylinux_2_17_x86_64.whl"
    dist = make_dist(tmp_path, {wheel: b"new-content"})
    route = {
        "/bbpe_tokenizer_cli/0.5.4/json": (
            200,
            {"urls": [{"filename": wheel, "digests": {"sha256": "0" * 64}}]},
        )
    }
    with fake_pypi(route) as base:
        proc = run_guard(
            "--package", "bbpe_tokenizer_cli", "--version", "0.5.4",
            "--dist", str(dist), "--index-url", base,
        )
    assert proc.returncode == 1
    assert "内容冲突" in proc.stderr
    assert "禁止覆盖或混用" in proc.stderr


def test_guard_rejects_empty_dist_dir(tmp_path):
    dist = tmp_path / "empty"
    dist.mkdir()
    proc = run_guard(
        "--package", "bbpe_tokenizer_cli", "--version", "0.5.4",
        "--dist", str(dist), "--index-url", "http://127.0.0.1:1",
    )
    assert proc.returncode == 1
    assert "没有 wheel/sdist" in proc.stderr
