"""D06：版本口径与发布策略回归。

这些测试只读仓库与运行脚本，不创建 tag、不打包、不清空 dist。
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

try:
    import tomllib
except ModuleNotFoundError:
    # Python 3.9–3.10 的测试环境需安装 tomli；不能因缺少解析器静默放行。
    import tomli as tomllib

ROOT = Path(__file__).resolve().parents[1]
CHECK_VERSION = ROOT / "scripts" / "check_version.py"


def run_check(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(CHECK_VERSION), *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )


def cargo_version() -> str:
    text = (ROOT / "Cargo.toml").read_text(encoding="utf-8")
    section = None
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("["):
            section = stripped
            continue
        if section == "[package]":
            m = re.match(r'^version\s*=\s*"([^"]+)"', stripped)
            if m:
                return m.group(1)
    raise AssertionError("Cargo.toml 缺少 [package].version")


def test_version_sources_are_consistent():
    proc = run_check("--json")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    data = json.loads(proc.stdout)
    assert data["ok"] is True, data["problems"]
    assert data["cargo_version"] == data["pyproject_version"] == cargo_version()
    assert data["cli_package_version"] == cargo_version()
    assert data["cli_extra_pin"] == cargo_version()
    assert data["cli_license_files_in_sync"] is True
    # 模型格式版本与产品版本是不同口径，必须显式可见
    assert data["model_format"] == "bbpe-rs-model"
    assert data["model_format_version"] == 1


def test_version_mismatch_is_actionable():
    proc = run_check("--expect", "9.9.9", "--json")
    assert proc.returncode == 1, "期望版本不一致时必须失败"
    data = json.loads(proc.stdout)
    assert data["ok"] is False
    assert any("9.9.9" in p for p in data["problems"]), data["problems"]


def test_require_clean_reports_dirty_workspace():
    dirty = bool(
        subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        ).stdout.strip()
    )
    proc = run_check("--require-clean", "--json")
    data = json.loads(proc.stdout)
    assert data["git_dirty"] is dirty
    if dirty:
        assert proc.returncode == 1
        assert any("工作区不干净" in p for p in data["problems"])
    else:
        assert proc.returncode == 0


def test_require_tag_matches_repository_state():
    proc = run_check("--require-tag", "--json")
    data = json.loads(proc.stdout)
    if data["exact_tag_at_head"]:
        assert proc.returncode == 0, data["problems"]
    else:
        assert proc.returncode == 1
        assert any("tag" in p for p in data["problems"]), data["problems"]


def test_python_package_version_matches_cargo():
    import bbpe_tokenizer

    assert bbpe_tokenizer.__version__ == cargo_version()


def test_check_script_requires_machine_report_generation():
    text = (ROOT / "scripts" / "check.sh").read_text(encoding="utf-8")
    assert "summary.json 生成失败" in text
    assert "|| true" not in text[text.index("# 机读汇总"):text.index("echo\nif [ \"$FAILED\"", text.index("# 机读汇总"))]


def test_check_script_usage_and_unknown_group():
    check = ROOT / "scripts" / "check.sh"
    no_arg = subprocess.run(
        ["bash", str(check)], capture_output=True, text=True, check=False
    )
    assert no_arg.returncode == 2, "未指定检查组应以用法错误退出"
    assert "至少指定一个检查组" in no_arg.stderr

    unknown = subprocess.run(
        ["bash", str(check), "no-such-group"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert unknown.returncode == 2
    assert "未知检查组" in unknown.stderr

    help_out = subprocess.run(
        ["bash", str(check), "--help"], capture_output=True, text=True, check=False
    )
    assert help_out.returncode == 0
    assert "scripts/check.sh rust" in help_out.stdout


def test_release_script_help_documents_strict_mode():
    proc = subprocess.run(
        ["bash", str(ROOT / "scripts" / "release.sh"), "--help"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "--strict" in proc.stdout
    assert "BUDGET" not in proc.stdout  # 防止误把 bench 预算开关混进发布脚本


def test_strict_release_runs_all_candidate_gates():
    text = (ROOT / "scripts" / "release.sh").read_text(encoding="utf-8")
    assert "scripts/check.sh rust rust-msrv python-base inference-cpu artifacts release" in text


def test_artifact_smoke_includes_cli_validation():
    text = (ROOT / "scripts" / "check.sh").read_text(encoding="utf-8")
    assert 'run_step artifacts build-cli 1' in text
    assert '--cli "$ROOT/target/release/bbpe"' in text


def test_saved_model_declares_format_version(tmp_path):
    from bbpe_tokenizer import BBPETrainer, TextFileReader, TrainerConfig

    corpus = tmp_path / "corpus.txt"
    corpus.write_text("中文 abc 123\n" * 200, encoding="utf-8")
    trainer = BBPETrainer(TrainerConfig(300))
    trainer.train(TextFileReader(str(corpus)))
    model = tmp_path / "tokenizer.json"
    trainer.save(str(model))

    data = json.loads(model.read_text(encoding="utf-8"))
    assert data["format"] == "bbpe-rs-model"
    assert data["format_version"] == 1
    # 模型文件不承载产品版本字段；产品版本只由包元数据/发布清单定义
    assert "product_version" not in data


def gate_sandbox(tmp_path, toolchains="1.85.0-test-host"):
    (tmp_path / "scripts").mkdir()
    shutil.copy2(ROOT / "scripts/check.sh", tmp_path / "scripts/check.sh")
    (tmp_path / "Cargo.toml").write_text('rust-version = "1.85"\n', encoding="utf-8")
    tools = tmp_path / "bin"
    tools.mkdir()
    calls = tmp_path / "calls"
    for name, body in {
        "rustup": f"printf '%s\\n' '{toolchains}'\n",
        "cargo": 'printf \'%s\\n\' "$*" >> "$GATE_CALLS"\n',
    }.items():
        tool = tools / name
        tool.write_text("#!/bin/sh\n" + body, encoding="utf-8")
        tool.chmod(0o755)
    env = dict(os.environ, PATH=str(tools) + os.pathsep + os.environ["PATH"],
               BBPE_PYTHON=sys.executable, BBPE_CHECK_LOG_DIR=str(tmp_path / "report"),
               GATE_CALLS=str(calls))
    env.pop("BBPE_MSRV", None)
    return env, calls


def run_sandbox_gate(tmp_path, env):
    return subprocess.run(
        ["bash", str(tmp_path / "scripts/check.sh"), "rust-msrv"],
        env=env, capture_output=True, text=True, check=False,
    )


def test_report_write_failure_fails_gate(tmp_path):
    env, calls = gate_sandbox(tmp_path)
    (tmp_path / "report/summary.json").mkdir(parents=True)
    proc = run_sandbox_gate(tmp_path, env)
    assert calls.exists(), proc.stdout + proc.stderr
    assert proc.returncode == 1
    assert "summary.json 生成失败" in proc.stderr


def test_msrv_accepts_minor_alias_for_declared_minor(tmp_path):
    env, calls = gate_sandbox(tmp_path, "1.850.0-wrong\n1.85-test-host")
    proc = run_sandbox_gate(tmp_path, env)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    commands = calls.read_text()
    assert "+1.85-test-host check" in commands
    assert "+1.850.0" not in commands
    summary = json.loads((tmp_path / "report/summary.json").read_text())
    assert summary["conclusion"] == "pass"
    assert len(summary["steps"]) == 2


def test_msrv_accepts_latest_patch_for_declared_minor(tmp_path):
    env, calls = gate_sandbox(tmp_path, "1.850.0-wrong\n1.85.1-test-host")
    proc = run_sandbox_gate(tmp_path, env)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    commands = calls.read_text()
    assert "+1.85.1-test-host check" in commands
    assert "+1.850.0" not in commands
    summary = json.loads((tmp_path / "report/summary.json").read_text())
    assert summary["conclusion"] == "pass"
    assert len(summary["steps"]) == 2


def test_missing_declared_msrv_fails_instead_of_using_old_version(tmp_path):
    env, calls = gate_sandbox(tmp_path, "1.84.0-test-host")
    proc = run_sandbox_gate(tmp_path, env)
    assert proc.returncode == 1
    assert not calls.exists()
    summary = json.loads((tmp_path / "report/summary.json").read_text())
    assert summary["conclusion"] == "fail"


def test_strict_candidate_environment_cannot_skip_or_override_msrv(tmp_path):
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    checker = scripts / "check.sh"
    checker.write_text(
        '#!/bin/sh\n[ "$BBPE_ALLOW_MISSING_INFERENCE" = 0 ] || exit 10\n'
        '[ -z "${BBPE_MSRV+x}" ] || exit 11\n'
        '[ "$*" = "rust rust-msrv python-base inference-cpu artifacts release" ]\n'
    )
    checker.chmod(0o755)
    text = (ROOT / "scripts/release.sh").read_text()
    start = text.index("  env -u BBPE_MSRV")
    command = text[start:text.index("\nelse", start)]
    env = dict(os.environ, BBPE_ALLOW_MISSING_INFERENCE="1", BBPE_MSRV="stable")
    proc = subprocess.run(["bash", "-c", command], cwd=tmp_path, env=env)
    assert proc.returncode == 0


EXPERIMENT_FLAG = "experiment-no-cancel-checks"


def _read_toml(path: Path) -> dict:
    with path.open("rb") as source:
        return tomllib.load(source)


def _feature_closure(features: dict, selected: list[str]) -> set[str]:
    enabled = set()
    pending = list(selected)
    while pending:
        feature = pending.pop()
        if feature not in enabled:
            enabled.add(feature)
            pending.extend(features.get(feature, []))
    return enabled


def release_input_offenders(root: Path) -> list[str]:
    """辅助静态门禁：覆盖默认闭包、maturin 显式输入及递归发布脚本/CI。"""
    features = _read_toml(root / "Cargo.toml").get("features", {})
    offenders = []
    if EXPERIMENT_FLAG in _feature_closure(features, ["default"]):
        offenders.append("Cargo.toml: default features 闭包启用实验特性")
    maturin = _read_toml(root / "pyproject.toml").get("tool", {}).get("maturin", {})
    if maturin.get("all-features") or EXPERIMENT_FLAG in _feature_closure(
        features, maturin.get("features", [])
    ):
        offenders.append("pyproject.toml: tool.maturin 发布输入启用实验特性")
    candidates = [
        path for path in (root / "scripts").rglob("*")
        if path.is_file() and path.suffix in {"", ".sh", ".bash", ".py"}
    ] + [
        path for path in (root / ".github" / "workflows").rglob("*")
        if path.is_file() and path.suffix in {".yml", ".yaml"}
    ]
    for path in sorted(candidates):
        for lineno, line in enumerate(
            path.read_text(encoding="utf-8", errors="replace").splitlines(), 1
        ):
            stripped = line.strip()
            if EXPERIMENT_FLAG in stripped and not stripped.startswith("#"):
                offenders.append(f"{path.relative_to(root)}:{lineno}: {stripped}")
    return offenders


def test_experiment_feature_is_not_a_release_input():
    offenders = release_input_offenders(ROOT)
    assert not offenders, "发布链路不得启用实验特性:\n" + "\n".join(offenders)


def _smoke_module():
    path = ROOT / "tests/installed_artifact_smoke.py"
    spec = importlib.util.spec_from_file_location("installed_artifact_smoke", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("metadata", [None, [], [EXPERIMENT_FLAG], (), "", {}, [1]])
def test_installed_smoke_validates_experimental_metadata(metadata):
    module = ModuleType("fake_bbpe_rs")
    module.EXPERIMENTAL_FEATURES = metadata
    validate = _smoke_module().validate_release_features
    if metadata == []:
        assert validate(module) == "无实验特性"
    else:
        with pytest.raises((RuntimeError, TypeError), match="实验特性|EXPERIMENTAL_FEATURES"):
            validate(module)


def test_installed_smoke_reports_missing_experimental_metadata_as_failure(capsys):
    smoke = _smoke_module()
    smoke.check(
        "no-experimental-features",
        lambda: smoke.validate_release_features(ModuleType("missing_metadata")),
    )
    assert len(smoke.FAILS) == 1
    assert "缺少 EXPERIMENTAL_FEATURES" in smoke.FAILS[0]
    assert "FAIL no-experimental-features" in capsys.readouterr().out


@pytest.mark.parametrize("expression", ["None", "[]", "['experiment-no-cancel-checks']", "()", "[1]"])
def test_installed_smoke_metadata_gate_survives_optimized_python(expression):
    code = (
        "import importlib.util; from types import ModuleType; "
        f"spec = importlib.util.spec_from_file_location('smoke', {str(ROOT / 'tests/installed_artifact_smoke.py')!r}); "
        "smoke = importlib.util.module_from_spec(spec); spec.loader.exec_module(smoke); "
        "module = ModuleType('fake_bbpe_rs'); "
        f"metadata = {expression}; "
        "module.__dict__.update({} if metadata is None else {'EXPERIMENTAL_FEATURES': metadata}); "
        "smoke.validate_release_features(module)"
    )
    proc = subprocess.run(
        [sys.executable, "-O", "-c", code], capture_output=True, text=True, check=False
    )
    assert (proc.returncode == 0) is (expression == "[]"), proc.stdout + proc.stderr
    if expression != "[]":
        assert "RuntimeError" in proc.stderr or "TypeError" in proc.stderr


def _release_input_fixture(root: Path, cargo: str = "", maturin: str = ""):
    (root / "Cargo.toml").write_text("[features]\n" + cargo, encoding="utf-8")
    (root / "pyproject.toml").write_text("[tool.maturin]\n" + maturin, encoding="utf-8")


@pytest.mark.parametrize("relative", [
    "scripts/nested/build.sh", "scripts/nested/build.py", "scripts/nested/release",
    ".github/workflows/release.yml", ".github/workflows/release.yaml",
])
def test_release_input_scan_covers_nested_scripts_and_workflow_suffixes(tmp_path, relative):
    _release_input_fixture(tmp_path)
    path = tmp_path / relative
    path.parent.mkdir(parents=True)
    path.write_text(f"# {EXPERIMENT_FLAG}\ncargo build --features {EXPERIMENT_FLAG}\n")
    offenders = release_input_offenders(tmp_path)
    assert len(offenders) == 1
    assert f"{relative}:2:" in offenders[0]
    path.write_text(f"# cargo build --features {EXPERIMENT_FLAG}\n")
    assert release_input_offenders(tmp_path) == []


@pytest.mark.parametrize("cargo,maturin,expected", [
    ('default = [\n "release",\n]\nrelease = ["nested"]\nnested = ["experiment-no-cancel-checks"]\n', "", "Cargo.toml"),
    ('default = []\nrelease = ["experiment-no-cancel-checks"]\n', 'features = ["release"]\n', "pyproject.toml"),
    ("default = []\n", 'features = ["experiment-no-cancel-checks"]\n', "pyproject.toml"),
    ("default = []\n", "all-features = true\n", "pyproject.toml"),
])
def test_release_input_scan_checks_semantic_manifest_features(tmp_path, cargo, maturin, expected):
    _release_input_fixture(tmp_path, cargo, maturin)
    offenders = release_input_offenders(tmp_path)
    assert len(offenders) == 1
    assert offenders[0].startswith(expected + ":")


def test_feature_closure_handles_cycles_without_enabling_unselected_experiments(tmp_path):
    _release_input_fixture(
        tmp_path,
        'default = ["safe"]\nsafe = ["default"]\nexperiment-no-cancel-checks = []\n',
    )
    assert release_input_offenders(tmp_path) == []


def test_sdist_gate_requires_isolated_install_and_installed_smoke():
    text = (ROOT / "scripts/check.sh").read_text()
    assert '"$PY" -m venv --clear "$SDIST_VENV"' in text
    assert '"$SDIST_VENV/bin/python" -I -m pip install --no-cache-dir --no-deps' in text
    assert '--config-settings=build-args=--locked "$SDIST"' in text
    assert '"$SDIST_VENV/bin/python" -I tests/installed_artifact_smoke.py' in text
    assert 'missing_dep artifacts build-sdist 1' in text


def test_cli_distribution_manifest_contract():
    root_pyproject = _read_toml(ROOT / "pyproject.toml")
    root_maturin = root_pyproject["tool"]["maturin"]
    assert root_maturin["features"] == ["python-extension"]
    assert any(
        dep.startswith("maturin>=1.16")
        for dep in root_pyproject["build-system"]["requires"]
    )
    cli_path = ROOT / "packaging" / "cli" / "pyproject.toml"
    cli = _read_toml(cli_path)
    assert cli["project"]["name"] == "bbpe_tokenizer_cli"
    assert cli["project"]["version"] == cargo_version()
    assert cli["project"]["readme"] == "../../README.md"
    assert cli["project"]["license-files"] == ["legal/LICENSE-*"]
    assert not cli["project"].get("dependencies")
    assert any(
        dep.startswith("maturin>=1.16")
        for dep in cli["build-system"]["requires"]
    )
    maturin = cli["tool"]["maturin"]
    assert maturin["bindings"] == "bin"
    assert maturin["manifest-path"] == "../../Cargo.toml"
    assert maturin["no-default-features"] is True
    assert maturin["locked"] is True
    assert maturin["targets"] == [{"name": "bbpe", "kind": "bin"}]
    assert maturin["sbom"]["rust"] is False
    cargo = _read_toml(ROOT / "Cargo.toml")
    assert "packaging/" in cargo["package"]["exclude"]


def test_cli_extra_exact_pin_and_license_copies():
    root = _read_toml(ROOT / "pyproject.toml")
    assert root["project"]["optional-dependencies"]["cli"] == [
        f"bbpe_tokenizer_cli=={cargo_version()}"
    ]
    for name in ("LICENSE-APACHE", "LICENSE-MIT"):
        assert (ROOT / "packaging" / "cli" / "legal" / name).read_bytes() == (
            ROOT / name
        ).read_bytes()


def test_artifact_gate_builds_and_smokes_cli_packages():
    text = (ROOT / "scripts" / "check.sh").read_text(encoding="utf-8")
    assert "build_cli_wheel" in text and "build_cli_sdist" in text
    assert 'bbpe_tokenizer_cli-$PRODUCT_VERSION-*.whl' in text
    assert 'bbpe_tokenizer_cli-$PRODUCT_VERSION.tar.gz' in text
    assert "tests/cli_artifact_smoke.py" in text
    assert "cli-installed-smoke" in text
    assert "cli-sdist-installed-smoke" in text


def test_pypi_workflow_builds_and_publishes_cli_first():
    text = (ROOT / ".github" / "workflows" / "pypi.yml").read_text(encoding="utf-8")
    for marker in (
        "cli-linux:",
        "cli-musllinux:",
        "cli-windows:",
        "cli-macos:",
        "cli-sdist:",
        "publish-cli:",
        "publish-api:",
        "working-directory: packaging/cli",
        "maturin-version: v1.16.0",
        "tests/cli_artifact_smoke.py",
        "scripts/pypi_publish_guard.py",
        "skip-existing: true",
        "needs: [linux, musllinux, windows, macos, sdist, publish-cli]",
    ):
        assert marker in text, marker
    assert text.count("environment: pypi") >= 2
    assert text.index("publish-cli:") < text.index("publish-api:")


def test_local_publish_script_orders_cli_and_guards_existing_release():
    text = (ROOT / "scripts" / "publish-pypi.sh").read_text(encoding="utf-8")
    assert "scripts/pypi_publish_guard.py" in text
    assert text.count("scripts/pypi_publish_guard.py") >= 2
    assert "UPLOAD_CLI" in text and "UPLOAD_API" in text
    assert text.index("已发布 CLI 包") < text.index("已发布 API 包")
    assert '--package bbpe_tokenizer_cli' in text
    assert '--package bbpe_tokenizer ' in text
