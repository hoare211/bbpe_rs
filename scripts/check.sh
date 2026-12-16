#!/usr/bin/env bash
#
# 共享质量门禁入口：本地开发、发布预检与 CI 都调用本脚本。
#
# 设计约束：
#   1. 只做检查：不创建 tag、不发布、不清空 dist/。
#   2. 单一事实源：release.sh 与 CI 不另抄一份命令清单，只选择检查组。
#   3. 严格退出：所选组缺少该组必需依赖时失败，不做“静默跳过”。
#      推理栈组允许用 --allow-missing-inference 显式降级为 skipped，
#      但该选择会写进报告，且不属于“通过”。
#
# 用法：
#   scripts/check.sh rust                     # Rust 核心/显式 Python feature 检查
#   scripts/check.sh python-base              # Python 基础测试（非推理）
#   scripts/check.sh inference-cpu            # 真实 torch/transformers CPU 推理测试
#   scripts/check.sh artifacts                # wheel/sdist 构建与隔离安装冒烟
#   scripts/check.sh release                  # 版本一致性 + 统一构建 ignored 检查
#   scripts/check.sh rust-msrv                # 声明的 MSRV 工具链验证
#   scripts/check.sh all                      # 全部（含 MSRV、推理，要求环境齐备）
#   scripts/check.sh all --allow-missing-inference
#
# 环境变量：
#   BBPE_PYTHON=<path>        指定 Python 解释器；默认优先 .venv-py312/bin/python
#   BBPE_CHECK_LOG_DIR=<dir>  报告目录；默认 target/check-reports/<UTC>-<pid>
#   BBPE_MSRV=<version>       MSRV 工具链；默认读取 Cargo.toml 的 rust-version
#   BBPE_ALLOW_MISSING_INFERENCE=1  等价于命令行开关（供 CI 的 non-blocking 任务使用）
#
# 报告（均在日志目录内）：
#   steps.jsonl   每步一行：status/group/name/required/duration/log/detail
#   summary.txt   人读汇总
#   summary.json  机读汇总（含 commit、dirty、python、rustc、结论）
#   NN-<name>.log 每步完整输出
#
set -uo pipefail

cd "$(dirname "$0")/.."
ROOT="$PWD"

ALLOW_MISSING_INFERENCE="${BBPE_ALLOW_MISSING_INFERENCE:-0}"
CHECK_GROUPS=()

usage() {
  sed -n '2,32p' "$0" | sed 's/^# \{0,1\}//'
  exit "${1:-0}"
}

while [ $# -gt 0 ]; do
  case "$1" in
    --allow-missing-inference) ALLOW_MISSING_INFERENCE=1 ;;
    --log-dir) shift; BBPE_CHECK_LOG_DIR="${1:-}" ;;
    -h|--help) usage 0 ;;
    -*) echo "未知选项: $1" >&2; usage 2 ;;
    *) CHECK_GROUPS+=("$1") ;;
  esac
  shift
done

if [ ${#CHECK_GROUPS[@]} -eq 0 ]; then
  echo "错误：至少指定一个检查组（rust|rust-msrv|python-base|inference-cpu|artifacts|release|all）" >&2
  usage 2
fi

EXPANDED=()
for g in "${CHECK_GROUPS[@]}"; do
  case "$g" in
    all)
      EXPANDED+=("rust" "python-base" "inference-cpu" "artifacts" "release" "rust-msrv")
      ;;
    rust|rust-msrv|python-base|inference-cpu|artifacts|release)
      EXPANDED+=("$g")
      ;;
    *)
      echo "错误：未知检查组 '$g'" >&2
      usage 2
      ;;
  esac
done
CHECK_GROUPS=("${EXPANDED[@]}")

LOG_DIR="${BBPE_CHECK_LOG_DIR:-$ROOT/target/check-reports/$(date -u +%Y%m%dT%H%M%SZ)-$$}"
case "$LOG_DIR" in
  /*) ;;
  *) LOG_DIR="$ROOT/$LOG_DIR" ;;
esac
mkdir -p "$LOG_DIR"
: >"$LOG_DIR/steps.jsonl"
RESULTS="$LOG_DIR/results.tsv"
: >"$RESULTS"

COMMIT="$(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
DIRTY="$( [ -n "$(git status --porcelain 2>/dev/null)" ] && echo true || echo false )"
# 单行输出，避免 `rustc -Vv | head -1` 在 pipefail 下被 SIGPIPE 判成失败。
RUSTC_VER="$(rustc --version 2>/dev/null || echo 'rustc: unknown')"

PY=""
resolve_python() {
  if [ -n "${BBPE_PYTHON:-}" ]; then
    PY="$BBPE_PYTHON"
  elif [ -x "$ROOT/.venv-py312/bin/python" ]; then
    PY="$ROOT/.venv-py312/bin/python"
  else
    PY="$(command -v python3 || true)"
  fi
  [ -n "$PY" ] || { PY="python3"; }
  # 后续可能 cd 到别处（sdist 重建、CLI 子工程），统一成绝对路径。
  if command -v "$PY" >/dev/null 2>&1; then
    PY="$(command -v "$PY")"
  fi
  case "$PY" in
    /*) ;;
    */*) PY="$ROOT/$PY" ;;
  esac
}
resolve_python
PY_VERSION="$("$PY" -V 2>&1 | head -1 || echo 'python: unknown')"

STEP_INDEX=0
FAILED=0
SKIPPED=0

append_result() { # status group name required duration log detail
  local status="$1" group="$2" name="$3" required="$4" duration="$5" log="$6" detail="${7:-}"
  # 字段以制表符分隔；detail 去掉换行与制表符
  detail="$(printf '%s' "$detail" | tr '\t\n' '  ')"
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
    "$status" "$group" "$name" "$required" "$duration" "$log" "$detail" >>"$RESULTS"
  printf '{"status":"%s","group":"%s","name":"%s","required":%s,"duration_secs":%s,"log":"%s","detail":"%s"}\n' \
    "$status" "$group" "$name" \
    "$( [ "$required" = "1" ] && echo true || echo false )" \
    "$duration" "${log//\\/\\\\}" "${detail//\"/\\\"}" >>"$LOG_DIR/steps.jsonl"
}

run_step() { # group name required cmd...
  local group="$1" name="$2" required="$3"
  shift 3
  STEP_INDEX=$((STEP_INDEX + 1))
  local log="$LOG_DIR/$(printf '%02d' "$STEP_INDEX")-$name.log"
  local start="$SECONDS"
  printf '▶ [%s] %s\n' "$group" "$name"
  if "$@" >"$log" 2>&1; then
    append_result pass "$group" "$name" "$required" "$((SECONDS - start))" "$log" ""
    printf '  ✅ %s (%ss)\n' "$name" "$((SECONDS - start))"
  else
    local rc=$?
    append_result fail "$group" "$name" "$required" "$((SECONDS - start))" "$log" "exit=$rc"
    FAILED=1
    printf '  ❌ %s 失败（exit=%s），日志: %s\n' "$name" "$rc" "$log" >&2
    tail -25 "$log" >&2 || true
  fi
}

# 依赖缺失：required=1 时计为失败；否则显式记 skipped。
missing_dep() { # group name required detail
  local group="$1" name="$2" required="$3" detail="$4"
  if [ "$required" = "1" ]; then
    append_result fail "$group" "$name" 1 0 "" "$detail"
    FAILED=1
    printf '  ❌ [%s] %s：%s\n' "$group" "$name" "$detail" >&2
  else
    append_result skip "$group" "$name" 0 0 "" "$detail"
    SKIPPED=$((SKIPPED + 1))
    printf '  ⚠️  [%s] %s 跳过：%s\n' "$group" "$name" "$detail"
  fi
}

has_group() { local g; for g in "${CHECK_GROUPS[@]}"; do [ "$g" = "$1" ] && return 0; done; return 1; }

echo "== bbpe 质量门禁 =="
echo "  commit: $COMMIT (dirty=$DIRTY)"
echo "  工具链: $RUSTC_VER"
echo "  Python: $PY ($PY_VERSION)"
echo "  检查组: ${CHECK_GROUPS[*]}"
echo "  报告:   $LOG_DIR"
echo

if has_group rust; then
  if ! command -v cargo >/dev/null 2>&1; then
    missing_dep rust cargo 1 "未找到 cargo"
  else
    run_step rust fmt 1 cargo fmt --check
    run_step rust clippy-no-default 1 \
      cargo clippy --locked --no-default-features --all-targets -- -D warnings
    run_step rust clippy-python 1 \
      cargo clippy --locked --features python-extension --all-targets -- -D warnings
    run_step rust test-no-default 1 cargo test --locked --no-default-features
    # Python 扩展需要 libpython；这是“声明支持”的绑定层，缺库即失败（不再告警跳过）。
    run_step rust test-python 1 cargo test --locked --features python-extension
    run_step rust build-cli-release 1 \
      cargo build --release --locked --no-default-features
  fi
fi

if has_group rust-msrv; then
  MSRV="${BBPE_MSRV:-$(sed -n 's/^rust-version *= *"\([^"]*\)".*/\1/p' Cargo.toml | head -1)}"
  if [ -z "$MSRV" ]; then
    missing_dep rust-msrv msrv 1 "Cargo.toml 未声明 rust-version"
  elif ! command -v rustup >/dev/null 2>&1; then
    missing_dep rust-msrv msrv 1 "未找到 rustup，无法安装/切换 MSRV $MSRV"
  else
    # Cargo.toml 声明的是 "1.85"，rustup 可能使用 minor 别名（1.85-<host>）
    # 或同 minor 的任意 patch（1.85.1-<host>）；三位版本保持精确匹配。
    MSRV_TOOLCHAIN="$(rustup toolchain list 2>/dev/null \
      | awk -v v="$MSRV" 'BEGIN {
          n = split(v, parts, ".")
          if (n == 2) {
            pattern = "^" parts[1] "\\." parts[2] "(\\.[0-9]+)?(-|$)"
          } else {
            gsub(/\./, "\\.", v)
            pattern = "^" v "(-|$)"
          }
        }
        $1 ~ pattern {print $1; exit}')"
    if [ -z "$MSRV_TOOLCHAIN" ]; then
      missing_dep rust-msrv msrv 1 \
        "工具链 $MSRV 未安装（rustup toolchain install $MSRV；本机不自动联网安装）"
    else
      run_step rust-msrv check 1 \
        cargo "+$MSRV_TOOLCHAIN" check --locked --no-default-features --all-targets
      run_step rust-msrv test 1 cargo "+$MSRV_TOOLCHAIN" test --locked --no-default-features
    fi
  fi
fi

if has_group python-base; then
  if ! "$PY" -c 'import pytest' >/dev/null 2>&1; then
    missing_dep python-base pytest 1 "$PY 缺少 pytest（设置 BBPE_PYTHON 指向已装依赖的环境）"
  elif ! PYTHONPATH="$ROOT/python" "$PY" -c 'import bbpe_tokenizer' >/dev/null 2>&1; then
    missing_dep python-base extension 1 \
      "无法从 python/ 导入 bbpe_tokenizer（需 maturin develop 产物或 PYTHONPATH=python）"
  else
    run_step python-base pytest 1 \
      env PYTHONPATH="$ROOT/python" "$PY" -m pytest tests/ -q \
      -m "not inference and not gpu"
  fi
fi

if has_group inference-cpu; then
  if ! "$PY" -c 'import torch' >/dev/null 2>&1; then
    missing_dep inference-cpu torch "$([ "$ALLOW_MISSING_INFERENCE" = "1" ] && echo 0 || echo 1)" \
      "未安装 torch（pip install 'bbpe_tokenizer[logits]'）"
  elif ! "$PY" -c 'import transformers' >/dev/null 2>&1; then
    missing_dep inference-cpu transformers "$([ "$ALLOW_MISSING_INFERENCE" = "1" ] && echo 0 || echo 1)" \
      "未安装 transformers（pip install 'bbpe_tokenizer[logits]'）"
  elif ! PYTHONPATH="$ROOT/python" "$PY" -c 'import bbpe_tokenizer' >/dev/null 2>&1; then
    missing_dep inference-cpu extension 1 "无法从 python/ 导入 bbpe_tokenizer"
  else
    run_step inference-cpu pytest 1 \
      env PYTHONPATH="$ROOT/python" "$PY" -m pytest tests/ -q -m "inference and not gpu"
  fi
fi

if has_group artifacts; then
  MATURIN_CMD=()
  if command -v maturin >/dev/null 2>&1; then
    MATURIN_CMD=("$(command -v maturin)")
  elif "$PY" -m maturin --version >/dev/null 2>&1; then
    MATURIN_CMD=("$PY" -m maturin)
  fi
  if [ ${#MATURIN_CMD[@]} -eq 0 ]; then
    missing_dep artifacts maturin 1 "未找到 maturin（pip install maturin）"
  elif ! command -v "$PY" >/dev/null 2>&1 && [ ! -x "$PY" ]; then
    missing_dep artifacts python 1 "未找到 Python 解释器"
  else
    ART_DIR="$LOG_DIR/artifacts"
    PRODUCT_VERSION="$(sed -n 's/^version *= *"\([^"]*\)".*/\1/p' Cargo.toml | head -1)"
    CLI_ART_DIR="$ART_DIR/cli"
    mkdir -p "$ART_DIR" "$CLI_ART_DIR"
    build_cli_wheel() {
      (cd "$ROOT/packaging/cli" && "${MATURIN_CMD[@]}" build --release --locked --out "$CLI_ART_DIR")
    }
    build_cli_sdist() {
      (cd "$ROOT/packaging/cli" && "${MATURIN_CMD[@]}" sdist --out "$CLI_ART_DIR")
    }
    # --interpreter 必须显式指定：maturin build 默认可能挑 PATH 里的 python3，
    # 产出与后面 venv 不匹配的 wheel（实测 cp310 wheel 装进 cp312 venv 失败）。
    run_step artifacts build-cli 1 \
      cargo build --release --locked --no-default-features
    run_step artifacts build-wheel 1 "${MATURIN_CMD[@]}" build --release --locked \
      --interpreter "$PY" -o "$ART_DIR"
    run_step artifacts build-sdist 1 "${MATURIN_CMD[@]}" sdist -o "$ART_DIR"
    run_step artifacts build-cli-wheel 1 build_cli_wheel
    run_step artifacts build-cli-sdist 1 build_cli_sdist
    if compgen -G "$CLI_ART_DIR/bbpe_tokenizer_cli-$PRODUCT_VERSION-*.whl" >/dev/null; then
      CLI_WHEEL="$(ls -1 "$CLI_ART_DIR"/bbpe_tokenizer_cli-"$PRODUCT_VERSION"-*.whl | head -1)"
      CLI_VENV="$ART_DIR/cli-venv"
      if "$PY" -m venv --clear "$CLI_VENV" >>"$LOG_DIR/artifacts-cli-venv.log" 2>&1; then
        if "$CLI_VENV/bin/python" -m pip install --no-index --no-deps "$CLI_WHEEL" \
            >>"$LOG_DIR/artifacts-cli-install.log" 2>&1; then
          run_step artifacts cli-installed-smoke 1 \
            "$CLI_VENV/bin/python" tests/cli_artifact_smoke.py \
            --expect-prefix "$CLI_VENV" --expect-version "$PRODUCT_VERSION" \
            --wheel "$CLI_WHEEL"
        else
          missing_dep artifacts cli-installed-smoke 1 "CLI wheel 隔离安装失败（见 artifacts-cli-install.log）"
        fi
        if compgen -G "$CLI_ART_DIR/bbpe_tokenizer_cli-$PRODUCT_VERSION.tar.gz" >/dev/null; then
          CLI_SDIST="$CLI_ART_DIR/bbpe_tokenizer_cli-$PRODUCT_VERSION.tar.gz"
          CLI_SDIST_VENV="$ART_DIR/cli-sdist-venv"
          if "$PY" -m venv --clear "$CLI_SDIST_VENV" >>"$LOG_DIR/artifacts-cli-sdist.log" 2>&1; then
            run_step artifacts cli-sdist-install 1 \
              "$CLI_SDIST_VENV/bin/python" -I -m pip install --no-cache-dir --no-deps \
              --config-settings=build-args=--locked "$CLI_SDIST"
            run_step artifacts cli-sdist-installed-smoke 1 \
              "$CLI_SDIST_VENV/bin/python" -I tests/cli_artifact_smoke.py \
              --expect-prefix "$CLI_SDIST_VENV" --expect-version "$PRODUCT_VERSION"
          else
            missing_dep artifacts cli-sdist-install 1 "无法创建 CLI sdist 隔离环境（见 artifacts-cli-sdist.log）"
          fi
        else
          missing_dep artifacts build-cli-sdist 1 "maturin 未产出 CLI $PRODUCT_VERSION sdist"
        fi
      else
        missing_dep artifacts cli-venv 1 "无法创建 CLI 隔离虚拟环境"
      fi
    else
      missing_dep artifacts build-cli-wheel 1 "maturin 未产出 CLI wheel"
    fi
    if compgen -G "$ART_DIR/bbpe_tokenizer-$PRODUCT_VERSION-*.whl" >/dev/null; then
      WHEEL="$(ls -1 "$ART_DIR"/bbpe_tokenizer-"$PRODUCT_VERSION"-*.whl | head -1)"
      VENV="$ART_DIR/venv"
      if "$PY" -m venv --clear "$VENV" >>"$LOG_DIR/artifacts-venv.log" 2>&1; then
        if "$VENV/bin/python" -m pip install --no-index --no-deps "$WHEEL" \
            >>"$LOG_DIR/artifacts-install.log" 2>&1; then
          PRODUCT_VERSION="$(sed -n 's/^version *= *"\([^"]*\)".*/\1/p' Cargo.toml | head -1)"
          run_step artifacts installed-smoke 1 \
            "$VENV/bin/python" tests/installed_artifact_smoke.py \
            --expect-prefix "$VENV" --expect-version "$PRODUCT_VERSION" \
            --cli "$ROOT/target/release/bbpe"
        else
          missing_dep artifacts installed-smoke 1 "wheel 隔离安装失败（见 artifacts-install.log）"
        fi
        if compgen -G "$ART_DIR/bbpe_tokenizer-$PRODUCT_VERSION.tar.gz" >/dev/null; then
          SDIST="$ART_DIR/bbpe_tokenizer-$PRODUCT_VERSION.tar.gz"
          SDIST_VENV="$ART_DIR/sdist-venv"
          if "$PY" -m venv --clear "$SDIST_VENV" >>"$LOG_DIR/artifacts-sdist.log" 2>&1; then
            run_step artifacts sdist-install 1 \
              "$SDIST_VENV/bin/python" -I -m pip install --no-cache-dir --no-deps \
              --config-settings=build-args=--locked "$SDIST"
            run_step artifacts sdist-installed-smoke 1 \
              "$SDIST_VENV/bin/python" -I tests/installed_artifact_smoke.py \
              --expect-prefix "$SDIST_VENV" --expect-version "$PRODUCT_VERSION" \
              --cli "$ROOT/target/release/bbpe"
          else
            missing_dep artifacts sdist-install 1 "无法创建 sdist 隔离环境（见 artifacts-sdist.log）"
          fi
        else
          missing_dep artifacts build-sdist 1 "maturin 未产出 $PRODUCT_VERSION sdist"
        fi
      else
        missing_dep artifacts venv 1 "无法创建隔离虚拟环境"
      fi
    else
      missing_dep artifacts build-wheel 1 "maturin 未产出 wheel"
    fi
  fi
fi

if has_group release; then
  run_step release version-consistency 1 "$PY" scripts/check_version.py --json
  run_step release unified-build 1 \
    cargo test --locked --release --no-default-features -- --ignored t10_unified_build
fi

echo
echo "== 汇总 =="
printf '%-8s %-14s %-22s %s\n' STATUS GROUP STEP DETAIL
while IFS=$'\t' read -r status group name required duration log detail; do
  printf '%-8s %-14s %-22s %s\n' "$status" "$group" "$name" "${detail:-${duration}s}"
done <"$RESULTS"
{
  echo "commit: $COMMIT"
  echo "dirty: $DIRTY"
  echo "rustc: $RUSTC_VER"
  echo "python: $PY ($PY_VERSION)"
  echo "groups: ${CHECK_GROUPS[*]}"
} >"$LOG_DIR/summary.txt"
cat "$RESULTS" >>"$LOG_DIR/summary.txt"

# 机读汇总必须由 Python 生成合法 JSON；无法生成时门禁失败。
if command -v "$PY" >/dev/null 2>&1 || [ -x "$PY" ]; then
  if ! "$PY" - "$RESULTS" "$LOG_DIR/summary.json" "$COMMIT" "$DIRTY" "$RUSTC_VER" "$PY_VERSION" "${CHECK_GROUPS[*]}" <<'PY'
import json, sys
tsv, out, commit, dirty, rustc, pyver, groups = sys.argv[1:8]
rows = []
with open(tsv, encoding="utf-8") as f:
    for line in f:
        parts = line.rstrip("\n").split("\t")
        if len(parts) < 7:
            continue
        status, group, name, required, duration, log, detail = parts
        rows.append({
            "status": status,
            "group": group,
            "name": name,
            "required": required == "1",
            "duration_secs": float(duration or 0),
            "log": log,
            "detail": detail,
        })
failed = [r for r in rows if r["required"] and r["status"] == "fail"]
skipped = [r for r in rows if r["status"] == "skip"]
summary = {
    "commit": commit,
    "dirty": dirty == "true",
    "rustc": rustc,
    "python": pyver,
    "groups": groups.split(),
    "conclusion": "fail" if failed else ("pass_with_skips" if skipped else "pass"),
    "failed": [r["name"] for r in failed],
    "skipped": [r["name"] for r in skipped],
    "steps": rows,
}
with open(out, "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)
    f.write("\n")
PY
  then
    FAILED=1
    echo "❌ summary.json 生成失败，门禁证据不完整" >&2
  fi
else
  FAILED=1
  echo "❌ 未找到 Python，无法生成必需的 summary.json" >&2
fi

echo
if [ "$FAILED" -ne 0 ]; then
  echo "❌ 门禁失败（存在未通过的必需检查）。报告: $LOG_DIR"
  exit 1
fi
if [ "$SKIPPED" -ne 0 ]; then
  echo "⚠️  必需检查通过，但存在显式跳过项（不计为通过）。报告: $LOG_DIR"
  exit 0
fi
echo "✅ 全部所选检查通过。报告: $LOG_DIR"
