#!/usr/bin/env bash
#
# 本地 PyPI 发布：构建当前平台的 wheel 与 sdist，验证后上传。
# 自动发布请推送 vX.Y.Z 产品 tag，由 .github/workflows/pypi.yml 构建全部平台。
#
# 用法：
#   scripts/publish-pypi.sh --dry-run   # 只检查和构建，不上传
#   scripts/publish-pypi.sh             # 使用 .env 中的 PYPI_TOKEN 上传
#
# 正式上传要求工作区干净且 HEAD 精确指向 v<version> tag。令牌只通过环境变量
# 传给 maturin，不放入命令行、产物或日志；PyPI 版本号不可复用。
#
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT="$PWD"

DRY_RUN=0
for arg in "$@"; do
  case "$arg" in
    --dry-run) DRY_RUN=1 ;;
    -h|--help) sed -n '2,11p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "未知选项: $arg" >&2; exit 2 ;;
  esac
done

if [ -x "$ROOT/.venv-py312/bin/python" ]; then
  PY="$ROOT/.venv-py312/bin/python"
else
  PY="$(command -v python3 || echo python3)"
fi

if command -v maturin >/dev/null 2>&1; then
  MATURIN=(maturin)
elif "$PY" -m maturin --version >/dev/null 2>&1; then
  MATURIN=("$PY" -m maturin)
else
  echo "未找到 maturin（pip install 'maturin>=1.0,<2.0'）" >&2
  exit 1
fi

VERSION="$(sed -n 's/^version *= *"\([^"]*\)".*/\1/p' Cargo.toml | head -1)"
[ -n "$VERSION" ] || { echo "无法读取 Cargo.toml 产品版本" >&2; exit 1; }
"$PY" scripts/check_version.py --expect "$VERSION" --require-clean --require-tag

# 复用统一门禁：wheel/sdist 构建、隔离安装和安装态冒烟。
BBPE_PYTHON="$PY" scripts/check.sh artifacts

OUT="$ROOT/target/pypi/$VERSION-$(date -u +%Y%m%dT%H%M%SZ)-$$"
mkdir -p "$OUT"
"${MATURIN[@]}" build --release --locked --compatibility pypi \
  --interpreter "$PY" --out "$OUT"
"${MATURIN[@]}" sdist --out "$OUT"

shopt -s nullglob
WHEELS=("$OUT"/bbpe_tokenizer-"$VERSION"-*.whl)
SDISTS=("$OUT"/bbpe_tokenizer-"$VERSION"-*.tar.gz)
if [ "${#WHEELS[@]}" -ne 1 ] || [ "${#SDISTS[@]}" -ne 1 ]; then
  echo "产物数量异常：应各有一个 wheel 和 sdist，目录 $OUT" >&2
  exit 1
fi
WHEEL_NAMES=("${WHEELS[@]##*/}")
SDIST_NAMES=("${SDISTS[@]##*/}")
(cd "$OUT" && sha256sum "${WHEEL_NAMES[@]}" "${SDIST_NAMES[@]}" > SHA256SUMS)

echo
echo "PyPI $VERSION 产物（SHA256SUMS 已生成）:"
printf '  %s\n' "${WHEEL_NAMES[@]}" "${SDIST_NAMES[@]}"
echo "  目录: $OUT"

if [ "$DRY_RUN" = "1" ]; then
  echo "  dry-run：未上传。"
  exit 0
fi

TOKEN="${PYPI_TOKEN:-}"
if [ -z "$TOKEN" ] && [ -f "$ROOT/.env" ]; then
  TOKEN="$(sed -n 's/^PYPI_TOKEN=//p' "$ROOT/.env" | tail -n 1)"
  TOKEN="${TOKEN%$'\r'}"
  if [[ "$TOKEN" == \"*\" || "$TOKEN" == \'*\' ]]; then
    TOKEN="${TOKEN:1:${#TOKEN}-2}"
  fi
fi
if [ -z "${MATURIN_PYPI_TOKEN:-}" ] && [ -z "$TOKEN" ]; then
  echo "缺少 PyPI 令牌：请在 .env 中设置 PYPI_TOKEN，或设置 MATURIN_PYPI_TOKEN" >&2
  exit 1
fi
export MATURIN_PYPI_TOKEN="${MATURIN_PYPI_TOKEN:-$TOKEN}"
export MATURIN_NON_INTERACTIVE=1

"${MATURIN[@]}" upload --non-interactive "${WHEELS[@]}" "${SDISTS[@]}"
echo "已上传 PyPI $VERSION。"
