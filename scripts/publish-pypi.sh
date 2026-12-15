#!/usr/bin/env bash
#
# 本地 PyPI 发布：构建当前平台的 API 与 CLI wheel / sdist，验证后按顺序上传。
# 自动发布请推送 vX.Y.Z 产品 tag，由 .github/workflows/pypi.yml 构建全部平台。
#
# 用法：
#   scripts/publish-pypi.sh --dry-run   # 只检查和构建，不上传
#   scripts/publish-pypi.sh             # 使用 .env 中的 PYPI_TOKEN 上传
#
# 正式上传要求工作区干净且 HEAD 精确指向 v<version> tag。令牌只通过环境变量
# 传给 maturin，不放入命令行、产物或日志；PyPI 版本号不可复用。
# 发布顺序固定为先 CLI 包后 API 包；同一版本重复触发时只补发未上传文件，
# 若同名远端文件与本地内容不同则拒绝上传。
#
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT="$PWD"

DRY_RUN=0
for arg in "$@"; do
  case "$arg" in
    --dry-run) DRY_RUN=1 ;;
    -h|--help) sed -n '2,14p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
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
  echo "未找到 maturin（pip install 'maturin>=1.16,<2.0'）" >&2
  exit 1
fi

VERSION="$(sed -n 's/^version *= *"\([^"]*\)".*/\1/p' Cargo.toml | head -1)"
[ -n "$VERSION" ] || { echo "无法读取 Cargo.toml 产品版本" >&2; exit 1; }
"$PY" scripts/check_version.py --expect "$VERSION" --require-clean --require-tag

# 复用统一门禁：API/CLI wheel 与 sdist 构建、隔离安装和安装态冒烟。
BBPE_PYTHON="$PY" scripts/check.sh artifacts

OUT="$ROOT/target/pypi/$VERSION-$(date -u +%Y%m%dT%H%M%SZ)-$$"
API_OUT="$OUT/api"
CLI_OUT="$OUT/cli"
mkdir -p "$API_OUT" "$CLI_OUT"
"${MATURIN[@]}" build --release --locked --compatibility pypi \
  --interpreter "$PY" --out "$API_OUT"
"${MATURIN[@]}" sdist --out "$API_OUT"
(
  cd "$ROOT/packaging/cli"
  "${MATURIN[@]}" build --release --locked --compatibility pypi --out "$CLI_OUT"
  "${MATURIN[@]}" sdist --out "$CLI_OUT"
)

shopt -s nullglob
API_WHEELS=("$API_OUT"/bbpe_tokenizer-"$VERSION"-*.whl)
API_SDISTS=("$API_OUT"/bbpe_tokenizer-"$VERSION".tar.gz)
CLI_WHEELS=("$CLI_OUT"/bbpe_tokenizer_cli-"$VERSION"-*.whl)
CLI_SDISTS=("$CLI_OUT"/bbpe_tokenizer_cli-"$VERSION".tar.gz)
if [ "${#API_WHEELS[@]}" -ne 1 ] || [ "${#API_SDISTS[@]}" -ne 1 ] \
    || [ "${#CLI_WHEELS[@]}" -ne 1 ] || [ "${#CLI_SDISTS[@]}" -ne 1 ]; then
  echo "产物数量异常：API 与 CLI 应各有一个 wheel 和 sdist，目录 $OUT" >&2
  exit 1
fi
API_WHEEL_NAMES=("${API_WHEELS[@]##*/}")
API_SDIST_NAMES=("${API_SDISTS[@]##*/}")
CLI_WHEEL_NAMES=("${CLI_WHEELS[@]##*/}")
CLI_SDIST_NAMES=("${CLI_SDISTS[@]##*/}")
(cd "$API_OUT" && sha256sum "${API_WHEEL_NAMES[@]}" "${API_SDIST_NAMES[@]}" > SHA256SUMS)
(cd "$CLI_OUT" && sha256sum "${CLI_WHEEL_NAMES[@]}" "${CLI_SDIST_NAMES[@]}" > SHA256SUMS)

echo
echo "PyPI $VERSION 产物（SHA256SUMS 已生成）:"
printf '  API: %s\n' "${API_WHEEL_NAMES[@]}" "${API_SDIST_NAMES[@]}"
printf '  CLI: %s\n' "${CLI_WHEEL_NAMES[@]}" "${CLI_SDIST_NAMES[@]}"
echo "  目录: $OUT"

if [ "$DRY_RUN" = "1" ]; then
  echo "  dry-run：未上传。"
  exit 0
fi

# 上传前先检查两个包的同版本既有文件：全部通过后才开始上传，避免先发 CLI 后卡在 API。
"$PY" scripts/pypi_publish_guard.py --package bbpe_tokenizer_cli \
  --version "$VERSION" --dist "$CLI_OUT" --new-list "$CLI_OUT/new-files.txt"
"$PY" scripts/pypi_publish_guard.py --package bbpe_tokenizer \
  --version "$VERSION" --dist "$API_OUT" --new-list "$API_OUT/new-files.txt"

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

UPLOAD_CLI=()
while IFS= read -r name; do
  [ -n "$name" ] && UPLOAD_CLI+=("$CLI_OUT/$name")
done <"$CLI_OUT/new-files.txt"
UPLOAD_API=()
while IFS= read -r name; do
  [ -n "$name" ] && UPLOAD_API+=("$API_OUT/$name")
done <"$API_OUT/new-files.txt"

if [ "${#UPLOAD_CLI[@]}" -eq 0 ]; then
  echo "CLI $VERSION 已全部发布且内容一致，跳过上传。"
else
  (cd "$ROOT/packaging/cli" && "${MATURIN[@]}" upload --non-interactive "${UPLOAD_CLI[@]}")
  echo "已发布 CLI 包 bbpe_tokenizer_cli $VERSION。"
fi

if [ "${#UPLOAD_API[@]}" -eq 0 ]; then
  echo "API $VERSION 已全部发布且内容一致，跳过上传。"
else
  (cd "$ROOT" && "${MATURIN[@]}" upload --non-interactive "${UPLOAD_API[@]}")
  echo "已发布 API 包 bbpe_tokenizer $VERSION。"
fi
