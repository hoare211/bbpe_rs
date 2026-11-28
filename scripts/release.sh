#!/usr/bin/env bash
#
# 发布脚本：**同一次提交**产出两个产物
#
#   dist/bbpe-<ver>-full.tar.gz   完整工具链（全部 bin）
#   dist/bbpe-<ver>-v2.tar.gz     v2 演示形态（train + inspect，最小闭环）
#
# 关键性质：两个产物来自**同一次 cargo 构建**，v2 包里的 `train` 与完整包里的
# `train` 是同一个文件。⟹ 没有分支、没有代码分叉、没有版本漂移；
# "v2 演示版"只是"少发几个 bin"的打包选择。
#
# 质量门禁不在此重复维护：检查命令全部由 scripts/check.sh 提供。
#   - 开发快照（默认）：Rust 检查必过；Python/版本不一致只告警。
#   - 正式候选（--strict）：干净工作区 + 精确产品 tag + 版本一致 +
#     Rust/MSRV/Python/推理/安装产物检查 + 统一构建全部必过。
#
# 用法：
#   ./scripts/release.sh              # 开发快照；版本号取 Cargo.toml 产品版本
#   ./scripts/release.sh 0.5.0        # 开发快照，显式版本
#   ./scripts/release.sh --strict     # 正式候选（要求干净树 + tag v<version>）
#   ./scripts/release.sh --strict 0.5.0
#
# 发布策略：tag 即构建配方，产物不随仓库归档（dist/ 被 .gitignore 忽略）。
# 在提交对应的干净树上，用下面的 BUILD_CMD + 同版本 rustc 重跑本脚本即可重建。
#
set -euo pipefail
cd "$(dirname "$0")/.."

STRICT=0
POSITIONAL=()
for arg in "$@"; do
  case "$arg" in
    --strict|-s) STRICT=1 ;;
    -h|--help)
      sed -n '2,30p' "$0" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    *)
      POSITIONAL+=("$arg")
      ;;
  esac
done

BUILD_CMD="cargo build --release --no-default-features --locked"
# 产品版本 tag 的形态是 v<数字>.<数字>.<数字>（如 v2.2.0）；同一提交上还挂着
# 锚点/里程碑 tag（demo-v2-rel*、vN-<name>），不能用裸 git describe 取版本号
# （实测：裸 describe 在 9595ea4 上返回 demo-v2-rel2.2.0）。
#
# C3：注意 `git tag --list` 收的是 **glob**（不是正则）—— 其中的 `.` 是字面量
# 圆点、`*` 是通配。这里刻意保持 glob 写法，**不要**"修正"成正则
# `^v[0-9]+\.[0-9]+\.[0-9]+$`：两者语义完全不同，改成正则会让本脚本匹配不到
# 任何 tag（`--list` 不做 ^ $ 锚定，`v2.2.0-rc1` 也会误匹配）。
VERSION_PATTERN='v[0-9]*.[0-9]*.[0-9]*'
# D06：默认版本取 Cargo 产品版本（唯一基准），而不是“最近的 tag”。
# 历史锚点 tag（demo-v2-rel*、v2.2.0 等）指向旧提交，拿来当默认版本会让
# 产物名与源码版本漂移；正式候选再由 --strict 校验精确 tag v<version>。
CARGO_VERSION="$(sed -n 's/^version *= *"\([^"]*\)".*/\1/p' Cargo.toml | head -1)"
VERSION="${POSITIONAL[0]:-${CARGO_VERSION:-dev}}"
# 归一化为裸版本号：产物一律命名 bbpe-<ver>-*.tar.gz（如 bbpe-2.2.0-full.tar.gz），
# 使"自动取 tag"与"显式传 2.2.0"两条路径输出同名。
VERSION="${VERSION#v}"
COMMIT="$(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
RUSTC_VER="$(rustc --version 2>/dev/null || true)"
[ -n "$RUSTC_VER" ] || RUSTC_VER="rustc: 未知"

# 完整包的 bin 列表（v2 包是它的子集）
# R4-27：`encode` / `decode` 是 Cargo.toml 声明的正式 bin，此前漏列 ⟹ 完整包
# 里没有这两个命令，而文档（使用说明 §编解码）却让用户直接调用。T-10 清单
# （tests/model_contract_test.rs）已同步补上，避免"发布了但没打进去"再复发。
FULL_BINS=(bbpe train sample sweep cut inspect compare encode decode bench bbpe_jsonl_bench run_real_data freeze_probe)
# v2 演示包的 bin 列表：小语料训练 + 模型体检，两步闭环
V2_BINS=(train inspect)
# 过渡别名（老脚本用；随完整包分发，v2 演示包不带，保持界面干净）
LEGACY_BINS=(train_vocab sweep_vocab cut_vocab sample_corpus inspect_model compare_merges)

if [ -x .venv-py312/bin/python ]; then
  PY=".venv-py312/bin/python"
else
  PY="$(command -v python3 || echo python3)"
fi

export BBPE_CHECK_LOG_DIR="target/check-reports/release-$(date -u +%Y%m%dT%H%M%SZ)-$$"

echo "== bbpe 发布 =="
echo "  版本: $VERSION | commit: $COMMIT"
echo "  工具链: $RUSTC_VER"
if [ "$STRICT" = "1" ]; then
  echo "  模式: 正式候选（严格：干净树 + 精确 tag + 必过检查）"
else
  echo "  模式: 开发快照（只要求 Rust 检查通过；正式发布请加 --strict）"
fi

# 配方检查：开发快照只告警；正式候选在此阶段直接阻断。
if [ -n "$(git status --porcelain 2>/dev/null)" ]; then
  if [ "$STRICT" = "1" ]; then
    echo "  ❌ 工作区不干净：正式发布会阻断（meta.git_commit 无法代表未提交改动）" >&2
    exit 1
  fi
  echo "  ⚠️  工作区不干净：产物内 meta.git_commit 只标识提交，无法代表未提交改动"
fi
if [ -z "$(git tag --points-at HEAD --list "$VERSION_PATTERN" 2>/dev/null)" ]; then
  if [ "$STRICT" = "1" ]; then
    echo "  ❌ HEAD 缺少产品版本 tag（$VERSION_PATTERN）：正式发布必须可按 tag 引用" >&2
    exit 1
  fi
  echo "  ⚠️  当前 HEAD 没有产品版本 tag（$VERSION_PATTERN）：产物只是构建快照"
fi

echo
echo "== ① 共享质量门禁（scripts/check.sh） =="
if [ "$STRICT" = "1" ]; then
  # 版本口径 + 干净树 + 精确 tag 由 check_version.py 阻断；随后跑全部候选门禁。
  "$PY" scripts/check_version.py --expect "$VERSION" --require-clean --require-tag
  env -u BBPE_MSRV BBPE_ALLOW_MISSING_INFERENCE=0 \
    scripts/check.sh rust rust-msrv python-base inference-cpu artifacts release
else
  scripts/check.sh rust
  if ! "$PY" scripts/check_version.py --expect "$VERSION"; then
    echo "  ⚠️  版本口径不一致（开发快照允许；正式发布将阻断）" >&2
  fi
  if ! scripts/check.sh python-base; then
    echo "  ⚠️  Python 基础测试未通过/未执行（开发快照允许；正式发布将阻断）" >&2
  fi
fi

echo
echo "== ①-b 产物 git_commit 一致性比对（G1 可追溯） =="
# B1：A6 的修复（只监视 `.git/HEAD`）被实证**无效** —— HEAD 的内容是
# `ref: refs/heads/<branch>`，只在切分支 / detach 时变，`git commit` 改的是它
# 指向的 ref 文件。build.rs 已改为监视该 ref + `packed-refs`，但这类"写了注释、
# 加了代码、没验证过"的失效最容易复发 —— 它比不修更危险，因为后来者会默认
# 它是好的。故发布时实测一次：训一个 1 行的玩具模型，读它 meta.git_commit。
probe_fail() {
  if [ "$STRICT" = "1" ]; then
    echo "  ❌ $1（正式候选阻断）" >&2
    exit 1
  fi
  echo "  ⚠️  $1"
}
if [ "$COMMIT" != "unknown" ] && [ -x ./target/release/bbpe ]; then
  probe="$(mktemp -d)"
  printf '{"text": "hello world 你好世界 abc 123"}\n' > "$probe/corpus.jsonl"
  if ./target/release/bbpe train --input "$probe/corpus.jsonl" --vocab 300 \
      --output "$probe/model.json" >/dev/null 2>&1; then
    built="$(sed -n 's/.*"git_commit"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' \
      "$probe/model.json" | head -1)"
    if [ -z "$built" ]; then
      probe_fail "产物缺少 meta.git_commit 字段，无法追溯构建提交"
    elif [ "$built" != "$COMMIT" ]; then
      probe_fail "产物内 git_commit=$built ≠ HEAD $COMMIT（build.rs 未跟随新提交；请 cargo clean 后重跑）"
    else
      echo "  ✅ 产物内 git_commit=$built 与 HEAD $COMMIT 一致"
    fi
  else
    probe_fail "探针训练失败，无法验证 git_commit 比对"
  fi
  rm -rf "$probe"
else
  probe_fail "无 git 信息或缺少 ./target/release/bbpe，无法比对 git_commit"
fi

# 统一构建门禁（T-10）已并入 `scripts/check.sh release`：只跑一次，避免两套清单漂移。

echo
echo "== ② 打包 =="
rm -rf dist
mkdir -p "dist/bbpe-$VERSION-full" "dist/bbpe-$VERSION-v2"

stage() { # stage <dir> <bins...>
  local dir="$1"; shift
  for b in "$@"; do
    if [ ! -f "target/release/$b" ]; then
      echo "  ❌ 缺少 bin: $b（构建失败？）" >&2
      exit 1
    fi
    cp "target/release/$b" "$dir/"
  done
}

stage "dist/bbpe-$VERSION-full" "${FULL_BINS[@]}" "${LEGACY_BINS[@]}"
stage "dist/bbpe-$VERSION-v2" "${V2_BINS[@]}"

# 两个包共用同一份使用说明（v2 包只需看“快速上手 + 小语料”两节）。
# 文档缺失时阻断发布，避免产出不含使用说明的发布包。
DOC_SRC="docs/使用说明.md"
if [ ! -f "$DOC_SRC" ]; then
  echo "  ❌ 未找到 $DOC_SRC（随包文档缺失），阻断发布" >&2
  exit 1
fi
for d in "dist/bbpe-$VERSION-full" "dist/bbpe-$VERSION-v2"; do
  cp "$DOC_SRC" "$d/"
done

# 包内说明卡：把"我是谁、怎么用"讲清楚
cat > "dist/bbpe-$VERSION-full/README.txt" <<EOF
bbpe $VERSION（完整工具链，commit $COMMIT）

统一入口：./bbpe <子命令>
  train   训练词表（不采样=全量精确；加 --sample-rate=大语料采样训练）
  sweep   一次训练扫全部词表规模，可 --export-at 直接导出
  cut     从 K_max 模型导出任意规模（零重训）
  sample  单独采样（进阶：一份样本训多个模型）
  compare 比对两条 merges 序列（判断采样率是否足够）
  inspect 模型体检 / 校验 / v0→v1 迁移
  encode  文本 → token id（验证训练产物；默认不放行任何 special）
  decode  token id → 文本（与 encode 成对使用，可做端到端回归）

词表规模单位：一律为总词表 = 256 基础字节 + merges 数 K。

详细用法见随包的 使用说明.md。
模型格式为 format_version=1；产品版本（$VERSION）与模型格式版本不是同一口径。

构建出处（tag 即构建配方，产物不随仓库归档）：
  提交:     $COMMIT
  构建命令: $BUILD_CMD
  工具链:   $RUSTC_VER
  重建:     在提交 $COMMIT 的干净树上执行上述构建命令，再跑 scripts/release.sh --strict
EOF

cat > "dist/bbpe-$VERSION-v2/README.txt" <<EOF
bbpe $VERSION · v2 演示形态（commit $COMMIT）

这是**同一次构建**产出的完整包的子集，只含两个命令：

  ./train   --input corpus.jsonl --vocab 100256 --output vocab.json
  ./inspect vocab.json --validate-only

适用场景：演示、教学、小语料（能装进内存）训练。
语料变大时不必换包：完整包里的 train 与本包的 train 是同一个文件，
只需加参数：--sample-rate 0.2 --heldout-rate 0.005 --heldout-out heldout.jsonl

⚠️ 本形态是"演示 / 小语料"用途的打包选择，不是另一条版本线：
   它不单独发版本号，也不单独演进，随每次发布从同一次提交裁剪。

构建出处（与完整包同一次构建、同一提交）：
  提交:     $COMMIT
  构建命令: $BUILD_CMD
  工具链:   $RUSTC_VER
  重建:     在提交 $COMMIT 的干净树上执行上述构建命令，再跑 scripts/release.sh --strict
EOF

echo "  ✅ 已打包 dist/bbpe-$VERSION-full 与 dist/bbpe-$VERSION-v2"

echo
echo "== ③ 归档 =="
tar -czf "dist/bbpe-$VERSION-full.tar.gz" -C dist "bbpe-$VERSION-full"
tar -czf "dist/bbpe-$VERSION-v2.tar.gz" -C dist "bbpe-$VERSION-v2"

echo
echo "== ④ 校验和 =="
(cd dist && sha256sum "bbpe-$VERSION-full.tar.gz" "bbpe-$VERSION-v2.tar.gz" | tee SHA256SUMS.txt)

# 候选清单：把版本、提交、检查报告与产物哈希绑在同一次运行里。
cat > "dist/release-manifest.json" <<EOF
{
  "product_version": "$VERSION",
  "model_format_version": 1,
  "commit": "$COMMIT",
  "dirty": $( [ -n "$(git status --porcelain 2>/dev/null)" ] && echo true || echo false ),
  "channel": $( [ "$STRICT" = "1" ] && echo '"release-candidate"' || echo '"dev-snapshot"' ),
  "rustc": "$RUSTC_VER",
  "check_report": "$BBPE_CHECK_LOG_DIR"
}
EOF

echo
echo "== 完成 =="
echo "  产物: dist/bbpe-$VERSION-full.tar.gz  dist/bbpe-$VERSION-v2.tar.gz"
echo "  清单: dist/release-manifest.json"
echo "  检查报告: $BBPE_CHECK_LOG_DIR"
echo
echo "  若要给演示形态打一个可引用的锚点，用 tag 而不是分支（tag 是快照，不会漂移）："
echo "    git tag demo-v2-rel${VERSION#v} && git push origin demo-v2-rel${VERSION#v}"
