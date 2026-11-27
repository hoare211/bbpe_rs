#!/usr/bin/env bash
# run_all.sh — 200G 语料分词器训练端到端流水线（对应 README §6）
#
# D05 变更（2026-11-21）：
#   - 每次运行使用独立目录 runs/<run-id>/，不再覆盖 output/ 的历史实验；
#   - 启动即写 manifest.json（提交、二进制哈希、机器、数据、抽样配置、阈值）；
#   - 阶段失败写入 failed_stage 与退出码，重试产生新的 run-id；
#   - 增加小/中规模预检（PRECHECK_ONLY=1）与预算确认门槛（BUDGET_CONFIRMED=1）。
#
# 用法：
#   # 1) 预检（推荐先跑）：小样本正确性 + 资源预检
#   PRECHECK_ONLY=1 bash bench/200G规模语料/run_all.sh /data/corpus/train.jsonl 150256
#
#   # 2) 正式运行（必须先确认机器/磁盘/时间预算）
#   BUDGET_CONFIRMED=1 bash bench/200G规模语料/run_all.sh /data/corpus/train.jsonl 150256
#
# 环境变量：
#   SAMPLE_RATE=0.02 HELDOUT_RATE=0.005 COMPARE_RATE=0.05
#   BUDGET_CONFIRMED=1     正式运行必需；未确认时脚本只做环境检查后退出
#   PRECHECK_ONLY=1        只跑预检（小样本训练 + inspect）
#   PRECHECK_LINES=200000  预检样本行数
#   RUN_ID=<id>            自定义运行目录名
#   BBPE=target/release/bbpe  PYTHON=python3  PY_BENCH=.venv-bench/bin/python
#   SKIP_HF=1 HF_MAX_GB=1 COMPARE_GB=1 COMPARE_PROCS=8
#
# 步骤：precheck → train(采样 + held-out) → inspect → sweep →
#       compare(嵌套样本对照) → eval_quality → bench_encode → compare_engines
set -Eeuo pipefail

CORPUS="${1:?用法: run_all.sh <train.jsonl> <总词表 如 150256>}"
VOCAB="${2:-150256}"
SAMPLE_RATE="${SAMPLE_RATE:-0.02}"
HELDOUT_RATE="${HELDOUT_RATE:-0.005}"
COMPARE_RATE="${COMPARE_RATE:-0.05}"
BUDGET_CONFIRMED="${BUDGET_CONFIRMED:-0}"
PRECHECK_ONLY="${PRECHECK_ONLY:-0}"
PRECHECK_LINES="${PRECHECK_LINES:-200000}"

BBPE="${BBPE:-target/release/bbpe}"
PYTHON="${PYTHON:-python3}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"

RUN_ID="${RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)}"
RUN_DIR="$HERE/runs/$RUN_ID"
OUT="$RUN_DIR"
CURRENT_STAGE="bootstrap"
mkdir -p "$RUN_DIR"/{logs,data,models,precheck}
mkdir -p "$HERE/runs"
printf '%s\n' "$RUN_ID" >"$HERE/runs/LATEST"

log() { echo -e "\n\033[1;36m== $* ==\033[0m" | tee -a "$OUT/logs/pipeline_main.log"; }
say() { echo "$*" | tee -a "$OUT/logs/pipeline_main.log"; }

cd "$ROOT"

COMMIT="$(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
DIRTY="$( [ -n "$(git status --porcelain 2>/dev/null)" ] && echo true || echo false )"
BIN_SHA="$(sha256sum "$BBPE" 2>/dev/null | awk '{print $1}' || true)"
MEM_GB="$(awk '/MemTotal/ {printf "%.1f", $2/1024/1024}' /proc/meminfo 2>/dev/null || echo unknown)"

write_manifest() { # status
  local status="$1"
  "$PYTHON" - "$OUT/manifest.json" "$status" <<'PY' || true
import json, os, platform, subprocess, sys, time
out, status = sys.argv[1], sys.argv[2]
env = os.environ
def envv(name, default=""):
    return env.get(name, default)
data = {
    "run_id": envv("RUN_ID"),
    "status": status,
    "started_at": envv("BBPE_RUN_STARTED"),
    "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "stage": envv("BBPE_CURRENT_STAGE"),
    "failed_stage": envv("BBPE_FAILED_STAGE") or None,
    "failed_exit_code": int(env["BBPE_FAILED_EXIT"]) if env.get("BBPE_FAILED_EXIT") else None,
    "git_commit": envv("BBPE_COMMIT"),
    "git_dirty": envv("BBPE_DIRTY") == "true",
    "binary": envv("BBPE_BIN"),
    "binary_sha256": envv("BBPE_BIN_SHA") or None,
    "machine": {
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "mem_total_gb_approx": envv("BBPE_MEM_GB"),
        "python": platform.python_version(),
    },
    "data": {
        "corpus": envv("BBPE_CORPUS"),
        "corpus_bytes": int(env["BBPE_CORPUS_BYTES"]) if env.get("BBPE_CORPUS_BYTES", "").isdigit() else None,
        "vocab": int(env["BBPE_VOCAB"]) if env.get("BBPE_VOCAB", "").isdigit() else None,
        "sample_rate": envv("BBPE_SAMPLE_RATE"),
        "heldout_rate": envv("BBPE_HELDOUT_RATE"),
        "compare_rate": envv("BBPE_COMPARE_RATE"),
        "train_sample_bytes": int(env["BBPE_TRAIN_SAMPLE_BYTES"]) if env.get("BBPE_TRAIN_SAMPLE_BYTES", "").isdigit() else None,
    },
    "thresholds": {
        "correctness_diffs_allowed": 0,
        "perf_regression_investigation_line": "10%（须在测量前确认；不是既有项目标准）",
    },
    "notes": [
        "采样训练不是全量精确训练；报告必须同时记录原始语料量与实际训练样本量。",
        "性能数字必须绑定本次 run-id、机器与数据清单，不能跨批次直接比较绝对吞吐。",
    ],
}
with open(out, "w", encoding="utf-8") as f:
    json.dump(data, f, ensure_ascii=False, indent=2)
    f.write("\n")
PY
}

on_error() {
  local code=$?
  export BBPE_FAILED_STAGE="$CURRENT_STAGE"
  export BBPE_FAILED_EXIT="$code"
  say "❌ 阶段失败：$CURRENT_STAGE（exit=$code）。运行目录：$RUN_DIR"
  write_manifest "failed"
  printf '%s\n' "$CURRENT_STAGE" >"$RUN_DIR/failed_stage.txt"
  exit "$code"
}
trap on_error ERR

# 显式失败也必须写清单：`exit 1` 不会触发 ERR trap。
die() {
  echo "❌ $*" >&2
  export BBPE_FAILED_STAGE="$CURRENT_STAGE"
  export BBPE_FAILED_EXIT=1
  write_manifest "failed"
  printf '%s\n' "$CURRENT_STAGE" >"$RUN_DIR/failed_stage.txt"
  exit 1
}

stage_begin() {
  CURRENT_STAGE="$1"
  export BBPE_CURRENT_STAGE="$CURRENT_STAGE"
  log "$1"
}

# 记录本次运行的静态口径（只写一次；retry 使用新 RUN_ID）
export BBPE_RUN_STARTED="$(date -u +%Y%m%dT%H%M%SZ)"
export BBPE_COMMIT="$COMMIT" BBPE_DIRTY="$DIRTY"
export BBPE_BIN="$BBPE" BBPE_BIN_SHA="$BIN_SHA" BBPE_MEM_GB="$MEM_GB"
export BBPE_CORPUS="$CORPUS" BBPE_VOCAB="$VOCAB"
export BBPE_SAMPLE_RATE="$SAMPLE_RATE" BBPE_HELDOUT_RATE="$HELDOUT_RATE"
export BBPE_COMPARE_RATE="$COMPARE_RATE"
export RUN_ID
export BBPE_CURRENT_STAGE="$CURRENT_STAGE"
[ -f "$CORPUS" ] && export BBPE_CORPUS_BYTES="$(stat -c %s "$CORPUS" 2>/dev/null || echo '')"
write_manifest "running"

stage_begin "0/8 环境检查"
[ -f "$CORPUS" ] || die "语料不存在：$CORPUS"
command -v "$BBPE" >/dev/null || die "未找到 $BBPE，先 cargo build --release --no-default-features"
# R4-10：标准安装（pyproject.toml: module-name = "bbpe_tokenizer.bbpe_rs"）下
# 顶层 `import bbpe_rs` 不存在，实测路径是 `bbpe_tokenizer.bbpe_rs`。
# 原脚本只试顶层路径，失败仅打印"跳过"，质量/性能两步被静默略过而流水线
# 仍报"完成"。现在：按候选路径探测，**全部失败即阻断**（这两步是本流水线
# 的组成部分，不是可选装饰）。
if PYTHONPATH="$ROOT/python" "$PYTHON" -c "
import importlib, sys
for name in ('bbpe_tokenizer.bbpe_rs', 'bbpe_rs'):
    try:
        importlib.import_module(name); sys.exit(0)
    except ImportError:
        continue
sys.exit(1)
" 2>/dev/null; then
    say "✅ Python 绑定可用（bbpe_tokenizer.bbpe_rs 或 bbpe_rs）"
else
    echo "先执行：maturin develop --release --skip-install" >&2
    echo "（pyproject.toml 声明 module-name = \"bbpe_tokenizer.bbpe_rs\"，装在包内）" >&2
    die "找不到 Rust Python 绑定（已尝试 bbpe_tokenizer.bbpe_rs / bbpe_rs）"
fi
{
  echo "run_id: $RUN_ID"
  echo "commit: $COMMIT (dirty=$DIRTY)"
  echo "binary: $BBPE ($BIN_SHA)"
  nproc
  free -g | head -2
} | tee "$OUT/logs/env.log"

if [ "$PRECHECK_ONLY" != "1" ] && [ "$BUDGET_CONFIRMED" != "1" ]; then
  say "⚠️ 未设置 BUDGET_CONFIRMED=1：已完成环境检查，未启动训练/基准。"
  say "   预检可先跑：PRECHECK_ONLY=1 bash $0 $CORPUS $VOCAB"
  say "   正式运行前请确认 CPU/内存/磁盘/语料访问与时间预算，然后："
  say "   BUDGET_CONFIRMED=1 bash $0 $CORPUS $VOCAB"
  write_manifest "blocked-budget"
  exit 0
fi

PRECHECK_CORPUS="$OUT/precheck/corpus.jsonl"
stage_begin "1/8 小/中规模预检（前 ${PRECHECK_LINES} 行）"
"$PYTHON" - "$CORPUS" "$PRECHECK_CORPUS" "$PRECHECK_LINES" <<'PY'
import itertools, sys
src, dst, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
with open(src, "rb") as f, open(dst, "wb") as g:
    for line in itertools.islice(f, n):
        g.write(line)
PY
"$BBPE" train --input "$PRECHECK_CORPUS" --format jsonl --vocab 4096 \
  --output "$OUT/precheck/vocab_4096.json" 2>&1 | tee "$OUT/logs/precheck_train.log"
"$BBPE" inspect "$OUT/precheck/vocab_4096.json" --validate-only \
  | tee "$OUT/logs/precheck_inspect.log"
say "✅ 预检通过（小样本训练 + 契约校验）"

if [ "$PRECHECK_ONLY" = "1" ]; then
  write_manifest "precheck-ok"
  say "PRECHECK_ONLY=1：停止于预检。运行目录：$RUN_DIR"
  exit 0
fi

if [ "$BUDGET_CONFIRMED" != "1" ]; then
  say "⚠️ 预检完成，但未设置 BUDGET_CONFIRMED=1：未启动大规模训练。"
  write_manifest "blocked-budget"
  exit 0
fi

stage_begin "2/8 训练（采样 ${SAMPLE_RATE} + held-out ${HELDOUT_RATE}）"
# shellcheck disable=SC2086
time "$BBPE" train \
    --input "$CORPUS" --format jsonl \
    --vocab "$VOCAB" \
    --output "$OUT/models/vocab_${VOCAB}.json" \
    --sample-rate "$SAMPLE_RATE" --sample-seed 42 \
    --heldout-rate "$HELDOUT_RATE" --heldout-seed 7 \
    --heldout-out "$OUT/data/heldout.jsonl" \
    --sample-out "$OUT/data/train_sample.jsonl" \
    2>&1 | tee "$OUT/logs/train.log"
TRAIN_SAMPLE_BYTES="$(stat -c %s "$OUT/data/train_sample.jsonl" 2>/dev/null || echo 0)"
export BBPE_TRAIN_SAMPLE_BYTES="$TRAIN_SAMPLE_BYTES"

stage_begin "3/8 模型契约校验（inspect V1–V7）"
"$BBPE" inspect "$OUT/models/vocab_${VOCAB}.json" --validate-only | tee "$OUT/logs/inspect.log"

stage_begin "4/8 sweep 选 K 并导出（一次训练，贪心前缀性质）"
"$BBPE" sweep --model "$OUT/models/vocab_${VOCAB}.json" --held-out "$OUT/data/heldout.jsonl" \
    --vocabs 33024,49408,65792,98560,131328,"$VOCAB" \
    --export-at 100256 --max-bytes 52428800 \
    2>&1 | tee "$OUT/logs/sweep.log"

stage_begin "5/8 采样充分性：${COMPARE_RATE} 嵌套样本对照（分叉点判据）"
# R4-12：对照训练必须带**与基准训练相同**的 held-out 参数（rate/seed 一致）。
# 采样器会把 held-out 命中行从训练集排除；两份训练输入的 held-out 配置不同
# 时，train_2% ⊇ train_5% 的嵌套性被破坏，compare 的结果混入了 held-out
# 差异而非采样率差异。held-out 输出写到单独文件（确定性采样下内容与基准
# 训练产出的 data/heldout.jsonl 相同，不覆盖它以免影响 sweep 已用过的文件）。
# shellcheck disable=SC2086
"$BBPE" train --input "$CORPUS" --format jsonl --vocab "$VOCAB" \
    --output "$OUT/models/vocab_${VOCAB}_$(echo "$COMPARE_RATE" | tr -d .).json" \
    --sample-rate "$COMPARE_RATE" --sample-seed 42 \
    --heldout-rate "$HELDOUT_RATE" --heldout-seed 7 \
    --heldout-out "$OUT/data/heldout_compare.jsonl" \
    2>&1 | tee "$OUT/logs/train_compare.log"
"$BBPE" compare \
    --a "$OUT/models/vocab_${VOCAB}_$(echo "$COMPARE_RATE" | tr -d .).json" \
    --b "$OUT/models/vocab_${VOCAB}.json" \
    --at 1000,10000,50000,100000,"$((VOCAB - 256))" \
    2>&1 | tee "$OUT/logs/compare.log"

# R4-11：sweep 的导出文件名是 `<源模型 stem>_<总词表>.json`（sweep.rs），
# 即 .../vocab_${VOCAB}_100256.json。缺失即失败，绝不静默评估旧文件。
EXPORT_AT=100256
MODEL="$OUT/models/vocab_${VOCAB}_${EXPORT_AT}.json"
if [ ! -f "$MODEL" ]; then
    echo "若改名失败，请检查上面的 sweep 日志" >&2
    die "未找到 sweep 导出模型 $MODEL（sweep --export-at ${EXPORT_AT} 应产出该文件）"
fi
export BBPE_MODEL="$MODEL"

stage_begin "6/8 正确性 + 质量（round-trip / offsets / special / fertility）"
PYTHONPATH="$ROOT/python" "$PYTHON" "$HERE/eval_quality.py" --model "$MODEL" \
    --input "$OUT/data/heldout.jsonl" --format jsonl \
    --json "$OUT/quality_report.json" | tee "$OUT/logs/quality.log"

stage_begin "7/8 编解码性能（吞吐 / 加速比 / 延迟 / RSS）"
PYTHONPATH="$ROOT/python" "$PYTHON" "$HERE/bench_encode.py" --model "$MODEL" \
    --input "$OUT/data/heldout.jsonl" --format jsonl --threads 1,4,8,16 \
    --json "$OUT/bench_encode.json" | tee "$OUT/logs/bench_encode.log"

stage_begin "8/8 三方编码对照（bbpe / tiktoken / HF tokenizers，同文本同进程数）"
# 说明（2026-11-07）：
# - 对照必须**同一批次**测完，绝对吞吐会随机器状态漂移（实测同配置不同时刻差 20%），
#   跨批次只能比比值；
# - HF 训练内存约 67×语料（1GB 语料峰值 ~68GB），**无法吃全量语料**，
#   故先用 HF_MAX_GB 切片，默认 1GB；SKIP_HF=1 可跳过 HF 一栏；
# - 依赖装在 .venv-bench（uv），系统 python3 通常没有 tokenizers/tiktoken。
PY_BENCH="${PY_BENCH:-$ROOT/.venv-bench/bin/python}"
[ -x "$PY_BENCH" ] || PY_BENCH="$PYTHON"
HF_MODEL="$OUT/models/hf_bpe_${VOCAB}.json"
HF_ARGS=()
if [ "${SKIP_HF:-0}" = "1" ]; then
    say "  ⚠️ SKIP_HF=1：跳过 HF 训练与对照，只比 bbpe / tiktoken"
elif [ -f "$HF_MODEL" ]; then
    say "  复用本次 run 已有 HF 模型：$HF_MODEL"
    HF_ARGS=(--hf-model "$HF_MODEL")
else
    HF_CORPUS="${HF_CORPUS:-$OUT/data/train_sample.jsonl}"
    HF_MAX_GB="${HF_MAX_GB:-1}"
    if [ ! -f "$HF_CORPUS" ]; then
        die "找不到 $HF_CORPUS（第 2 步未产出采样文件），HF 对照无法进行"
    else
        say "  HF 未就绪：按 ${HF_MAX_GB}GB 切片训练（内存约 67×语料，不能吃全量）"
        RAYON_NUM_THREADS="${HF_THREADS:-8}" \
        taskset -c "${HF_CORES:-0-7}" "$PY_BENCH" "$HERE/bench_hf.py" train \
            "$HF_CORPUS" "$VOCAB" "$HF_MODEL" "$HF_MAX_GB" \
            2>&1 | tee "$OUT/logs/hf_train.log"
        [ -f "$HF_MODEL" ] && HF_ARGS=(--hf-model "$HF_MODEL")
    fi
fi

# shellcheck disable=SC2086
PYTHONPATH="$ROOT/python" "$PY_BENCH" "$HERE/compare_engines.py" \
    --from-jsonl "$OUT/data/heldout.jsonl" --max-gb "${COMPARE_GB:-1}" \
    --text-out "$OUT/logs/compare_text.txt" \
    --bbpe-model "$MODEL" "${HF_ARGS[@]}" \
    --procs "${COMPARE_PROCS:-8}" \
    --json "$OUT/compare_engines.json" 2>&1 | tee "$OUT/logs/compare_engines.log"

stage_begin "完成"
write_manifest "completed"
say "产物目录：$RUN_DIR"
say "最终模型：$MODEL（K_max 全量: $OUT/models/vocab_${VOCAB}.json）"
say "下次重跑请使用新的 RUN_ID；本次证据与上述 run-id 绑定。"
