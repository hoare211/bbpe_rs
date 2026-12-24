# bbpe_rs

[![CI](https://github.com/hoare211/bbpe_rs/actions/workflows/quality.yml/badge.svg)](https://github.com/hoare211/bbpe_rs/actions/workflows/quality.yml)
[![PyPI](https://img.shields.io/pypi/v/bbpe_tokenizer.svg)](https://pypi.org/project/bbpe_tokenizer/)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#许可证)

用 Rust 实现的 byte-level BPE 分词器训练器与编码器，带 Python 绑定。为
**装不进内存的语料**和**需要可复现模型产物**的流水线而设计。

`bbpe_rs` 从原始 JSONL 或纯文本训练词表，可在不重训的前提下导出任意更小规模
的分词器，并用确定性的 Rust 内核完成编解码。模型是一个普通 JSON 文件，自带
出身信息（构建 commit、语料统计、预分词 pattern），加载时做自洽性校验。

> **状态：0.6.0（pre-1.0）。** 模型格式已稳定；公开 API 仍可能在小版本间调整。

English README: [README.md](https://github.com/hoare211/bbpe_rs/blob/main/README.md)。

## 特性

- **流式语料读取** —— JSONL / 纯文本逐行处理，语料规模由磁盘而非内存决定。
- **超内存训练** —— 加 `--sample-rate` 对远大于内存的语料做行级随机采样训练，
  并生成独立 held-out 集用于验收。
- **免重训导出** —— 一次训练到 `K_max`，再用 `bbpe cut` 导出任意更小词表，
  merge 顺序完全一致。
- **确定性** —— 相同语料与参数产出相同 merges 与 token id，与线程数无关。
- **可复现产物** —— 模型记录构建 commit、语料计数、采样参数与预分词 pattern；
  `bbpe inspect` 会重新校验，失败时以非零退出码结束。
- **Python 绑定** —— 训练与长文本编码释放 GIL，支持 `Ctrl+C`、
  `CancellationToken` 与 `timeout`。
- **TokenBuffer / DLPack** —— 大批量编码结果可作为只读连续缓冲区消费，
  或独占交接给 CPU Tensor，无需先物化为 Python `list[int]`。
- **Rust 核心零 `unsafe`** —— FFI 相关的 `unsafe` 仅隔离在 Python 绑定层。

## 安装与快速上手

| 需求 | 安装 | 获得的内容 |
|---|---|---|
| 只用 Python | `python -m pip install bbpe_tokenizer` | Python API，不含 CLI 或 Torch |
| 只用命令行 | `python -m pip install bbpe_tokenizer_cli` | 仅原生 `bbpe`，不含 Python API |
| Python + CLI | `python -m pip install "bbpe_tokenizer[cli]"` | Python API 与匹配版本的原生 `bbpe` |
| Rust 库 | `cargo add bbpe_rs` | Rust API，默认不启用 PyO3 |
| Cargo CLI | `cargo install bbpe_rs --locked --bin bbpe` | 仅把 `bbpe` 放入 PATH，不安装 `cut` 等通用名称 |

pip 包需要 Python 3.8+；已发布 wheel 不需要 Rust，源码构建需要 Rust 1.85+
（edition 2024）。完整 release 压缩包包含 8 个正式独立子命令、旧别名和 4 个
进阶工具；v2 演示包仅包含 `train` 与 `inspect`。基准和探针不是另一套正式训练
API，详见[分发说明](docs/使用说明.md#3-安装与构建)。

### CLI

```bash
(
  set -euo pipefail
  work=$(mktemp -d)
  trap 'rm -rf "$work"' EXIT
  mkdir -p "$work/output"
  for _ in $(seq 1 100); do
    printf 'hello world 你好世界\nbyte pair encoding merges frequent pairs\n'
  done > "$work/train.txt"
  model="$work/output/vocab.json"

  bbpe train --input "$work/train.txt" --format text --vocab 300 --output "$model"
  bbpe inspect "$model" --validate-only
  bbpe encode --model "$model" --text '你好世界' --json |
    bbpe decode --model "$model" --ids-stdin --raw
  printf '\n'
)
```

`--vocab 300` 表示最多 44 条 merge（另有 256 个基础字节）。执行
`bbpe --help`、`bbpe train --help` 或 `bbpe help train` 查看参数说明。脚本可用
`--json`；`decode --raw` 则保留原文有没有末尾换行。`bbpe --version` 是程序版本，
不是模型的 `format_version`。源码构建可执行 `cargo build --release --locked --bin bbpe`。

### 大语料

把自己的语料放到 `data/large.jsonl`，每行是一个 `{"text": "..."}` 对象：

```bash
bbpe train \
    --input data/large.jsonl --format jsonl \
    --vocab 100256 --output output/vocab_100k.json \
    --sample-rate 0.2 --heldout-rate 0.005 --heldout-out output/heldout.jsonl
```

未配置采样和 held-out 时全量训练。`--sample-rate` 按行随机采样；只配置
held-out 时，剩余行全部用于训练。如需 `--max-bytes` 或 `--sample-out` 而不
降采样，显式传 `--sample-rate 1`。峰值 RSS 预估为 `9.2 × 训练语料字节数`；
超出可用内存预算时，预检可在训练前拒绝请求并提示降采样。

### Python

安装基础包后，可直接复制下面的示例。它在临时目录生成语料和模型，不依赖
已有文件、CLI 或 Torch：

```python
from pathlib import Path
from tempfile import TemporaryDirectory

from bbpe_tokenizer import BBPETokenizer, BBPETrainer, TextFileReader, TrainerConfig

with TemporaryDirectory() as tmp:
    root = Path(tmp)
    corpus = root / "train.txt"
    model = root / "vocab.json"
    corpus.write_text("hello world 你好世界\n" * 100, encoding="utf-8")

    trainer = BBPETrainer(TrainerConfig(vocab_size=300))
    trainer.train(TextFileReader(corpus))
    trainer.save(model)

    tok = BBPETokenizer(model)
    ids = tok.encode_ordinary("你好世界")
    assert tok.decode(ids) == "你好世界"
    print(ids)
```

也可从 `bbpe_tokenizer.bbpe_rs` 导入同一个 `BBPETokenizer`。在同一 Python
会话里，即使临时模型文件已移除，加载完成的 `tok` 仍可使用。大批量结果无需
先物化为 Python `list[int]`：

```python
text = "你好世界\n" * 10_000
buf = tok.encode_ordinary_parallel_buffer(text, num_threads=2)
view = memoryview(buf)  # 只读、连续 int32
```

`encode_ordinary_dlpack(text)` 可一次性独占交接给 `torch.from_dlpack(...)`。
NumPy 为可选依赖：`pip install "bbpe_tokenizer[numpy]"`。

`bbpe_tokenizer[logits]` 安装可选的 `torch` / `transformers`，供
`UTF8StrictLogitsProcessor` 使用。它接收 `BBTokenizer` 包装类而非原生
`BBPETokenizer`，约束 UTF-8 延续字节，但不是完整的 Unicode 校验器。见
[CPU 示例](docs/使用说明.md#82-高层-bbtokenizer)。

### 源码安装与升级

源码目录中可执行 `python -m pip install .` 安装 Python API；也可在已激活且
装有 `maturin` 的虚拟环境中执行 `maturin develop --release`。组合升级请继续带
extra：`python -m pip install --upgrade "bbpe_tokenizer[cli]"`。卸载两个包可用
`python -m pip uninstall bbpe_tokenizer bbpe_tokenizer_cli`。如果 PATH 中还有
Cargo 版本，可用 `command -v bbpe` 确认实际调用来源。

## 性能

以下为单机 43 GB 内存 + SSD、中文网页语料、10 万词表下的实测值，仅供参考，
不构成性能承诺。

| 场景 | 吞吐 |
|---|---|
| 训练（8.28 GB JSONL 语料） | 约 3.7 MB/s |
| 语料采样 | 约 56 MB/s |
| 训练峰值 RSS | 约 9.2 × 语料字节数 |

在自己的机器上复测：

```bash
cargo run --release --bin bench -- data/corpus.jsonl 2256 2
```

## 模型格式

模型是单个 JSON 文档（`format = "bbpe-rs-model"`、`format_version = 1`），包含
字节词表、有序 merge 列表、预分词 pattern、special tokens 与 `meta` 块。缺少
`format` / `pre_tokenizer_pattern` 的 v0 旧模型可迁移；先将原训练正则写入
`training-pattern.txt`：

```bash
bbpe inspect --migrate legacy_tokenizer.json vocab_v1.json --pattern "$(cat training-pattern.txt)"
```

## 目录结构

```text
src/            Rust 库、CLI 分发与各子命令
python/         Python 包（Rust 扩展的薄封装）
tests/          Rust 集成测试与 pytest 用例
bench/          大语料准备与编码基准
examples/       小型 Rust 探针
scripts/        共享质量门禁与发布工具
docs/           使用说明（中文）
```

## 文档

- [使用说明](docs/使用说明.md) —— CLI 参考、Python API、模型契约与故障排查。
- [README.md](https://github.com/hoare211/bbpe_rs/blob/main/README.md) —— 英文 README。

## 发布（维护者）

推送精确的产品 tag（如 `v0.6.0`）会触发
[`.github/workflows/pypi.yml`](.github/workflows/pypi.yml)：先运行严格发布门禁，
再为 Python API（`bbpe_tokenizer`）和原生 CLI（`bbpe_tokenizer_cli`）分别构建各平台
wheel 与 sdist，对每个 CLI 制品执行安装冒烟，最后通过 Trusted Publishing **先发布 CLI 包、
再发布 API 包**。首次发布前，在 PyPI 账户侧栏的 **Publishing** 页面分别为
`bbpe_tokenizer` 与 `bbpe_tokenizer_cli` 添加 pending Trusted Publisher：owner 为
`hoare211`、repository 为 `bbpe_rs`、workflow 为 `pypi.yml`、environment 为 `pypi`；
每个项目的首次上传会自动创建对应项目。同时在 GitHub 仓库创建同名 `pypi` environment，
后续可按需添加保护规则。API 包通过 `cli` extra 精确绑定同版本 CLI 包。

本地构建并发布当前平台的 API 与 CLI wheel / sdist：

```bash
scripts/publish-pypi.sh --dry-run   # 只验证和构建，不上传
scripts/publish-pypi.sh             # 使用 .env 中的 PYPI_TOKEN 上传
```

本地脚本同样先发布 CLI 包再发布 API 包，上传前核对 PyPI 同版本既有文件与本地内容一致，
内容不一致则拒绝上传，只补发缺失制品。本地发布要求工作区干净，且 `HEAD` 精确指向
`v<version>` tag；已发布 tag 不得移动，PyPI 版本号不得复用。本地令牌需要同时具备两个包
的上传权限，或为两个包分别提供凭据。

## 参与贡献

见 [CONTRIBUTING.md](https://github.com/hoare211/bbpe_rs/blob/main/CONTRIBUTING.md)。安全漏洞报告见 [SECURITY.md](https://github.com/hoare211/bbpe_rs/blob/main/SECURITY.md)。

## 许可证

本项目采用双许可，你可任选其一：

- Apache License 2.0（[LICENSE-APACHE](https://github.com/hoare211/bbpe_rs/blob/main/LICENSE-APACHE)）
- MIT（[LICENSE-MIT](https://github.com/hoare211/bbpe_rs/blob/main/LICENSE-MIT)）

这是 Rust 生态的常见做法：选择最适合你项目的许可证即可。

除非你明确声明，否则按 Apache-2.0 的定义有意提交以纳入本项目的任何贡献，
都将按上述双许可授权，不附加任何额外条款。
