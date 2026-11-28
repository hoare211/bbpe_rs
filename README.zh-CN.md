# bbpe_rs

[![CI](https://github.com/hoare211/bbpe_rs/actions/workflows/quality.yml/badge.svg)](https://github.com/hoare211/bbpe_rs/actions/workflows/quality.yml)
[![PyPI](https://img.shields.io/pypi/v/bbpe_tokenizer.svg)](https://pypi.org/project/bbpe_tokenizer/)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#许可证)

用 Rust 实现的 byte-level BPE 分词器训练器与编码器，带 Python 绑定。为
**装不进内存的语料**和**需要可复现模型产物**的流水线而设计。

`bbpe_rs` 从原始 JSONL 或纯文本训练词表，可在不重训的前提下导出任意更小规模
的分词器，并用确定性的 Rust 内核完成编解码。模型是一个普通 JSON 文件，自带
出身信息（构建 commit、语料统计、预分词 pattern），加载时做自洽性校验。

> **状态：0.5.2（pre-1.0）。** 模型格式已稳定；公开 API 仍可能在小版本间调整。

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

## 快速上手

环境要求：Rust 1.85+（edition 2024）；只有 Python 绑定需要 Python 3.8+。

```bash
git clone https://github.com/hoare211/bbpe_rs.git
cd bbpe_rs

# 纯 CLI：不拉 pyo3，编译更快
cargo build --release --no-default-features
```

建一个小语料并训练：

```bash
mkdir -p data output
for _ in $(seq 1 100); do
  printf '{"text": "hello world 你好世界"}\n{"text": "byte pair encoding merges frequent pairs"}\n{"text": "分词器需要足够多样的语料"}\n'
done > data/train.jsonl

./target/release/bbpe train \
    --input data/train.jsonl --format jsonl \
    --vocab 300 --output output/vocab.json

./target/release/bbpe inspect output/vocab.json
./target/release/bbpe encode --model output/vocab.json --text 'hello world'
./target/release/bbpe decode --model output/vocab.json --ids 104,101,108   # hel
```

`--vocab 300` 表示 256 个基础字节 + 44 条 merge。上面重复三次的句子只是冒烟
语料，真实训练请换成自己的数据。

每个子命令也可作为独立 bin 调用（`train`、`inspect`、`encode`、`decode` …），
或统一用 `bbpe <子命令>`。

### 大语料

```bash
./target/release/bbpe train \
    --input data/large.jsonl --format jsonl \
    --vocab 100256 --output output/vocab_100k.json \
    --sample-rate 0.2 --heldout-rate 0.005 --heldout-out output/heldout.jsonl
```

不传 `--sample-rate` 即全量精确训练；传了则按行随机采样，并把 held-out 单独落盘。
训练峰值 RSS 约为 `9.2 × 训练语料字节数`。开工前会做内存预检，超预算时直接给出
可复制的降采样命令，而不是硬扛到 OOM。

### Python

```bash
pip install bbpe_tokenizer

# 从源码安装（需要 Rust 1.85+）：
pip install maturin
maturin develop --release        # 或：pip install .
```

```python
from bbpe_tokenizer import BBPETokenizer, BBPETrainer, TrainerConfig, JsonlFileReader

# 训练
trainer = BBPETrainer(TrainerConfig(vocab_size=100256))
trainer.train(JsonlFileReader.static_text("data/train.jsonl"))
trainer.save("output/vocab.json")

# 编码 / 解码
tok = BBPETokenizer("output/vocab.json")
ids = tok.encode_ordinary("hello world")
print(ids, tok.decode(ids))
```

`torch` / `transformers` 是可选依赖，仅 `UTF8StrictLogitsProcessor` 需要：

```bash
pip install "bbpe_tokenizer[logits]"
```

大批量结果无需先物化为 Python `list[int]`：

```python
buf = tok.encode_ordinary_parallel_buffer(text, num_threads=8)
view = memoryview(buf)  # 只读、连续 int32
```

`encode_ordinary_dlpack(text)` 可一次性独占交接给 `torch.from_dlpack(...)`。
NumPy 为可选依赖：`pip install "bbpe_tokenizer[numpy]"`。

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
`format` / `pre_tokenizer_pattern` 的 v0 旧模型可迁移：

```bash
bbpe inspect legacy_tokenizer.json --migrate vocab_v1.json --pattern "<训练时使用的 pattern>"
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

- [docs/使用说明.md](https://github.com/hoare211/bbpe_rs/blob/main/docs/%E4%BD%BF%E7%94%A8%E8%AF%B4%E6%98%8E.md) —— 完整使用说明：CLI 参考、Python API、
  模型契约、故障排查。
- [README.md](https://github.com/hoare211/bbpe_rs/blob/main/README.md) —— 英文 README。

## 发布（维护者）

推送精确的产品 tag（如 `v0.5.2`）会触发
[`.github/workflows/pypi.yml`](.github/workflows/pypi.yml)：先运行严格发布门禁，
再构建各平台 wheel 和 sdist，最后通过 Trusted Publishing 将 `bbpe_tokenizer`
发布到 PyPI。首次发布前，在 PyPI 账户侧栏的 **Publishing** 页面为项目
`bbpe_tokenizer` 添加 pending Trusted Publisher：owner 为 `hoare211`、repository
为 `bbpe_rs`、workflow 为 `pypi.yml`、environment 为 `pypi`；首次上传会自动创建项目。
同时在 GitHub 仓库创建同名 `pypi` environment，后续可按需添加保护规则。

本地构建并发布当前平台的 wheel 与 sdist：

```bash
scripts/publish-pypi.sh --dry-run   # 只验证和构建，不上传
scripts/publish-pypi.sh             # 使用 .env 中的 PYPI_TOKEN 上传
```

本地发布要求工作区干净，且 `HEAD` 精确指向 `v<version>` tag。已发布 tag 不得移动，
PyPI 版本号不得复用。

## 参与贡献

见 [CONTRIBUTING.md](https://github.com/hoare211/bbpe_rs/blob/main/CONTRIBUTING.md)。安全漏洞报告见 [SECURITY.md](https://github.com/hoare211/bbpe_rs/blob/main/SECURITY.md)。

## 许可证

本项目采用双许可，你可任选其一：

- Apache License 2.0（[LICENSE-APACHE](https://github.com/hoare211/bbpe_rs/blob/main/LICENSE-APACHE)）
- MIT（[LICENSE-MIT](https://github.com/hoare211/bbpe_rs/blob/main/LICENSE-MIT)）

这是 Rust 生态的常见做法：选择最适合你项目的许可证即可。

除非你明确声明，否则按 Apache-2.0 的定义有意提交以纳入本项目的任何贡献，
都将按上述双许可授权，不附加任何额外条款。
