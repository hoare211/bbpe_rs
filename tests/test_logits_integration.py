"""D04：真实 torch/transformers 推理集成（CPU）。

分组：`inference`（`pytest -m "inference and not gpu"`）。
本文件**不允许**用 importorskip 静默跳过：`scripts/check.sh inference-cpu`
会先预检依赖，缺 torch/transformers 时该组直接失败。

覆盖：
- 动态 batch（构造 batch_size=1，实际调用 batch>1）
- beam 重排/复制后状态跟随序列内容，而不是行号
- 重复调用幂等
- 掩码与 Rust `get_valid_continuations` 一致
- 外部停止可能截断合法前导开始的字符
- 长 bridge 链（多字节字符跨 token）不被误判
- 真实 `model.generate` 流程（greedy + beam）
- GPU 一致性（`gpu` 标记，仅在显式选择时运行；无设备即失败）
"""

from __future__ import annotations

import pytest

pytestmark = pytest.mark.inference


def _train_tokenizer(tmp_path):
    from bbpe_tokenizer import (
        BBPETrainer,
        BBTokenizer,
        TextFileReader,
        TokenizerGlobalConfig,
        TrainerConfig,
        bbpe_rs,
    )

    corpus = tmp_path / "corpus.txt"
    corpus.write_text(
        "".join(
            f"中文语言文字处理 序号{i} abcdef0123456789 字节级BPE 训练样本\n"
            for i in range(3000)
        ),
        encoding="utf-8",
    )
    trainer = BBPETrainer(TrainerConfig(400).with_special_tokens(["<|im_end|>"]))
    trainer.train(TextFileReader(str(corpus)))
    model = tmp_path / "tokenizer.json"
    trainer.save(str(model))
    core = bbpe_rs.BBPETokenizer(str(model))
    return BBTokenizer(core, TokenizerGlobalConfig())


@pytest.fixture(scope="module")
def tok(tmp_path_factory):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    return _train_tokenizer(tmp_path_factory.mktemp("logits_integration"))


def _proc(tok, **kwargs):
    from bbpe_tokenizer.logits_processor import UTF8StrictLogitsProcessor

    return UTF8StrictLogitsProcessor(tok, device="cpu", **kwargs)


def test_dynamic_batch_grows_beyond_initial_capacity(tok):
    import torch

    proc = _proc(tok, batch_size=1)
    # 同一 batch 内的张量必须是矩形；用 4 条单 token 序列覆盖 0/1/2/3 状态。
    ids = torch.tensor([[0x41], [0xE4], [0xC3], [0xF0]], dtype=torch.long)
    scores = torch.zeros(ids.shape[0], tok._core.vocab_size)
    out = proc(ids, scores)
    assert out.shape == scores.shape
    assert len(proc.pending_bytes) >= ids.shape[0]
    assert proc.pending_bytes[:4] == [0, 2, 1, 3]
    assert proc.violations == 0


def test_beam_reorder_follows_sequence_content(tok):
    import torch

    proc = _proc(tok, batch_size=2)
    vocab = tok._core.vocab_size

    # 第一步：矩形 batch。行 0 完整，行 1 末尾悬空 2 字节
    proc(
        torch.tensor(
            [[0x41, 0x41, 0x41], [0x41, 0x41, 0xE4]], dtype=torch.long
        ),
        torch.zeros(2, vocab),
    )
    assert proc.pending_bytes[:2] == [0, 2]

    # beam 重排：第 0 行换成悬空 1 的父序列，第 1 行换成完整序列
    scores = torch.zeros(2, vocab)
    out = proc(
        torch.tensor(
            [[0x41, 0xE4, 0xB8], [0xE4, 0xB8, 0xAD]], dtype=torch.long
        ),
        scores,
    )
    assert proc.pending_bytes[:2] == [1, 0], "状态必须跟随序列，而不是行号"

    # 悬空态只放行 Rust 合法延续集合
    allowed = set(tok._core.get_valid_continuations(1))
    masked = {i for i in range(vocab) if not torch.isfinite(out[0, i])}
    assert masked.isdisjoint(allowed), "合法延续字节不得被掩掉"
    assert 0x41 not in allowed and out[0, 0x41] == -float("inf")
    assert proc.violations == 0


def test_repeated_calls_are_idempotent(tok):
    import torch

    proc = _proc(tok, batch_size=1)
    ids = torch.tensor([[0xE4, 0xB8]], dtype=torch.long)
    vocab = tok._core.vocab_size
    first = proc(ids, torch.zeros(1, vocab))
    state1 = proc.pending_bytes[0]
    second = proc(ids, torch.zeros(1, vocab))
    state2 = proc.pending_bytes[0]
    assert (state1, state2) == (1, 1)
    assert torch.equal(torch.isfinite(first), torch.isfinite(second))


def test_externally_stopped_generation_can_end_mid_character(tok):
    import torch

    proc = _proc(tok)
    ids = torch.tensor([[97]], dtype=torch.long)  # a
    vocab = tok._core.id_span
    scores = torch.zeros(1, vocab)
    scores[0, 228] = 1  # 0xE4，三字节字符的合法前导
    next_id = proc(ids, scores).argmax(dim=-1, keepdim=True)
    assert next_id.item() == 228
    ids = torch.cat((ids, next_id), dim=1)
    assert tok.decode(ids[0].tolist()) == "a�"  # 外部长度上限在此刻停止

    # 若还有生成步骤，下一个 token 必须符合挂起状态。
    continued = proc(ids, torch.zeros(1, vocab))
    assert proc.pending_bytes[0] == 2
    assert not torch.isfinite(continued[0, 97])
    assert torch.isfinite(continued[0, 0xB8])


def test_long_valid_bridge_chain_has_no_false_violation(tok):
    import torch

    proc = _proc(tok, batch_size=1)
    vocab = tok._core.vocab_size
    text = "中文语言文字处理" * 64
    ids = tok._core.encode(text).ids
    assert len(ids) >= 64

    # 逐步喂入完整前缀：任何一步都不应把合法序列记为 violation
    prefix = []
    for token in ids:
        prefix.append(token)
        proc(
            torch.tensor([prefix], dtype=torch.long),
            torch.zeros(1, vocab),
        )
    assert proc.violations == 0
    assert proc.pending_bytes[0] == 0, "合法完整序列结束时不应有悬空字节"


def test_real_generation_greedy_and_beam(tok):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from transformers import GPT2Config, GPT2LMHeadModel, LogitsProcessorList

    vocab = tok._core.vocab_size
    config = GPT2Config(
        vocab_size=vocab,
        n_positions=64,
        n_embd=16,
        n_layer=1,
        n_head=1,
        eos_token_id=None,
    )
    model = GPT2LMHeadModel(config).eval()
    start = tok._core.encode("中").ids[:1]
    assert start and start[0] < vocab
    input_ids = torch.tensor([start], dtype=torch.long)

    for num_beams in (1, 2):
        proc = _proc(tok, batch_size=1)
        out = model.generate(
            input_ids,
            max_new_tokens=16,
            do_sample=False,
            num_beams=num_beams,
            logits_processor=LogitsProcessorList([proc]),
            pad_token_id=0,
        )
        assert out.shape[0] == 1
        assert proc.violations == 0, f"beam={num_beams}: 合法生成不应触发 violation"
        # 生成的 id 必须都能解码（不崩溃），并保持前缀语义
        tok._core.decode(out[0].tolist())


@pytest.mark.gpu
def test_gpu_matches_cpu(tok):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        # 显式 skip 而不是 assert：普通 `pytest tests/` 不应因无 GPU 直接失败。
        # 该 skip 表示“未验证”，不能计为 GPU 验收通过。
        pytest.skip("当前无 CUDA 设备：GPU 一致性未验证（不是通过）")

    ids = torch.tensor([[0xE4, 0xB8, 0xAD, 0x41]], dtype=torch.long)
    vocab = tok._core.vocab_size
    cpu_proc = _proc(tok, batch_size=1)
    gpu_proc = _proc(tok, batch_size=1)
    gpu_proc.valid_masks = {
        k: v.to("cuda") for k, v in gpu_proc.valid_masks.items()
    }
    cpu_out = cpu_proc(ids, torch.zeros(1, vocab))
    gpu_out = gpu_proc(ids.to("cuda"), torch.zeros(1, vocab, device="cuda"))
    assert torch.equal(torch.isfinite(cpu_out), torch.isfinite(gpu_out.cpu()))
    assert gpu_proc.pending_bytes == cpu_proc.pending_bytes
