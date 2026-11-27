import torch
from transformers import LogitsProcessor

# 导入局部核心类以添加类型提示
from .core import BBTokenizer

class UTF8StrictLogitsProcessor(LogitsProcessor):
    """
    依靠底层 Rust 预计算的 O(1) 状态机，在 GPU 侧掩盖非法 UTF-8 字节。
    大幅降低流式输出中的中文字节断裂/乱码概率。

    R4-17（保证边界，勿夸大）：本处理器保证的是 —— 在掩码全程生效、没有
    其它 LogitsProcessor 绕过它的前提下，生成序列不会出现"悬空的多字节
    前导字节"（每个字符的延续字节数必须被后续 token 补齐）。Rust 侧 FSM
    已把 C0/C1（overlong）与 F5–F7（超出 U+10FFFF）排除出合法前导字节，
    因此这些非法序列不会被放行。但它**不是**完整的 UTF-8 校验器：
    surrogate / 超范围标量等形态取决于词表内容，请以 decode 结果为准。

    命名说明（第五轮收敛）：类名中的 "Strict" 是历史名称，实际保证是
    **前导字节级**（非法前导不开启悬空 + 悬空必须补齐），而非序列级
    完整 UTF-8 合法性。为兼容已有 API 保留原名；所有文档声明均按此口径。
    """

    def __init__(self, tokenizer: BBTokenizer, batch_size: int = 1, device: str = "cuda"):
        # 直接拿到 Rust 底层的引用
        self.tokenizer = tokenizer._core
        # m18：原先 `pending_bytes` 按构造时的 batch_size 一次性定长，而 __call__
        # 用的是**实际** batch（`input_ids.shape[0]`）。动态 batch 一旦大于初值
        # 就会 IndexError 崩溃。这里只作为初始容量，__call__ 会按需扩容。
        #
        # R11（2026-11-20 评审）：本列表**不再是状态来源**，只是每步的诊断快照。
        # 状态一律由真实序列前缀（`_pending_after`）重算 —— beam search 会重排 /
        # 复制父序列，按行号缓存的旧状态会张冠李戴。
        self.pending_bytes = [0] * max(1, batch_size)

        # 【性能核弹】：初始化时将 4 个合法状态数组全部推入 GPU 显存
        self.valid_masks = {
            i: torch.tensor(
                self.tokenizer.get_valid_continuations(i),
                dtype=torch.long,
                device=device
            )
            for i in range(4)
        }

        # m18：状态机被强行突破的次数。正常掩码生效时应恒为 0；
        # 若持续增长，说明有别的 LogitsProcessor 绕过了本掩码，需排查。
        self.violations = 0
        self._violation_prefixes = set()
        self._valid_ids = {
            i: set(self.tokenizer.get_valid_continuations(i)) for i in range(4)
        }

    def _pending_after(self, ids) -> int:
        """从完整前缀恢复状态；合法 bridge 链不依赖有限窗口内存在边界。"""
        pending = 0
        for k, token in enumerate(ids):
            provides, hangs = self.tokenizer.get_utf8_token_props(token)
            if token not in self._valid_ids[pending]:
                prefix = tuple(ids[:k + 1])
                if prefix not in self._violation_prefixes:
                    self._violation_prefixes.add(prefix)
                    self.violations += 1
                pending = hangs
            elif provides == pending:
                pending = hangs
            else:
                pending -= provides
        return pending

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        batch_size = input_ids.shape[0]
        # m18：按实际 batch 扩容，避免动态 batch 越界崩溃
        if len(self.pending_bytes) < batch_size:
            self.pending_bytes.extend([0] * (batch_size - len(self.pending_bytes)))

        tail = input_ids.tolist()

        for i in range(batch_size):
            # 1. 由真实前缀重算状态（R11：不再依赖"上一轮同一行号"）
            current_pending = self._pending_after(tail[i])
            self.pending_bytes[i] = current_pending  # 诊断快照

            # 2. 物理阉割非法预测 (GPU 张量内极速替换)
            mask = torch.ones_like(scores[i], dtype=torch.bool)

            # 拿到合法 ID 的索引，将这些位置设为 False (放行)
            valid_idx = self.valid_masks.get(current_pending, self.valid_masks[0])
            mask[valid_idx] = False

            # 将被拉黑的非法词概率变为负无穷
            scores[i, mask] = -float('inf')

        return scores
