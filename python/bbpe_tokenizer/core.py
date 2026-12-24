from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
from contextlib import contextmanager
from dataclasses import fields
from typing import Dict, Iterator, List, Optional, Tuple, Union

# 导入局部的配置类
from .config import TokenizerGlobalConfig, _validate_chat_template_version
# 导入通过 Maturin 编译打包进来的 Rust 底层引擎
from . import bbpe_rs

_CHECKPOINT_LOCK = threading.RLock()


@contextmanager
def _checkpoint_lock(directory):
    """checkpoint 目录锁。

    平台边界（D03）：本实现依赖 Unix `flock`。Windows 没有 `fcntl`，
    此前会在 `import fcntl` 处抛出与用户操作毫无关联的 ImportError；
    现在给出可理解的限制说明。本阶段**不**承诺 Windows 支持，也不提供
    替代锁；跨平台的强事务语义需另行设计（见 当前状态与支持矩阵）。
    """
    with _CHECKPOINT_LOCK:
        try:
            import fcntl
        except ImportError as exc:  # pragma: no cover - 仅在 Windows 等平台触发
            raise RuntimeError(
                "checkpoint 目录锁依赖 Unix flock（fcntl）；当前平台不支持。"
                "请在 Linux/macOS 上使用 BBTokenizer.save_pretrained/from_pretrained，"
                "或改用底层 bbpe_rs.BBPETokenizer 单文件接口。"
            ) from exc
        lock = os.open(directory, os.O_RDONLY)
        try:
            fcntl.flock(lock, fcntl.LOCK_EX)
            yield
        finally:
            os.close(lock)


class BBTokenizer:
    def __init__(self, core_tokenizer: bbpe_rs.BBPETokenizer, config: TokenizerGlobalConfig):
        self._core = core_tokenizer
        self.config = config

    @classmethod
    def from_pretrained(cls, model_dir: Union[str, os.PathLike[str]]) -> "BBTokenizer":
        """从目录读取 tokenizer.json；内嵌配置优先于外部配置。"""
        model_dir = os.fspath(model_dir)
        with _checkpoint_lock(model_dir):
            return cls._load_checkpoint(model_dir)

    @classmethod
    def _load_checkpoint(cls, model_dir):
        json_path = os.path.join(model_dir, "tokenizer.json")
        config_path = os.path.join(model_dir, "tokenizer_config.json")
        core_tokenizer = bbpe_rs.BBPETokenizer(json_path)
        with open(json_path, "r", encoding="utf-8") as model_file:
            cfg_data = json.load(model_file).get("_bbpe_config")
        if cfg_data is None and os.path.exists(config_path):
            with open(config_path, "r", encoding="utf-8") as f:
                cfg_data = json.load(f)
        cfg_data = cfg_data or {}
        version = _validate_chat_template_version(
            cfg_data.get("chat_template_version", 1), context=f"checkpoint {model_dir!r}："
        )
        config = TokenizerGlobalConfig(chat_template_version=version)
        for field in fields(config):
            name = field.name
            if name != "chat_template_version" and name in cfg_data:
                setattr(config, name, cfg_data[name])
        # 旧 checkpoint 常把历史模板直接保存在 chat_template，没有任何
        # 覆盖标记。逐字保留；新 checkpoint 只有显式覆盖才走自定义 Jinja。
        if cfg_data.get("chat_template_custom", True) and "chat_template" in cfg_data:
            config.chat_template = cfg_data["chat_template"]

        return cls(core_tokenizer, config)

    def save_pretrained(self, save_dir: Union[str, os.PathLike[str]]) -> None:
        """保存模型核心文件与配置供下游使用。

        Notes:
            产物固定为 `tokenizer.json`（JSON 格式）。当前 Rust 引擎仅支持
            JSON 加载，不存在二进制缓存格式（见 from_pretrained 的 M6 说明）。
            无效的 `chat_template_version` 在创建目录或暂存文件前抛出 `ValueError`。

        提交点与保证（D02，公开契约）：
            - 两个文件**分别**原子替换，不是多文件联合事务。
            - `tokenizer.json` 内嵌 `_bbpe_config`，是权威快照；
              `tokenizer_config.json` 是兼容导出。
            - 顺序：先外部配置，后模型文件。模型文件替换成功 = 本次提交完成。
            - 模型替换失败会尝试回滚外部配置；回滚失败时同时报告主因与回滚错误，
              并明确指出目录可能处于“配置已更新、模型未更新”的部分提交状态。
            - 不承诺断电/介质故障下的目录持久化或跨文件原子性；进程在两次
              `os.replace` 之间被杀时同样可能留下部分提交。恢复方式：重新调用
              `save_pretrained`（模型仍是旧版本，配置可由内嵌快照重建）。
        """
        save_dir = os.fspath(save_dir)
        cfg_data = self.config.to_dict()
        config_json = json.dumps(cfg_data, indent=4, ensure_ascii=False)
        os.makedirs(save_dir, exist_ok=True)
        with _checkpoint_lock(save_dir):
            staged = []
            try:
                for _ in range(2):
                    fd, path = tempfile.mkstemp(prefix=".bbpe-checkpoint-", dir=save_dir)
                    os.close(fd)
                    staged.append(path)
                model_tmp, config_tmp = staged
                self._core.save(model_tmp)
                with open(model_tmp, "r", encoding="utf-8") as f:
                    model = json.load(f)
                model["_bbpe_config"] = cfg_data
                for path, text in (
                    (model_tmp, json.dumps(model, ensure_ascii=False)),
                    (config_tmp, config_json),
                ):
                    with open(path, "w", encoding="utf-8") as f:
                        f.write(text)
                        f.flush()
                        os.fsync(f.fileno())
                config_path = os.path.join(save_dir, "tokenizer_config.json")
                model_path = os.path.join(save_dir, "tokenizer.json")
                old_config = None
                if os.path.exists(config_path):
                    with open(config_path, "rb") as f:
                        old_config = f.read()
                os.replace(config_tmp, config_path)
                try:
                    os.replace(model_tmp, model_path)
                except BaseException as publish_error:
                    rollback_error = None
                    try:
                        if old_config is None:
                            os.unlink(config_path)
                        else:
                            with open(config_tmp, "wb") as f:
                                f.write(old_config)
                                f.flush()
                                os.fsync(f.fileno())
                            os.replace(config_tmp, config_path)
                    except BaseException as exc:  # 保留次生错误，但不掩盖主因
                        rollback_error = exc
                    if rollback_error is not None:
                        raise RuntimeError(
                            "checkpoint 模型文件发布失败，且外部配置回滚失败："
                            f"publish={publish_error!r}; rollback={rollback_error!r}; "
                            f"目录 {save_dir!r} 可能处于“配置已更新、模型未更新”的部分提交状态，"
                            "请重新调用 save_pretrained() 修复。"
                        ) from publish_error
                    raise
            finally:
                cleanup_failures = []
                for path in staged:
                    try:
                        if os.path.exists(path):
                            os.unlink(path)
                    except OSError as exc:
                        cleanup_failures.append((path, exc))
                # 有主异常在飞时不得用清理错误覆盖它；否则清理失败必须显式报告。
                if cleanup_failures and sys.exc_info()[0] is None:
                    detail = "; ".join(f"{p}: {e}" for p, e in cleanup_failures)
                    raise RuntimeError(
                        f"checkpoint 已提交，但暂存文件清理失败：{detail}"
                    )

    def encode(self, text: str, allowed_special: Optional[List[str]] = None) -> bbpe_rs.Encoding:
        """返回 `Encoding`；offsets 是原文 UTF-8 字节区间。

        默认不解析 special token。`tokens` 只用于展示，使用 `decode(ids)` 还原原文。
        """
        return self._core.encode(text, allowed_special=allowed_special)

    # 对齐 Tiktoken 的极速编码接口
    def encode_ordinary(self, text: str) -> List[int]:
        """
        极速编码方法：
        完全忽略任何特殊字符解析，不返回 offsets 对齐信息，仅返回 Token ID 列表。
        适用于海量纯文本的安全、极速分词。

        R4-4：预分词失败（自定义 pattern 未覆盖全部文本）时抛 RuntimeError，
        与 encode 同口径 —— 不再返回空/不完整结果且仅 stderr 告警。
        """
        return self._core.encode_ordinary(text)

    def encode_parallel(self, text: str, allowed_special: Optional[List[str]] = None, num_threads: Optional[int] = None):
        """
        [长文本专用] 多线程全功能编码方法：
        利用底层 Rayon 线程池加速万字以上超长文本的分词。
        返回包含 ids, tokens, offsets 的富文本对象。
        *警告：请勿在依赖 os.fork() 的多进程环境 (如 PyTorch DataLoader / Celery) 中盲目调用，以防线程池死锁。
        """
        return self._core.encode_parallel(text, allowed_special=allowed_special, num_threads=num_threads)

    def encode_ordinary_parallel(self, text: str, num_threads: Optional[int] = None) -> List[int]:
        """
        [长文本专用] 多线程极速编码方法：
        利用底层 Rayon 线程池，完全忽略特殊字符解析，不返回 offsets 对齐信息，仅返回 Token ID 列表。
        适用于海量纯文本 (如几十万字小说) 的极致安全、极速分词。

        `None` 和 `0` 自动选择进程级有界线程池，可能复用现有池；正数指定
        容量，最多缓存 3 种容量。短文本可能走串行，超线程预算或预分词失败会
        抛 RuntimeError。list、只读 buffer 和单次消费 DLPack 沿用同一调度。
        推理运行时初始化后请勿在 fork 子进程复用，请使用 spawn。
        """
        return self._core.encode_ordinary_parallel(text, num_threads=num_threads)

    def encode_ordinary_buffer(self, text: str):
        """极速编码，返回只读连续缓冲区（`TokenBuffer`）而不是 `list[int]`。

        与 `encode_ordinary` 走同一条严格、可取消的路径，区别只在结果表示：
        大批量结果不再逐个装箱成 Python 整数，可用

            memoryview(result)
            numpy.frombuffer(result, dtype=numpy.int32)   # 需可选依赖 [numpy]

        零拷贝消费。只支持整数索引，需要列表时调用 `result.to_list()`。

        收益随规模变化：并行/中长文本最明显，短文本提升有限。
        """
        return self._core.encode_ordinary_buffer(text)

    def encode_ordinary_parallel_buffer(self, text: str, num_threads: Optional[int] = None):
        """`encode_ordinary_parallel` 的缓冲区版本，取消与线程预算语义一致。"""
        return self._core.encode_ordinary_parallel_buffer(
            text, num_threads=num_threads
        )

    def encode_ordinary_dlpack(self, text: str) -> bbpe_rs.DLPackTokens:
        """返回 CPU int32 单次消费对象，直接交给 torch.from_dlpack；不依赖 NumPy。"""
        return self._core.encode_ordinary_dlpack(text)

    def encode_ordinary_parallel_dlpack(
        self, text: str, num_threads: Optional[int] = None
    ) -> bbpe_rs.DLPackTokens:
        """并行编码并交接独占内存；重复消费抛 BufferError，不自动搬运到 GPU。"""
        return self._core.encode_ordinary_parallel_dlpack(text, num_threads=num_threads)

    def decode(self, ids: List[int]) -> str:
        """基础解码方法"""
        return self._core.decode(ids)

    def apply_chat_template(
        self,
        messages: List[Dict[str, str]],
        add_generation_prompt: bool = False,
        tokenize: bool = True
    ) -> Union[str, List[int]]:
        """渲染对话模板。

        v2 的 `tokenize=True` 走与 SFT 相同的安全分段：role/content 均按
        ordinary 编码，BOS/EOS 只从已注册 special 取单一 ID；不会把正文中的
        special 文本当作控制符，也不会因跨边界 BPE 合并改变 SFT IDs。
        v1 与自定义模板保持 Jinja 渲染及历史 special 解析行为。
        """
        version = _validate_chat_template_version(self.config.chat_template_version)
        if tokenize and version == 2 and self.config._custom_chat_template is None:
            return [
                token
                for _, prefix, response in self._dialogue_turns(messages, version, add_generation_prompt)
                for part in (prefix, response)
                for token in part
            ]
        # R4-19：chat_template 来自模型目录（`tokenizer_config.json`），对
        # 不可信模型目录而言就是**不可信输入**。普通 `jinja2.Environment` 允许
        # 模板访问任意属性 / 调用任意方法（`''.__class__.__mro__[1]...` 式
        # 沙箱逃逸），`apply_chat_template` 于是构成服务端模板注入面。
        # 改用 `SandboxedEnvironment`：属性访问与可调用对象受限，
        # 与 transformers 自身渲染 chat template 的做法一致。
        #
        # D03：jinja2 只在渲染模板时需要。放在函数内导入，使“训练 + 编解码”
        # 的基础路径不因模板渲染依赖而多一次导入（与 torch 的惰性策略一致）。
        from jinja2.sandbox import SandboxedEnvironment

        env = SandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
        env.filters["tojson"] = lambda obj: json.dumps(obj, ensure_ascii=False)

        template = env.from_string(self.config.chat_template)
        rendered = template.render(messages=messages, add_generation_prompt=add_generation_prompt)

        if tokenize:
            # 推理端自己拼好的模板，我们允许解析里面的 special token
            return self.encode(rendered, allowed_special=["all"]).ids
        return rendered

    def _special_id(self, token: str, what: str) -> int:
        """R4-18：取 special token 的**唯一** id，未注册/多 token 时显式失败。

        原实现 `self.encode(bos, allowed_special=["all"]).ids[0]` 有两个静默
        失败形态：① 配置里的 BOS/EOS 未注册为 special 时，它会被编码成**多个
        普通 token**，只取首 ID、其余静默丢弃（拼接出的 prompt 边界全错）；
        ② 编码结果为空时 `IndexError`（与"配置错误"毫无关联的报错）。
        这里要求"恰好一个 token"且它是 special，否则抛出可操作的错误。
        """
        ids = self.encode(token, allowed_special=["all"]).ids
        if len(ids) != 1 or not self._core.is_special_id(ids[0]):
            raise ValueError(
                f"{what} {token!r} 未注册为 special token：编码得到 {len(ids)} 个 token "
                f"（期望恰好 1 个且 ID 已注册为 special）。请把 {token!r} 加入 TrainerConfig.with_special_tokens "
                f"并重新训练，或在 tokenizer_config.json 中修正。"
            )
        return ids[0]

    def _dialogue_turns(
        self, messages: List[Dict[str, str]], version: int, add_generation_prompt: bool = False
    ) -> Iterator[Tuple[str, List[int], List[int]]]:
        """按已校验的版本逐轮产出 (role, 前缀 IDs, 正文与尾部 IDs)，不跨段合并。"""
        if version == 2 and not messages and not add_generation_prompt:
            return
        bos_id = self._special_id(self.config.bos_token, "bos_token")
        eos = [self._special_id(self.config.eos_token, "eos_token")] if messages or version == 1 else []

        def encode_role(role: str) -> List[int]:
            if version == 1:
                return self.encode(role, allowed_special=["all"]).ids
            return self.encode_ordinary(role)

        # v1 保留对换行的历史 special 解析；v2 换行也是普通文本。
        newline = [encode_role("\n")[0]] if version == 1 else self.encode_ordinary("\n")
        for msg in messages:
            role = msg["role"]
            prefix = [bos_id] + encode_role(role) + newline
            response = self.encode_ordinary(msg["content"]) + eos + newline
            yield role, prefix, response
        if add_generation_prompt:
            role = self.config.role_assistant
            yield role, [bos_id] + encode_role(role) + newline, []

    def encode_dialogue_safely(self, messages: List[Dict[str, str]]) -> Dict[str, List[int]]:
        """按内置对话格式产生 SFT IDs 和 labels，不执行自定义 Jinja 模板。

        除 assistant 正文、EOS 和末尾换行外，其余 labels 均为 -100；
        `role_assistant` 可配置。正文始终按普通文本编码，v2 的角色也如此。
        """
        version = _validate_chat_template_version(self.config.chat_template_version)
        input_ids = []
        labels = []
        for role, prefix, response in self._dialogue_turns(messages, version):
            input_ids.extend(prefix)
            input_ids.extend(response)
            labels.extend([-100] * len(prefix))
            labels.extend(response if role == self.config.role_assistant else [-100] * len(response))
        return {"input_ids": input_ids, "labels": labels}
