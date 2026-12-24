# /home/hoare/projects/bbpe_rs/python/bbpe_tokenizer/config.py

from dataclasses import dataclass
from typing import Dict, Any, Optional


def _validate_chat_template_version(version: object, *, context: str = "") -> int:
    if type(version) is not int or version not in (1, 2):
        raise ValueError(f"{context}不支持的 chat_template_version={version!r}；请选择整数 1 或 2")
    return version


@dataclass
class TokenizerGlobalConfig:
    bos_token: str = "<|im_start|>"
    eos_token: str = "<|im_end|>"
    pad_token: str = "<|endoftext|>"
    unk_token: str = "<|endoftext|>"

    role_system: str = "system"
    role_user: str = "user"
    role_assistant: str = "assistant"

    tool_call_start: str = "<tool_call>"
    tool_call_end: str = "</tool_call>"
    think_start: str = "<think>"
    think_end: str = "</think>"

    model_max_length: int = 131072

    # 外部自定义模板（构造参数位置为兼容历史调用而保留）。
    _custom_chat_template: Optional[str] = None

    # 默认模板版本。v1 保留历史模板（包括其行首空白）；v2 与
    # encode_dialogue_safely 的安全拼装逐字符一致。旧 checkpoint 回填 v1。
    chat_template_version: int = 2

    def use_builtin_chat_template(self, version: int = 2) -> None:
        """选择内置模板版本，并清除模板覆盖（包括旧 checkpoint 保存的模板）。

        此操作会替换推理时使用的自定义模板，并选择 SFT 使用的内置版本；
        如需保留自定义模板，请勿调用。无效版本不会修改配置。
        """
        self.chat_template_version = _validate_chat_template_version(version)
        self._custom_chat_template = None

    @property
    def chat_template(self) -> str:
        """如果外部赋了值，就用外部的；否则动态生成。"""
        version = _validate_chat_template_version(self.chat_template_version)
        if self._custom_chat_template is not None:
            return self._custom_chat_template

        # v1 是历史模板：保留其文本输出（包括 Jinja 行首空白），以免旧
        # checkpoint 的评估样本在重载后静默改变。v2 显式使用 whitespace
        # 控制符，渲染结果与 encode_dialogue_safely 的逐段格式一致。
        if version == 1:
            return f"""{{%- for message in messages %}}
    {{{{ '{self.bos_token}' + message['role'] + '\\n' + message['content'] + '{self.eos_token}\\n' }}}}
{{%- endfor %}}
{{%- if add_generation_prompt %}}
    {{{{ '{self.bos_token}{self.role_assistant}\\n' }}}}
{{%- endif %}}"""
        # repr 保护引号、换行等配置字符，不把用户配置拼成模板表达式。
        newline = "\n"
        return f"""{{%- for message in messages -%}}
{{{{ {self.bos_token!r} + message['role'] + {newline!r} + message['content'] + {self.eos_token + newline!r} }}}}{{%- endfor -%}}
{{%- if add_generation_prompt -%}}
{{{{ {self.bos_token + self.role_assistant + newline!r} }}}}{{%- endif -%}}"""

    @chat_template.setter
    def chat_template(self, value: str):
        """允许通过 setattr 或 json 读取来覆盖模板"""
        self._custom_chat_template = value

    def to_dict(self) -> Dict[str, Any]:
        """序列化为 `tokenizer_config.json` 的内容。

        R10（2026-11-20 评审）：凡是**影响行为**的配置都必须持久化。原实现只写
        token 名称与模板，漏掉了 `role_system/role_user/role_assistant` 与工具 /
        思考标记：`core.encode_dialogue_safely()` 按 `role_assistant` 决定回答的
        loss mask，配置里写 `role_assistant="bot"` 再 `save_pretrained()`，
        重新加载后角色被恢复成 `assistant`，原本的回答全部变成 `-100` labels，
        而保存的 chat template 里还是 `bot` —— 模板与 mask 配置互相矛盾。
        """
        version = _validate_chat_template_version(self.chat_template_version)
        return {
            "bos_token": self.bos_token,
            "eos_token": self.eos_token,
            "pad_token": self.pad_token,
            "unk_token": self.unk_token,
            # 对话角色（决定 SFT labels 的生成角色）
            "role_system": self.role_system,
            "role_user": self.role_user,
            "role_assistant": self.role_assistant,
            # 工具调用 / 思考标记（模板与下游解析共同依赖）
            "tool_call_start": self.tool_call_start,
            "tool_call_end": self.tool_call_end,
            "think_start": self.think_start,
            "think_end": self.think_end,
            "model_max_length": self.model_max_length,
            "clean_up_tokenization_spaces": False,
            "add_bos_token": False,
            "add_eos_token": False,
            "chat_template_version": version,
            # 保留渲染后的模板定义供外部工具读取，另存覆盖标记，
            # 让本包回载时能区分内置模板与用户自定义模板。
            "chat_template_custom": self._custom_chat_template is not None,
            "chat_template": self.chat_template,
            "tokenizer_class": "PreTrainedTokenizerFast"
        }
