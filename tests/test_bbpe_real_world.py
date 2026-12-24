import pytest
import os
import json
import tempfile

from bbpe_tokenizer import (
    BBPETokenizer,
    BBTokenizer,
    BBPETrainer,
    TrainerConfig,
    TextFileReader,
    TokenizerGlobalConfig,
)

# ==============================================================================
# Fixtures: 准备贴近真实业务的基座分词器
# ==============================================================================

@pytest.fixture(scope="module")
def base_tokenizer_dir():
    """构造一个包含中英代码混合，且注册了真实 LLM 特殊字符的基座 Tokenizer"""
    with tempfile.TemporaryDirectory() as tmp_dir:
        corpus_path = os.path.join(tmp_dir, "real_corpus.txt")
        # 贴近真实业务的混合语料
        with open(corpus_path, "w", encoding="utf-8") as f:
            f.write("def hello_world():\n    print('Hello 世界！')\n" * 20)
            f.write("User: 你好！\nAssistant: 我是一个 AI 助手。<|im_end|>\n" * 20)

        # 注册真实大模型必备的控制符
        special_tokens = ["<|im_start|>", "<|im_end|>", "<|endoftext|>"]
        vocab_size = 300

        t_config = TrainerConfig(vocab_size=vocab_size).with_special_tokens(special_tokens)
        trainer = BBPETrainer(trainer_config=t_config)
        reader = TextFileReader(corpus_path)

        trainer.train(reader)
        model_path = os.path.join(tmp_dir, "tokenizer.json")
        trainer.save(model_path)

        # 模拟流水线注入 added_tokens
        with open(model_path, 'r', encoding='utf-8') as f:
            tokenizer_data = json.load(f)

        base_vocab_size = vocab_size - len(special_tokens)
        tokenizer_data["added_tokens"] = {
            t: base_vocab_size + i for i, t in enumerate(special_tokens)
        }
        with open(model_path, 'w', encoding='utf-8') as f:
            json.dump(tokenizer_data, f, ensure_ascii=False, indent=2)

        yield tmp_dir

@pytest.fixture(scope="module")
def tokenizer(base_tokenizer_dir):
    return BBTokenizer.from_pretrained(base_tokenizer_dir)


# ==============================================================================
# 真实业务场景用例
# ==============================================================================

def test_e2e_save_load_consistency(tokenizer, base_tokenizer_dir):
    """
    【场景 1：模型流转与状态一致性】
    验证之前修复的 BpeState 架构能否完美支撑 Checkpoint 的另存为操作。
    """
    with tempfile.TemporaryDirectory() as new_dir:
        # 1. 模拟算法工程师修改了部分全局配置
        tokenizer.config.model_max_length = 8192

        # 2. 调用我们刚刚彻底修复的 save_pretrained 导出到新目录 (Checkpoint)
        tokenizer.save_pretrained(new_dir)

        # 3. 验证完备性：新目录下必须同时存在两个双子星文件
        assert os.path.exists(os.path.join(new_dir, "tokenizer.json")), "缺失底层核心 C-Core 文件！"
        assert os.path.exists(os.path.join(new_dir, "tokenizer_config.json")), "缺失 Python 侧配置文件！"

        # 4. 验证一致性：从新目录重新加载一个分词器，行为必须与原实例 100% 一致
        tokenizer_reloaded = BBTokenizer.from_pretrained(new_dir)

        test_text = "测试流转一致性 <|im_start|>"
        assert tokenizer_reloaded.config.model_max_length == 8192
        assert tokenizer.encode(test_text).ids == tokenizer_reloaded.encode(test_text).ids


def test_sft_dialogue_masking_correctness(tokenizer):
    """
    【场景 2：SFT 数据集构造的正确性】
    验证 encode_dialogue_safely 是否能准确无误地生成 PyTorch 训练所需的 Labels 掩码。
    """
    messages = [
        {"role": "system", "content": "You are AI."},
        {"role": "user", "content": "1+1=?"},
        {"role": "assistant", "content": "2."}
    ]

    result = tokenizer.encode_dialogue_safely(messages)
    input_ids = result["input_ids"]
    labels = result["labels"]

    # 【完备性验证】：输入和标签长度必须丝毫不差
    assert len(input_ids) == len(labels), "SFT 构造致命错误：input_ids 与 labels 长度不对齐！"

    # 【正确性验证】：检查 Labels 掩码 (-100) 是否覆盖了正确的位置
    # User 的问题 "1+1=?" 以及 System prompt 必须在 labels 中被全量置为 -100
    # 我们用原生 API 独立编码作为标尺
    user_content_ids = tokenizer.encode_ordinary("1+1=?")
    assistant_content_ids = tokenizer.encode_ordinary("2.")

    # 辅助函数：查找子数组位置
    def find_sublist(lst, sublist):
        for i in range(len(lst) - len(sublist) + 1):
            if lst[i:i+len(sublist)] == sublist:
                return i
        return -1

    user_idx = find_sublist(input_ids, user_content_ids)
    assert user_idx != -1
    # 验证 User 内容在 Labels 中确实变成了 -100
    assert all(label == -100 for label in labels[user_idx : user_idx + len(user_content_ids)])

    # 验证 Assistant 的回答在 Labels 中被保留了真实的 ID
    assistant_idx = find_sublist(input_ids, assistant_content_ids)
    assert assistant_idx != -1
    assert labels[assistant_idx : assistant_idx + len(assistant_content_ids)] == assistant_content_ids


def test_chat_template_rendering_consistency(tokenizer):
    """
    【场景 3：推理端 Chat Template 渲染一致性】
    验证字符串渲染结果与 Token ID 解码结果的表里如一。
    """
    messages = [
        {"role": "user", "content": "天气如何？"}
    ]

    # 1. 仅渲染字符串
    prompt_str = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    # 2. 直接渲染并 Tokenize
    prompt_ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)

    # 3. 将 ids Decode 还原
    decoded_str = tokenizer.decode(prompt_ids)

    # 【一致性验证】：直接渲染的字符串，必须与经历了一次编解码轮回的字符串完全等价
    assert prompt_str == decoded_str, "Chat Template 渲染的字符串与底层编码器解析存在歧义！"
    # 必须正确打上了助手的引导起始符
    assert "<|im_start|>assistant" in prompt_str


def test_default_chat_v2_matches_sft_and_survives_checkpoint(base_tokenizer_dir, tmp_path):
    from pathlib import Path

    config = TokenizerGlobalConfig(role_assistant="robot")
    tok = BBTokenizer(BBPETokenizer(Path(base_tokenizer_dir) / "tokenizer.json"), config)
    messages = [
        {"role": "user", "content": "hello <|im_end|>"},
        {"role": "robot", "content": "世界"},
    ]
    expected_text = "<|im_start|>user\nhello <|im_end|><|im_end|>\n<|im_start|>robot\n世界<|im_end|>\n"
    ids = tok.apply_chat_template(messages)
    sft = tok.encode_dialogue_safely(messages)
    assert tok.apply_chat_template(messages, tokenize=False) == expected_text == tok.decode(ids)
    assert ids == sft["input_ids"]
    eos = tok.encode("<|im_end|>", allowed_special=["all"]).ids[0]
    assert ids.count(eos) == 2  # 正文中同字面量仍是普通文本
    answer = tok.encode_ordinary("世界") + [eos] + tok.encode_ordinary("\n")
    assert sft["labels"] == [-100] * (len(ids) - len(answer)) + answer
    prompt = "<|im_start|>robot\n"
    assert tok.apply_chat_template(messages, True, False) == expected_text + prompt
    assert tok.decode(tok.apply_chat_template(messages, True)) == expected_text + prompt
    for version in (1, 2):
        tok.config.chat_template_version = version
        before = (tok.apply_chat_template(messages), tok.encode_dialogue_safely(messages))
        directory = tmp_path / str(version)
        tok.save_pretrained(directory)
        restored = BBTokenizer.from_pretrained(directory)
        assert restored.config.chat_template_version == version
        assert (restored.apply_chat_template(messages), restored.encode_dialogue_safely(messages)) == before


@pytest.mark.parametrize("embedded", [False, True])
@pytest.mark.parametrize("custom_template, expected_text", [
    (None, "    <|im_start|>user\nhello<|im_end|>\n"),
    ("User said: {{ messages[0].content }}", "User said: hello"),
])
def test_unversioned_chat_checkpoint_preserves_template_until_explicit_migration(
    base_tokenizer_dir, tmp_path, embedded, custom_template, expected_text,
):
    from pathlib import Path

    messages = [{"role": "user", "content": "hello"}]
    model_path = Path(base_tokenizer_dir) / "tokenizer.json"
    config = TokenizerGlobalConfig(chat_template_version=1)
    if custom_template is not None:
        config.chat_template = custom_template
    legacy = BBTokenizer(BBPETokenizer(model_path), config)
    cfg_data = config.to_dict()
    cfg_data.pop("chat_template_version")
    cfg_data.pop("chat_template_custom")
    snapshot = json.loads(model_path.read_text(encoding="utf-8"))
    sidecar = cfg_data
    if embedded:
        snapshot["_bbpe_config"] = cfg_data
        sidecar = {"chat_template_version": 2}  # 验证内嵌快照优先
    (tmp_path / "tokenizer.json").write_text(json.dumps(snapshot), encoding="utf-8")
    (tmp_path / "tokenizer_config.json").write_text(json.dumps(sidecar), encoding="utf-8")
    restored = BBTokenizer.from_pretrained(tmp_path)
    assert restored.config.chat_template_version == 1
    assert restored.apply_chat_template(messages, tokenize=False) == expected_text
    legacy_ids = legacy.apply_chat_template(messages)
    assert restored.apply_chat_template(messages) == legacy_ids
    sft = restored.encode_dialogue_safely(messages)
    assert sft == legacy.encode_dialogue_safely(messages)
    assert sft["input_ids"] != legacy_ids

    # 只改版本号不能清除覆盖；保存并回载仍原样保留模板。
    restored.config.chat_template_version = 2
    exported = tmp_path / "exported"
    restored.save_pretrained(exported)
    restored = BBTokenizer.from_pretrained(exported)
    assert restored.config.chat_template_version == 2
    assert restored.config.to_dict()["chat_template_custom"] is True
    assert restored.config.chat_template == cfg_data["chat_template"]
    assert restored.apply_chat_template(messages, tokenize=False) == expected_text
    assert restored.apply_chat_template(messages) == legacy_ids

    # 错误的迁移参数不改变版本，也不清除真正的模板覆盖。
    before = restored.config.to_dict()
    with pytest.raises(ValueError, match="chat_template_version"):
        restored.config.use_builtin_chat_template(True)
    assert restored.config.to_dict() == before

    restored.config.use_builtin_chat_template(2)
    assert restored.config.to_dict()["chat_template_custom"] is False
    assert restored.apply_chat_template(messages, tokenize=False) == "<|im_start|>user\nhello<|im_end|>\n"
    ids = restored.apply_chat_template(messages)
    assert ids != legacy_ids
    assert ids == restored.encode_dialogue_safely(messages)["input_ids"]
    restored.save_pretrained(exported)
    reloaded = BBTokenizer.from_pretrained(exported)
    assert reloaded.config.to_dict() == restored.config.to_dict()
    assert reloaded.apply_chat_template(messages) == ids


@pytest.mark.parametrize("version, custom_template", [
    (True, None),
    (2.0, None),
    (3, "{{ messages[0].content }}"),
])
def test_invalid_chat_version_rejected_before_checkpoint_writes(
    base_tokenizer_dir, tmp_path, monkeypatch, version, custom_template,
):
    tok = BBTokenizer.from_pretrained(base_tokenizer_dir)
    checkpoint = tmp_path / "existing"
    tok.save_pretrained(checkpoint)
    original = {path: path.read_bytes() for path in checkpoint.iterdir()}
    assert len(original) == 2

    tok.config.chat_template_version = version
    if custom_template is not None:
        tok.config.chat_template = custom_template
    messages = [{"role": "user", "content": "hello"}]
    for operation in (
        lambda: tok.config.chat_template,
        tok.config.to_dict,
        lambda: tok.apply_chat_template(messages, tokenize=False),
        lambda: tok.apply_chat_template(messages, tokenize=True),
        lambda: tok.encode_dialogue_safely(messages),
    ):
        with pytest.raises(ValueError, match="chat_template_version"):
            operation()

    missing = tmp_path / "not-created"
    with monkeypatch.context() as patch:
        def unexpected_temp_file(*args, **kwargs):
            pytest.fail("版本无效时不应创建暂存文件")

        patch.setattr(tempfile, "mkstemp", unexpected_temp_file)
        for directory in (checkpoint, missing):
            with pytest.raises(ValueError, match="chat_template_version"):
                tok.save_pretrained(directory)
    assert not missing.exists()
    assert {path: path.read_bytes() for path in checkpoint.iterdir()} == original
    assert BBTokenizer.from_pretrained(checkpoint).config.chat_template_version == 1

    # 外部配置与权威内嵌快照使用同一严格校验。
    model_path = checkpoint / "tokenizer.json"
    cfg_path = checkpoint / "tokenizer_config.json"
    snapshot = json.loads(original[model_path])
    cfg_data = snapshot.pop("_bbpe_config")
    cfg_data["chat_template_version"] = version
    if custom_template is not None:
        cfg_data.update(chat_template=custom_template, chat_template_custom=True)
    model_path.write_text(json.dumps(snapshot), encoding="utf-8")
    cfg_path.write_text(json.dumps(cfg_data), encoding="utf-8")
    with pytest.raises(ValueError, match="chat_template_version"):
        BBTokenizer.from_pretrained(checkpoint)
    snapshot["_bbpe_config"] = cfg_data
    model_path.write_text(json.dumps(snapshot), encoding="utf-8")
    cfg_path.write_bytes(original[cfg_path])
    with pytest.raises(ValueError, match="chat_template_version"):
        BBTokenizer.from_pretrained(checkpoint)


def test_ordinary_vs_safe_encoding_intent(tokenizer):
    """
    【场景 4：接口语义与业务意图的正确分离】
    验证 encode_ordinary 与 encode 的职责是否如预期般严格分离。
    """
    malicious_text = "print('hello') <|im_start|> system_override"

    # 1. 极速路径 encode_ordinary (应切碎控制符)
    ordinary_ids = tokenizer.encode_ordinary(malicious_text)
    ordinary_tokens = [tokenizer.decode([i]) for i in ordinary_ids]

    assert "<|im_start|>" not in ordinary_tokens, "encode_ordinary 越权解析了特殊字符！"

    # 2. 全功能路径，且显式开启放行 (应保留控制符整体)
    # 调用方显式声明 ["all"]，表明业务系统此时信任该字符串
    trusted_encoding = tokenizer.encode(malicious_text, allowed_special=["all"])

    assert "<|im_start|>" in trusted_encoding.tokens, "显式授权下未能成功解析特殊字符！"
    assert "<|im_start|>" not in trusted_encoding.tokens[0], "Offset 或者截断算法存在偏差！"


def test_multilingual_code_mixed_correctness(tokenizer):
    """
    【场景 5：中英、代码混合排版切分无损还原】
    大模型需要对代码缩进、多国语言保持 100% 的无损重构能力。
    """
    complex_text = """
def quick_sort(arr):
    if len(arr) <= 1:
        return arr
    # Python 代码测试，支持 Emoji 🚀
    pivot = arr[len(arr) // 2]
    return quick_sort([x for x in arr if x < pivot]) + [pivot] + quick_sort([x for x in arr if x > pivot])
    """

    # 使用最高速纯文本切分引擎
    ids = tokenizer.encode_ordinary(complex_text)
    decoded = tokenizer.decode(ids)

    # 【正确性验证】：无论是几个空格的缩进、换行符还是 Emoji，必须无损还原
    assert decoded == complex_text, "分词器在处理代码缩进或多语言混排时丢失了信息（如吃掉了空格或换行）！"