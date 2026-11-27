"""原生 DLPack 交接：等价、可写、一次性、生命周期与清理。

需要 PyTorch（含 CPU 构建即可）；未安装时整文件跳过。GPU 相关断言只在
CUDA 可用时执行。
"""

from __future__ import annotations

import gc

import pytest

pytestmark = pytest.mark.inference

torch = pytest.importorskip("torch")

from bbpe_tokenizer import bbpe_rs

TEXT = "你好世界 hello world 中文分词 " * 40


@pytest.fixture(scope="module")
def core(tmp_path_factory):
    d = tmp_path_factory.mktemp("dlpack")
    corpus = d / "corpus.txt"
    corpus.write_text(
        "Hello 世界! 这是一个基于 Rust 的分词器测试。\n" * 300, encoding="utf-8"
    )
    trainer = bbpe_rs.BBPETrainer(bbpe_rs.TrainerConfig(300))
    trainer.train(bbpe_rs.TextFileReader(str(corpus)))
    model = d / "model.json"
    trainer.save(str(model))
    return bbpe_rs.BBPETokenizer(str(model))


def test_dlpack_matches_list(core):
    ref = core.encode_ordinary(TEXT)
    tensor = torch.from_dlpack(core.encode_ordinary_dlpack(TEXT))
    assert tensor.dtype == torch.int32
    assert tuple(tensor.shape) == (len(ref),)
    assert tensor.tolist() == ref


def test_parallel_dlpack_matches_list(core):
    ref = core.encode_ordinary_parallel(TEXT, num_threads=2)
    tensor = torch.from_dlpack(
        core.encode_ordinary_parallel_dlpack(TEXT, num_threads=2)
    )
    assert tensor.tolist() == ref


def test_tensor_is_writable_and_isolated(core):
    """所有权已转移：写入 Tensor 不应影响任何后续编码结果。"""
    tensor = torch.from_dlpack(core.encode_ordinary_dlpack(TEXT))
    first = int(tensor[0])
    tensor[0] = -1
    assert int(tensor[0]) == -1
    assert core.encode_ordinary(TEXT)[0] == first


def test_capsule_is_single_use(core):
    capsule = core.encode_ordinary_dlpack(TEXT)
    torch.from_dlpack(capsule)
    with pytest.raises(BufferError):
        torch.from_dlpack(capsule)


def test_tensor_outlives_source_expression(core):
    """临时表达式产出的 capsule 被消费后，数据仍归 Tensor 所有。"""
    tensor = torch.from_dlpack(core.encode_ordinary_dlpack(TEXT))
    expected = tensor.tolist()
    gc.collect()
    assert tensor.tolist() == expected


def test_unconsumed_capsule_is_cleaned_up(core):
    capsule = core.encode_ordinary_dlpack(TEXT)
    del capsule
    gc.collect()


def test_gpu_transfer_matches(core):
    if not torch.cuda.is_available():
        pytest.skip("CUDA 不可用")
    ref = core.encode_ordinary(TEXT)
    tensor = torch.from_dlpack(core.encode_ordinary_dlpack(TEXT))
    gpu = tensor.to("cuda")
    assert gpu.device.type == "cuda"
    assert gpu.cpu().tolist() == ref


@pytest.mark.parametrize('kwargs,exception', [
    ({'stream': 0}, ValueError), ({'dl_device': (2, 0)}, BufferError),
    ({'copy': True}, BufferError), ({'max_version': (-1, 0)}, OverflowError),
    ({'max_version': 'bad'}, TypeError),
])
def test_invalid_request_does_not_consume(core, kwargs, exception):
    obj = core.encode_ordinary_dlpack(TEXT)
    with pytest.raises(exception):
        obj.__dlpack__(**kwargs)
    assert torch.from_dlpack(obj).tolist() == core.encode_ordinary(TEXT)


@pytest.mark.parametrize('version,name', [(None, 'dltensor'), ((0, 8), 'dltensor'),
                                         ((1, 0), 'dltensor_versioned'),
                                         ((2, 0), 'dltensor_versioned')])
def test_protocol_negotiation(core, version, name):
    import ctypes
    obj = core.encode_ordinary_dlpack(TEXT)
    assert isinstance(obj, bbpe_rs.DLPackTokens)
    assert obj.__dlpack_device__() == (1, 0)
    n = len(obj)
    capsule = obj.__dlpack__(max_version=version, copy=False, dl_device=(1, 0))
    get_name = ctypes.pythonapi.PyCapsule_GetName
    get_name.argtypes = [ctypes.py_object]
    get_name.restype = ctypes.c_char_p
    assert get_name(capsule).decode() == name
    assert len(obj) == n
    with pytest.raises(BufferError):
        obj.__dlpack__()
    del capsule
    gc.collect()


def test_empty(core):
    obj = core.encode_ordinary_dlpack('')
    assert len(obj) == 0
    tensor = torch.from_dlpack(obj)
    assert tensor.dtype == torch.int32 and tensor.numel() == 0


def test_wrapper(core):
    from bbpe_tokenizer import BBTokenizer, DLPackTokens
    wrapped = BBTokenizer.__new__(BBTokenizer)
    wrapped._core = core
    for obj in (wrapped.encode_ordinary_dlpack(TEXT),
                wrapped.encode_ordinary_parallel_dlpack(TEXT, num_threads=2)):
        assert isinstance(obj, DLPackTokens)
        assert torch.from_dlpack(obj).tolist() == core.encode_ordinary(TEXT)


def test_concurrent_export(core):
    from concurrent.futures import ThreadPoolExecutor
    obj = core.encode_ordinary_dlpack(TEXT)
    def export(_):
        try:
            return obj.__dlpack__()
        except BufferError:
            return None
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(export, range(16)))
    assert sum(result is not None for result in results) == 1


@pytest.mark.parametrize('version', [None, (1, 0)])
def test_explicit_capsule_consumption(core, version):
    obj = core.encode_ordinary_dlpack(TEXT)
    capsule = obj.__dlpack__(max_version=version)
    tensor = torch.from_dlpack(capsule)
    assert tensor.tolist() == core.encode_ordinary(TEXT)
    del obj, capsule
    gc.collect()
    assert tensor.tolist() == core.encode_ordinary(TEXT)


@pytest.mark.parametrize('parallel', [False, True])
@pytest.mark.parametrize('mode', ['custom', 'early', 'queued', 'race'])
def test_cancel_scenarios(tmp_path, parallel, mode):
    import os
    import subprocess
    import sys
    from test_token_buffer_cancel import CHILD, env as model_fixture
    # 复用模型工厂和场景驱动，不复制信号测试实现。
    class Factory:
        def mktemp(self, _):
            return tmp_path
    model = model_fixture.__wrapped__(Factory())
    method = ('encode_ordinary_parallel_dlpack' if parallel else 'encode_ordinary_dlpack')
    replacement = f'tok.{method}(text' + (', num_threads=2)' if parallel else ')')
    child = CHILD.replace('tok.encode_ordinary_buffer(text)', replacement)
    environment = dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path))
    proc = subprocess.run([sys.executable, '-c', child, mode, model, '1.0'],
                          env=environment, text=True, capture_output=True, timeout=120)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert any(event in proc.stdout for event in ('CUSTOM_OK', 'EARLY_OK', 'QUEUED_OK',
                                                  'RACE_ABORT', 'RACE_DONE'))


@pytest.mark.parametrize('parallel', [False, True])
def test_fork_and_budget(tmp_path, parallel):
    import os
    import subprocess
    import sys
    from test_token_buffer_cancel import env as model_fixture
    class Factory:
        def mktemp(self, _):
            return tmp_path
    model = model_fixture.__wrapped__(Factory())
    method = 'encode_ordinary_parallel_dlpack' if parallel else 'encode_ordinary_dlpack'
    code = f'''
import os
from bbpe_tokenizer.bbpe_rs import BBPETokenizer
tok = BBPETokenizer({model!r})
tok.encode_ordinary_parallel_dlpack('warmup ' * 200000, num_threads=2)
pid = os.fork()
if pid == 0:
    try:
        tok.{method}('hi')
    except RuntimeError as exc:
        os._exit(0 if 'fork' in str(exc).lower() else 8)
    os._exit(9)
_, status = os.waitpid(pid, 0)
assert os.waitstatus_to_exitcode(status) == 0
assert len(tok.{method}('parent')) > 0
try:
    tok.encode_ordinary_parallel_dlpack('budget ' * 200000, num_threads=100000)
except RuntimeError:
    pass
else:
    raise AssertionError('budget ignored')
'''
    proc = subprocess.run([sys.executable, '-c', code], text=True, capture_output=True,
                          env=dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path)), timeout=60)
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_repeated_cleanup(core):
    for _ in range(300):
        obj = core.encode_ordinary_dlpack('cleanup')
        capsule = obj.__dlpack__(max_version=(1, 0))
        assert obj._release_count() == 0
        del capsule
        assert obj._release_count() == 1
        del obj
        obj = core.encode_ordinary_dlpack('cleanup')
        tensor = torch.from_dlpack(obj)
        assert obj._release_count() == 0
        del tensor
        assert obj._release_count() == 1
    gc.collect()
