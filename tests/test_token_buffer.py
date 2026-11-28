"""只读 TokenBuffer：与列表路径等价、只读、生命周期与零拷贝消费。

对应实现见 `src/bindings/python.rs` 的 `TokenBuffer` 与
`encode_ordinary[_parallel]_buffer`。这里不依赖真实大模型：用小型训练模型即可
覆盖语义，规模性能由 `bench/binding_attribution` 负责。
"""

from __future__ import annotations

import gc
import os
import subprocess
import sys

import pytest

from bbpe_tokenizer import bbpe_rs
from bbpe_tokenizer.core import BBTokenizer

TEXT = "你好世界 hello world 中文分词 " * 40


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    d = tmp_path_factory.mktemp("token_buffer")
    corpus = d / "corpus.txt"
    corpus.write_text(
        "Hello 世界! 这是一个基于 Rust 的分词器测试。\n" * 300, encoding="utf-8"
    )
    trainer = bbpe_rs.BBPETrainer(bbpe_rs.TrainerConfig(300))
    trainer.train(bbpe_rs.TextFileReader(str(corpus)))
    model = d / "model.json"
    trainer.save(str(model))
    return bbpe_rs.BBPETokenizer(str(model)), str(model)


@pytest.fixture(scope="module")
def core(env):
    return env[0]


def test_buffer_matches_list(core):
    buf = core.encode_ordinary_buffer(TEXT)
    ref = core.encode_ordinary(TEXT)
    assert isinstance(buf, bbpe_rs.TokenBuffer)
    assert len(buf) == len(ref)
    assert buf.to_list() == ref
    assert [buf[i] for i in range(len(buf))] == ref


def test_parallel_buffer_matches_list(core):
    buf = core.encode_ordinary_parallel_buffer(TEXT, num_threads=2)
    ref = core.encode_ordinary_parallel(TEXT, num_threads=2)
    assert buf.to_list() == ref


def test_readonly_and_format(core):
    buf = core.encode_ordinary_buffer(TEXT)
    mv = memoryview(buf)
    assert mv.readonly is True
    assert mv.itemsize == 4
    assert mv.ndim == 1
    assert mv.format == "i"
    assert mv.shape == (len(buf),)
    assert mv.strides == (4,)
    with pytest.raises((TypeError, BufferError)):
        mv[0] = 1


@pytest.mark.parametrize("flags", [0, 4, 8, 12, 24, 28, 0x11C])
def test_buffer_request_flags(core, flags):
    import ctypes

    class PyBuffer(ctypes.Structure):
        _fields_ = [
            ("buf", ctypes.c_void_p),
            ("obj", ctypes.c_void_p),
            ("len", ctypes.c_ssize_t),
            ("itemsize", ctypes.c_ssize_t),
            ("readonly", ctypes.c_int),
            ("ndim", ctypes.c_int),
            ("format", ctypes.c_char_p),
            ("shape", ctypes.POINTER(ctypes.c_ssize_t)),
            ("strides", ctypes.POINTER(ctypes.c_ssize_t)),
            ("suboffsets", ctypes.POINTER(ctypes.c_ssize_t)),
            ("internal", ctypes.c_void_p),
        ]

    get_buffer = ctypes.pythonapi.PyObject_GetBuffer
    get_buffer.argtypes = [ctypes.py_object, ctypes.POINTER(PyBuffer), ctypes.c_int]
    get_buffer.restype = ctypes.c_int
    release = ctypes.pythonapi.PyBuffer_Release
    release.argtypes = [ctypes.POINTER(PyBuffer)]
    release.restype = None
    buf = core.encode_ordinary_buffer(TEXT)
    view = PyBuffer()
    assert get_buffer(buf, ctypes.byref(view), flags) == 0
    try:
        assert view.len == len(buf) * 4
        assert view.itemsize == 4
        assert view.readonly == 1
        assert view.ndim == 1
        assert view.format == (b"i" if flags & 4 else None)
        assert bool(view.shape) == bool(flags & 8)
        assert bool(view.strides) == ((flags & 24) == 24)
        assert not view.suboffsets
        if view.shape:
            assert view.shape[0] == len(buf)
        if view.strides:
            assert view.strides[0] == 4
        assert ctypes.string_at(view.buf, view.len) == bytes(memoryview(buf))
    finally:
        release(ctypes.byref(view))


def test_multiple_concurrent_views(core):
    """同一 buffer 允许多个 view 并存，互不影响。"""
    buf = core.encode_ordinary_buffer(TEXT)
    a = memoryview(buf)
    b = memoryview(buf)
    assert len(a) == len(b) == len(buf)
    assert a[0] == b[0] and a[-1] == b[-1]
    del a
    assert b[0] == buf[0]
    del b


def test_view_outlives_result_variable(core):
    ref = core.encode_ordinary(TEXT)
    buf = core.encode_ordinary_buffer(TEXT)
    mv = memoryview(buf)
    del buf
    gc.collect()
    assert len(mv) == len(ref)
    assert mv[0] == ref[0]


def test_empty_and_index_bounds(core):
    empty = core.encode_ordinary_buffer("")
    assert len(empty) == 0
    assert len(memoryview(empty)) == 0

    buf = core.encode_ordinary_buffer("abc def")
    assert buf[-1] == buf.to_list()[-1]
    with pytest.raises(IndexError):
        buf[len(buf)]
    with pytest.raises(IndexError):
        buf[-len(buf) - 1]


def test_wrapper_forwards(core):
    """Python 包装层必须转发到同一实现，而不是回退到列表。"""
    wrapped = BBTokenizer.__new__(BBTokenizer)
    wrapped._core = core
    buf = wrapped.encode_ordinary_buffer(TEXT)
    assert buf.to_list() == core.encode_ordinary(TEXT)


def test_numpy_zero_copy_optional(core):
    np = pytest.importorskip("numpy")
    buf = core.encode_ordinary_buffer(TEXT)
    arr = np.frombuffer(buf, dtype=np.int32)
    assert arr.shape == (len(buf),)
    assert arr.flags.writeable is False
    assert arr.tolist() == core.encode_ordinary(TEXT)
    assert isinstance(arr.base, memoryview)


def _run(code: str, model: str) -> subprocess.CompletedProcess:
    """在独立解释器里跑一段脚本，避免 fork/信号污染 pytest 进程。"""
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(sys.path)
    return subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=120
    )


def test_buffer_entry_rejects_fork_child(env):
    """父进程建池后 fork：子进程必须明确拒绝，父进程继续可用。"""
    model = env[1]
    code = f"""
import os, sys
from bbpe_tokenizer.bbpe_rs import BBPETokenizer

tok = BBPETokenizer({model!r})
tok.encode_ordinary_parallel_buffer("预热" * 200000, num_threads=2)  # 建池
pid = os.fork()
if pid == 0:
    try:
        tok.encode_ordinary_buffer("hi")
    except RuntimeError as exc:
        rejected = "fork" in str(exc).lower()
        print("CHILD_ERR", rejected, flush=True)
        os._exit(0 if rejected else 8)
    os._exit(9)
_, status = os.waitpid(pid, 0)
assert os.waitstatus_to_exitcode(status) == 0, status
print("PARENT_OK", len(tok.encode_ordinary_buffer("still works")))
"""
    proc = _run(code, model)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "CHILD_ERR True" in proc.stdout, proc.stdout + proc.stderr
    assert "PARENT_OK" in proc.stdout


def test_buffer_entry_rejects_over_budget(env):
    """显式线程数超过统一预算时必须明确报错，不能静默缩容。"""
    model = env[1]
    too_many = (os.cpu_count() or 4) * 2 + 16
    code = f"""
from bbpe_tokenizer.bbpe_rs import BBPETokenizer

tok = BBPETokenizer({model!r})
try:
    tok.encode_ordinary_parallel_buffer("预热" * 200000, num_threads={too_many})
except RuntimeError as exc:
    print("BUDGET_ERR", str(exc)[:80])
else:
    raise SystemExit("预算未生效")
"""
    proc = _run(code, model)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "BUDGET_ERR" in proc.stdout, proc.stdout + proc.stderr


def test_buffer_entry_is_interruptible(env):
    """运行中的 SIGINT 必须提前中止，且不返回部分结果。"""
    model = env[1]
    code = f"""
import os, signal, sys, threading, time
from bbpe_tokenizer.bbpe_rs import BBPETokenizer

tok = BBPETokenizer({model!r})
text = "长文本取消检验" * 1200000
t0 = time.perf_counter()
tok.encode_ordinary_buffer(text)
baseline = time.perf_counter() - t0

def fire():
    time.sleep(0.05)
    os.kill(os.getpid(), signal.SIGINT)

threading.Thread(target=fire, daemon=True).start()
t0 = time.perf_counter()
try:
    tok.encode_ordinary_buffer(text)
except KeyboardInterrupt:
    hit = time.perf_counter() - t0
    print("INTERRUPTED", round(hit, 3), round(baseline, 3))
else:
    raise SystemExit("未中断")
"""
    proc = _run(code, model)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "INTERRUPTED" in proc.stdout, proc.stdout + proc.stderr
    _, hit, baseline = proc.stdout.split()
    assert float(hit) < float(baseline) * 0.8, (hit, baseline)
