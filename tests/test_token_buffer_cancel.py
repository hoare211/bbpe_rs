"""缓冲区入口的取消专项：自定义 handler、极早取消、排队取消与完成竞态。

每个场景都在独立子进程里跑，避免信号污染 pytest 进程。矩阵（运行中 SIGINT）
由 `test_inference_cancel_matrix.py` 覆盖；这里只补它的边界形态。
"""

from __future__ import annotations

import os
import subprocess
import sys

import pytest

from bbpe_tokenizer import bbpe_rs

CHILD = r'''
import os
import signal
import sys
import threading
import time

from bbpe_tokenizer.bbpe_rs import BBPETokenizer

mode, model = sys.argv[1], sys.argv[2]
tok = BBPETokenizer(model)
text = "长文本取消与竞态检验 abcdef0123456789 语言文字处理" * 300000  # ~12MB


def start_baseline():
    t0 = time.perf_counter()
    tok.encode_ordinary_buffer(text)
    return time.perf_counter() - t0


def _busy():
    try:
        tok.encode_ordinary_buffer(text)
    except BaseException:
        pass


def _alarm_interrupt(signum, frame):
    raise KeyboardInterrupt()


def fire_after(seconds):
    def run():
        time.sleep(seconds)
        os.kill(os.getpid(), signal.SIGINT)

    threading.Thread(target=run, daemon=True).start()


if mode == "custom":
    class MyCancel(Exception):
        pass

    def handler(signum, frame):
        raise MyCancel("stop")

    signal.signal(signal.SIGINT, handler)
    fire_after(0.05)
    try:
        tok.encode_ordinary_buffer(text)
    except MyCancel as exc:
        print("CUSTOM_OK", exc)
    except KeyboardInterrupt:
        print("CUSTOM_WRONG")
    else:
        print("CUSTOM_DONE")

elif mode == "early":
    baseline = start_baseline()
    signal.signal(signal.SIGALRM, _alarm_interrupt)
    signal.setitimer(signal.ITIMER_REAL, 0.001)
    t0 = time.perf_counter()
    try:
        tok.encode_ordinary_buffer(text)
    except KeyboardInterrupt:
        print("EARLY_OK", round(time.perf_counter() - t0, 3), round(baseline, 3))
    else:
        print("EARLY_DONE")
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)

elif mode == "queued":
    # 先把执行器 worker 占满，让主线程任务只能排队；再在排队期间发信号。
    for _ in range(os.cpu_count() or 4):
        threading.Thread(target=_busy, daemon=True).start()
    time.sleep(0.05)
    signal.signal(signal.SIGALRM, _alarm_interrupt)
    signal.setitimer(signal.ITIMER_REAL, 0.001)
    t0 = time.perf_counter()
    try:
        tok.encode_ordinary_buffer(text)
    except KeyboardInterrupt:
        print("QUEUED_OK", round(time.perf_counter() - t0, 3))
    else:
        print("QUEUED_DONE")

elif mode == "race":
    ratio = float(sys.argv[3])
    baseline = start_baseline()
    fire_after(ratio * baseline)
    try:
        buf = tok.encode_ordinary_buffer(text)
    except KeyboardInterrupt:
        print("RACE_ABORT", round(baseline, 3))
    else:
        print("RACE_DONE", len(buf), round(baseline, 3))
'''


def _busy(tok, text):
    try:
        tok.encode_ordinary_buffer(text)
    except BaseException:
        pass


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    d = tmp_path_factory.mktemp("token_buffer_cancel")
    corpus = d / "corpus.txt"
    corpus.write_text(
        "Hello 世界! 这是一个基于 Rust 的分词器测试。\n" * 300, encoding="utf-8"
    )
    trainer = bbpe_rs.BBPETrainer(bbpe_rs.TrainerConfig(300))
    trainer.train(bbpe_rs.TextFileReader(str(corpus)))
    model = d / "model.json"
    trainer.save(str(model))
    return str(model)


def _run(
    env_model: str, mode: str, *extra: str, timeout: int = 120
) -> subprocess.CompletedProcess:
    e = dict(os.environ)
    e["PYTHONPATH"] = os.pathsep.join(sys.path)
    return subprocess.run(
        [sys.executable, "-c", CHILD, mode, env_model, *extra],
        capture_output=True,
        text=True,
        env=e,
        timeout=timeout,
    )


def test_custom_handler_propagates_original_exception(env):
    proc = _run(env, "custom")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "CUSTOM_OK" in proc.stdout, proc.stdout + proc.stderr
    assert "CUSTOM_WRONG" not in proc.stdout


def test_very_early_interrupt_returns_quickly(env):
    proc = _run(env, "early")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "EARLY_OK" in proc.stdout, proc.stdout + proc.stderr
    _, hit, baseline = proc.stdout.split()
    assert float(hit) < float(baseline) * 0.5, (hit, baseline)


def test_queued_task_is_removed_promptly(env):
    proc = _run(env, "queued")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "QUEUED_OK" in proc.stdout, proc.stdout + proc.stderr
    _, elapsed = proc.stdout.split()
    assert float(elapsed) < 1.0, elapsed


@pytest.mark.parametrize("ratio", [0.85, 0.95, 1.0, 1.05])
def test_completion_race_never_returns_partial(env, ratio):
    """信号在完成边界附近到达时，结果只能是“干净中断”或“完整结果”。"""
    ref = _run(env, "race", "10")  # 10 倍耗时，必然完成
    assert ref.returncode == 0, ref.stdout + ref.stderr
    parts = ref.stdout.split()
    assert parts[0] == "RACE_DONE", ref.stdout + ref.stderr
    tokens = int(parts[1])

    proc = _run(env, "race", str(ratio))
    assert proc.returncode == 0, proc.stdout + proc.stderr
    line = proc.stdout.strip()
    if line.startswith("RACE_ABORT"):
        return
    assert line.startswith("RACE_DONE"), proc.stdout + proc.stderr
    assert int(line.split()[1]) == tokens, f"返回长度不一致: {line} vs {tokens}"
