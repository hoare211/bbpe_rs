"""推理入口矩阵的 Ctrl+C 验证（方案 §8.1 / §7.5）。

`test_inference_sigint.py` 只覆盖 `encode_ordinary`。本文件把**每个**可能走长
路径的入口都钉住：漏掉任何一个，都会出现“某个 API 用户按 Ctrl+C 没反应”的
静默体验差异。

子进程自行定时发送 SIGINT，父进程对包含 READY 前启动阶段的整个生命周期限时。
本矩阵只证明 Python 绑定返回 KeyboardInterrupt；worker 停止由 Rust 确定性测试证明。
每个用例独立进程，保证执行器是冷的、状态不串。
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

from bbpe_tokenizer import BBPETrainer, TextFileReader, TrainerConfig

LINE = "中文语言文字处理与字节级 BPE 分词器训练 abcabc 中文中文 0123456789 "

# 每个算子都在子进程里执行；文本规模保证长路径（≥1MiB）且总耗时 ≥2s。
CHILD = r'''
import os
import signal
import sys
import threading
import time

from bbpe_tokenizer.bbpe_rs import BBPETokenizer

# 执行器与显式 Rayon 池共享 2×CPU 的线程预算；显式池不能超过可用核数。
try:
    available_cpus = len(os.sched_getaffinity(0))
except AttributeError:
    available_cpus = os.cpu_count() or 1
num_threads = max(1, min(8, available_cpus))

op = sys.argv[1]
model = sys.argv[2]
tok = BBPETokenizer(model)
text = "中文分词训练样本 abcdef0123456789 语言文字处理" * 400000  # ~15MB
# decode 阈值是 200k ids；用完整文本的 ids（~11M）保证耗时可被子进程内的
# 定时器打断，而不是靠父进程 sleep 的时序碰运气。
ids = tok.encode_ordinary(text) if op == "decode" else None

def fire():
    time.sleep(0.05)
    os.kill(os.getpid(), signal.SIGINT)

print("READY", time.monotonic(), flush=True)
threading.Thread(target=fire, daemon=True).start()

def run():
    if op == "encode":
        return tok.encode(text)
    if op == "encode_parallel":
        return tok.encode_parallel(text, num_threads=num_threads)
    if op == "encode_ordinary":
        return tok.encode_ordinary(text)
    if op == "encode_ordinary_parallel":
        return tok.encode_ordinary_parallel(text, num_threads=num_threads)
    if op == "encode_ordinary_batch":
        return tok.encode_ordinary_batch([text, text])
    if op == "encode_ordinary_buffer":
        return tok.encode_ordinary_buffer(text)
    if op == "encode_ordinary_parallel_buffer":
        return tok.encode_ordinary_parallel_buffer(text, num_threads=num_threads)
    if op == "encode_dlpack":
        return tok.encode_ordinary_dlpack(text)
    if op == "encode_parallel_dlpack":
        return tok.encode_ordinary_parallel_dlpack(text, num_threads=num_threads)
    if op == "decode":
        return tok.decode(ids)
    raise AssertionError(f"未知算子 {op}")

try:
    run()
except KeyboardInterrupt:
    print("INTERRUPTED", time.monotonic(), flush=True)
else:
    print("DONE", flush=True)
'''

OPS = [
    "encode",
    "encode_parallel",
    "encode_ordinary",
    "encode_ordinary_parallel",
    "encode_ordinary_batch",
    "encode_ordinary_buffer",
    "encode_ordinary_parallel_buffer",
    "encode_dlpack",
    "encode_parallel_dlpack",
    "decode",
]


def run_child(command, *, env=None, timeout=25):
    """Bound startup as well as inference, including children that never print READY."""
    proc = subprocess.Popen(
        command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env
    )
    try:
        out, err = proc.communicate(timeout=timeout)
    except BaseException:
        proc.kill()
        proc.communicate(timeout=5)
        raise
    return subprocess.CompletedProcess(command, proc.returncode, out, err)


class TestChildDeadline(unittest.TestCase):
    def test_child_that_never_becomes_ready_times_out(self):
        start = time.monotonic()
        with self.assertRaises(subprocess.TimeoutExpired):
            run_child([sys.executable, "-c", "import time; time.sleep(60)"], timeout=0.2)
        self.assertLess(time.monotonic() - start, 5)


class TestInferenceCancelMatrix(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        corpus = root / "corpus.txt"
        cls.model = str(root / "model.json")
        corpus.write_text((LINE + "\n") * 3000, encoding="utf-8")
        t = BBPETrainer(TrainerConfig(300))
        t.train(TextFileReader(str(corpus)))
        t.save(cls.model)
        cls.env = os.environ.copy()
        import bbpe_tokenizer
        src = str(Path(bbpe_tokenizer.__file__).resolve().parent.parent)
        cls.env["PYTHONPATH"] = os.pathsep.join(
            p for p in (src, cls.env.get("PYTHONPATH", "")) if p
        )

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def _run_op(self, op: str):
        try:
            result = run_child(
                [sys.executable, "-c", CHILD, op, self.model], env=self.env
            )
        except subprocess.TimeoutExpired:
            self.fail(f"{op}: 子进程启动或推理超过 25s")
        out, err = result.stdout, result.stderr
        self.assertEqual(result.returncode, 0, f"{op}: {out}\n{err}")
        events = {line.split()[0]: line.split()[1:] for line in out.splitlines()}
        self.assertIn("READY", events, f"{op}: 未收到 READY\n{out}\n{err}")
        self.assertIn("INTERRUPTED", events, f"{op}: 未收到 KeyboardInterrupt\n{out}\n{err}")
        self.assertNotIn("DONE", events, f"{op}: 应抛出 KeyboardInterrupt 而非返回结果")
        elapsed = float(events["INTERRUPTED"][0]) - float(events["READY"][0])
        self.assertGreaterEqual(elapsed, 0)
        self.assertLess(elapsed, 10, f"{op}: 绑定返回异常太慢（{elapsed:.2f}s）")

    def test_every_long_entry_is_interruptible(self):
        for op in OPS:
            with self.subTest(op=op):
                self._run_op(op)


if __name__ == "__main__":
    unittest.main()
