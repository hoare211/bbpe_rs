"""R6-1 P1：GIL 释放、状态槽并发访问、cleanup 回压。

这三项是 P1 相对 P0 的核心增量，且都不需要进程级信号（信号链路由
`test_cancel_sigint.py` 覆盖）。
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

from bbpe_tokenizer import BBPETrainer, TextFileReader, TrainerConfig

LINE = "中文语言文字处理与字节级 BPE 分词器训练 abcabc 中文中文 0123456789 "


class TestP1Binding(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.corpus = Path(self.tmp.name) / "corpus.txt"
        # 真实多行语料；该规模训练约 1~2s，足以覆盖下面的线程时序
        self.corpus.write_text((LINE + "\n") * 60000, encoding="utf-8")

    def tearDown(self):
        self.tmp.cleanup()

    def test_gil_released_during_training(self):
        trainer = BBPETrainer(TrainerConfig(4000))
        started = threading.Event()
        progressed = threading.Event()
        progressed_at = []

        def worker():
            started.set()
            time.sleep(0.001)
            progressed_at.append(time.perf_counter())
            progressed.set()

        th = threading.Thread(target=worker)
        th.start()
        self.assertTrue(started.wait(5), "worker 线程未能启动")

        train_started = time.perf_counter()
        trainer.train(TextFileReader(str(self.corpus)))
        train_finished = time.perf_counter()

        # 若 train 持有 GIL，worker 只能在训练返回后运行；用时间戳排除
        # "训练前已推进" 的竞态，同时避免固定 sleep 造成的快机器误判。
        self.assertTrue(
            progressed.is_set()
            and train_started <= progressed_at[0] <= train_finished,
            "训练期间未释放 GIL：worker 线程无法推进（m10 回归）",
        )
        th.join(10)

    def test_concurrent_trainer_access_gives_clear_error(self):
        trainer = BBPETrainer(TrainerConfig(4000))
        results: list[str] = []
        done = threading.Event()
        probe = str(Path(self.tmp.name) / "concurrent.json")

        def worker():
            # 不依赖固定 sleep（release 构建训练比 debug 快数倍，sleep 会让
            # 断言在训练结束后才执行）。轮询到「训练中」那一刻为止：训练开始
            # 前 save() 成功（写一个未训练模型），训练开始后必报明确错误。
            while not done.is_set():
                try:
                    trainer.save(probe)
                except RuntimeError as e:
                    results.append(str(e))
                    return
                except BaseException as e:  # noqa: BLE001 - 测试需记录任何异常类型
                    results.append(f"OTHER:{e}")
                    return
                time.sleep(0.002)

        th = threading.Thread(target=worker)
        th.start()
        try:
            trainer.train(TextFileReader(str(self.corpus)))
        finally:
            done.set()
        th.join(10)

        self.assertEqual(len(results), 1, f"并发 save 未按预期报错：{results}")
        self.assertIn("训练", results[0])
        self.assertNotIn("Already borrowed", results[0])

    def test_wait_cleanup_is_noop_after_normal_run(self):
        trainer = BBPETrainer(TrainerConfig(320))
        trainer.wait_cleanup()
        trainer.train(TextFileReader(str(self.corpus)))
        trainer.wait_cleanup()
        self.assertTrue(trainer.is_trained())

    @unittest.skipUnless(hasattr(os, "mkfifo"), "需要 POSIX FIFO")
    def test_cleanup_releases_gil_and_serializes_waiters(self):
        code = r'''
import os, sys, tempfile, threading, time
from bbpe_tokenizer import BBPETrainer, TextFileReader, TrainerConfig, TrainingCancelled

with tempfile.TemporaryDirectory() as root:
    fifo = os.path.join(root, "blocked-corpus")
    os.mkfifo(fifo)
    trainer = BBPETrainer(TrainerConfig(320))
    reader = TextFileReader(fifo)
    try:
        trainer.train(reader, sample_rate=1.0, timeout=0.01, oom_precheck=False)
    except TrainingCancelled:
        pass
    else:
        raise AssertionError("训练应在 FIFO 等待中取消")

    entered = [threading.Event(), threading.Event()]
    done = [threading.Event(), threading.Event()]
    errors = []
    def wait(index):
        entered[index].set()
        try:
            if index == 0 and sys.argv[1] == "train":
                try:
                    trainer.train(reader, oom_precheck=False)
                except RuntimeError:
                    pass  # 取消后的状态已丢弃，必须先 reset。
                else:
                    raise AssertionError("取消后不能直接重训")
            else:
                getattr(trainer, sys.argv[1] if index == 0 else "wait_cleanup")()
        except BaseException as exc:
            errors.append(repr(exc))
        finally:
            done[index].set()

    threads = [threading.Thread(target=wait, args=(i,), daemon=True) for i in range(2)]
    for i, thread in enumerate(threads):
        thread.start()
        assert entered[i].wait(2)
        time.sleep(0.05)
        assert not done[i].is_set(), "回压不能在 worker 退出前返回"
    # 仅解除 open 并送 EOF；取消检查可能在打开后立即关闭读端。
    with open(fifo, "w"):
        pass
    for thread in threads:
        thread.join(5)
        assert not thread.is_alive(), "清理锁或 GIL 死锁"
    assert not errors, errors
    trainer.reset()
    print("CLEANUP_OK", flush=True)
'''
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join(sys.path)
        for entry in ("wait_cleanup", "reset", "train"):
            with self.subTest(entry=entry):
                proc = subprocess.run(
                    [sys.executable, "-c", code, entry],
                    capture_output=True, text=True, env=env, timeout=15,
                )
                self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
                self.assertIn("CLEANUP_OK", proc.stdout)

    def test_save_works_after_normal_training(self):
        trainer = BBPETrainer(TrainerConfig(320))
        trainer.train(TextFileReader(str(self.corpus)))
        out = Path(self.tmp.name) / "model.json"
        trainer.save(str(out))
        self.assertTrue(out.exists())


if __name__ == "__main__":
    unittest.main()
