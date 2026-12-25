"""推理运行时 fork 与线程预算回归；所有潜在阻塞均由外层进程限时。"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from bbpe_tokenizer import BBPETrainer, TextFileReader, TrainerConfig


FORK_CHILD = r'''
import os
import signal
import sys
import time
import traceback

from bbpe_tokenizer.bbpe_rs import BBPETokenizer

tok = BBPETokenizer(sys.argv[1])
mode = sys.argv[2]
short = "abc def 0123456789 " * 1000
assert 5000 < len(short.encode()) < (1 << 20)
if mode == "explicit":
    tok.encode_ordinary_parallel(short, num_threads=1)
elif mode == "default":
    tok.encode_ordinary_parallel(short)
elif mode == "executor":
    tok.encode_ordinary("abc def " * 150000)
else:
    raise AssertionError(mode)

pid = os.fork()
if pid == 0:
    try:
        # Tiny arguments deliberately take the short binding path, even though
        # only one of the three distinct parent runtime kinds was initialized.
        calls = {
            "encode_ordinary": lambda: tok.encode_ordinary("abc"),
            "encode": lambda: tok.encode("abc", allowed_special=["all"]),
            "encode_parallel": lambda: tok.encode_parallel("abc", num_threads=1),
            "encode_ordinary_parallel": lambda: tok.encode_ordinary_parallel("abc", num_threads=1),
            "encode_ordinary_batch": lambda: tok.encode_ordinary_batch(["abc"]),
            "decode": lambda: tok.decode([97]),
        }
        fork_errors = {}
        for name, call in calls.items():
            try:
                call()
            except RuntimeError as exc:
                assert "fork" in str(exc).lower(), (name, str(exc))
                fork_errors[name] = (type(exc), str(exc))
            else:
                raise AssertionError(name + " reused inherited runtime")
        # Full short encoding must reject at the binding, not wrap the error
        # as an underlying Rust capacity error.
        assert fork_errors["encode"] == fork_errors["encode_ordinary"], fork_errors
        print("FORK_REJECTED", mode, len(calls), flush=True)
    except BaseException:
        traceback.print_exc()
        os._exit(1)
    os._exit(0)

deadline = time.monotonic() + 10
while time.monotonic() < deadline:
    done, status = os.waitpid(pid, os.WNOHANG)
    if done:
        assert os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0, status
        break
    time.sleep(0.01)
else:
    os.kill(pid, signal.SIGKILL)
    raise AssertionError("fork child blocked in inherited runtime")
assert tok.encode_ordinary("abc"), "父进程推理必须继续可用"
'''


BUDGET_CHILD = r'''
import os
import sys
from pathlib import Path

# Restrict only this fresh process, before importing/initializing Rust pools.
cpus = sorted(os.sched_getaffinity(0))
assert len(cpus) >= 2, cpus
os.sched_setaffinity(0, cpus[:2])
assert len(os.sched_getaffinity(0)) == 2

from bbpe_tokenizer.bbpe_rs import BBPETokenizer

tok = BBPETokenizer(sys.argv[1])
short = "abc def 0123456789 " * 1000
assert 5000 < len(short.encode()) < (1 << 20)

def workers():
    result = set()
    for task in Path("/proc/self/task").iterdir():
        try:
            name = (task / "comm").read_text().strip()
        except FileNotFoundError:
            continue
        if name.startswith(("bbpe-par-", "bbpe-infer-")):
            result.add(int(task.name))
    assert len(result) <= 2 * len(os.sched_getaffinity(0)), result
    return result

before = workers()
assert not before, before
assert tok.encode_ordinary_parallel(short, num_threads=4)
explicit = workers()
assert explicit, "explicit short call did not initialize a pool"
assert tok.encode_ordinary_parallel(short)
assert workers() == explicit, "default short call must reuse existing pool"
try:
    assert tok.encode_ordinary("abc def " * 150000)
except RuntimeError as exc:
    assert "预算" in str(exc) or "budget" in str(exc).lower(), str(exc)
    outcome = "budget rejected"
else:
    outcome = "fits budget"
workers()
print("BUDGET_BOUNDED", outcome, flush=True)
'''


CONTAINER_CHILD = r'''
import os
import sys
from pathlib import Path
from bbpe_tokenizer import BBPETokenizer

cpus = sorted(os.sched_getaffinity(0))
os.sched_setaffinity(0, cpus[:2])
tok = BBPETokenizer(sys.argv[1])
text = "abc def 0123456789\n" * 1000
method = getattr(tok, "encode_ordinary_parallel" + sys.argv[2])

def workers():
    return {
        task.name for task in Path("/proc/self/task").iterdir()
        if (task / "comm").read_text().startswith("bbpe-par-")
    }

expected = len(tok.encode_ordinary(text))
assert not workers()
assert len(method(text)) == expected
pool = workers()
assert len(pool) == 2, pool
assert len(method(text, 0)) == expected
assert workers() == pool
assert len(method(text, 1)) == expected
assert len(method(text, 2)) == expected
try:
    method(text, 1000)
except RuntimeError as exc:
    assert "预算" in str(exc) or "budget" in str(exc).lower(), str(exc)
else:
    raise AssertionError("容器绕过并行线程预算")
'''


@unittest.skipUnless(os.name == "posix" and hasattr(os, "fork"), "requires POSIX fork")
class TestInferenceRuntime(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        root = Path(cls.tmp.name)
        corpus = root / "corpus.txt"
        cls.model = str(root / "model.json")
        corpus.write_text(("abc def 中文分词 0123456789\n") * 300, encoding="utf-8")
        trainer = BBPETrainer(TrainerConfig(280))
        trainer.train(TextFileReader(str(corpus)))
        trainer.save(cls.model)
        cls.env = os.environ.copy()
        src = str(Path(__file__).resolve().parents[1] / "python")
        cls.env["PYTHONPATH"] = os.pathsep.join(
            p for p in (src, cls.env.get("PYTHONPATH", "")) if p
        )

    def run_child(self, script, *args, env=None):
        proc = subprocess.Popen(
            [sys.executable, "-c", script, self.model, *args],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=self.env if env is None else env,
            start_new_session=True,
        )
        try:
            out, err = proc.communicate(timeout=30)
        except BaseException:
            # Kill the fork descendant too: it may own the captured pipe ends.
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.communicate(timeout=5)
            raise
        self.assertEqual(proc.returncode, 0, f"{out}\n{err}")
        return out

    def test_fork_after_each_runtime_kind_rejects_all_six_short_apis(self):
        for legacy in (False, True):
            env = self.env.copy()
            env.pop("BBPE_VARIANT_S21_PY_SHORT", None)
            if legacy:
                env["BBPE_VARIANT_S21_PY_SHORT"] = "A"
            for mode in ("explicit", "default", "executor"):
                with self.subTest(mode=mode, legacy=legacy):
                    out = self.run_child(FORK_CHILD, mode, env=env)
                    self.assertIn(f"FORK_REJECTED {mode} 6", out)

    @unittest.skipUnless(
        sys.platform.startswith("linux")
        and hasattr(os, "sched_getaffinity")
        and hasattr(os, "sched_setaffinity")
        and Path("/proc/self/task").is_dir(),
        "requires Linux affinity and procfs",
    )
    def test_two_cpu_budget_is_shared_by_short_pools_and_long_executor(self):
        if len(os.sched_getaffinity(0)) < 2:
            self.skipTest("requires at least two available CPUs")
        out = self.run_child(BUDGET_CHILD)
        self.assertIn("BUDGET_BOUNDED", out)
        # 每种容器都在独立进程测试，不能借用某个先前 API 已创建的池。
        for suffix in ("", "_buffer", "_dlpack"):
            with self.subTest(container=suffix or "list"):
                self.run_child(CONTAINER_CHILD, suffix)


if __name__ == "__main__":
    unittest.main()
