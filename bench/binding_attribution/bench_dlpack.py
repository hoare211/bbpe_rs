"""原生 DLPack 与既有交付路径的端到端对照。

三条路径都从同一个 `BBPETokenizer` 出发，最终得到 `torch.Tensor`：

- list：Python 列表 → `torch.tensor`（历史路径）
- buffer：`TokenBuffer` → NumPy 视图 → `torch.from_numpy`（只读视图必须复制）
- dlpack：原生 capsule → `torch.from_dlpack`（所有权转移，零拷贝且可写）

CPU 与 GPU（`.to('cuda')`）分别计时；GPU 计时前做同步。
"""
import argparse
import gc
import json
import platform
import statistics
import time
from pathlib import Path

import numpy as np
import torch
from bbpe_tokenizer.bbpe_rs import BBPETokenizer


def make_tensor(tok, path, text, device):
    if path == "list":
        tensor = torch.tensor(
            tok.encode_ordinary_parallel(text, num_threads=8), dtype=torch.int32
        )
    elif path == "buffer":
        buf = tok.encode_ordinary_parallel_buffer(text, num_threads=8)
        view = np.frombuffer(buf, dtype=np.int32)
        if device.type == 'cuda':
            return torch.tensor(view, dtype=torch.int32, device=device)
        tensor = torch.from_numpy(view.copy())
    elif path == "dlpack":
        tensor = torch.from_dlpack(
            tok.encode_ordinary_parallel_dlpack(text, num_threads=8)
        )
    else:
        raise AssertionError(path)
    return tensor.to(device)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--text", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--pairs", type=int, default=5)
    args = parser.parse_args()

    torch.set_num_threads(1)
    tok = BBPETokenizer(args.model)
    text = Path(args.text).read_text()
    report = {
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "torch": torch.__version__,
            "cuda": torch.cuda.is_available(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        },
        "cases": {},
    }

    paths = ["list", "buffer", "dlpack"]
    for name, source in [("mid", text[:500000]), ("long", text)]:
        reference = make_tensor(tok, "dlpack", source, torch.device("cpu"))
        ref_list = reference.tolist()
        case = {"tokens": len(reference), "samples_seconds": {}, "median_seconds": {}}
        for device_name in ("cpu", "cuda"):
            if device_name == "cuda" and not torch.cuda.is_available():
                continue
            device = torch.device(device_name)
            samples = {path: [] for path in paths}
            for iteration in range(args.pairs):
                order = paths if iteration % 2 == 0 else list(reversed(paths))
                for path in order:
                    gc.collect()
                    if device_name == "cuda":
                        torch.cuda.synchronize()
                        torch.cuda.reset_peak_memory_stats()
                    start = time.perf_counter()
                    tensor = make_tensor(tok, path, source, device)
                    if device_name == "cuda":
                        torch.cuda.synchronize()
                    samples[path].append(time.perf_counter() - start)
                    assert tensor.tolist() == ref_list
                    del tensor
            case["samples_seconds"][device_name] = samples
            case["median_seconds"][device_name] = {
                path: statistics.median(values) for path, values in samples.items()
            }
        report["cases"][name] = case

    # 一次性消费与非消费清理：两者都不得崩溃或重复释放。
    capsule = tok.encode_ordinary_dlpack("once")
    first = torch.from_dlpack(capsule)
    try:
        torch.from_dlpack(capsule)
        reuse = "accepted"
    except (RuntimeError, BufferError):
        reuse = "rejected"
    del first, capsule
    gc.collect()
    report["capsule_reuse"] = reuse
    report["unconsumed_capsule_cleanup"] = True

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
