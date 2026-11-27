"""DLPack 发布门禁：相同最终 dtype 的消费/编码/转换/H2D 分段矩阵。"""
import argparse
import gc
import json
import platform
import statistics
import time
from pathlib import Path

import numpy as np
import torch
from bbpe_tokenizer import bbpe_rs


def encode(tok, path, text):
    method = {'list': tok.encode_ordinary_parallel,
              'buffer': tok.encode_ordinary_parallel_buffer,
              'dlpack': tok.encode_ordinary_parallel_dlpack}[path]
    return method(text, num_threads=8)


def consume(value, path, dtype, device):
    if path == 'list':
        return torch.tensor(value, dtype=dtype, device=device)
    if path == 'buffer':
        view = np.frombuffer(value, dtype=np.int32)
        if device == 'cuda':
            return torch.tensor(view, dtype=dtype, device=device)
        tensor = torch.from_numpy(view.copy())
    else:
        tensor = torch.from_dlpack(value)
    return tensor.to(device=device, dtype=dtype)


def sync(device):
    if device == 'cuda':
        torch.cuda.synchronize()


def summary(samples):
    return {'samples_seconds': samples, 'median_seconds': statistics.median(samples),
            'min_seconds': min(samples), 'max_seconds': max(samples)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', required=True)
    p.add_argument('--text', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--pairs', type=int, default=5)
    args = p.parse_args()
    torch.set_num_threads(1)
    tok = bbpe_rs.BBPETokenizer(args.model)
    full = Path(args.text).read_text()
    devices = ['cpu', 'cuda'] if torch.cuda.is_available() else ['cpu']
    paths = ['list', 'buffer', 'dlpack']
    report = {'environment': {'python': platform.python_version(), 'torch': torch.__version__,
                              'numpy': np.__version__, 'platform': platform.platform(),
                              'gpu': torch.cuda.get_device_name(0) if 'cuda' in devices else None},
              'pairs': args.pairs, 'cases': {}}
    for name, text in [('short', full[:32]), ('mid', full[:500000]), ('long', full)]:
        reference = torch.from_dlpack(tok.encode_ordinary_dlpack(text)).clone()
        case = {'tokens': reference.numel(), 'matrix': {}, 'isolated': {}}
        for dtype in [torch.int32, torch.int64]:
            for device in devices:
                for scope in ['consume_only', 'end_to_end']:
                    key = f'{dtype}/{device}/{scope}'
                    samples = {path: [] for path in paths}
                    for iteration in range(args.pairs + 1):
                        for path in paths if iteration % 2 == 0 else paths[::-1]:
                            value = encode(tok, path, text) if scope == 'consume_only' else None
                            gc.collect()
                            sync(device)
                            start = time.perf_counter()
                            if scope == 'end_to_end':
                                value = encode(tok, path, text)
                            tensor = consume(value, path, dtype, device)
                            sync(device)
                            elapsed = time.perf_counter() - start
                            assert tensor.dtype == dtype
                            assert torch.equal(tensor.cpu(), reference.to(dtype))
                            if iteration:
                                samples[path].append(elapsed)
                            del tensor, value
                    case['matrix'][key] = {path: summary(values) for path, values in samples.items()}
        for dtype in [torch.int32, torch.int64]:
            cpu = reference.to(dtype)
            operations = {'cpu_dtype_conversion': (lambda: reference.to(dtype), 'cpu')}
            if 'cuda' in devices:
                operations['pageable_h2d'] = (lambda: cpu.to('cuda'), 'cuda')
            for op, (fn, device) in operations.items():
                samples = []
                for iteration in range(args.pairs + 1):
                    sync(device)
                    start = time.perf_counter()
                    value = fn()
                    sync(device)
                    elapsed = time.perf_counter() - start
                    assert torch.equal(value.cpu(), cpu)
                    if iteration:
                        samples.append(elapsed)
                    del value
                case['isolated'][f'{dtype}/{op}'] = summary(samples)
        report['cases'][name] = case
    Path(args.output).write_text(json.dumps(report, indent=2) + '\n')
    print('completed:', args.output)


if __name__ == '__main__':
    main()
