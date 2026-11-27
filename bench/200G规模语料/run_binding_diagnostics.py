"""独立进程、交替顺序执行 2GB 无框架/Torch 分组诊断。"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--wait-pid', type=int)
    parser.add_argument('--rounds', type=int, default=3)
    args = parser.parse_args()
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    script = Path(__file__).with_name('bench_binding_corpus.py')
    state = {'status': 'waiting', 'wait_pid': args.wait_pid,
             'driver_sha256': hashlib.sha256(script.read_bytes()).hexdigest(),
             'runs': []}

    def save():
        temp = output / 'diagnostics.tmp'
        temp.write_text(json.dumps(state, ensure_ascii=False, indent=2) + '\n')
        temp.replace(output / 'diagnostics.json')

    save()
    if args.wait_pid:
        identity = Path(f'/proc/{args.wait_pid}/stat')
        initial = identity.read_text().rsplit(')', 1)[1].split()[19] if identity.exists() else None
        while identity.exists():
            fields = identity.read_text().rsplit(')', 1)[1].split()
            if fields[0] == 'Z' or fields[19] != initial:
                break
            time.sleep(30)
    state['status'] = 'running'
    save()
    paths = ['list', 'buffer', 'dlpack_export_drop', 'list_torch', 'buffer_torch', 'dlpack']
    try:
        for iteration in range(args.rounds):
            for path in paths if iteration % 2 == 0 else paths[::-1]:
                dest = output / f'round{iteration + 1}-{path}.json'
                command = [sys.executable, str(script), '--input', args.input,
                           '--model', args.model, '--path', path, '--threads', '16',
                           '--max-bytes', '2000000000', '--warmup-bytes', '32000000',
                           '--drop-cache', '--verify-batches', '4', '--output', str(dest)]
                print('starting', dest.name, flush=True)
                with dest.with_suffix('.log').open('w') as log:
                    subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT,
                                   timeout=1800, env=os.environ.copy())
                result = json.loads(dest.read_text())
                state['runs'].append({'path': path, 'round': iteration + 1,
                                      'result': result['result'], 'memory': result['memory'],
                                      'verification': result['verification']})
                save()
        counts = {(r['result']['raw_bytes'], r['result']['text_bytes'],
                   r['result']['tokens']) for r in state['runs']}
        if len(counts) != 1:
            raise ValueError('paths processed different byte/token counts')
        state['summary'] = {
            path: {key: statistics.median([r[section][key] for r in state['runs']
                                           if r['path'] == path])
                   for section, key in [('result', 'mb_per_s_raw'),
                                        ('result', 'encode_mb_per_s'),
                                        ('memory', 'peak_rss_mb')]}
            for path in paths}
        state['status'] = 'completed'
    except Exception as exc:
        state['status'] = 'failed'
        state['error'] = str(exc)
        raise
    finally:
        save()


if __name__ == '__main__':
    main()
