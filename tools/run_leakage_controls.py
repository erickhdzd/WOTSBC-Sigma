"""Run resumable final controls with immutable source provenance."""
import argparse
import hashlib
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
from reproduction import child_env, device_info, output_path, provenance_check

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--quick', action='store_true')
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    args = parser.parse_args()
    runtime = device_info(args.device)
    import torch
    out = output_path(parser, args, 'leakage_controls')
    files = ('ai/leakage_controls.py', 'ai/confirmatory.py', 'ai/wotsbc_ai.py', 'tools/run_leakage_controls.py', 'tools/analyze_leakage_controls.py', 'LEAKAGE_CONTROLS_PROTOCOL.md', 'ai/final_controls.py')
    files += ('tools/reproduction.py', 'ai/checkpointing.py')
    provenance = {'sources': {f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in files}, 'python': sys.version, 'platform': platform.platform(), 'numpy': np.__version__, 'torch': str(torch.__version__), 'device': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu', 'quick': args.quick, 'runtime': runtime}
    path = out / 'provenance.json'
    provenance_check(path, provenance)
    for seed in ([999] if args.quick else range(200, 220)):
        target = out / f'{seed}.json'
        if not target.exists():
            subprocess.run([sys.executable, str(ROOT / 'ai/leakage_controls.py'), '--seed', str(seed), '--output', str(target), *(['--quick'] if args.quick else [])], check=True, env=child_env(out, seed))
        print(f'Completed {seed}', flush=True)


if __name__ == '__main__':
    main()
