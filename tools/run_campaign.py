"""Run immutable, resumable confirmatory campaigns; never overwrite historical data."""
import argparse
import hashlib
import json
import platform
import random
import subprocess
import sys
from itertools import product
from pathlib import Path

from reproduction import child_env, device_info, output_path, provenance_check

ROOT = Path(__file__).resolve().parents[1]
SEEDS = range(100, 120)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['ledger', 'ai'])
    parser.add_argument('--quick', action='store_true')
    parser.add_argument('--cli', type=Path, default=ROOT / 'build/wotsbc_cli')
    parser.add_argument(
        '--output-dir',
        type=Path,
        default=None,
        help='Alternative campaign output directory',
    )
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    args = parser.parse_args()
    if args.mode == 'ledger' and args.device == 'cuda':
        parser.error('Ledger uses CPU only')

    out = output_path(parser, args, 'campaign_' + args.mode)
    sources = ['ai/wotsbc_ai.py', 'ai/confirmatory.py', 'tools/run_campaign.py', 'tools/analyze_campaign.py', 'src/wotsbc_cli.cpp', 'include/wotsbc.hpp', 'CAMPAIGN_PROTOCOL.md', 'tools/reproduction.py', 'ai/checkpointing.py']
    provenance = {'sources': {s: digest(ROOT / s) for s in sources}, 'python': sys.version, 'platform': platform.platform(), 'quick': args.quick}
    if args.mode == 'ledger':
        provenance['binary'] = digest(args.cli)
    else:
        provenance['runtime'] = device_info(args.device)
        import numpy
        import scipy
        import torch
        provenance['versions'] = [numpy.__version__, scipy.__version__, torch.__version__]
        provenance['device'] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'
    manifest = out / 'provenance.json'
    provenance_check(manifest, provenance)
    for seed in ([999] if args.quick else (SEEDS if args.mode == 'ai' else range(100, 105))):
        if args.mode == 'ai':
            jobs = [(f'{seed}.json', [sys.executable, str(ROOT / 'ai/confirmatory.py'), '--seed', str(seed)] + (['--quick'] if args.quick else []))]
        else:
            grid = list(product((16, 256), (0, 1, 2), (4, 16, 32), (0, 25, 50), (0, 1)))
            if args.quick:
                grid = [(16, 1, 4, 25, 0), (16, 1, 4, 25, 1)]
            random.Random(seed).shuffle(grid)
            jobs = []
            for order, (w, b, nodes, invalid, instrument) in enumerate(grid):
                name = f'{seed}_{order:03}_{w}_{b}_{nodes}_{invalid}_{instrument}.json'
                cmd = [str(args.cli.resolve()), 'ledger-sim', '--w', str(w), '--nodes', str(nodes), '--wallets', '32', '--rounds', '2' if args.quick else '100', '--invalid-percent', str(invalid), '--instrument', str(instrument), '--seed', str(seed)]
                cmd += ['--plain'] if b == 2 else ['--b', str(b)]
                jobs.append((name, cmd))
        for name, cmd in jobs:
            path = out / name
            if path.exists():
                continue
            result = subprocess.run(cmd, cwd=ROOT, stdout=subprocess.PIPE, text=True, check=True, env=child_env(out, seed))
            data = json.loads(result.stdout)
            data['command'] = cmd
            temp = path.with_suffix('.tmp')
            temp.write_text(json.dumps(data, indent=2), encoding='utf-8')
            temp.replace(path)
            print(f'Completed {args.mode}/{name}', flush=True)


if __name__ == '__main__':
    main()
