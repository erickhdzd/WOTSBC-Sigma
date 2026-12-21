"""Shared output isolation and explicit device selection for new campaigns."""
import json
import os
from pathlib import Path
from typing import Literal

ROOT = Path(__file__).resolve().parents[1]


def output_path(parser, args, name):
    base = (args.output_dir or ROOT.parent / 'wotsbc_reproduction').resolve()
    out = base / ('quick' if args.quick else 'full') / name
    if out.resolve().is_relative_to(ROOT):
        parser.error('Reproduction outputs must be outside the canonical project')
    out.mkdir(parents=True, exist_ok=True)
    return out


def device_info(request: Literal["auto", "cpu", "cuda"]):
    if request == 'cpu':
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
    import torch
    available = torch.cuda.is_available()
    if request == 'cuda' and not available:
        raise RuntimeError('CUDA requested but unavailable')
    return {'request': request, 'device': torch.cuda.get_device_name(0) if available else 'cpu',
            'cuda': torch.version.cuda, 'torch': str(torch.__version__)}


def provenance_check(path, provenance):
    if path.exists():
        old = json.loads(path.read_text(encoding='utf-8'))
        if old != provenance:
            differences = sorted(k for k in old.keys() | provenance.keys() if old.get(k) != provenance.get(k))
            raise RuntimeError(f'Provenance differs: {differences}; choose a new --output-dir')
    elif any(path.parent.iterdir()):
        raise RuntimeError('Nonempty output without provenance; choose a new --output-dir')
    else:
        temp = path.with_suffix('.tmp')
        temp.write_text(json.dumps(provenance, indent=2), encoding='utf-8')
        temp.replace(path)


def child_env(out, seed):
    return {**os.environ, 'WOTSBC_CHECKPOINT_DIR': str(out / 'checkpoints' / str(seed))}
