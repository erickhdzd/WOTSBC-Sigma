"""Synthetic SHA-256 profiling with actual Wots derivation address schedules."""
import argparse
import json
import math

import numpy as np
import wotsbc_ai as core


def shifted(x, rng):
    shifts = rng.integers(-2, 3, size=len(x))
    idx = np.arange(x.shape[1])[None, :] - shifts[:, None]
    return np.where((idx >= 0) & (idx < x.shape[1]), np.take_along_axis(x, np.clip(idx, 0, x.shape[1]-1), axis=1), 0)


def traces(rng, mid, device, indices, kind, sigma, secret=None):
    n = len(indices)
    blocks = core.prf_template(np.asarray(indices, dtype=np.uint64))
    blocks[:, 9] = kind
    keys = rng.integers(0, 256, size=(n, 32), dtype=np.uint8) if secret is None else np.broadcast_to(secret, (n, 32))
    full = blocks.copy()
    full[:, 22:54] = keys
    _, tr = core.compress_trace(mid, core.bytes_to_words(full), 64)
    win = tr[:, 4:7, :]
    vals = np.stack([(win >> (8*q)) & 255 for q in range(4)], axis=-1)
    x = (device.leak_byte(vals) + rng.normal(0, sigma, vals.shape)).astype(np.float32).reshape(n, -1)
    z = (tr[:, 5, 1] & 255).astype(np.uint8)
    return x, z, blocks


def run(seed, quick):
    rng = np.random.default_rng(seed)
    nprof, reps, epochs = (1024, 2, 1) if quick else (30000, 100, 12)
    rows = []
    device = core.Device(rng)
    for b, length in ((3, 67), (1, 65), (0, 64)):
        mid = core.prf_midstate(bytes(range(32)), core.tag_of(32, 16, b))
        radix = math.isqrt(length - 1) + 1
        groups = math.ceil(length / radix)
        for kind, max_index in ((3, length), (5, groups)):
            xp, labels, _ = traces(rng, mid, device, rng.integers(0, max_index, nprof), kind, 1.0)
            yp = ((labels[:, None] >> np.arange(8)) & 1).astype(np.float32)
            counts = np.bincount(labels, minlength=256)
            means = np.stack([(np.bincount(labels, weights=c, minlength=256)+float(c.mean()))/(counts+1) for c in xp.T], axis=1)
            variances = np.maximum(np.mean((xp-means[labels])**2, axis=0), 1e-6)
            augmented = shifted(xp, rng)
            models = {name: core.train_torch(name, augmented, yp, epochs, seed) for name in ('mlp', 'cnn', 'transformer')}
            schedules = [('flat', np.arange(length)), ('subseed', np.arange(radix))] if kind == 3 else [('tree_root', np.arange(groups))]
            for policy, indices in schedules:
                for condition in ('aligned', 'jitter'):
                    ranks = {m: [] for m in ('template', *models)}
                    for _ in range(reps):
                        secret = rng.integers(0, 256, 32, dtype=np.uint8)
                        x, _, blocks = traces(rng, mid, device, indices, kind, 1.0, secret)
                        jitter = 2 if condition == 'jitter' else 0
                        if jitter:
                            x = shifted(x, rng)
                        zh = ((core.p_value(mid, blocks, 5)[None, :] + np.arange(256, dtype=np.uint32)[:, None]) & 255).astype(np.uint8)
                        bits = (zh[..., None] >> np.arange(8)) & 1
                        scores = {'template': core.window_template_scores(x, zh, means, variances, jitter)}
                        for name, predict in models.items():
                            probs = np.clip(predict(x), 1e-6, 1-1e-6)
                            scores[name] = (bits*np.log(probs)[None]+(1-bits)*np.log(1-probs)[None]).sum(axis=2)
                        for name, score in scores.items():
                            ranks[name].append(core.rank_of(score.sum(axis=1), int(secret[1])))
                    for name, values in ranks.items():
                        rows.append({'b': b, 'policy': policy, 'condition': condition, 'method': name, 'traces': len(indices), 'ranks': values})
    return {'seed': seed, 'profile': nprof, 'reps': reps, 'epochs': epochs, 'rows': rows}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--quick', action='store_true')
    args = parser.parse_args()
    print(json.dumps(run(args.seed, args.quick)))
