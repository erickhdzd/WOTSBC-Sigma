"""Audit stored robust profiling results and summarize paired seed effects."""
import argparse
import csv
import json
from collections import defaultdict
from itertools import product
from pathlib import Path

import numpy as np
from scipy.stats import t

ROOT = Path(__file__).resolve().parents[1] / 'reports'
METHODS = ('cpa_hw', 'profiled_template', 'sklearn_mlp', 'torch_mlp', 'torch_cnn', 'torch_transformer')

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--extended', action='store_true')
    args = parser.parse_args()
    methods = METHODS + ('hw_likelihood', 'window_template') if args.extended else METHODS
    mode = 'extended' if args.extended else 'robust'
    baseline = 'window_template' if args.extended else 'profiled_template'
    cells = defaultdict(dict)
    for seed in range(42, 47):
        data = json.loads((ROOT / f'ai_profiled_{mode}_{seed}.json').read_text())
        assert (data['seed'], data['profiling_traces'], data['reps'], data['torch']) == (seed, 60000, 100, True)
        expected = {(s, z, n, m) for s in ('matched', 'noise_shift', 'device_shift', 'misaligned') for z in (.5, 1., 2.) for n in (1, 2, 5, 9, 18, 36, 65) for m in methods}
        for row in data['rows']:
            key = tuple(row[k] for k in ('scenario', 'sigma', 'attack_traces', 'method'))
            assert key in expected
            expected.remove(key)
            r = np.asarray(row['ranks'])
            assert r.shape == (100,) and np.all((r >= 0) & (r <= 255))
            metrics = np.array([np.mean(r < .5), np.mean(r), np.mean(np.log2(r + 1))])
            assert np.allclose(metrics, [row['success_rank0'], row['mean_rank'], row['guessing_entropy_bits']])
            assert np.isclose(np.median(r), row['median_rank'])
            assert row['target_sigma'] == key[1] * (2 if key[0] == 'noise_shift' else 1)
            cells[key][seed] = metrics
        assert not expected
    contrasts = []
    for key, values in sorted(cells.items()):
        if key[3] == baseline:
            continue
        d = np.array([values[s][2] - cells[(*key[:3], baseline)][s][2] for s in range(42, 47)])
        sd = float(d.std(ddof=1))
        mean = float(d.mean())
        # Exact paired sign-flip test; exchangeability under the null is assumed.
        null = np.asarray(list(product((-1, 1), repeat=len(d)))) @ d / len(d)
        pvalue = float(np.mean(np.abs(null) >= abs(mean) - 1e-12))
        contrasts.append((key, mean, sd, pvalue))
    order = sorted(range(len(contrasts)), key=lambda k: contrasts[k][3])
    adjusted = {}
    running = 0.0
    for j, i in enumerate(order):
        running = max(running, min(1.0, (len(order) - j) * contrasts[i][3]))
        adjusted[i] = running
    with (ROOT / f'ai_{mode}_contrasts.csv').open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['scenario', 'sigma', 'traces', 'method', 'baseline', 'mean_log_rank_delta', 'paired_dz', 'p_exact', 'p_holm'])
        for i, (key, mean, sd, pvalue) in enumerate(contrasts):
            w.writerow([*key, baseline, mean, mean / sd if sd else '', pvalue, adjusted[i]])
    with (ROOT / f'ai_{mode}_analysis.csv').open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['scenario','sigma','traces','method','success','mean_rank','mean_log_rank','log_rank_delta_vs_' + baseline,'ci95_low','ci95_high'])
        for key, values in sorted(cells.items()):
            a = np.array([values[s] for s in range(42, 47)])
            b = np.array([cells[(*key[:3], baseline)][s] for s in range(42, 47)])
            d = a[:, 2] - b[:, 2]
            h = t.ppf(.975, 4) * d.std(ddof=1) / np.sqrt(5)
            w.writerow([*key, *a.mean(axis=0), d.mean(), d.mean()-h, d.mean()+h])
    print(f'PASS: {len(cells) * 5} rows; {len(cells) * 500} ranks; {len(cells)} summary cells')

if __name__ == '__main__':
    main()
