"""Audit external signature measurements and summarize independent run quantiles."""
import csv
import json
from pathlib import Path

import numpy as np

REPORTS = Path(__file__).resolve().parents[1] / 'reports'
SIZES = {'ED25519': 64, 'ML-DSA-44': 2420, 'ML-DSA-87': 4627,
         'SLH-DSA-SHA2-128f': 17088, 'SLH-DSA-SHA2-256f': 49856}
OPERATIONS = ('keygen', 'sign', 'verify')


def main():
    records = []
    versions = set()
    for seed in range(42, 47):
        data = json.loads((REPORTS / f'external_{seed}.json').read_text(encoding='utf-8'))
        assert data['order_seed'] == seed and data['reps'] == 1000
        versions.add(data['openssl'])
        assert len(data['rows']) == len(SIZES)
        assert {row['algorithm'] for row in data['rows']} == set(SIZES)
        for row in data['rows']:
            name = row['algorithm']
            assert row['ok'] and row['sig_bytes'] == SIZES[name]
            for operation in OPERATIONS:
                samples = np.asarray(row[f'{operation}_samples_ms'], dtype=np.float64)
                assert samples.shape == (1000,) and np.isfinite(samples).all() and (samples >= 0).all()
                quantiles = np.quantile(samples, [.5, .95, .99], method='inverted_cdf')
                records.append((seed, name, SIZES[name], operation, *quantiles))
    assert len(versions) == 1
    with (REPORTS / 'external_analysis.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['seed', 'algorithm', 'sig_bytes', 'operation', 'p50_ms', 'p95_ms', 'p99_ms'])
        writer.writerows(records)
    print(f'PASS: {len(records)} operation blocks; 75000 raw samples')


if __name__ == '__main__':
    main()
