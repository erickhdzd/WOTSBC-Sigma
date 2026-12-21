"""Independent audit and descriptive summaries of the frozen campaign."""
import csv
import hashlib
import json
import math
import random
from collections import defaultdict
from itertools import product
from pathlib import Path
from zipfile import ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'reports/campaign20'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write_csv(name, rows):
    with (BASE / name).open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    ai = defaultdict(list)
    ledger = {}
    for mode in ('ai', 'ledger'):
        provenance = read(BASE / mode / 'provenance.json')
        assert not provenance['quick']
        with ZipFile(ROOT / 'reports/historical/campaign20_sources.zip') as snapshot:
            for name, digest in provenance['sources'].items():
                assert hashlib.sha256(snapshot.read(name)).hexdigest() == digest, name
    for seed in range(100, 120):
        report = read(BASE / 'ai' / f'{seed}.json')
        assert (report['seed'], report['profile'], report['reps'], report['epochs']) == (seed, 30000, 100, 12)
        seen = set()
        for row in report['rows']:
            key = tuple(row[k] for k in ('b', 'policy', 'condition', 'method'))
            assert key not in seen
            seen.add(key)
            length = {3: 67, 1: 65, 0: 64}[row['b']]
            radix = math.isqrt(length - 1) + 1
            assert row['traces'] == {'flat': length, 'subseed': radix, 'tree_root': math.ceil(length / radix)}[row['policy']]
            ranks = np.asarray(row['ranks'], dtype=float)
            assert ranks.shape == (100,) and np.all(np.isfinite(ranks)) and np.all((ranks >= 0) & (ranks <= 255))
            ai[key].append((float(np.log2(ranks + 1).mean()), float((ranks < .5).mean()), float(ranks.mean())))
        assert seen == set(product((3, 1, 0), ('flat', 'subseed', 'tree_root'), ('aligned', 'jitter'), ('template', 'mlp', 'cnn', 'transformer')))
    rows = []
    for key, values in sorted(ai.items()):
        x = np.asarray(values)
        rows.append(dict(zip(('b', 'policy', 'condition', 'method'), key)) | {'logrank': x[:, 0].mean(), 'success': x[:, 1].mean(), 'mean_rank': x[:, 2].mean(), 'seed_sd_logrank': x[:, 0].std(ddof=1)})
    write_csv('ai_descriptive.csv', rows)
    totals = defaultdict(int)
    for seed in range(100, 105):
        grid = list(product((16, 256), (0, 1, 2), (4, 16, 32), (0, 25, 50), (0, 1)))
        random.Random(seed).shuffle(grid)
        for order, key in enumerate(grid):
            w, b, nodes, invalid, instrument = key
            d = read(BASE / 'ledger' / ('_'.join(map(str, (seed, f'{order:03}', *key))) + '.json'))
            assert (d['seed'], d['nodes'], d['invalid_percent'], int(d['instrumented'])) == (seed, nodes, invalid, instrument)
            assert d['wallets'] == 32 and d['blocks'] == 100 and d['txs'] == 3200
            assert d['consistent'] and d['supply_conserved'] and d['other_rejections'] == 0
            assert d['invalid_offered'] == 3200 * invalid // (100-invalid) == d['bad_signature_rejections']
            assert d['invalid_admissions'] == nodes * d['invalid_offered']
            samples = np.asarray(d['round_samples_ms'])
            assert samples.shape == (100,) and np.all(np.isfinite(samples)) and np.all(samples > 0)
            for q in (50, 95, 99):
                assert abs(np.quantile(samples, q/100, method='inverted_cdf') - d[f'round_p{q}_ms']) < .00001
            assert abs(d['tx_per_s_end_to_end'] - 3200/d['seconds']) < .001
            if instrument:
                assert d['verify_calls'] == (nodes + 1) * 3200 + d['invalid_offered']
                assert 0 < d['verify_ms'] <= d['step_ms']
                if b != 2:
                    assert d['verify_chain_steps'] == d['verify_calls'] * {(16, 0): 480, (16, 1): 487, (256, 0): 4080, (256, 1): 4207}[w,b]
            else:
                assert d['verify_calls'] == d['verify_chain_steps'] == 0
            ledger[seed, *key] = d
            for field in ('txs', 'blocks', 'invalid_offered', 'invalid_admissions', 'verify_calls', 'verify_chain_steps'):
                totals[field] += d[field]
    rows = []
    for w,b,n,i in product((16,256),(0,1),(4,16,32),(0,25,50)):
        row: dict[str, int | float] = {'w': w, 'b': b, 'nodes': n, 'invalid': i}
        for field, mode in [('tx_per_s_end_to_end',0),('round_p99_ms',0),('verify_ms',1),('sign_ms',1),('step_ms',1),('verify_chain_steps',1),('admission_ms',1),('serialize_ms',1),('confirm_ms',1)]:
            ratios = [ledger[s,w,b,n,i,mode][field]/ledger[s,w,2,n,i,mode][field] for s in range(100,105)]
            row[field+'_ratio'] = float(np.exp(np.log(ratios).mean()))
        rows.append(row)
    write_csv('ledger_descriptive.csv', rows)
    print(json.dumps({'ai_cells':len(ai),'ranks':144000,'ledger_runs':len(ledger),**totals},indent=2))


if __name__ == '__main__':
    main()
