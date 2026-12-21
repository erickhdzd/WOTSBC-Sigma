"""Primary paired contrasts only; seed is the unit of inference."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1] / 'reports/campaign20'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['ai', 'ledger'])
    args = parser.parse_args()
    folder = ROOT / args.mode
    contrasts = {}
    for seed in range(100, 120 if args.mode == 'ai' else 105):
        if args.mode == 'ai':
            report = json.loads((folder / f'{seed}.json').read_text())
            assert report['seed'] == seed and report['reps'] == 100
            cells = {}
            for row in report['rows']:
                ranks = np.asarray(row['ranks'])
                assert ranks.shape == (100,) and np.all((ranks >= 0) & (ranks <= 255))
                key = tuple(row[k] for k in ('b', 'policy', 'condition', 'method'))
                assert key not in cells
                cells[key] = float(np.log2(ranks+1).mean())
            assert len(cells) == 72
            diffs = {'tree_vs_flat_b1': cells[1,'subseed','aligned','template']-cells[1,'flat','aligned','template'],
                     'band_vs_plain_flat': cells[1,'flat','aligned','template']-cells[3,'flat','aligned','template'],
                     'transformer_vs_template_jitter': cells[1,'flat','jitter','transformer']-cells[1,'flat','jitter','template']}
        else:
            cells = {}
            for path in folder.glob(f'{seed}_*.json'):
                _, _, w, b, nodes, invalid, instrument = path.stem.split('_')
                key = tuple(map(int, (w,b,nodes,invalid,instrument)))
                report = json.loads(path.read_text())
                assert report['seed'] == seed and report['consistent'] and report['supply_conserved']
                assert report['blocks'] == 100 and len(report['round_samples_ms']) == 100
                assert report['bad_signature_rejections'] == report['invalid_offered']
                assert key not in cells
                cells[key] = report
            assert len(cells) == 108
            diffs = {}
            for w in (16,256):
                for metric in ('tx_per_s_end_to_end','round_p99_ms'):
                    diffs[f'w{w}_b1_vs_plain_{metric}'] = float(np.mean([np.log(cells[w,1,n,i,0][metric]/cells[w,2,n,i,0][metric]) for n in (4,16,32) for i in (0,25,50)]))
        for key, value in diffs.items():
            contrasts.setdefault(key, []).append(value)
    results = []
    for key, values in contrasts.items():
        x = np.asarray(values)
        nonzero = x[x != 0]
        p = binomtest(int((nonzero > 0).sum()), len(nonzero)).pvalue if len(nonzero) else 1.0
        results.append({'contrast':key,'mean':float(x.mean()),'median':float(np.median(x)),'positive':int((x>0).sum()),'p':p,'seed_deltas':values})
    running = 0.0
    for i, row in enumerate(sorted(results,key=lambda r:r['p'])):
        running = max(running,min(1.0,(len(results)-i)*row['p']))
        row['holm'] = running
    (folder/'primary_analysis.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
    print(json.dumps(results,indent=2))


if __name__ == '__main__':
    main()
