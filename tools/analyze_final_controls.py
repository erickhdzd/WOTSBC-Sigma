"""Analyze six frozen paired contrasts; seed is the inference unit."""
import csv
import hashlib
import json
import math
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'reports/final_controls'


def main():
    provenance = json.loads((BASE / 'provenance.json').read_text(encoding='utf-8'))
    assert not provenance['quick']
    for name, digest in provenance['sources'].items():
        with ZipFile(ROOT / "reports/historical/final_controls_sources.zip") as snapshot:
            assert hashlib.sha256(snapshot.read(name)).hexdigest() == digest
    contrasts = [[] for _ in range(6)]
    descriptive = []
    for seed in range(100, 120):
        data = json.loads((BASE / f'{seed}.json').read_text(encoding='utf-8'))
        assert data['seed'] == seed and not data['quick'] and len(data['curves']) == 12
        rows = data['rows']
        assert len(rows) == 46
        def metric(rows_=rows, **kwargs):
            matches = [r for r in rows_ if all(r.get(k) == v for k, v in kwargs.items())]
            assert len(matches) == 1
            return float(np.log2(np.asarray(matches[0]['ranks']) + 1).mean())
        def context(b, budget):
            return metric(study='context', b=b, budget=budget, condition='aligned')
        def training(size, augmentation, method):
            return metric(study='training', size=size, augmentation=augmentation, method=method, condition='jitter')
        values = (context(1,65)-context(3,65), context(0,65)-context(3,65), context(1,67)-context(1,64), training(60000,'jitter','transformer')-training(60000,'aligned','transformer'), training(60000,'jitter','transformer')-training(30000,'jitter','transformer'), training(60000,'jitter','transformer')-training(60000,'none','template'))
        for bucket, value in zip(contrasts, values, strict=True):
            bucket.append(value)
        for row in rows:
            ranks = np.asarray(row['ranks'])
            assert len(ranks) == 100 and np.isfinite(ranks).all() and ((ranks >= 0) & (ranks <= 255)).all()
            descriptive.append(dict(seed=seed, **{k: v for k,v in row.items() if k != 'ranks'}, success=float((ranks < .5).mean()), mean_rank=float(ranks.mean()), mean_logrank=float(np.log2(ranks+1).mean())))
    result = []
    for i, values in enumerate(contrasts):
        pos, neg = sum(v>0 for v in values), sum(v<0 for v in values)
        p = float(binomtest(pos,pos+neg).pvalue) if pos+neg else 1.0
        result.append({'contrast': i + 1, 'mean': math.fsum(values) / 20, 'positive': pos, 'negative': neg, 'p': p})
    previous = 0.0
    for j, row in enumerate(sorted(result,key=lambda r:r['p'])):
        previous = max(previous,min(1.0,(6-j)*row['p']))
        row['holm'] = previous
    (BASE/'contrasts.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    with (BASE/'descriptive.csv').open('w',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=sorted({k for r in descriptive for k in r}))
        writer.writeheader()
        writer.writerows(descriptive)
    print(json.dumps(result,indent=2))


if __name__ == '__main__':
    main()
