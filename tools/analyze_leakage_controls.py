"""Audit raw ranks and calculate frozen seed-level contrasts."""
import csv
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'reports/leakage_controls'


def main():
    provenance = json.loads((BASE/'provenance.json').read_text())
    assert not provenance['quick']
    for name,digest in provenance['sources'].items():
        with ZipFile(ROOT / "reports/historical/leakage_controls_sources.zip") as snapshot:
            assert hashlib.sha256(snapshot.read(name)).hexdigest() == digest
    descriptive, contrasts, positive = [], {}, []
    for seed in range(200,220):
        data = json.loads((BASE/f'{seed}.json').read_text())
        assert data['seed'] == seed and not data['quick']
        assert len(data['rows']) == 54 and len(data['curves']) == 16
        metrics = {}
        for row in data['rows']:
            ranks = np.asarray(row['ranks'])
            assert len(ranks) == (4096 if row['study'].startswith('gaussian') else 100)
            assert np.isfinite(ranks).all() and ((ranks>=0)&(ranks<=255)).all()
            key = tuple(row.get(k,'') for k in ('study','method','tag','augmentation','condition'))
            assert key not in metrics
            success = float((ranks<.5).mean())
            value = float(np.log2(ranks+1).mean())
            metrics[key] = (value,success)
            descriptive.append({'seed':seed, **{k:v for k,v in row.items() if k!='ranks'}, 'success':success,'mean_rank':float(ranks.mean()),'mean_logrank':value})
        positive.append(metrics['gaussian_bits','bayes','','',''][1]-metrics['gaussian_bits','bce','','',''][1])
        for name in ('mlp','cnn','transformer'):
            diff = metrics['sha256',name+'_ce','','aligned','aligned'][0]-metrics['sha256',name+'_bce','','aligned','aligned'][0]
            contrasts.setdefault(name+'_ce_minus_bce',[]).append(diff)
        for tag in ('b0','b1'):
            diff = metrics['domain','template',tag,'','aligned'][0]-metrics['domain','template','b3','','aligned'][0]
            contrasts.setdefault(tag+'_minus_b3',[]).append(diff)
    result = []
    for name,values in contrasts.items():
        pos,neg = sum(v>0 for v in values),sum(v<0 for v in values)
        result.append({'contrast':name,'mean':float(np.mean(values)),'positive':pos,'negative':neg,'p':float(binomtest(pos,pos+neg).pvalue) if pos+neg else 1.})
    previous = 0.
    for i,row in enumerate(sorted(result,key=lambda r:r['p'])):
        previous = max(previous,min(1.,(len(result)-i)*row['p']))
        row['holm'] = previous
    gap = float(np.mean(positive))
    output = {'positive_control_gap':gap,'positive_control_pass':gap<=.05,'contrasts':result}
    (BASE/'contrasts.json').write_text(json.dumps(output,indent=2))
    with (BASE/'descriptive.csv').open('w',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=sorted({k for r in descriptive for k in r}))
        writer.writeheader()
        writer.writerows(descriptive)
    print(json.dumps(output,indent=2))


if __name__ == '__main__':
    main()
