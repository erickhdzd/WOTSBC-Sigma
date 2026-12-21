"""Gaussian positive controls and paired SHA-256 objective/domain diagnostics."""
import argparse
import hashlib
import json
from pathlib import Path
from typing import Literal

import numpy as np
import torch
import wotsbc_ai as core
from confirmatory import shifted, traces
from final_controls import rng, template
from scipy.special import logsumexp


def train(name, objective: Literal["bce", "ce"], x, y, xv, yv, seed, epochs):
    torch.manual_seed(seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    mu, sd = x.mean(0), x.std(0) + 1e-6
    def features(a):
        return torch.as_tensor((a-mu)/sd, dtype=torch.float32, device=device)
    def labels(a):
        if objective == 'ce':
            return torch.as_tensor(a.astype(np.int64), device=device)
        return torch.as_tensor((a[:, None] >> np.arange(8)) & 1, dtype=torch.float32, device=device)
    tx, ty, vx, vy = features(x), labels(y), features(xv), labels(yv)
    model = core.build_torch_model(name, x.shape[1], 256 if objective == 'ce' else 8).to(device)
    loss = torch.nn.CrossEntropyLoss() if objective == 'ce' else torch.nn.BCEWithLogitsLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.0001)
    best, stale, state, history = float('inf'), 0, None, []
    from checkpointing import Checkpoint
    checkpoint = Checkpoint(name, model, opt)
    saved = checkpoint.state
    if saved:
        best, stale, state, history = saved["best"], saved["stale"], saved["best_state"], saved["history"]
    for epoch in range(saved.get("epoch", 0), epochs) if stale < 5 else ():
        model.train()
        total = 0.0
        for idx in torch.randperm(len(tx), device=device).split(512):
            opt.zero_grad(set_to_none=True)
            value = loss(model(tx[idx]), ty[idx])
            value.backward()
            opt.step()
            total += value.item()*len(idx)
        model.eval()
        with torch.no_grad():
            val = sum(loss(model(a), b).item()*len(a) for a,b in zip(vx.split(512), vy.split(512), strict=True))/len(vx)
        history.append({'epoch': epoch+1, 'train': total/len(tx), 'validation': val})
        if val < best:
            best, stale = val, 0
            state = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        else:
            stale += 1
        checkpoint.save(epoch + 1, best=best, stale=stale, best_state=state, history=history)
        if stale >= 5:
            break
    if state is None:
        raise RuntimeError('No finite validation checkpoint')
    model.load_state_dict(state)
    model.eval()
    def predict(a):
        with torch.no_grad():
            logits = torch.cat([model(t).cpu() for t in features(a).split(512)]).numpy().astype(np.float64)
        if objective == 'ce':
            return logits-logsumexp(logits, axis=1, keepdims=True)
        bits = (np.arange(256)[:,None] >> np.arange(8)) & 1
        scores = logits @ bits.T - np.logaddexp(0, logits).sum(1, keepdims=True)
        return scores
    return predict, history


def ranks_from_scores(scores, hypotheses, secret):
    return core.rank_of(scores[np.arange(len(hypotheses.T))[None,:], hypotheses].sum(1), secret)


def run(seed, quick):
    n, nv, reps, epochs = (512, 128, 3, 2) if quick else (60000, 6000, 100, 40)
    rows, curves = [], []
    def record(study_name, method_name, ranks, **extra):
        rows.append({'study':study_name, 'method':method_name, 'ranks':ranks, **extra})
    # Uniform labels: posterior scores equal likelihood scores up to a common constant.
    bits = (np.arange(256)[:,None] >> np.arange(8)) & 1
    for study, means in [('gaussian_bits', 2*bits-1), ('gaussian_classes', rng(seed, 10).normal(0, 1, (256, 16)))]:
        def sample(stream, count, class_centers=means):
            gen = rng(seed, stream)
            sample_labels = gen.integers(0, 256, count)
            noise = gen.normal(0, 1, (count, class_centers.shape[1]))
            return (class_centers[sample_labels] + noise).astype(np.float32), sample_labels
        x,y = sample(11,n)
        xv,yv = sample(12,nv)
        xt,yt = sample(13, 256 if quick else 4096)
        fitted,var = template(x,y)
        for method, centers, variance in [('bayes',means,1.), ('template',fitted,var)]:
            scores = -.5*((xt[:,None,:]-centers[None,:,:])**2/variance).sum(2)
            record(study,method,[core.rank_of(s,int(t)) for s,t in zip(scores,yt,strict=True)])
        for objective in ('bce','ce'):
            predict,history = train('mlp',objective,x,y,xv,yv,seed,epochs)
            record(study,objective,[core.rank_of(s,int(t)) for s,t in zip(predict(xt),yt,strict=True)])
            curves.append({'study':study,'method':objective,'history':history})
    device = core.Device(rng(seed,20))
    indices = np.arange(65)
    tags = [(f'b{b}',core.tag_of(32,16,b)) for b in (3,1,0)]
    tags.extend((f'alt{i}',hashlib.sha256(f'WOTSBC-control-tag-{i}'.encode()).digest()[:8]) for i in range(8))
    for tag_name, tag in tags:
        mid = core.prf_midstate(bytes(range(32)),tag)
        x,y,_ = traces(rng(seed,21),mid,device,rng(seed,22).integers(0,65,n),3,1.)
        xv,yv,_ = traces(rng(seed,23),mid,device,rng(seed,24).integers(0,65,nv),3,1.)
        fitted,var = template(x,y)
        attacks = []
        for rep in range(reps):
            secret = rng(seed,1000+rep).integers(0,256,32,dtype=np.uint8)
            a,z,blocks = traces(rng(seed,2000+rep),mid,device,indices,3,1.,secret)
            hypotheses = ((core.p_value(mid,blocks,5)[None,:]+np.arange(256,dtype=np.uint32)[:,None])&255).astype(np.uint8)
            if not np.array_equal(z,hypotheses[int(secret[1])]):
                raise RuntimeError('Hypothesis identity failed')
            attacks.append((a,shifted(a,rng(seed,3000+rep)),hypotheses,int(secret[1])))
        for j,condition in enumerate(('aligned','jitter')):
            record('domain','template',[core.rank_of(core.window_template_scores(a[j],a[2],fitted,var,2*j).sum(1),a[3]) for a in attacks],tag=tag_name,condition=condition)
        if tag_name != 'b1':
            continue
        for name in ('mlp','cnn','transformer'):
            for objective in ('bce','ce'):
                for aug in ('aligned','jitter'):
                    xx,vv = (x,xv) if aug == 'aligned' else (shifted(x,rng(seed,25)),shifted(xv,rng(seed,26)))
                    predict,history = train(name,objective,xx,y,vv,yv,seed,epochs)
                    method = f'{name}_{objective}'
                    curves.append({'study':'sha256','method':method,'augmentation':aug,'history':history})
                    for j,condition in enumerate(('aligned','jitter')):
                        record('sha256',method,[ranks_from_scores(predict(a[j]),a[2],a[3]) for a in attacks],augmentation=aug,condition=condition)
    return {'seed':seed,'quick':quick,'rows':rows,'curves':curves}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed',type=int,required=True)
    parser.add_argument('--quick',action='store_true')
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    data = run(args.seed,args.quick)
    temp = args.output.with_suffix('.tmp')
    temp.write_text(json.dumps(data,allow_nan=False),encoding='utf-8')
    temp.replace(args.output)
