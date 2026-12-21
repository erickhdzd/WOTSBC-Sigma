"""Paired synthetic controls for profiling size, augmentation and parameter context."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import wotsbc_ai as core
from confirmatory import shifted, traces


def rng(seed, stream):
    return np.random.default_rng(np.random.SeedSequence([seed, stream]))


def template(x, labels):
    counts = np.bincount(labels, minlength=256)
    means = np.stack([(np.bincount(labels, weights=c, minlength=256) + float(c.mean())) / (counts + 1) for c in x.T], axis=1)
    return means, np.maximum(np.mean((x - means[labels]) ** 2, axis=0), 1e-6)


def train(name, x, labels, xv, lv, seed, epochs):
    torch.manual_seed(seed)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    mu, sd = x.mean(0), x.std(0) + 1e-6
    def tensor(a):
        return torch.as_tensor((a - mu) / sd, dtype=torch.float32, device=dev)
    def targets(a):
        return torch.as_tensor((a[:, None] >> np.arange(8)) & 1, dtype=torch.float32, device=dev)
    tx, ty, vx, vy = tensor(x), targets(labels), tensor(xv), targets(lv)
    model = core.build_torch_model(name, x.shape[1], 8).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.0001)
    loss = torch.nn.BCEWithLogitsLoss()
    best, state, stale, history = float('inf'), {}, 0, []
    from checkpointing import Checkpoint
    checkpoint = Checkpoint(name, model, opt)
    saved = checkpoint.state
    if saved:
        best, stale, state, history = saved["best"], saved["stale"], saved["best_state"], saved["history"]
    for epoch in range(saved.get("epoch", 0), epochs) if stale < 5 else ():
        model.train()
        total = 0.0
        for idx in torch.randperm(len(tx), device=dev).split(512):
            opt.zero_grad(set_to_none=True)
            value = loss(model(tx[idx]), ty[idx])
            value.backward()
            opt.step()
            total += value.item() * len(idx)
        model.eval()
        with torch.no_grad():
            val = sum(loss(model(a), b).item() * len(a) for a, b in zip(vx.split(512), vy.split(512), strict=True)) / len(vx)
        history.append({'epoch': epoch + 1, 'train': total / len(tx), 'validation': val})
        if val < best:
            best, stale = val, 0
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
        checkpoint.save(epoch + 1, best=best, stale=stale, best_state=state, history=history)
        if stale >= 5:
            break
    model.load_state_dict(state)
    model.eval()
    def predict(a):
        with torch.no_grad():
            return torch.sigmoid(model(tensor(a))).cpu().numpy()
    return predict, history


def run(seed, quick):
    sizes = (256, 512) if quick else (30000, 60000)
    reps, epochs, nval = (2, 1, 128) if quick else (100, 40, 6000)
    device = core.Device(rng(seed, 0))
    rows, curves = [], []
    indices = np.arange(67)
    profile_indices = rng(seed, 1).integers(0, 67, sizes[-1])
    val_indices = rng(seed, 2).integers(0, 67, nval)
    for b in (3, 1, 0):
        mid = core.prf_midstate(bytes(range(32)), core.tag_of(32, 16, b))
        xp, labels, _ = traces(rng(seed, 3), mid, device, profile_indices, 3, 1.0)
        xv, lv, _ = traces(rng(seed, 4), mid, device, val_indices, 3, 1.0)
        attacks = []
        for rep in range(reps):
            secret = rng(seed, 1000 + rep).integers(0, 256, 32, dtype=np.uint8)
            x, _, blocks = traces(rng(seed, 2000 + rep), mid, device, indices, 3, 1.0, secret)
            zh = ((core.p_value(mid, blocks, 5)[None, :] + np.arange(256, dtype=np.uint32)[:, None]) & 255).astype(np.uint8)
            attacks.append((x, shifted(x, rng(seed, 3000 + rep)), zh, int(secret[1])))
        means, var = template(xp[:sizes[0]], labels[:sizes[0]])
        for budget in (64, 65, 67):
            for condition in ('aligned', 'jitter'):
                j = 0 if condition == 'aligned' else 1
                ranks = [core.rank_of(core.window_template_scores(a[j][:budget], a[2][:, :budget], means, var, 2*j).sum(1), a[3]) for a in attacks]
                rows.append({'study': 'context', 'b': b, 'budget': budget, 'condition': condition, 'method': 'template', 'ranks': ranks})
        if b != 1:
            continue
        for size in sizes:
            means, var = template(xp[:size], labels[:size])
            for condition in ('aligned', 'jitter'):
                j = int(condition == 'jitter')
                ranks = [core.rank_of(core.window_template_scores(a[j][:65], a[2][:, :65], means, var, 2*j).sum(1), a[3]) for a in attacks]
                rows.append({'study': 'training', 'size': size, 'augmentation': 'none', 'condition': condition, 'method': 'template', 'ranks': ranks})
            for aug in ('aligned', 'jitter'):
                xx = xp[:size] if aug == 'aligned' else shifted(xp, rng(seed, 5))[:size]
                vv = xv if aug == 'aligned' else shifted(xv, rng(seed, 6))
                for name in ('mlp', 'cnn', 'transformer'):
                    predict, history = train(name, xx, labels[:size], vv, lv, seed, epochs)
                    curves.append({'size': size, 'augmentation': aug, 'method': name, 'history': history})
                    for condition in ('aligned', 'jitter'):
                        j = int(condition == 'jitter')
                        ranks = []
                        for a in attacks:
                            p = np.clip(predict(a[j][:65]), 1e-6, 1-1e-6)
                            bits = (a[2][:, :65, None] >> np.arange(8)) & 1
                            scores = (bits*np.log(p)[None] + (1-bits)*np.log1p(-p)[None]).sum((1, 2))
                            ranks.append(core.rank_of(scores, a[3]))
                        rows.append({'study': 'training', 'size': size, 'augmentation': aug, 'condition': condition, 'method': name, 'ranks': ranks})
    return {'seed': seed, 'quick': quick, 'rows': rows, 'curves': curves}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--quick', action='store_true')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    data = run(args.seed, args.quick)
    temp = args.output.with_suffix('.tmp')
    temp.write_text(json.dumps(data, indent=2), encoding='utf-8')
    temp.replace(args.output)
