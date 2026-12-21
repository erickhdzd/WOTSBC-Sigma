"""Finite-domain encoder checks and scoped analytical Pareto comparison."""
import csv
from collections import Counter
from fractions import Fraction
from functools import partial
from itertools import combinations
from pathlib import Path

from reference_layers import table, top_rank, unrank

ROOT = Path(__file__).resolve().parents[1]


def rounded_tsl(w: int, v: int, d: int, x: int) -> tuple[int, ...]:
    rows = table(w, v)
    if not 0 <= x < w**v:
        raise ValueError('input outside domain')
    return unrank(rows, w, d, x * rows[-1][d] // w**v)


def rounded_tl1c(w: int, v: int, cutoff: int, x: int) -> tuple[int, ...]:
    rows = table(w, v)
    if not 0 <= x < w**v:
        raise ValueError('input outside domain')
    size = sum(rows[-1][:cutoff + 1])
    return top_rank(rows, w, cutoff, x * size // w**v)


def weighted_rank(w: int, v: int, weights: tuple[Fraction, ...], x: int) -> tuple[int, ...]:
    """TLFC mapping for a supplied normalized per-vertex density, not optimizer."""
    rows = table(w, v)
    if len(weights) != len(rows[-1]) or any(p < 0 for p in weights):
        raise ValueError('invalid density')
    if sum(p * c for p, c in zip(weights, rows[-1], strict=True)) != 1:
        raise ValueError('density must sum to one over vertices')
    domain = w**v
    if not 0 <= x < domain:
        raise ValueError('input outside domain')
    offset = Fraction(0)
    for d, p in enumerate(weights):
        end = offset + p * rows[-1][d]
        if Fraction(x, domain) < end:
            rank = (Fraction(x, domain) - offset) // p
            vertex = unrank(rows, w, d, rank)
            digits = []
            remaining = d
            for _ in range(len_base(w, max(i for i, q in enumerate(weights) if q))):
                digits.append(remaining % w)
                remaining //= w
            return vertex + tuple(reversed(digits))
        offset = end
    raise AssertionError('unreachable')


def len_base(w: int, maximum: int) -> int:
    length = 0
    while maximum:
        length += 1
        maximum //= w
    return length


def check() -> None:
    cases = 0
    for w in range(2, 5):
        for v in range(1, 4):
            rows = table(w, v)
            domain = w**v
            for d, size in enumerate(rows[-1]):
                for enc, support in ((partial(rounded_tsl, w, v, d), size),
                                     (partial(rounded_tl1c, w, v, d), sum(rows[-1][:d + 1]))):
                    counts = Counter(enc(x) for x in range(domain))
                    assert len(counts) == support
                    assert max(counts.values()) - min(counts.values()) <= 1
                    assert len({sum(z) for z in counts}) == 1
                    cases += domain
            # A deliberately nonuniform density; not the paper's optimizer.
            raw = tuple(Fraction(1, d + 1) for d in range(len(rows[-1])))
            norm = sum(p * c for p, c in zip(raw, rows[-1], strict=True))
            weights = tuple(p / norm for p in raw)
            vectors = {weighted_rank(w, v, weights, x) for x in range(domain)}
            for a, b in combinations(vectors, 2):
                assert not all(x <= y for x, y in zip(a, b, strict=True))
                assert not all(y <= x for x, y in zip(a, b, strict=True))
            cases += domain
    print(f'{cases} finite input cases passed')


def pareto() -> None:
    reports = ROOT / 'reports'
    with (reports / 'exact_band_costs.csv').open(newline='') as stream:
        band = list(csv.DictReader(stream))
    with (reports / 'reference_layers.csv').open(newline='') as stream:
        refs = list(csv.DictReader(stream))
    data = []
    for r in band:
        data.append(('band', f"b{r['b']}", r['w'], *[float(r[k]) for k in ('signature_bytes','sign_mean','verify_mean','verify_max','expected_attempts')]))
    for r in refs:
        data.append(('reference', r['scheme'] + '-' + r['chains'], r['w'], *[float(r[k]) for k in ('assumed_wire_bytes','sign_mean','verify_mean','verify_max','abstract_draws')]))
    with (reports / 'scoped_pareto.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(('scope','scheme','w','bytes','sign_steps','verify_mean','verify_max','draws','nondominated_within_scope'))
        for a in data:
            front = not any(b[:3:2] == a[:3:2] and all(x <= y for x, y in zip(b[3:], a[3:], strict=True)) and any(x < y for x, y in zip(b[3:], a[3:], strict=True)) for b in data)
            writer.writerow((*a, front))


if __name__ == '__main__':
    check()
    pareto()
