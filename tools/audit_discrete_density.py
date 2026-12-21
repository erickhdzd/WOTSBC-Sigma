"""Exact finite-grid collision and chain-cost accounting for weighted layers."""
import csv
from collections import Counter
from fractions import Fraction
from math import ceil, floor
from pathlib import Path

from compare_encoders import len_base, weighted_rank
from optimize_reference import density
from reference_layers import table

ROOT = Path(__file__).resolve().parents[1]


def finite_metrics(w: int, v: int, weights: list[int], probabilities: tuple[Fraction, ...]) -> tuple[Fraction, Fraction, int]:
    domain = w**v
    offset = Fraction(0)
    squared = cost = occupied = 0
    for d, (size, p) in enumerate(zip(weights, probabilities, strict=True)):
        end = offset + size * p * domain
        # Number of grid points in [offset, end), including exact left endpoints.
        draws = ceil(end) - ceil(offset)
        q = floor(p * domain)
        r = draws - size * q
        assert 0 <= r <= size
        squared += (size - r) * q*q + r*(q+1)**2
        occupied += size if q else r
        cost += draws * d
        offset = end
    assert offset == domain
    return Fraction(squared, domain**2), Fraction(cost, domain), occupied


def main() -> None:
    results = []
    for w, v in ((3, 3), (4, 8), (16, 66), (16, 72), (256, 34)):
        weights = table(w, v)[-1]
        mu = Fraction(1, min(2**256, max(2, w**v // 2)))
        p = density(weights, mu)
        collision, mean, occupied = finite_metrics(w, v, weights, p)
        if w == 3:
            counts = Counter(weighted_rank(w, v, p, x) for x in range(w**v))
            assert collision == Fraction(sum(c*c for c in counts.values()), w**(2*v))
            assert occupied == len(counts)
            cutoff = max(d for d, value in enumerate(p) if value)
            assert mean == Fraction(sum(c * (v*(w-1)-sum(z[:v])) for z, c in counts.items()), w**v)
            assert all(len(z) == v + len_base(w, cutoff) for z in counts)
        results.append((w, v, str(collision), str(mu), collision <= mu, float(collision/mu), float(mean), str(occupied)))
    with (ROOT / 'reports/discrete_density.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(('w', 'v', 'collision_exact', 'budget_exact', 'within_budget', 'collision_budget_ratio', 'base_verify_mean', 'occupied_vertices'))
        writer.writerows(results)
    print(f'{len(results)} finite density cases; {sum(not r[4] for r in results)} exceed continuous budget')


if __name__ == '__main__':
    main()
