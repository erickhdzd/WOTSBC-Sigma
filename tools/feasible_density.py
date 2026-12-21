"""Construct feasible finite-grid densities; no claim of discrete optimality."""
import csv
from fractions import Fraction
from pathlib import Path

from audit_discrete_density import finite_metrics
from optimize_reference import density
from reference_layers import table

ROOT = Path(__file__).resolve().parents[1]


def feasible(w: int, v: int, budget: Fraction) -> tuple[Fraction, Fraction, Fraction, int]:
    weights = table(w, v)[-1]
    target = density(weights, budget)
    uniform = Fraction(1, w**v)

    collision, cost, occupied = finite_metrics(w, v, weights, (uniform,) * len(weights))
    best: tuple[Fraction, Fraction, Fraction, int] = (Fraction(0), collision, cost, occupied)

    assert best[1] <= budget
    low, high = Fraction(0), Fraction(1)
    for _ in range(32):
        mix = (low + high) / 2
        probabilities = tuple(mix * p + (1 - mix) * uniform for p in target)
        collision, cost, occupied = finite_metrics(w, v, weights, probabilities)
        if collision <= budget:
            low = mix
            if cost <= best[2]:
                best = (mix, collision, cost, occupied)
        else:
            high = mix
    assert best[1] <= budget
    return best



def main() -> None:
    rows = []
    for w, v in ((3, 3), (4, 8), (16, 66), (16, 72), (256, 34)):
        budget = Fraction(1, min(2**256, max(2, w**v // 2)))
        mix, collision, cost, occupied = feasible(w, v, budget)
        rows.append((w, v, str(mix), str(collision), str(budget), float(collision / budget), float(cost), str(occupied)))
    with (ROOT / 'reports/feasible_density.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(('w', 'v', 'mix_exact', 'collision_exact', 'budget_exact', 'collision_budget_ratio', 'base_verify_mean', 'occupied_vertices'))
        writer.writerows(rows)
    print(f'{len(rows)} feasible finite density cases')


if __name__ == '__main__':
    main()
