"""Analytical TLFC density and WOTS+C acceptance models, not cryptographic APIs."""
import csv
from fractions import Fraction
from math import isqrt
from pathlib import Path

from compare_encoders import len_base, weighted_rank
from reference_layers import table

ROOT = Path(__file__).resolve().parents[1]


def density(weights: list[int], mu: Fraction) -> tuple[Fraction, ...]:
    """Affine KKT density, rational approximation from the feasible side."""
    if not Fraction(1, sum(weights)) <= mu <= 1:
        raise ValueError('infeasible collision budget')
    if mu >= Fraction(1, weights[0]):
        return (Fraction(1, weights[0]),) + (Fraction(0),) * (len(weights) - 1)
    count = first = second = 0
    for cutoff, size in enumerate(weights):
        count += size
        first += cutoff * size
        second += cutoff * cutoff * size
        if mu < Fraction(1, count):
            continue
        mean = Fraction(first, count)
        variance_sum = second - Fraction(first * first, count)
        slope_squared = (mu - Fraction(1, count)) / variance_sum
        # Integer square root rounds slope down, preserving collision feasibility.
        scale = 2**512
        slope = Fraction(isqrt(slope_squared.numerator * scale**2 // slope_squared.denominator), scale)
        if Fraction(1, count) - slope * (cutoff - mean) < 0:
            continue
        if cutoff + 1 < len(weights) and Fraction(1, count) - slope * (cutoff + 1 - mean) > 0:
            continue
        result = tuple(Fraction(1, count) - slope * (d - mean) if d <= cutoff else Fraction(0)
                       for d in range(len(weights)))
        assert sum(p * c for p, c in zip(result, weights, strict=True)) == 1
        assert sum(p*p*c for p, c in zip(result, weights, strict=True)) <= mu
        return result
    raise ArithmeticError('no feasible prefix found at selected precision')


def main() -> None:
    rows = []
    for w, v in ((3, 3), (4, 8), (16, 66), (16, 72), (256, 34)):
        weights = table(w, v)[-1]
        mu = Fraction(1, min(2**256, max(2, w**v // 2)))
        p = density(weights, mu)
        cutoff = max(d for d, value in enumerate(p) if value)
        mean = sum(d*c*x for d, (c, x) in enumerate(zip(weights, p, strict=True)))
        collision = sum(c*x*x for c, x in zip(weights, p, strict=True))
        if w == 3:
            assert all(len(weighted_rank(w, v, p, x)) == v + len_base(w, cutoff) for x in range(w**v))
        rows.append((w, v, cutoff, len_base(w, cutoff), float(mean), float(collision), float(mu)))
    with (ROOT / 'reports/tlfc_density.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(('w', 'v', 'cutoff', 'checksum_chains', 'base_verify_mean', 'continuous_collision', 'budget'))
        writer.writerows(rows)
    with (ROOT / 'reports/wots_c_model.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(('w', 'digest_digits', 'zero_digits', 'target_sum', 'expected_draws', 'sign_steps', 'verify_steps'))
        for w, v in ((16, 64), (256, 32)):
            for z in range(3):
                length = v - z
                target = length * (w - 1) // 2
                accepted = table(w, length)[-1][target]
                writer.writerow((w, v, z, target, float(Fraction(w**v, accepted)), target, length*(w-1)-target))
    print(f'{len(rows)} continuous density cases; 6 WOTS+C acceptance models')


if __name__ == '__main__':
    main()
