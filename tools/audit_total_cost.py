"""Account for realized checksum work in feasible finite encodings."""
import csv
from fractions import Fraction
from math import ceil
from pathlib import Path

from compare_encoders import len_base
from feasible_density import feasible
from optimize_reference import density
from reference_layers import table

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    results = []
    for w, v in ((3, 3), (4, 8), (16, 66), (16, 72), (256, 34)):
        domain = w**v
        budget = Fraction(1, min(2**256, max(2, domain // 2)))
        mix, collision, base, _ = feasible(w, v, budget)
        counts = table(w, v)[-1]
        probabilities = tuple(mix * p + (1 - mix) / domain for p in density(counts, budget))
        width = len_base(w, max(d for d, p in enumerate(probabilities) if p))
        offset = Fraction(0)
        total = 0
        maximum = 0
        for d, (count, p) in enumerate(zip(counts, probabilities, strict=True)):
            end = offset + count * p * domain
            draws = ceil(end) - ceil(offset)
            digits = 0
            remaining = d
            while remaining:
                remaining, digit = divmod(remaining, w)
                digits += digit
            work = d + width * (w - 1) - digits
            total += draws * work
            if draws:
                maximum = max(maximum, work)
            offset = end
        assert offset == domain
        mean = Fraction(total, domain)
        assert mean >= base
        results.append((w, v, width, float(base), float(mean), float((v + width) * (w - 1) - mean), maximum, str(collision), str(budget)))
    with (ROOT / 'reports/finite_total_cost.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(('w', 'base_chains', 'checksum_chains', 'base_verify_mean', 'total_verify_mean', 'total_sign_mean', 'max_verify', 'collision_exact', 'budget_exact'))
        writer.writerows(results)
    print(f'{len(results)} total chain-cost cases')


if __name__ == '__main__':
    main()
