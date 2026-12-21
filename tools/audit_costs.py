"""Exact band costs and Pareto comparisons; standard library only."""
import csv
from fractions import Fraction
from pathlib import Path


def counts(w: int, length: int) -> list[int]:
    values = [1]
    for _ in range(length):
        output = []
        running = 0
        for i in range(len(values) + w - 1):
            if i < len(values):
                running += values[i]
            if w <= i < len(values) + w:
                running -= values[i - w]
            output.append(running)
        values = output
    return values


def digit_sum(value: int, w: int) -> int:
    result = 0
    while value:
        value, digit = divmod(value, w)
        result += digit
    return result


def main() -> None:
    rows = []
    for w, m in ((4, 128), (16, 64), (256, 32)):
        weights = counts(w, m)
        maximum = m * (w - 1)
        assert sum(weights) == 2**256
        full = 0
        remaining = maximum
        while remaining:
            full += 1
            remaining //= w
        for b in range(full + 1):
            width = maximum + 1 if b == full else w**b
            a = 0 if b == full else (maximum - width + 1) // 2
            accepted = sum(weights[a:a + width])
            costs = [c + b * (w - 1) - digit_sum(c - a, w)
                     for c in range(a, a + width)]
            mean = Fraction(sum(x * y for x, y in zip(costs, weights[a:a + width])), accepted)
            if b <= 1:
                assert len(set(costs)) == 1
            rows.append((w, b, 32 * (m + b + 1) + 4 * (b < full),
                         float(Fraction(2**256, accepted)), float(mean), min(costs), max(costs),
                         float((m + b) * (w - 1) - mean)))
    path = Path(__file__).resolve().parents[1] / 'reports' / 'exact_band_costs.csv'
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(('w', 'b', 'signature_bytes', 'expected_attempts', 'verify_mean',
                         'verify_min', 'verify_max', 'sign_mean'))
        writer.writerows(rows)
    print(f'Validated {len(rows)} configurations: {path.name}')


if __name__ == '__main__':
    main()
