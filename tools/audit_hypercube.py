"""Independently validate fixed-layer counts with exact integer arithmetic."""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def counts(w: int, v: int) -> list[int]:
    previous = [1]
    for _ in range(v):
        current = []
        running = 0
        for s in range(len(previous) + w - 1):
            if s < len(previous):
                running += previous[s]
            if w <= s < len(previous) + w:
                running -= previous[s - w]
            current.append(running)
        previous = current
    return previous


def main() -> None:
    source = json.loads((ROOT / 'reports/hypercube.json').read_text())
    n = source['n']
    rows = source['rows']
    checked = []
    for row in rows:
        if not row['kind'].startswith('top-layer'):
            continue
        w, v = row['w'], row['len']
        values = counts(w, v)
        layer = next(i for i, count in enumerate(values) if count >= 2 ** (8 * n))
        assert layer == row['verify_mean'] == row['verify_max']
        assert row['sign_mean'] == v * (w - 1) - layer
        assert row['sig_bytes'] == n * (v + 1)
        assert row['grind_tries'] == 1
        checked.append({'w': w, 'v': v, 'layer': layer, 'capacity': str(values[layer]),
                        'previous_capacity': str(values[layer - 1]) if layer else '0'})
    objectives = ('sig_bytes', 'grind_tries', 'verify_mean', 'verify_max', 'sign_mean')
    for row in rows:
        row['pareto'] = not any(
            other['w'] == row['w'] and all(other[k] <= row[k] for k in objectives)
            and any(other[k] < row[k] for k in objectives) for other in rows)
    with (ROOT / 'reports/hypercube_pareto.csv').open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (ROOT / 'reports/hypercube_audit.json').write_text(json.dumps(checked, indent=2) + '\n')
    print(f'Validated {len(checked)} top-layer configurations; {len(rows)} total rows')


if __name__ == '__main__':
    main()
