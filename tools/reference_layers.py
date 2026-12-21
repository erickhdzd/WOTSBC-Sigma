"""Mathematical reference encoders, not production signature implementations."""
import csv
import itertools
import random
from fractions import Fraction
from pathlib import Path


def table(w: int, v: int) -> list[list[int]]:
    rows = [[1]]
    for _ in range(v):
        prev = rows[-1]
        out = []
        total = 0
        for d in range(len(prev) + w - 1):
            total += prev[d] if d < len(prev) else 0
            total -= prev[d - w] if w <= d < len(prev) + w else 0
            out.append(total)
        rows.append(out)
    return rows


def count(row: list[int], d: int) -> int:
    return row[d] if 0 <= d < len(row) else 0


def unrank(rows: list[list[int]], w: int, d: int, rank: int) -> tuple[int, ...]:
    if not 0 <= rank < count(rows[-1], d):
        raise ValueError('invalid rank')
    result = []
    for row in reversed(rows[:-1]):
        for j in range(w):
            size = count(row, d - j)
            if rank < size:
                result.append(w - 1 - j)
                d -= j
                break
            rank -= size
    assert d == rank == 0
    return tuple(result)


def rank_vertex(rows: list[list[int]], w: int, vertex: tuple[int, ...]) -> int:
    d = sum(w - 1 - x for x in vertex)
    rank = 0
    for row, x in zip(reversed(rows[:-1]), vertex):
        j = w - 1 - x
        rank += sum(count(row, d - k) for k in range(j))
        d -= j
    return rank


def top_rank(rows: list[list[int]], w: int, cutoff: int, rank: int) -> tuple[int, ...]:
    for d in range(cutoff + 1):
        size = rows[-1][d]
        if rank < size:
            return *unrank(rows, w, d, rank), d
        rank -= size
    raise ValueError('invalid rank')


def tests() -> None:
    checked = 0
    for w in range(2, 6):
        for v in range(1, 5):
            rows = table(w, v)
            for vertex in itertools.product(range(w), repeat=v):
                d = sum(w - 1 - x for x in vertex)
                assert unrank(rows, w, d, rank_vertex(rows, w, vertex)) == vertex
                checked += 1
            for cutoff in range(len(rows[-1])):
                size = sum(rows[-1][:cutoff + 1])
                vectors = {top_rank(rows, w, cutoff, r) for r in range(size)}
                assert len(vectors) == size
                assert all(sum(x) == v * (w - 1) for x in vectors)
    print(f'{checked} exhaustive rank/unrank cases; all small top-layer sets validated')


def main() -> None:
    tests()
    rng = random.Random(42)
    target = 2**256
    output = []
    for w, dimensions in ((16, (64, 65, 66, 67, 69, 72)), (256, (32, 33, 34, 36))):
        for v in dimensions:
            rows = table(w, v)
            weights = rows[-1]
            middle = v * (w - 1) // 2

            # Garantiza asignación o lanza StopIteration si no se alcanza el target
            cutoff, total = next(
                (i, acc) for i, acc in enumerate(itertools.accumulate(weights)) if acc >= target
            )

            for _ in range(20):
                vector = top_rank(rows, w, cutoff, rng.randrange(total))
                assert sum(vector) == v * (w - 1)
            if w**v > target:
                output.append(('TL1C-uniform', w, v + 1, 32 * (v + 2), cutoff,
                               cutoff, v * (w - 1), 1, str(total)))
            if weights[middle] >= target:
                for name, d in (('WOTS-CS', middle), ('TSL-uniform', next(i for i, s in enumerate(weights) if s >= target))):
                    for _ in range(20):
                        r = rng.randrange(weights[d])
                        assert rank_vertex(rows, w, unrank(rows, w, d, r)) == r
                    output.append((name, w, v, 32 * (v + 1), d, d,
                                   v * (w - 1) - d, 1, str(weights[d])))
            if w**v >= target:
                output.append(('WOTS-TS', w, v, 32 * (v + 1) + 4, middle, middle,
                               v * (w - 1) - middle, float(Fraction(w**v, weights[middle])), str(weights[middle])))
    path = Path(__file__).resolve().parents[1] / 'reports' / 'reference_layers.csv'
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(('scheme', 'w', 'chains', 'assumed_wire_bytes', 'verify_mean', 'verify_max', 'sign_mean', 'abstract_draws', 'support'))
        writer.writerows(output)
    print(f'{len(output)} reference parameter rows')


if __name__ == '__main__':
    main()
