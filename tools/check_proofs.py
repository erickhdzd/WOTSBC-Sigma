"""Independent check of the number-theoretic lemmas behind the WOTS+BC Sigma security proof.

Pure Python, standard library only. Run from the repository root:

    python3 -I tools/check_proofs.py [--quick] [--out reports/proof_checks.json]

It re-implements the banded encoder from scratch (no code shared with include/wotsbc.hpp) and checks
  A  the antichain property exhaustively on small parameter sets, plus three negative controls;
  B  the antichain property on sampled digest pairs at full scale (n = 32, w = 16 and 256);
  C  the exact band mass, the signer's grind cost and the verifier/signer cost moments,
     compared row by row with reports/compare_n32.json and reports/compare_n16.json (written by the C++ code);
  E  grinding abort probability; F  programming identity. Historical security-bit estimates retired.
Exit status 0 only if every positive check passes and every negative control detects its defect.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import random
import sys
from fractions import Fraction
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent


class Band:
    """Banded checksum: admissible iff clo <= C(m) <= clo + W - 1; Enc(m) = m || b base-w digits of C - clo."""

    def __init__(self, w: int, len1: int, b: int):
        self.w, self.len1, self.b = w, len1, b
        self.cmax = len1 * (w - 1)
        d, t = 0, self.cmax
        while t > 0:
            d += 1
            t //= w
        self.len2full = d
        assert 0 <= b <= d
        self.plain = b == d
        if self.plain:
            self.clo, self.width = 0, self.cmax + 1
        else:
            self.width = w ** b
            self.clo = (self.cmax - (self.width - 1)) // 2
        self.L = len1 + b

    def csum(self, m) -> int:
        return sum(self.w - 1 - x for x in m)

    def admissible(self, m) -> bool:
        return self.clo <= self.csum(m) < self.clo + self.width

    def digits(self, v: int, nd: int | None = None) -> tuple:
        nd = self.b if nd is None else nd
        out, t = [0] * nd, v
        for j in range(nd - 1, -1, -1):
            out[j], t = t % self.w, t // self.w
        assert t == 0, "value does not fit in the checksum field"
        return tuple(out)

    def encode(self, m) -> tuple:
        return tuple(m) + self.digits(self.csum(m) - self.clo)


def digit_sum(v: int, w: int) -> int:
    s = 0
    while v:
        s += v % w
        v //= w
    return s


def dominating_pair(vecs: list[tuple[int, ...]]) -> tuple[tuple[int, ...], tuple[int, ...]] | None:
    """Return (v, v') with v' >= v componentwise and v' != v if the list vecs (distinct tuples) has one, else None."""
    n = len(vecs)
    if n < 2:
        return None
    dim = len(vecs[0])
    top = 1 + max(x for v in vecs for x in v)
    ge = [[0] * (top + 1) for _ in range(dim)]  # ge[k][val] = bitset of indices whose k-th entry is >= val
    for idx, v in enumerate(vecs):
        bit = 1 << idx
        for k in range(dim):
            for val in range(v[k] + 1):
                ge[k][val] |= bit
    full = (1 << n) - 1
    for idx, v in enumerate(vecs):
        mask = full & ~(1 << idx)
        for k in range(dim):
            mask &= ge[k][v[k]]
            if not mask:
                break
        if mask:
            return v, vecs[(mask & -mask).bit_length() - 1]
    return None


# ------------------------------------------------------------------------------------------------ A: exhaustive
def check_a(quick: bool) -> tuple[dict[str, Any], bool]:
    cases = [(2, 6), (2, 8), (3, 4), (4, 3), (4, 4), (5, 3), (8, 2), (16, 2)]
    if not quick:
        cases += [(16, 3), (4, 5), (2, 10)]
    sets, bad, rows = 0, 0, []
    nc = {"no_checksum": [0, 0], "wrapped_field": [0, 0], "band_not_enforced": [0, 0]}
    for w, len1 in cases:
        all_m = list(itertools.product(range(w), repeat=len1))
        full = Band(w, len1, 0).len2full
        for b in range(full + 1):
            band = Band(w, len1, b)
            encs = [band.encode(m) for m in all_m if band.admissible(m)]
            ok = dominating_pair(encs) is None and len(set(encs)) == len(encs)
            sets += 1
            bad += 0 if ok else 1
            rows.append({"w": w, "len1": len1, "b": b, "admissible": len(encs), "antichain": ok})
        # negative controls: each defective encoding must be caught by the very same checker
        nc["no_checksum"][1] += 1
        nc["no_checksum"][0] += dominating_pair(sorted(set(all_m))) is not None
        plain_band = Band(w, len1, full)
        if full >= 1:
            nc["wrapped_field"][1] += 1
            enc2 = sorted({tuple(m) + plain_band.digits(plain_band.csum(m) % w ** (full - 1), full - 1) for m in all_m})
            nc["wrapped_field"][0] += dominating_pair(enc2) is not None
        for b in range(1, full):
            band = Band(w, len1, b)
            nc["band_not_enforced"][1] += 1
            enc3 = sorted({tuple(m) + band.digits((band.csum(m) - band.clo) % band.width) for m in all_m})
            nc["band_not_enforced"][0] += dominating_pair(enc3) is not None
    return {"parameter_sets": sets, "violations": bad, "controls_detected_of_applicable": nc, "rows": rows}, bad == 0 and all(
        v[0] > 0 for v in nc.values()) and nc["no_checksum"][0] == nc["no_checksum"][1]


# ------------------------------------------------------------------------------------------------ B: sampled
def check_b(quick: bool, rng: random.Random) -> tuple[list[dict[str, Any]], bool]:
    trials = 4000 if quick else 20000
    res, ok = [], True
    for w in (16, 256):
        len1 = 256 // int(math.log2(w))
        full = Band(w, len1, 0).len2full
        for b in sorted({0, 1, 2, full} & set(range(full + 1))):
            band = Band(w, len1, b)
            pairs = bad = adm = 0
            for _ in range(trials):
                m = [rng.randrange(w) for _ in range(len1)]
                if not band.admissible(m):
                    continue
                adm += 1
                e = band.encode(m)
                for strategy in range(2):
                    m2 = list(m)
                    if strategy == 0:  # smallest possible dominating perturbation: one digit up by one
                        i = rng.randrange(len1)
                        if m2[i] == w - 1:
                            continue
                        m2[i] += 1
                    else:  # a random sparse dominating perturbation
                        for i in rng.sample(range(len1), rng.randint(1, 4)):
                            m2[i] += rng.randint(0, w - 1 - m2[i])
                        if m2 == m:
                            continue
                    if not band.admissible(m2):
                        continue
                    pairs += 1
                    e2 = band.encode(m2)
                    if all(x >= y for x, y in zip(e2, e)):
                        bad += 1
            res.append({"w": w, "b": b, "plain": band.plain, "admissible_samples": adm, "dominating_pairs_tested": pairs, "violations": bad})
            ok &= bad == 0
        # negative control at full scale: with no checksum every dominating perturbation is a comparable pair
        pairs = 0
        for _ in range(trials):
            m = [rng.randrange(w - 1) for _ in range(len1)]
            m2 = list(m)
            m2[rng.randrange(len1)] += 1
            pairs += all(x >= y for x, y in zip(m2, m))
        res.append({"w": w, "control": "no checksum", "comparable_pairs_found": pairs, "of": trials})
        ok &= pairs == trials
    return res, ok


# ------------------------------------------------------------------------------------------------ C: exact moments
def checksum_counts(w: int, len1: int):
    """counts[c] = #{m in [0,w)^len1 : sum(w-1-m_i) = c}, by sliding-window convolution."""
    counts = [1]
    for _ in range(len1):
        pre = [0]
        for x in counts:
            pre.append(pre[-1] + x)
        new = []
        for c in range(len(counts) + w - 1):
            hi, lo = min(c, len(counts) - 1) + 1, max(0, c - (w - 1))
            new.append(pre[hi] - pre[lo])
        counts = new
    return counts


def analyse(n: int, w: int, b: int) -> dict[str, Any]:
    len1 = 8 * n // int(math.log2(w))
    band = Band(w, len1, b)
    counts = checksum_counts(w, len1)
    total = w ** len1
    cs = [c for c in range(band.clo, min(band.clo + band.width, band.cmax + 1))]
    mass = sum(counts[c] for c in cs)
    p = Fraction(mass, total)
    vs = {c: c + b * (w - 1) - digit_sum(c - band.clo, w) for c in cs}
    ss = {c: band.cmax - c + digit_sum(c - band.clo, w) for c in cs}

    def moments(f):
        mean = Fraction(sum(counts[c] * f[c] for c in cs), mass)
        var = Fraction(sum(counts[c] * f[c] ** 2 for c in cs), mass) - mean ** 2
        return float(mean), math.sqrt(max(0.0, float(var))), min(f.values()), max(f.values())

    vm, vsd, vmin, vmax = moments(vs)
    sm, ssd, _, _ = moments(ss)
    return {"n": n, "w": w, "b": b, "len": band.L, "len2full": band.len2full, "clo": band.clo, "width": band.width, "p_band": float(p),
            "p_band_exact": f"{mass}/{total}", "tries": float(1 / p), "verify_mean": vm, "verify_sd": vsd, "verify_min": vmin,
            "verify_max": vmax, "sign_mean": sm, "sign_sd": ssd, "sig_bytes": n + (0 if band.plain else 4) + band.L * n}


def close(a, b, tol=0.0011):
    return abs(a - b) <= tol * max(1.0, abs(b) / 1000.0)


def check_c() -> tuple[list[dict[str, Any]], bool]:
    out, ok = [], True
    for fn, n in (("compare_n32.json", 32), ("compare_n16.json", 16)):
        path = ROOT / "reports" / fn
        if not path.exists():
            out.append({"file": fn, "skipped": "not found"})
            continue
        rows = json.loads(path.read_text())["rows"]
        match = 0
        for r in rows:
            a = analyse(n, r["w"], r["b"])
            nb = 8.0 * n
            tg = math.log2(a["len"] * (r["w"] - 1))
            gl = -math.log2(a["p_band"])
            cl = min(nb - tg, nb - gl)
            qu = min(nb / 2 - tg / 2, nb / 2 - gl / 2)
            pairs = [(a["len"], r["len"]), (a["sig_bytes"], r["sig_bytes"]), (a["tries"], r["grind_tries"]),
                     (a["verify_mean"], r["verify_mean"]), (a["verify_sd"], r["verify_sd"]), (a["verify_min"], r["verify_min"]),
                     (a["verify_max"], r["verify_max"]), (a["sign_mean"], r["sign_mean"]), (a["sign_sd"], r["sign_sd"]),
                     (cl, r["classical_bits"]), (qu, r["quantum_bits"])]
            good = all(close(x, y, 0.0061) for x, y in pairs)
            match += good
            ok &= good
            out.append({"file": fn, **{k: a[k] for k in ("n", "w", "b", "len", "p_band_exact", "tries", "verify_mean", "verify_sd",
                                                          "verify_min", "verify_max", "sign_mean")}, "matches_cpp": good})
        out.append({"file": fn, "rows_matching_cpp": f"{match}/{len(rows)}"})
    return out, ok


# ------------------------------------------------------------------------------------------------ E: abort bound
CTR_CAP = 1 << 22


def check_e() -> tuple[dict[str, Any], bool]:
    """eps_abort = (1-p)^(2^22): probability that Sign exhausts the counter cap (Hmsg2 as a random oracle).

    Only rows that grind (p < 1) matter: in the plain variant every digest is admissible and no counter exists.
    """
    rows, worst, count = [], None, 0
    for fn, n in (("compare_n32.json", 32), ("compare_n16.json", 16)):
        path = ROOT / "reports" / fn
        if not path.exists():
            continue
        for r in json.loads(path.read_text())["rows"]:
            p = analyse(n, r["w"], r["b"])["p_band"]
            if p >= 1.0:
                continue
            lg = CTR_CAP * math.log1p(-p) / math.log(2)
            rows.append({"n": n, "w": r["w"], "b": r["b"], "p_band": p, "log2_eps_abort": lg})
            worst = lg if worst is None else max(worst, lg)
            count += 1
    ok = worst is not None and worst < -5000
    return {"rows": rows, "grinding_rows": count, "worst_log2_eps_abort": worst, "threshold": -5000}, ok


# ------------------------------------------------------------------------------------------------ F: programming step
def check_f() -> tuple[dict[str, Any], bool]:
    """Exact check of the sampling identity behind the closing of CH (programming Hmsg2).

    Real signer: digests Hmsg2(mh, j) are iid uniform over the n_dig = w^len1 digests, ctr is the first admissible one and
    e = Enc(that digest). Programmed signer: draw e uniformly from the set E of admissible encodings first, then
    ctr ~ Geometric(p) with p = |adm| / n_dig. The two joint laws of (ctr, e) must be equal, which needs Enc to be
    injective on admissible digests (Lemma 2). Checked with exact rationals for every b on toy digests (n = 1 byte)."""
    rows, ok = [], True
    for w in (4, 16):
        len1 = 8 // int(math.log2(w))
        space = list(itertools.product(range(w), repeat=len1))
        n_dig = len(space)
        full = Band(w, len1, 0).len2full
        for b in range(full + 1):
            band = Band(w, len1, b)
            adm = [m for m in space if band.admissible(m)]
            encs = [band.encode(m) for m in adm]
            injective = len(set(encs)) == len(adm) and len(adm) > 0
            p = Fraction(len(adm), n_dig)
            same = injective
            if injective:
                n_enc = len(encs)
                jmax = 0 if p == 1 else 6
                for j in range(jmax + 1):
                    # real: first j draws non-admissible, draw j+1 equals the digest of e: (1-p)^j * (1/n_dig)
                    real = (1 - p) ** j * Fraction(1, n_dig)
                    # programmed: ctr = j with probability (1-p)^j p, e uniform over E
                    prog = (1 - p) ** j * p * Fraction(1, n_enc)
                    same = same and (real == prog)
                pf = float(p)
                marginal = sum((1 - pf) ** j / n_dig for j in range(20000)) if p < 1 else 1.0 / n_dig
                # marginal of e must be 1/|E|: sum_j (1-p)^j / n_dig = 1/(n_dig p) = 1/|adm|
                same = same and abs(float(marginal) - 1.0 / n_enc) < 1e-9
            rows.append({"w": w, "b": b, "plain": b == full, "digests": n_dig, "admissible": len(adm), "injective": injective,
                         "laws_equal": bool(same)})
            ok = ok and injective and same
    return {"programming_identity": rows}, ok


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="smaller exhaustive set and fewer samples")
    ap.add_argument("--out", default=str(ROOT / "reports" / ("proof_checks_quick.json" if "--quick" in sys.argv else "proof_checks.json")))
    args = ap.parse_args()
    rng = random.Random(20260611)
    a, oka = check_a(args.quick)
    b, okb = check_b(args.quick, rng)
    c, okc = check_c()
    e, oke = check_e()
    f, okf = check_f()
    nc = a["controls_detected_of_applicable"]
    print(f"A exhaustive antichain: {a['parameter_sets']} parameter sets, {a['violations']} violations; "
          f"negative controls caught: " + ", ".join(f"{k} {v[0]}/{v[1]}" for k, v in nc.items()))
    for r in b:
        if "control" in r:
            print(f"B control w={r['w']} ({r['control']}): comparable pairs {r['comparable_pairs_found']}/{r['of']}")
        else:
            print(f"B sampled w={r['w']:3d} b={r['b']}{' plain' if r['plain'] else ''}: dominating pairs tested {r['dominating_pairs_tested']:6d}, "
                  f"violations {r['violations']}")
    for r in c:
        if "rows_matching_cpp" in r:
            print(f"C {r['file']}: {r['rows_matching_cpp']} rows equal the C++ analysis")
    print(f"E abort bound: worst log2(eps_abort) = {e['worst_log2_eps_abort']:.0f} over {e['grinding_rows']} grinding rows "
          f"(required < {e['threshold']})")
    rows_f = f["programming_identity"]
    print(f"F programming identity: {sum(r['laws_equal'] for r in rows_f)}/{len(rows_f)} (w, b) cases with equal laws and injective Enc; "
          "historical bound retired")
    ok = oka and okb and okc and oke and okf
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"A": a, "B": b, "C": c, "E": e, "F": f, "pass": ok}, indent=1) + "\n")
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
