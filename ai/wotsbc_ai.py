"""wotsbc_ai.py - AI / side-channel / RAG companion of WOTS+BC Sigma (single file on purpose).

What this is: a *simulation harness* that tries to attack the signature scheme the way a reviewer's red team would:
  sca          Hamming-weight leakage of the real SHA-256 PRF block, sequential byte-wise CPA, success rate vs noise and
               number of traces per secret (compares flat key derivation, the bounded-use tree and an unbounded Merkle seed).
  profiled     profiled (template / deep-learning) attacks on one secret byte; CPA baseline, scikit-learn MLP (always) and
               PyTorch MLP / CNN / Transformer (when torch is importable), with optional trace jitter.
  distinguish  neural distinguishers against reduced-round SHA-256 (digest vs random, differential pair, bitwise preimage)
               with positive controls at few rounds and the 64-round null.
  rag          retrieval-augmented attack knowledge base (kb/attacks.md): BM25 + hashed n-gram embeddings, recall@k / MRR.
  coverage     joins kb/attacks.md with reports/tests.json (C++ battery) into reports/coverage.md.
  selfcheck    numpy SHA-256 against hashlib and against the C++ library (build/wotsbc_cli trace).
  all          everything above with defaults (use --quick for a short run).

What this is NOT: a security proof, a hardware measurement or a substitute for cryptanalysis. Every number here is
*negative evidence under a stated leakage model*. All paths are relative to the repository root (Windows friendly).

Python >= 3.11, numpy, scipy, scikit-learn. PyTorch is optional (GPU parts); no code path needs network access.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import struct
import subprocess
import sys
import time
import unicodedata
import warnings
import zlib
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

warnings.filterwarnings("ignore", message=".*Maximum iterations.*")   # capped-epoch MLPs are intentional
ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
KB_FILE = ROOT / "kb" / "attacks.md"


def cli_path() -> Path | None:
    env = os.environ.get("WOTSBC_CLI")
    cands = [Path(env)] if env else []
    exe = "wotsbc_cli.exe" if os.name == "nt" else "wotsbc_cli"
    cands += [ROOT / "build" / exe, ROOT / "build" / "Release" / exe, ROOT / "build" / "Debug" / exe, ROOT / "cmake-build-release" / exe, ROOT / "cmake-build-debug" / exe]
    for c in cands:
        if c.exists():
            return c
    return None


RUN_OPTIONS = {"quick": False}    # set by main(--quick): quick runs write ai_*_quick.json so they can never overwrite the stored full-run evidence


def save_json(name: str, obj) -> Path:
    REPORTS.mkdir(parents=True, exist_ok=True)
    p = REPORTS / (name.replace(".json", "_quick.json") if RUN_OPTIONS["quick"] and name.startswith("ai_") else name)
    p.write_text(json.dumps(obj, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)), encoding="utf-8")
    return p


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


# ======================================================================================================================
# 1. SHA-256 on numpy (batched, reduced rounds, register traces)
# ======================================================================================================================
K256 = np.array([
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2],
    dtype=np.uint32)
IV256 = np.array([0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19], dtype=np.uint32)
HW8 = np.array([i.bit_count() for i in range(256)], dtype=np.float32)


def rotr(x: np.ndarray, n: int) -> np.ndarray:
    return (x >> np.uint32(n)) | (x << np.uint32(32 - n))


def big_sigma1(e):
    return rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25)


def big_sigma0(a):
    return rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22)


def ch(e, f, g):
    return (e & f) ^ (~e & g)


def maj(a, b, c):
    return (a & b) ^ (a & c) ^ (b & c)


def schedule(w16: np.ndarray, rounds: int = 64) -> list[np.ndarray]:
    w = [w16[:, i].astype(np.uint32) for i in range(16)]
    for t in range(16, rounds):
        s0 = rotr(w[t - 15], 7) ^ rotr(w[t - 15], 18) ^ (w[t - 15] >> np.uint32(3))
        s1 = rotr(w[t - 2], 17) ^ rotr(w[t - 2], 19) ^ (w[t - 2] >> np.uint32(10))
        w.append((w[t - 16] + s0 + w[t - 7] + s1).astype(np.uint32))
    return w


def _compress(state: np.ndarray, w16: np.ndarray, rounds: int, trace: bool) -> tuple[np.ndarray, np.ndarray | None]:
    """state: (8,) or (B,8) uint32; W16: (B,16) uint32. Returns (B,8) [and (B,rounds,2) with the new a and e of every round]."""
    nb = w16.shape[0]
    st = np.broadcast_to(np.asarray(state, dtype=np.uint32), (nb, 8))
    a, b, c, d, e, f, g, h = [st[:, i].copy() for i in range(8)]
    w = schedule(w16, rounds)
    tr = np.zeros((nb, rounds, 2), dtype=np.uint32) if trace else None
    for t in range(rounds):
        t1 = (h + big_sigma1(e) + ch(e, f, g) + K256[t] + w[t]).astype(np.uint32)
        t2 = (big_sigma0(a) + maj(a, b, c)).astype(np.uint32)
        h, g, f, e, d, c, b, a = g, f, e, (d + t1).astype(np.uint32), c, b, a, (t1 + t2).astype(np.uint32)
        if tr is not None:
            tr[:, t, 0] = a
            tr[:, t, 1] = e
    out = (st + np.stack([a, b, c, d, e, f, g, h], axis=1)).astype(np.uint32)
    return out, tr


def compress(state: np.ndarray, w16: np.ndarray, rounds: int = 64) -> np.ndarray:
    """SHA-256 compression of (B,16) message words from `state`; returns (B,8) uint32."""
    return _compress(state, w16, rounds, False)[0]


def compress_trace(state: np.ndarray, w16: np.ndarray, rounds: int = 64) -> tuple[np.ndarray, np.ndarray]:
    """Same as compress, plus (B,rounds,2): the new a and e register of every round (the leakage points)."""
    out, tr = _compress(state, w16, rounds, True)
    assert tr is not None
    return out, tr


def bytes_to_words(blocks: np.ndarray) -> np.ndarray:
    """(B,64) uint8 -> (B,16) uint32 big endian."""
    b = blocks.astype(np.uint32).reshape(blocks.shape[0], 16, 4)
    return (b[:, :, 0] << 24) | (b[:, :, 1] << 16) | (b[:, :, 2] << 8) | b[:, :, 3]


def digest_bytes(state: np.ndarray) -> np.ndarray:
    s = state.astype(">u4")
    return s.view(np.uint8).reshape(state.shape[0], 32)


# --- the real PRF block layout used by the C++ library: ADRS(22) || secret(32) || 0x80 || 0.. || bitlen(118 bytes) ----------
PRF_ADRS_TYPE = 3
SECRET_OFF = 22


def tag_of(n: int, w: int, b: int, h: str = "sha256") -> bytes:
    return hashlib.sha256(f"DSAW-Sigma/1|n={n}|w={w}|b={b}|h={h}".encode()).digest()[:8]


def prf_midstate(pk_seed: bytes, tag: bytes) -> np.ndarray:
    blk0 = bytearray(64)
    blk0[1:1 + len(pk_seed)] = pk_seed
    blk0[33:41] = tag
    w = bytes_to_words(np.frombuffer(bytes(blk0), dtype=np.uint8)[None, :])
    return compress(IV256, w)[0]


def prf_template(adrs_b: np.ndarray, adrs_a: np.ndarray | None = None) -> np.ndarray:
    """(B,64) uint8 blocks with ADRS, padding and length filled in and the 32 secret bytes set to zero.
    ADRS = layer(1) tree(8) type(1) a(4) b(4) c(4); the attacker knows (a, b) of every call, the secret is what is missing."""
    nb = len(adrs_b)
    blk = np.zeros((nb, 64), dtype=np.uint8)
    blk[:, 9] = PRF_ADRS_TYPE
    be32 = lambda v: np.stack([(v >> 24) & 255, (v >> 16) & 255, (v >> 8) & 255, v & 255], axis=1).astype(np.uint8)
    if adrs_a is not None:
        blk[:, 10:14] = be32(np.asarray(adrs_a, dtype=np.uint64))
    blk[:, 14:18] = be32(np.asarray(adrs_b, dtype=np.uint64))
    blk[:, SECRET_OFF + 32] = 0x80
    blk[:, 56:64] = np.frombuffer(struct.pack(">Q", (64 + 22 + 32) * 8), dtype=np.uint8)
    return blk


def known_inputs(kind: str, nb: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """(a, b) ADRS fields of the B PRF calls an attacker can observe for ONE secret, by derivation scenario.
       seq_b       : one flat derivation, chain index b = 0..B-1                      (diversity: only ~6 varying bits)
       tree_group  : one tree sub-seed, b = 9g .. 9g+8                                 (diversity: ~4 varying bits)
       ab          : many leaves/keys sharing the secret: a in [0,1024), b in [0,65)   (diversity: favourable to the attacker)"""
    if kind == "seq_b":
        return np.zeros(nb, dtype=np.uint64), np.arange(nb, dtype=np.uint64)
    if kind == "tree_group":
        g = int(rng.integers(0, 8))
        return np.zeros(nb, dtype=np.uint64), (9 * g + np.arange(nb)).astype(np.uint64)
    return rng.integers(0, 1024, size=nb).astype(np.uint64), rng.integers(0, 65, size=nb).astype(np.uint64)


def selfcheck(verbose: bool = True) -> dict[str, Any]:
    rng = np.random.default_rng(1)
    res = {"hashlib_ok": True, "cli_ok": None}
    for _ in range(50):
        msg = rng.integers(0, 256, size=int(rng.integers(0, 55)), dtype=np.uint8).tobytes()
        pad = msg + b"\x80" + b"\x00" * ((55 - len(msg)) % 64) + struct.pack(">Q", len(msg) * 8)
        blk = np.frombuffer(pad, dtype=np.uint8)[None, :]
        if digest_bytes(compress(IV256, bytes_to_words(blk)))[0].tobytes() != hashlib.sha256(msg).digest():
            res["hashlib_ok"] = False
    cli = cli_path()
    if cli:
        pk_seed = bytes(range(32)); secret = bytes(range(100, 132))
        out = subprocess.run([str(cli), "trace", "--pk-seed", pk_seed.hex(), "--secret", secret.hex(), "--count", "3"], capture_output=True, text=True, check=True).stdout
        d = json.loads(out)
        ok = True
        mid = prf_midstate(pk_seed, tag_of(32, 16, 1))
        ok &= [int(x) for x in mid] == d["midstate"]
        tmpl = prf_template(np.arange(3, dtype=np.uint32))
        tmpl[:, SECRET_OFF:SECRET_OFF + 32] = np.frombuffer(secret, dtype=np.uint8)
        state, tr = compress_trace(mid, bytes_to_words(tmpl), 64)
        for k, t in enumerate(d["traces"]):
            ok &= tmpl[k].tobytes().hex() == t["block"]
            ok &= digest_bytes(state)[k].tobytes().hex() == t["prf"]
            ok &= [int(x) for x in tr[k].reshape(-1)] == t["ae"]
        res["cli_ok"] = bool(ok)
    else:
        res["cli_ok"] = None
    if verbose:
        print(f"selfcheck: numpy SHA-256 == hashlib: {res['hashlib_ok']}; numpy simulator == C++ library trace/PRF: {res['cli_ok']} (None = CLI not built)")
    return res


# ======================================================================================================================
# 2. Leakage model and sequential CPA
# ======================================================================================================================
def hw32(x: np.ndarray) -> np.ndarray:
    return HW8[x & 255] + HW8[(x >> 8) & 255] + HW8[(x >> 16) & 255] + HW8[(x >> 24) & 255]


def leakage(tr: np.ndarray, sigma: float, model: str, rng: np.random.Generator, rep: int = 1) -> np.ndarray:
    """tr: (B,64,2) new a/e registers per round. Returns:
       model 'word' : (B,64,2)    Hamming weight of the 32-bit register + noise
       model 'byte' : (B,64,2,4)  Hamming weight of each register byte (index 0 = least significant) + noise
       rep > 1 models averaging of `rep` identical measurements (noise / sqrt(rep))."""
    s = sigma / math.sqrt(rep)
    if model == "word":
        return hw32(tr) + rng.normal(0, s, size=tr.shape).astype(np.float32)
    bytes_ = np.stack([(tr >> (8 * q)) & 255 for q in range(4)], axis=-1)
    return HW8[bytes_] + rng.normal(0, s, size=bytes_.shape).astype(np.float32)


def pearson(pred: np.ndarray, x: np.ndarray) -> np.ndarray:
    pc = pred - pred.mean(axis=1, keepdims=True)
    xc = x - x.mean()
    num = pc @ xc
    den = np.sqrt((pc * pc).sum(axis=1) * float((xc * xc).sum())) + 1e-12
    return num / den


def cpa_attack(midstate: np.ndarray, tmpl: np.ndarray, leak: np.ndarray, model: str, truth: np.ndarray | None = None, rng: np.random.Generator | None = None) -> tuple[np.ndarray, list[int]]:
    """Recover the 32 secret bytes of the PRF block, least significant byte of each word first (carries then known).
    tmpl: (B,64) uint8 block with secret bytes zero. Returns (secret (32,) uint8, ranks); ranks is empty unless `truth` is given.
    With `truth` (evaluation only) the attack continues with the TRUE byte at every stage and returns (secret, ranks): the rank of the
    true byte among the 256 hypotheses at each stage, i.e. the residual guessing effort without error propagation."""
    nb = tmpl.shape[0]
    st = [np.full(nb, midstate[i], dtype=np.uint32) for i in range(8)]
    a, b, c, d, e, f, g, h = st
    rec = np.zeros(64, dtype=np.uint8)
    hyps = np.arange(256, dtype=np.uint32)
    unknown = np.zeros(64, dtype=bool)
    unknown[SECRET_OFF:SECRET_OFF + 32] = True
    last_unknown_round = (SECRET_OFF + 31) // 4
    ranks: list[int] = []
    for t in range(last_unknown_round + 1):
        pw = (d + h + big_sigma1(e) + ch(e, f, g) + K256[t]).astype(np.uint32)  # e_{t+1} without the message word W_t
        acc = np.zeros(nb, dtype=np.uint32)
        for q in range(4):  # byte q of the word, q = 0 least significant (carries only travel upwards)
            pos = 4 * t + (3 - q)
            if unknown[pos]:
                tot = (pw[None, :] + acc[None, :] + (hyps[:, None] << np.uint32(8 * q))).astype(np.uint32)
                pred = HW8[(tot >> np.uint32(8 * q)) & 255]
                x = leak[:, t, 1, q] if model == "byte" else leak[:, t, 1]
                # one to three traces: Pearson is undefined or meaningless, so rank hypotheses by squared error (a Gaussian likelihood)
                r = pearson(pred, x) if nb > 3 else -((pred - x[None, :]) ** 2).sum(axis=1)
                eps = 1e-9
                if truth is not None:
                    best = int(truth[pos - SECRET_OFF])
                    # expected rank under random tie-breaking: hypotheses with (numerically) identical scores are indistinguishable
                    ranks.append((r > r[best] + eps).sum() + 0.5 * (int((np.abs(r - r[best]) <= eps).sum()) - 1))
                else:
                    cand = np.flatnonzero(r >= r.max() - eps)
                    best = int(cand[0] if len(cand) == 1 or rng is None else rng.choice(cand))  # ties: coin flip, not "first index"
                rec[pos] = best
                acc = (acc + (np.uint32(best) << np.uint32(8 * q))).astype(np.uint32)
            else:
                acc = (acc + (tmpl[:, pos].astype(np.uint32) << np.uint32(8 * q))).astype(np.uint32)
        wt = acc
        t1 = (h + big_sigma1(e) + ch(e, f, g) + K256[t] + wt).astype(np.uint32)
        t2 = (big_sigma0(a) + maj(a, b, c)).astype(np.uint32)
        h, g, f, e, d, c, b, a = g, f, e, (d + t1).astype(np.uint32), c, b, a, (t1 + t2).astype(np.uint32)
    return rec[SECRET_OFF:SECRET_OFF + 32], ranks


def sca_trial(rng: np.random.Generator, pk_mid: np.ndarray, nb: int, sigma: float, model: str, rep: int, inputs: str):
    secret = rng.integers(0, 256, size=32, dtype=np.uint8)
    ia, ib = known_inputs(inputs, nb, rng)
    tmpl = prf_template(ib, ia)
    full = tmpl.copy()
    full[:, SECRET_OFF:SECRET_OFF + 32] = secret
    _, tr = compress_trace(pk_mid, bytes_to_words(full), 64)
    leak = leakage(tr, sigma, model, rng, rep)
    rec, _ = cpa_attack(pk_mid, tmpl, leak, model, rng=rng)
    _, ranks = cpa_attack(pk_mid, tmpl, leak, model, truth=secret)
    residual_bits = float(sum(math.log2(r + 1) for r in ranks))  # rank-sum estimate of the remaining enumeration effort (<= 8*32 = 256 bits)
    return int(np.array_equal(rec, secret)), int(np.count_nonzero(rec == secret)), residual_bits


class Scenario(NamedTuple):
    """One side-channel design scenario: how many traces of ONE secret exist, how often each is measured, which ADRS inputs are known."""
    name: str
    traces: int
    rep: int
    inputs: str


def run_sca(quick: bool, seed: int = 1) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    mid = prf_midstate(bytes(range(32)), tag_of(32, 16, 1))
    sigmas = [0.0, 0.5, 1.0, 2.0, 4.0] if not quick else [0.0, 1.0, 2.0]
    bs = [9, 18, 36, 65, 130, 260, 500, 1000] if not quick else [9, 65, 200]
    models = ["word", "byte"]
    runs_small, runs_big = (30, 12) if not quick else (8, 5)
    grid = []
    t0 = time.time()
    for model in models:
        for sigma in sigmas:
            for n_traces in bs:
                runs = runs_big if n_traces >= 500 else runs_small
                ok = by = 0
                res_bits = []
                for _ in range(runs):
                    s, nb, rb = sca_trial(rng, mid, n_traces, sigma, model, 1, "ab")
                    ok += s; by += nb; res_bits.append(rb)
                lo, hi = wilson(ok, runs)
                grid.append({"model": model, "sigma": sigma, "traces": n_traces, "runs": runs, "full_key_success": ok / runs, "ci95": [lo, hi], "byte_accuracy": by / (32 * runs),
                             "residual_bits_mean": float(np.mean(res_bits))})
    # threshold B*(sigma): smallest grid size with >= 90% full-key success (None = not reached on the grid)
    thr = []
    for model in models:
        for sigma in sigmas:
            hit = [r["traces"] for r in grid if r["model"] == model and r["sigma"] == sigma and r["full_key_success"] >= 0.9]
            thr.append({"model": model, "sigma": sigma, "traces_for_90pct": min(hit) if hit else None})
    # design scenarios with their REAL known-input diversity and trace caps
    scen = [
        Scenario("tree KDF top seed, one derivation (8 uses)", 8, 1, "seq_b"),
        Scenario("tree KDF sub-seed, one derivation (9 uses)", 9, 1, "tree_group"),
        Scenario("tree KDF sub-seed, keygen + sign (9 inputs, measured twice)", 9, 2, "tree_group"),
        Scenario("flat KDF, one derivation (65 uses)", 65, 1, "seq_b"),
        Scenario("flat KDF, keygen + sign (65 inputs, measured twice)", 65, 2, "seq_b"),
        Scenario("Merkle master seed h=10, flat (65 x 1024 = 66,560 uses; simulated with 1000)", 1000, 1, "ab"),
        Scenario("forward tree: every secret absorbed once (1 trace)", 1, 1, "ab"),
        Scenario("forward tree: absorbed once, measured twice (2 traces)", 2, 1, "ab"),
    ]
    srows: list[dict[str, Any]] = []
    runs = 24 if not quick else 6
    for sc in scen:
        for model in models:
            for sigma in ([0.0, 1.0, 2.0] if not quick else [1.0]):
                n_runs = runs if sc.traces < 500 else max(5, runs // 3)
                outs = [sca_trial(rng, mid, sc.traces, sigma, model, sc.rep, sc.inputs) for _ in range(n_runs)]
                ok = sum(o[0] for o in outs)
                lo, hi = wilson(ok, n_runs)
                srows.append({**sc._asdict(), "model": model, "sigma": sigma, "runs": n_runs, "full_key_success": ok / n_runs, "ci95": [lo, hi],
                              "residual_bits_mean": float(np.mean([o[2] for o in outs]))})
    out = {"what": "sequential byte-wise first-order CPA on the real SHA-256 PRF block, Hamming-weight leakage + Gaussian noise (SIMULATION; greedy attacker = lower bound)",
           "layout": f"ADRS(22) || secret(32) at byte {SECRET_OFF} || padding; models: word = HW of the 32-bit register, byte = HW per byte (8-bit / probing)",
           "grid": grid, "thresholds": thr, "scenarios": srows, "seconds": time.time() - t0,
           "caps": {"tree_per_secret_derivation": 9, "tree_keygen_plus_sign": 18, "flat_per_derivation": 65, "flat_keygen_plus_sign": 130, "merkle_h10_master": 66560}}
    save_json("ai_sca.json", out)
    return out


# ======================================================================================================================
# 3. Profiled (template / deep-learning) attack on one secret byte with an UNKNOWN, non-Hamming-weight leakage function
# ======================================================================================================================
class Device:
    """Hidden leakage function of the target hardware: per-bit weights plus nearest-neighbour bit interactions.
    The attacker does NOT know it (so the Hamming-weight CPA suffers model mismatch); a profiling attacker learns it from a clone."""

    def __init__(self, rng: np.random.Generator):
        self.w = rng.uniform(0.4, 1.6, size=8).astype(np.float32)
        self.pairs = rng.uniform(-0.6, 0.6, size=7).astype(np.float32)

    def leak_byte(self, vals: np.ndarray) -> np.ndarray:
        bits = ((vals[..., None].astype(np.uint32) >> np.arange(8, dtype=np.uint32)) & 1).astype(np.float32)
        return bits @ self.w + (bits[..., :-1] * bits[..., 1:]) @ self.pairs


PROF_ROUNDS = (4, 5, 6)             # leakage window: a/e registers of three rounds, four bytes each -> 24 samples
TARGET_IDX = ((5 - PROF_ROUNDS[0]) * 2 + 1) * 4 + 0   # sample holding byte 0 of e_6 (the value Z = low byte of P_5 + sk[1])


def p_value(midstate: np.ndarray, tmpl: np.ndarray, t: int) -> np.ndarray:
    """P_t = e_{t+1} without the message word W_t, for every trace (uses only W_0..W_{t-1}, i.e. known bytes when t <= 5)."""
    nb = tmpl.shape[0]
    w = schedule(bytes_to_words(tmpl), 16)
    a, b, c, d, e, f, g, h = [np.full(nb, midstate[i], dtype=np.uint32) for i in range(8)]
    for r in range(t):
        t1 = (h + big_sigma1(e) + ch(e, f, g) + K256[r] + w[r]).astype(np.uint32)
        t2 = (big_sigma0(a) + maj(a, b, c)).astype(np.uint32)
        h, g, f, e, d, c, b, a = g, f, e, (d + t1).astype(np.uint32), c, b, a, (t1 + t2).astype(np.uint32)
    return (d + h + big_sigma1(e) + ch(e, f, g) + K256[t]).astype(np.uint32)


def prof_dataset(rng, mid, dev: Device, n: int, sigma: float, fixed_secret: np.ndarray | None = None):
    ia, ib = known_inputs("ab", n, rng)
    tmpl = prf_template(ib, ia)
    full = tmpl.copy()
    secret = rng.integers(0, 256, size=(n, 32), dtype=np.uint8) if fixed_secret is None else np.broadcast_to(fixed_secret, (n, 32))
    full[:, SECRET_OFF:SECRET_OFF + 32] = secret
    _, tr = compress_trace(mid, bytes_to_words(full), 64)
    win = tr[:, PROF_ROUNDS[0]:PROF_ROUNDS[-1] + 1, :]                          # (n, 3, 2)
    bytes_ = np.stack([(win >> (8 * q)) & 255 for q in range(4)], axis=-1)       # (n, 3, 2, 4)
    x = (dev.leak_byte(bytes_) + rng.normal(0, sigma, size=bytes_.shape)).astype(np.float32).reshape(n, -1)
    z = (tr[:, 5, 1] & 255).astype(np.uint8)
    y = ((z[:, None] >> np.arange(8, dtype=np.uint8)) & 1).astype(np.float32)
    return x, y, tmpl, secret


def rank_of(score: np.ndarray, truth: int) -> float:
    eps = 1e-9
    return float((score > score[truth] + eps).sum() + 0.5 * (int((np.abs(score - score[truth]) <= eps).sum()) - 1))


def torch_available() -> bool:
    try:
        import torch  # noqa: F401
        return True
    except (ImportError, OSError):
        return False


def build_torch_model(name: str, n_in: int, n_out: int) -> Any:
    from torch import nn

    class MLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.f = nn.Sequential(nn.Linear(n_in, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, n_out))

        def forward(self, x):
            return self.f(x)

    class CNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.c = nn.Sequential(nn.Conv1d(1, 32, 3, padding=1), nn.GELU(), nn.Conv1d(32, 64, 3, padding=1), nn.GELU(), nn.AdaptiveAvgPool1d(6))
            self.h = nn.Sequential(nn.Flatten(), nn.Linear(64 * 6, 128), nn.GELU(), nn.Linear(128, n_out))

        def forward(self, x):
            return self.h(self.c(x[:, None, :]))

    class TinyTransformer(nn.Module):
        def __init__(self, d: int = 64):
            super().__init__()
            self.emb = nn.Linear(1, d)
            self.pos = nn.Parameter(0.02 * __import__("torch").randn(n_in, d))
            layer = nn.TransformerEncoderLayer(d_model=d, nhead=4, dim_feedforward=128, dropout=0.0, batch_first=True, activation="gelu")
            self.enc = nn.TransformerEncoder(layer, num_layers=2)
            self.out = nn.Linear(d, n_out)

        def forward(self, x):
            z = self.emb(x[..., None]) + self.pos
            return self.out(self.enc(z).mean(dim=1))

    return {"mlp": MLP, "cnn": CNN, "transformer": TinyTransformer}[name]()


def train_torch(name: str, xtr: np.ndarray, ytr: np.ndarray, epochs: int, seed: int):
    """Returns predict(X)->probabilities (numpy). Uses CUDA when available. No DataLoader workers (Windows friendly)."""
    import torch
    torch.manual_seed(seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mu, sd = xtr.mean(0, keepdims=True), xtr.std(0, keepdims=True) + 1e-6
    x = torch.tensor((xtr - mu) / sd, dtype=torch.float32, device=dev)
    y = torch.tensor(ytr, dtype=torch.float32, device=dev)
    model = build_torch_model(name, x.shape[1], y.shape[1]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    steps = epochs * math.ceil(len(x) / 512)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=steps)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    from checkpointing import Checkpoint
    checkpoint = Checkpoint(name, model, opt, sched)
    for epoch in range(checkpoint.state.get("epoch", 0), epochs):
        perm = torch.randperm(len(x), device=dev)
        for i in range(0, len(x), 512):
            idx = perm[i:i + 512]
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(x[idx]), y[idx])
            loss.backward()
            opt.step()
            sched.step()
        checkpoint.save(epoch + 1)
    model.eval()

    def predict(xn: np.ndarray) -> np.ndarray:
        # batched: the transformer on a whole test set at once (40,000 x 256 tokens) needs several GiB of attention memory
        out = []
        with torch.no_grad():
            for start in range(0, len(xn), 2048):
                z = model(torch.tensor((xn[start:start + 2048] - mu) / sd, dtype=torch.float32, device=dev))
                out.append(torch.sigmoid(z).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, y.shape[1]), dtype=np.float32)
    return predict


def window_template_scores(x: np.ndarray, zh: np.ndarray, means: np.ndarray, variances: np.ndarray, jitter: int) -> np.ndarray:
    """Marginal log likelihood on common interior support, with uniform latent shift."""
    from scipy.special import logsumexp

    width = x.shape[1]
    observed = x[:, jitter:width - jitter]
    terms = []
    for shift in range(-jitter, jitter + 1):
        start, end = jitter - shift, width - jitter - shift
        mu = means[zh, start:end]
        var = variances[start:end]
        terms.append(-0.5 * (((observed[None] - mu) ** 2 / var) + np.log(2 * np.pi * var)).sum(axis=-1))
    return np.asarray(logsumexp(np.stack(terms), axis=0)) - math.log(len(terms))


def run_profiled(quick: bool, seed: int = 2, sigmas=(0.5, 1.0, 2.0), robust: bool = False, extended: bool = False) -> dict[str, Any]:
    from sklearn.neural_network import MLPClassifier
    rng = np.random.default_rng(seed)
    mid = prf_midstate(bytes(range(32)), tag_of(32, 16, 1))
    n_prof = 12000 if quick else 60000
    n_atts = [1, 2, 5, 9, 18, 36, 65]
    reps = 20 if quick else 100
    rows = []
    t0 = time.time()
    use_torch = torch_available()
    if extended and not robust:
        raise ValueError("Extended evaluation requires robust mode")
    if robust and not use_torch:
        raise RuntimeError("Robust profiling requires PyTorch")
    for sigma in sigmas:
        dev = Device(rng)
        xp, yp, _, _ = prof_dataset(rng, mid, dev, n_prof, sigma)
        models = {}
        clf = MLPClassifier(hidden_layer_sizes=(128, 128), max_iter=40 if not quick else 25, early_stopping=True, random_state=seed)
        clf.fit(xp, yp)
        models["sklearn_mlp"] = clf.predict_proba
        if use_torch:
            for nm in ("mlp", "cnn", "transformer"):
                models["torch_" + nm] = train_torch(nm, xp, yp, epochs=12 if not quick else 5, seed=seed)
        # Estimate a leakage template using profiling data only, with shrinkage for sparse classes.
        labels = (yp.astype(np.uint16) @ (1 << np.arange(8))).astype(int)
        counts = np.bincount(labels, minlength=256)
        sums = np.bincount(labels, weights=xp[:, TARGET_IDX], minlength=256)
        template = (sums + xp[:, TARGET_IDX].astype(np.float64).mean()) / (counts + 1)
        variance = max(float(np.mean((xp[:, TARGET_IDX] - template[labels]) ** 2)), 1e-6)
        # Profile the complete window, including nuisance samples. Diagonal Gaussian
        # approximation; no target labels or true shifts enter the likelihood.
        extended_profile = None
        if extended:
            means = np.stack([(np.bincount(labels, weights=col, minlength=256) + np.mean(col, dtype=np.float32)) / (counts + 1) for col in xp.T], axis=1)
            variances = np.maximum(np.mean((xp - means[labels]) ** 2, axis=0), 1e-6)
            hw = HW8[labels].astype(np.float64)
            hw_slope, hw_offset = np.linalg.lstsq(np.column_stack((hw, np.ones_like(hw))), xp[:, TARGET_IDX], rcond=None)[0]
            hw_variance = max(float(np.mean((xp[:, TARGET_IDX] - hw_slope * hw - hw_offset) ** 2)), 1e-6)
            extended_profile = (hw_slope, hw_offset, hw_variance, means, variances)
        scenarios = [("matched", dev, sigma, 0)]
        if robust:
            scenarios.extend([("noise_shift", dev, sigma * 2, 0),
                              ("device_shift", Device(rng), sigma, 0),
                              ("misaligned", dev, sigma, 2)])
        for scenario, target, noise, jitter in scenarios:
            # Nested trace budgets on the same independent target secrets.
            acc = defaultdict(list)
            for _ in range(reps):
                secret = rng.integers(0, 256, size=32, dtype=np.uint8)
                x, _, tmpl, _ = prof_dataset(rng, mid, target, max(n_atts), noise, fixed_secret=secret)
                if jitter:
                    shifts = rng.integers(-jitter, jitter + 1, size=len(x))
                    idx = np.arange(x.shape[1])[None, :] - shifts[:, None]
                    x = np.where((idx >= 0) & (idx < x.shape[1]),
                                 np.take_along_axis(x, np.clip(idx, 0, x.shape[1] - 1), axis=1), 0)
                zh = ((p_value(mid, tmpl, 5)[None, :] + np.arange(256, dtype=np.uint32)[:, None]) & 255).astype(np.uint8)
                truth = int(secret[1])
                zbits = (zh[..., None] >> np.arange(8, dtype=np.uint8)) & 1
                scores = {"profiled_template": -(x[None, :, TARGET_IDX] - template[zh]) ** 2 / (2 * variance)}
                if extended_profile is not None:
                    hw_slope, hw_offset, hw_variance, means, variances = extended_profile
                    scores["hw_likelihood"] = -(x[None, :, TARGET_IDX] - (HW8[zh] * hw_slope + hw_offset)) ** 2 / (2 * hw_variance)
                    scores["window_template"] = window_template_scores(x, zh, means, variances, jitter)
                for nm, pred in models.items():
                    pr = np.clip(pred(x), 1e-6, 1 - 1e-6)
                    scores[nm] = (zbits * np.log(pr)[None] + (1 - zbits) * np.log(1 - pr)[None]).sum(axis=2)
                for n_att in n_atts:
                    cpa = pearson(HW8[zh[:, :n_att]], x[:n_att, TARGET_IDX]) if n_att > 2 else np.zeros(256)
                    acc[n_att, "cpa_hw"].append(rank_of(cpa, truth))
                    for nm, score in scores.items():
                        acc[n_att, nm].append(rank_of(score[:, :n_att].sum(axis=1), truth))
            for (n_att, nm), ranks in acc.items():
                r = np.asarray(ranks)
                successes = int((r < 0.5).sum())
                rows.append({"scenario": scenario, "sigma": sigma, "target_sigma": noise, "attack_traces": n_att, "method": nm,
                             "success_rank0": successes / reps, "success_ci95": wilson(successes, reps), "mean_rank": float(r.mean()),
                             "median_rank": float(np.median(r)), "guessing_entropy_bits": float(np.mean(np.log2(r + 1))), "ranks": ranks})
    out = {"what": "Synthetic profiled attack on one SHA-256 PRF secret byte; not physical leakage or full-key recovery",
           "seed": seed, "profiling_traces": n_prof, "reps": reps, "torch": use_torch, "rows": rows, "seconds": time.time() - t0}
    save_json(f"ai_profiled_extended_{seed}.json" if extended else (f"ai_profiled_robust_{seed}.json" if robust else "ai_profiled.json"), out)
    return out


# ======================================================================================================================
# 4. Distinguishers against reduced-round SHA-256 and against the real PRF block (boosted trees, MLP, optional torch)
#    Purpose: a *regression harness with positive controls*. A learner that fails at 64 rounds proves nothing by itself;
#    the harness is only meaningful because the same code does find structure at few rounds, and because an exact algebraic
#    oracle (below) shows how far ahead of "generic ML" a ten-line structural check is.
# ======================================================================================================================
def _bits(words: np.ndarray) -> np.ndarray:
    return np.unpackbits(digest_bytes(words), axis=1)


def _rand_words(rng: np.random.Generator, n: int, k: int) -> np.ndarray:
    return rng.integers(0, 2 ** 32, size=(n, k), dtype=np.uint64).astype(np.uint32)


def structure_check(words: np.ndarray, r: int) -> tuple[np.ndarray, int]:
    """Exact algebraic oracle on the r-round digest (feed-forward is invertible: state = digest - IV).
    SHA-2 identity: e_k = a_k + a_{k-4} - Sigma0(a_{k-1}) - Maj(a_{k-1}, a_{k-2}, a_{k-3}).  The digest carries a_r..a_{r-3} and e_r..e_{r-3};
    solving the identity for k = r, r-1, r-2, r-3 yields a_{r-4}..a_{r-7}; every solved index <= 0 must equal the known IV word.
    Returns (all checks pass per row, number of checks). Zero checks (r >= 8) means: no oracle exists, the answer carries no information."""
    n = words.shape[0]
    s = (words.astype(np.uint32) - IV256[None, :]).astype(np.uint32)
    a = {r: s[:, 0], r - 1: s[:, 1], r - 2: s[:, 2], r - 3: s[:, 3]}
    e = {r: s[:, 4], r - 1: s[:, 5], r - 2: s[:, 6], r - 3: s[:, 7]}
    ok = np.ones(n, dtype=bool)
    nchk = 0
    for idx, ivw in zip((0, -1, -2, -3), IV256[:4]):          # a_0, a_-1, a_-2, a_-3 = initial a, b, c, d
        if idx in a:
            ok &= a[idx] == ivw
            nchk += 1
        else:
            a[idx] = np.full(n, ivw, dtype=np.uint32)
    for idx, ivw in zip((0, -1, -2, -3), IV256[4:]):          # e_0 .. e_-3 = initial e, f, g, h
        if idx in e:
            ok &= e[idx] == ivw
            nchk += 1
    for j in range(4):
        k = r - j
        if k < 1:
            break
        known = (a[k] - big_sigma0(a[k - 1]) - maj(a[k - 1], a[k - 2], a[k - 3])).astype(np.uint32)
        if k - 4 >= 1:
            a[k - 4] = (e[k] - known).astype(np.uint32)       # solve for the hidden earlier a-value
        else:
            ok &= (known + a[k - 4]).astype(np.uint32) == e[k]
            nchk += 1
    return ok, nchk


def ds_digest(rng, r: int, n: int):
    h = n // 2
    real = compress(IV256, _rand_words(rng, h, 16), r)
    words = np.vstack([real, _rand_words(rng, n - h, 8)])
    y = np.r_[np.ones(h, np.int8), np.zeros(n - h, np.int8)]
    p = rng.permutation(n)
    return _bits(words[p]).astype(np.float32), y[p], words[p]


def ds_diff(rng, r: int, n: int):
    w = _rand_words(rng, n, 16)
    y = (rng.random(n) < 0.5).astype(np.int8)
    w2 = w.copy()
    w2[:, 0] ^= np.uint32(1)                                   # single-bit input difference in word 0
    pw = np.where(y[:, None] == 1, w2, _rand_words(rng, n, 16))
    h1, h2 = compress(IV256, w, r), compress(IV256, pw, r)
    return np.hstack([_bits(h1), _bits(h1 ^ h2)]).astype(np.float32), y


def ds_preimage(rng, r: int, n: int, bits=(0, 7, 15, 31)):
    m = _rand_words(rng, n, 1)[:, 0]
    w = np.zeros((n, 16), dtype=np.uint32)
    w[:, 0], w[:, 1], w[:, 15] = m, np.uint32(0x80000000), np.uint32(32)   # SHA-256 padding of a 4-byte message
    x = _bits(compress(IV256, w, r)).astype(np.float32)
    return x, {j: ((m >> np.uint32(j)) & np.uint32(1)).astype(np.int8) for j in bits}


def ds_prf_counter(rng, r: int, n: int, mid: np.ndarray):
    """Real PRF block layout. Label 1: (PRF(s,b), PRF(s,b+1)) with the SAME secret; label 0: independent secrets.
    A secure PRF makes both classes identical; reduced rounds (secret enters only from round 5 on) must show structure."""
    y = (rng.random(n) < 0.5).astype(np.int8)
    s1 = rng.integers(0, 256, size=(n, 32), dtype=np.uint8)
    s2 = np.where(y[:, None] == 1, s1, rng.integers(0, 256, size=(n, 32), dtype=np.uint8))
    b = rng.integers(0, 60000, size=n).astype(np.uint64)

    def out(sec, bb):
        t = prf_template(bb)
        t[:, SECRET_OFF:SECRET_OFF + 32] = sec
        return compress(mid, bytes_to_words(t), r)
    h1, h2 = out(s1, b), out(s2, b + 1)
    return np.hstack([_bits(h1), _bits(h1 ^ h2)]).astype(np.float32), y


def _score(y: np.ndarray, yhat: np.ndarray) -> dict[str, Any]:
    from scipy.stats import binomtest
    n = len(y)
    k = int((y == yhat).sum())
    lo, hi = wilson(k, n)
    p = float(binomtest(k, n, 0.5).pvalue)
    return {"n_test": n, "correct": k, "acc": k / n, "ci95": [lo, hi], "p_value": p, "detected": bool(p < 1e-4 and k / n > 0.5)}


def fit_binary(name: str, xtr, ytr, xte, seed: int, quick: bool) -> np.ndarray:
    if name == "hgb":
        from sklearn.ensemble import HistGradientBoostingClassifier
        m = HistGradientBoostingClassifier(max_iter=60 if quick else 100, learning_rate=0.1, max_leaf_nodes=31, early_stopping=False, random_state=seed)
        m.fit(xtr, ytr)
        return m.predict(xte).astype(np.int8)
    if name == "mlp":
        from sklearn.neural_network import MLPClassifier
        cap = min(len(xtr), 30000)
        m = MLPClassifier(hidden_layer_sizes=(256, 128), max_iter=15 if quick else 30, early_stopping=True, n_iter_no_change=4, random_state=seed)
        m.fit(xtr[:cap], ytr[:cap])
        return m.predict(xte).astype(np.int8)
    pred = train_torch(name[len("torch_"):], xtr, ytr[:, None].astype(np.float32), epochs=4 if quick else 12, seed=seed)
    return (pred(xte)[:, 0] > 0.5).astype(np.int8)


def run_distinguish(quick: bool, seed: int = 3) -> dict[str, Any]:
    t0 = time.time()
    rng = np.random.default_rng(seed)
    rounds = (1, 2, 4, 6, 7, 8, 12, 64) if quick else (1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 16, 64)
    prf_rounds = (2, 5, 6, 8, 12, 64) if quick else (2, 4, 5, 6, 7, 8, 10, 12, 16, 64)
    mlp_rounds = {2, 7, 8, 64} if quick else {2, 4, 6, 7, 8, 12, 64}
    n_tr, n_te = (12000, 10000) if quick else (40000, 40000)
    use_torch = torch_available()
    rows: list[dict[str, Any]] = []
    oracle: list[dict[str, Any]] = []

    def add(exp, rnd, model, y, yhat):
        rows.append({"experiment": exp, "rounds": rnd, "model": model, **_score(y, yhat)})

    def models(rnd, tokens):
        ms = ["hgb"] + (["mlp"] if rnd in mlp_rounds else [])
        if use_torch:
            ms += ["torch_mlp"] + (["torch_transformer"] if tokens <= 256 else [])
        return ms

    mid = prf_midstate(bytes(range(32)), tag_of(32, 16, 1))
    for r in rounds:
        # D1: digest vs uniform random
        xtr, ytr, _ = ds_digest(rng, r, n_tr)
        xte, yte, wte = ds_digest(rng, r, n_te)
        for nm in models(r, 256):
            add("D1_digest_vs_random", r, nm, yte, fit_binary(nm, xtr, ytr, xte, seed, quick))
        ok, nchk = structure_check(wte, r)
        if nchk > 0:
            add("D1_digest_vs_random", r, "algebraic_oracle", yte, ok.astype(np.int8))
        oracle.append({"rounds": r, "checks": nchk, "real_pass_rate": float(ok[yte == 1].mean()), "random_pass_rate": float(ok[yte == 0].mean())})
        if r == 4:                                             # label-shuffle null: the pipeline itself must not manufacture accuracy
            add("D1_label_shuffled_control", r, "hgb", yte, fit_binary("hgb", xtr, rng.permutation(ytr), xte, seed, quick))
        # D2: single-bit input-difference vs random pair
        xtr, ytr = ds_diff(rng, r, n_tr)
        xte, yte = ds_diff(rng, r, n_te)
        for nm in models(r, 512):
            add("D2_differential_pair", r, nm, yte, fit_binary(nm, xtr, ytr, xte, seed, quick))
        # D3: predict input bits from the digest (32-bit message, one block)
        xtr, ybits_tr = ds_preimage(rng, r, n_tr // 2)
        xte, ybits_te = ds_preimage(rng, r, n_te)
        for j in ybits_tr:
            add(f"D3_preimage_bit{j}", r, "hgb", ybits_te[j], fit_binary("hgb", xtr, ybits_tr[j], xte, seed, quick))
    for r in prf_rounds:                                       # D4: counter-adjacent PRF outputs of the real block layout
        xtr, ytr = ds_prf_counter(rng, r, n_tr, mid)
        xte, yte = ds_prf_counter(rng, r, n_te, mid)
        for nm in models(r, 512):
            add("D4_prf_same_secret_counter", r, nm, yte, fit_binary(nm, xtr, ytr, xte, seed, quick))

    # summary: highest round at which each experiment/model is still detected, and the null rows
    frontier: dict[str, int] = {}
    for rw in rows:
        key = f"{rw['experiment']}|{rw['model']}"
        if rw["detected"]:
            frontier[key] = max(frontier.get(key, 0), rw["rounds"])
    null_rows = [rw for rw in rows if rw["rounds"] == 64]
    sh = [rw for rw in rows if rw["experiment"] == "D1_label_shuffled_control"]
    d1_low = [rw for rw in rows if rw["experiment"] == "D1_digest_vs_random" and rw["model"] == "hgb" and rw["rounds"] <= 2]
    orc_ok = all(o["real_pass_rate"] == 1.0 and o["random_pass_rate"] == 0.0 for o in oracle if o["checks"] > 0)
    out = {"what": "learned and algebraic distinguishers against reduced-round SHA-256 (and the real PRF block); detected = binomial p < 1e-4 and accuracy > 0.5",
           "seed": seed, "train": n_tr, "test": n_te, "torch": use_torch, "rows": rows, "oracle": oracle, "frontier_last_detected_round": frontier,
           "controls": {"low_round_positive_control_detected": bool(d1_low) and all(x["detected"] for x in d1_low),
                        "algebraic_oracle_exact": bool(orc_ok),
                        "null_64_rounds_false_detections": [f"{x['experiment']}|{x['model']}" for x in null_rows if x["detected"]],
                        "null_64_rounds_total_tests": len(null_rows),
                        "label_shuffle_detected": any(x["detected"] for x in sh)},
           "seconds": time.time() - t0,
           "note": "torch models are executed only when torch imports" if not use_torch else "torch executed",
           "interpretation": "negative evidence only: the algebraic oracle detects r<=7 with certainty while generic learners stop earlier; failure to distinguish 64 rounds is expected and is not a proof"}
    save_json("ai_distinguish.json", out)
    return out


# ======================================================================================================================
# 5. RAG over the attack knowledge base: BM25 + hashed n-gram embedding (+ optional sentence-transformers) fused with RRF.
#    The "answer" is composed only from KB text and measured test status (no free generation, so it cannot hallucinate evidence).
# ======================================================================================================================
_STOP = {
    'a', 'an', 'the', 'of', 'to', 'in', 'on', 'for', 'and', 'or',
    'is', 'are', 'was', 'be', 'by', 'with', 'from', 'that', 'this', 'it',
    'as', 'at', 'into', 'than', 'then', 'so', 'if', 'when', 'can', 'its',
    'their', 'which', 'who', 'what', 'how', 'does', 'do', 'el', 'la', 'los',
    'las', 'un', 'una', 'unos', 'unas', 'de', 'del', 'al', 'y', 'o',
    'en', 'con', 'por', 'para', 'que', 'como', 'es', 'son', 'se', 'su',
    'sus', 'lo',
}
ES2EN = {
    "falsificar": "forgery", "falsificacion": "forgery", "falsificaciones": "forgery", "fallo": "fault", "fallos": "fault", "falla": "fault", "fallas": "fault",
    "inyeccion": "injection", "reutilizacion": "reuse", "reutilizar": "reuse", "reutiliza": "reuse", "reuso": "reuse", "clave": "key", "claves": "key",
    "firma": "signature", "firmas": "signature", "firmar": "sign", "transaccion": "transaction", "transacciones": "transaction",
    "reenvio": "replay", "reenviar": "replay", "repeticion": "replay", "ataque": "attack", "ataques": "attack", "canal": "channel", "lateral": "side",
    "temporizacion": "timing", "tiempo": "timing", "memoria": "memory", "aleatoriedad": "randomness", "aleatorio": "random", "aleatorios": "random",
    "semilla": "seed", "bloque": "block", "bloques": "block", "proponente": "proposer", "denegacion": "denial", "servicio": "service", "coste": "cost",
    "costo": "cost", "verificacion": "verification", "cuantico": "quantum", "cuantica": "quantum", "mensaje": "message", "mensajes": "message",
    "comprobacion": "checksum", "doble": "double", "gasto": "spend", "cadena": "chain", "copia": "backup", "respaldo": "backup", "restaurar": "restore",
    "indice": "index", "hoja": "leaf", "arbol": "tree", "potencia": "power", "correlacion": "correlation", "neuronal": "neural", "neuronales": "neural",
    "aprendizaje": "learning", "perfilado": "profiled", "colision": "collision", "colisiones": "collision", "truncado": "truncated",
    "modificar": "tamper", "alterar": "tamper", "manipulacion": "tampering", "sustitucion": "substitution", "victima": "victim", "atacante": "attacker",
    "secreto": "secret", "secretos": "secret", "filtracion": "leakage", "fuga": "leakage", "malformado": "malformed", "entrada": "input", "bifurcacion": "fork",
    "multiples": "multi", "objetivo": "target", "objetivos": "target", "parametros": "parameter", "parametro": "parameter", "otra": "another",
}


def norm_text(s: str) -> str:
    s = unicodedata.normalize("NFKD", s.lower())
    return "".join(c for c in s if not unicodedata.combining(c))


def _stem(t: str) -> str:
    if len(t) > 4 and t.endswith("ies"):
        return t[:-3] + "y"
    if len(t) > 3 and t.endswith("s") and not t.endswith("ss"):
        return t[:-1]
    return t


def toks(s: str, glossary: bool = False) -> list[str]:
    out: list[str] = []
    for t in re.findall(r"[a-z0-9]+", norm_text(s)):
        if t in _STOP or len(t) < 2:
            continue
        out.append(_stem(t))
        if glossary and t in ES2EN:
            out.extend(_stem(w) for w in ES2EN[t].split())
    return out


def expand_ids(s: str) -> list[str]:
    out: list[str] = []
    for part in re.split(r"[,\s]+", (s or "").strip()):
        if not part or part.lower() == "none":
            continue
        m = re.fullmatch(r"([A-Z])(\d+)-([A-Z])?(\d+)", part)
        if m:
            out += [f"{m.group(1)}{i:02d}" for i in range(int(m.group(2)), int(m.group(4)) + 1)]
        else:
            out.append(part)
    return out


def load_kb(path: Path = KB_FILE) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    cur = None
    for line in path.read_text(encoding="utf-8").splitlines():
        m = re.match(r"^##\s+(ATK-\d+)\s*\|\s*(.+?)\s*$", line)
        if m:
            cur = {"id": m.group(1), "title": m.group(2)}
            entries.append(cur)
            continue
        m = re.match(r"^-\s+(class|summary|defence|tests|ai|refs|status):\s*(.*)$", line)
        if m and cur is not None:
            cur[m.group(1)] = m.group(2).strip()
    for e in entries:
        e["test_ids"] = expand_ids(e.get("tests", ""))
        e["ai_list"] = [x for x in re.split(r"[,\s]+", e.get("ai", "")) if x]
        e["text"] = " ".join(e.get(k, "") for k in ("title", "class", "summary", "defence", "refs"))
    return entries


class BM25:
    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.docs = [Counter(d) for d in docs]
        self.len = np.array([len(d) for d in docs], dtype=np.float64)
        self.avg = float(self.len.mean())
        df = Counter(t for d in self.docs for t in d)
        n_docs = len(docs)
        self.idf = {t: math.log((n_docs - n + 0.5) / (n + 0.5) + 1.0) for t, n in df.items()}
        self.k1, self.b = k1, b

    def scores(self, q: list[str]) -> np.ndarray:
        s = np.zeros(len(self.docs))
        for t in set(q):
            if t not in self.idf:
                continue
            for i, d in enumerate(self.docs):
                f = d.get(t, 0)
                if f:
                    s[i] += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.len[i] / self.avg))
        return s


class HashedNgram:
    """Embedding-free dense retriever: hashed character 3/4-grams of every word, sublinear tf, idf learned on the KB, cosine similarity."""
    def __init__(self, texts: list[list[str]], dim: int = 4096):
        self.dim = dim
        raw = np.stack([self._tf(t) for t in texts])
        df = (raw > 0).sum(0)
        self.idf = np.log((len(texts) + 1) / (df + 1)) + 1.0
        self.M = self._norm(raw * self.idf)

    def _tf(self, tokens: list[str]) -> np.ndarray:
        v = np.zeros(self.dim)
        for t in tokens:
            p = f"^{t}$"
            for n in (3, 4):
                for i in range(max(0, len(p) - n + 1)):
                    v[zlib.crc32(p[i:i + n].encode()) % self.dim] += 1
        return np.where(v > 0, 1 + np.log(np.maximum(v, 1)), 0.0)

    @staticmethod
    def _norm(mat: np.ndarray) -> np.ndarray:
        return mat / (np.linalg.norm(mat, axis=-1, keepdims=True) + 1e-12)

    def scores(self, q: list[str]) -> np.ndarray:
        return self.M @ self._norm(self._tf(q) * self.idf)


def st_encoder():
    """Optional dense encoder (sentence-transformers) from a LOCAL model path/name in $WOTSBC_EMBED_MODEL. Not executed in the reference sandbox."""
    name = os.environ.get("WOTSBC_EMBED_MODEL")
    if not name:
        return None
    try:
        from sentence_transformers import SentenceTransformer
        dev = "cuda" if torch_available() and __import__("torch").cuda.is_available() else "cpu"
        m = SentenceTransformer(name, device=dev)
        return lambda texts: np.asarray(m.encode(list(texts), normalize_embeddings=True))
    except (ImportError, OSError, ValueError, RuntimeError):
        return None


def rrf(rankings: list[np.ndarray], k: int = 60) -> np.ndarray:
    s = np.zeros(len(rankings[0]))
    for sc in rankings:
        order = np.argsort(-sc, kind="stable")
        rank = np.empty(len(sc), dtype=np.int64)
        rank[order] = np.arange(1, len(sc) + 1)
        s += 1.0 / (k + rank)
    return s


class Retriever:
    def __init__(self, entries: list[dict[str, Any]], glossary: bool = True):
        self.entries, self.glossary = entries, glossary
        tk = [toks(e["text"]) for e in entries]
        self.bm25, self.ng = BM25(tk), HashedNgram(tk)
        self.enc = st_encoder()
        if self.enc is not None:
            self.D = self.enc([e["text"] for e in entries])

    def ranked(self, query: str, mode: str = "hybrid") -> np.ndarray:
        q = toks(query, self.glossary)
        parts = {"bm25": self.bm25.scores(q), "ngram": self.ng.scores(q)}
        if self.enc is not None:
            parts["dense"] = self.D @ self.enc([query])[0]
        sc = rrf(list(parts.values())) if mode == "hybrid" else parts[mode]
        return np.argsort(-sc, kind="stable")

    def search(self, query: str, k: int = 3, mode: str = "hybrid") -> list[dict[str, Any]]:
        return [self.entries[i] for i in self.ranked(query, mode)[:k]]


# Self-authored retrieval benchmark (paraphrases and Spanish; gold = acceptable entries). Small by design: it checks the wiring, not general RAG quality.
RAG_QUERIES = [
    ("en", "can an attacker extend a signed digit vector to a larger message", ["ATK-01"]),
    ("en", "signature on one message gives signatures on every dominating message when no checksum exists", ["ATK-01"]),
    ("en", "verifier recomputes the checksum digits but ignores the admissible window", ["ATK-03"]),
    ("en", "fault makes the signer compute a smaller checksum", ["ATK-14"]),
    ("en", "glitch skips hash iterations so deeper chain elements are revealed", ["ATK-15"]),
    ("en", "two aligned faults defeat the redundant checksum computation", ["ATK-16"]),
    ("en", "what happens when one-time key signs two different messages", ["ATK-05"]),
    ("en", "wallet signs two transactions with the same nonce and key", ["ATK-06", "ATK-05"]),
    ("en", "correlation power analysis of the seed expansion", ["ATK-17"]),
    ("en", "convolutional network learns the leakage of a clone device", ["ATK-18"]),
    ("en", "secret dependent branch leaks through execution time", ["ATK-19"]),
    ("en", "lookup table indexed by secret and cache state", ["ATK-20"]),
    ("en", "secret keys remain in freed memory after signing", ["ATK-21"]),
    ("en", "biased random number generator for key seeds", ["ATK-22"]),
    ("en", "rebroadcast a transaction on a forked network", ["ATK-24", "ATK-23"]),
    ("en", "attacker changes the amount of a signed transfer", ["ATK-25"]),
    ("en", "adversary presents their own valid key to move the victim's funds", ["ATK-26"]),
    ("en", "malicious block proposer includes invalid transactions", ["ATK-27"]),
    ("en", "duplicate the last odd node so two transaction lists share a root", ["ATK-28"]),
    ("en", "flood the mempool with garbage signatures to exhaust validators", ["ATK-29"]),
    ("en", "verification cost varies by message which hurts gas estimation", ["ATK-30"]),
    ("en", "parser crashes on truncated signature bytes", ["ATK-31"]),
    ("en", "neural network tries to tell sha-256 output from random bits", ["ATK-32"]),
    ("en", "restoring a backup reuses a leaf index of the stateful tree", ["ATK-33"]),
    ("en", "Grover speedup against hash chains", ["ATK-11"]),
    ("en", "signature accepted under another parameter set or hash function", ["ATK-08"]),
    ("en", "laser fault injection and rowhammer", ["ATK-36"]),
    ("es", "un fallo en el cálculo del checksum permite falsificar firmas", ["ATK-14"]),
    ("es", "reutilización de la clave de un solo uso en dos firmas", ["ATK-05"]),
    ("es", "doble gasto con dos transacciones del mismo nonce", ["ATK-06", "ATK-05"]),
    ("es", "ataque de canal lateral con redes neuronales perfiladas", ["ATK-18", "ATK-17"]),
    ("es", "reenvío de una transacción antigua", ["ATK-23", "ATK-24"]),
    ("es", "denegación de servicio por verificación costosa", ["ATK-29", "ATK-30"]),
    ("es", "restaurar una copia de respaldo y reutilizar el índice de la hoja", ["ATK-33"]),
    ("es", "el atacante manipula el importe de una transacción firmada", ["ATK-25"]),
    ("es", "fuga de información por tiempo de ejecución dependiente del secreto", ["ATK-19"]),
    ("es", "un proponente malicioso incluye transacciones inválidas en el bloque", ["ATK-27"]),
]


def _ranks(ret: Retriever, mode: str) -> list[int]:
    out = []
    for _, q, gold in RAG_QUERIES:
        order = ret.ranked(q, mode)
        pos = [i + 1 for i, idx in enumerate(order) if ret.entries[idx]["id"] in gold]
        out.append(min(pos) if pos else len(order) + 1)
    return out


def _summ(ranks: list[int]) -> dict[str, Any]:
    r = np.array(ranks)
    return {"n": len(r), "recall@1": float((r <= 1).mean()), "recall@3": float((r <= 3).mean()), "recall@5": float((r <= 5).mean()), "mrr": float((1.0 / r).mean())}


def run_rag() -> dict[str, Any]:
    entries = load_kb()
    langs = np.array([l for l, _, _ in RAG_QUERIES])
    res: dict[str, Any] = {"kb_entries": len(entries), "queries": len(RAG_QUERIES), "dense_encoder": os.environ.get("WOTSBC_EMBED_MODEL") if st_encoder() else None,
                 "chance_recall@1": 1.0 / len(entries), "chance_recall@3": 3.0 / len(entries), "systems": {}}
    per_query: list[dict[str, Any]] = []
    for glossary in (False, True):
        ret = Retriever(entries, glossary=glossary)
        for mode in ("bm25", "ngram", "hybrid"):
            rk = _ranks(ret, mode)
            res["systems"][f"{mode}{'+glossary' if glossary else ''}"] = {"all": _summ(rk), "en": _summ(list(np.array(rk)[langs == "en"])), "es": _summ(list(np.array(rk)[langs == "es"]))}
            if glossary and mode == "hybrid":
                per_query = [{"lang": l, "query": q, "gold": g, "rank": int(r)} for (l, q, g), r in zip(RAG_QUERIES, rk)]
    res["per_query_hybrid_glossary"] = per_query
    res["misses_at_3"] = [x for x in per_query if x["rank"] > 3]
    res["note"] = (f"self-authored {len(RAG_QUERIES)}-query benchmark over the project's own KB (queries are paraphrases, not copied sentences); it tests retrieval wiring and the Spanish "
                   "glossary, not general RAG quality. Answers are templates built only from KB text and measured test status.")
    save_json("ai_rag.json", res)
    return res


def tests_path() -> Path | None:
    env = os.environ.get("WOTSBC_TESTS")
    exe = "wotsbc_tests.exe" if os.name == "nt" else "wotsbc_tests"
    cands = ([Path(env)] if env else []) + [ROOT / "build" / exe, ROOT / "build" / "Release" / exe, ROOT / "build" / "Debug" / exe, ROOT / "cmake-build-release" / exe, ROOT / "cmake-build-debug" / exe]
    return next((c for c in cands if c.exists()), None)


def load_test_status() -> dict[str, bool]:
    for name in ("tests.json", "tests_quick.json"):
        p = REPORTS / name
        if p.exists():
            return {t["id"]: bool(t["pass"]) for t in json.loads(p.read_text(encoding="utf-8"))["tests"]}
    return {}


def compose_answer(e: dict[str, Any], status: dict[str, bool]) -> str:
    ev = ", ".join(f"{t}:{'PASS' if status[t] else 'FAIL'}" if t in status else f"{t}:not-run" for t in e["test_ids"]) or "none (documented limit)"
    lines = [f"[{e['id']}] {e['title']}  (class: {e.get('class', '?')})", f"  attack  : {e.get('summary', '')}", f"  defence : {e.get('defence', '')}", f"  evidence: C++ tests {ev}"]
    if e["ai_list"]:
        lines.append("  ai      : " + ", ".join(f"python ai/wotsbc_ai.py {a}" for a in e["ai_list"]))
    return "\n".join(lines)


def rag_query(q: str, topk: int = 3, run: bool = False) -> int:
    entries = load_kb()
    ret = Retriever(entries, glossary=True)
    status = load_test_status()
    hits = ret.search(q, topk)
    print(f"query: {q}")
    for e in hits:
        print(compose_answer(e, status))
    if run:
        exe = tests_path()
        if exe is None:
            print("wotsbc_tests not built: nothing to run")
            return 1
        ids = []
        for e in hits[:2]:
            ids += [t for t in e["test_ids"] if t not in ids]
        print(f"running {len(ids[:12])} related C++ tests (--filter per id):")
        bad = 0
        for t in ids[:12]:
            tmp = REPORTS / "_rag_run.json"
            REPORTS.mkdir(parents=True, exist_ok=True)
            r = subprocess.run([str(exe), "--filter", t, "--quick", "--json", str(tmp)], check=False, capture_output=True, text=True)
            ok = r.returncode == 0
            bad += 0 if ok else 1
            print(f"  {t}: {'PASS' if ok else 'FAIL'}")
        tmp = REPORTS / "_rag_run.json"
        if tmp.exists():
            tmp.unlink()
        return 1 if bad else 0
    return 0


def run_cpp(quick: bool) -> dict[str, Any]:
    exe = tests_path()
    if exe is None:
        return {"ran": False, "reason": "build/wotsbc_tests not found (build it with CMake first)"}
    REPORTS.mkdir(parents=True, exist_ok=True)
    out = REPORTS / ("tests_quick.json" if quick else "tests.json")
    r = subprocess.run([str(exe)] + (["--quick"] if quick else []) + ["--json", str(out)], check=False, capture_output=True, text=True)
    return {"ran": True, "rc": r.returncode, "summary": (r.stdout.strip().splitlines() or [""])[-1], "report": str(out.relative_to(ROOT))}


# ======================================================================================================================
# 6. Coverage: threat (kb/attacks.md) -> C++ tests (reports/tests.json) -> AI experiments (reports/ai_*.json)
# ======================================================================================================================
def run_coverage() -> dict[str, Any]:
    entries = load_kb()
    status = load_test_status()
    suite = {}
    for name in ("tests.json", "tests_quick.json"):
        p = REPORTS / name
        if p.exists():
            d = json.loads(p.read_text(encoding="utf-8"))
            suite = {k: d[k] for k in ("suite", "version", "quick", "seed", "passed", "failed")}
            break
    ai_have = {n: (REPORTS / f"ai_{n}.json").exists() for n in ("sca", "profiled", "distinguish", "rag")}
    referenced: set[str] = {t for e in entries for t in e["test_ids"]}
    unknown: list[str] = sorted(t for t in referenced if t not in status)
    unmapped: list[str] = sorted(t for t in status if t not in referenced)
    rows = []
    for e in entries:
        ids = e["test_ids"]
        passed = sum(1 for t in ids if status.get(t))
        if e.get("status") == "limit":
            st = "LIMIT (documented, not claimed)"
        elif not ids:
            st = "NO TEST"
        elif passed == len(ids):
            st = "covered"
        else:
            st = "FAILING"
        miss_ai = [a for a in e["ai_list"] if not ai_have.get(a, False)]
        rows.append({"id": e["id"], "title": e["title"], "class": e.get("class", ""), "tests": ids, "tests_passed": passed, "ai": e["ai_list"], "ai_reports_missing": miss_ai, "status": st})
    cnt = Counter(r["status"].split()[0] for r in rows)
    md = ["# WOTS+BC Sigma threat coverage", "",
          "Generated by `python ai/wotsbc_ai.py coverage` from `kb/attacks.md`, `reports/tests.json` and `reports/ai_*.json`. Coverage means *a test exercises the mitigation*; it is not a proof.", ""]
    if suite:
        md.append(f"Battery: {suite['passed']} passed, {suite['failed']} failed ({suite['suite']} {suite['version']}, seed {suite['seed']}, quick={suite['quick']}).")
        md.append("")
    md += ["| ID | Threat | Class | C++ tests (pass/total) | AI experiments | Status |", "|---|---|---|---|---|---|"]
    for r in rows:
        ai = ", ".join(r["ai"]) + (" (report missing: " + ", ".join(r["ai_reports_missing"]) + ")" if r["ai_reports_missing"] else "") if r["ai"] else "-"
        md.append(f"| {r['id']} | {r['title']} | {r['class']} | {r['tests_passed']}/{len(r['tests'])} | {ai} | {r['status']} |")
    md += ["", f"Threats: {len(rows)}; covered {cnt.get('covered', 0)}; documented limits {cnt.get('LIMIT', 0)}; no test {cnt.get('NO', 0)}; failing {cnt.get('FAILING', 0)}.", ""]
    md.append("Tests not tied to a specific threat (functional correctness, statistics, performance): " + (", ".join(unmapped) if unmapped else "none") + ".")
    md.append("Test ids referenced by the KB but absent from the report: " + (", ".join(unknown) if unknown else "none") + ".")
    (REPORTS / "coverage.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    out = {"suite": suite, "threats": rows, "unmapped_tests": unmapped, "unknown_test_ids": unknown, "counts": dict(cnt), "ai_reports_present": ai_have}
    save_json("coverage.json", out)
    return out

def _print_distinguish(r: dict[str, Any]) -> None:
    print(f"distinguishers (torch: {r['torch']}); detected = p<1e-4 and acc>0.5; '*' marks detection; n_test={r['test']}")
    exps = sorted({str(x["experiment"]) for x in r["rows"]})
    for ex in exps:
        for md in sorted({str(x["model"]) for x in r["rows"] if str(x["experiment"]) == ex}):
            cells = [
                f"r{x['rounds']}={x['acc']:.3f}{'*' if x['detected'] else ''}"
                for x in sorted(r["rows"], key=lambda z: int(z["rounds"]))
                if str(x["experiment"]) == ex and str(x["model"]) == md
            ]
            print(f"  {ex[:28]:28s} {md[:16]:16s} " + " ".join(cells))
    print("controls:", json.dumps(r["controls"]))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["selfcheck", "sca", "profiled", "profiled-robust", "profiled-extended", "distinguish", "rag", "coverage", "cpp", "all"])
    ap.add_argument("--quick", action="store_true", help="short run (smaller grids / fewer repetitions)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--query", type=str, default=None, help="rag: free-text attack description (EN or ES); prints matching KB entries with measured evidence")
    ap.add_argument("--topk", type=int, default=3)
    ap.add_argument("--run", action="store_true", help="rag --query: also run the related C++ tests (needs build/wotsbc_tests)")
    args = ap.parse_args()
    RUN_OPTIONS["quick"] = bool(args.quick)
    if args.cmd == "selfcheck":
        return 0 if selfcheck()["hashlib_ok"] else 1
    if args.cmd == "sca":
        r = run_sca(args.quick, args.seed)
        print("traces needed for >=90% full-key recovery (grid, favourable known-input diversity):")
        for t in r["thresholds"]:
            print(f"  {t['model']:4s} sigma={t['sigma']:<4} -> {t['traces_for_90pct']}")
        print("design scenarios (real input diversity, trace caps):")
        for row in r["scenarios"]:
            print(f"  {row['name'][:66]:66s} {row['model']:4s} sigma={row['sigma']:<4} success={row['full_key_success']:.2f} residual={row['residual_bits_mean']:5.1f} bits (n={row['runs']})")
        return 0
    if args.cmd in ("profiled", "profiled-robust", "profiled-extended"):
        r = run_profiled(args.quick, args.seed, robust=args.cmd != "profiled", extended=args.cmd == "profiled-extended")
        print(f"profiled attack (torch: {r['torch']}), rank over 256 hypotheses, success = rank 0:")
        for sg in sorted({float(x['sigma']) for x in r['rows']}):
            for n in (5, 18, 65):
                line = [f"{x['method']}={x['success_rank0']:.2f}/{x['mean_rank']:.0f}" for x in r['rows'] if x['sigma'] == sg and x['attack_traces'] == n and x['scenario'] == 'matched']
                print(f"  sigma={sg:<4} N={n:<3} " + "  ".join(line))
        return 0
    if args.cmd == "distinguish":
        _print_distinguish(run_distinguish(args.quick, args.seed))
        return 0
    if args.cmd == "rag":
        if args.query:
            return rag_query(args.query, args.topk, args.run)
        r = run_rag()
        print(f"RAG benchmark: {r['queries']} queries over {r['kb_entries']} KB entries (chance recall@1 = {r['chance_recall@1']:.3f}, recall@3 = {r['chance_recall@3']:.3f})")
        for nm, v in r["systems"].items():
            a = v["all"]
            print(f"  {nm:16s} R@1={a['recall@1']:.2f} R@3={a['recall@3']:.2f} R@5={a['recall@5']:.2f} MRR={a['mrr']:.2f} | EN R@3={v['en']['recall@3']:.2f} | ES R@3={v['es']['recall@3']:.2f}")
        for m in r["misses_at_3"]:
            print(f"  miss@3: [{m['lang']}] {m['query']!r} gold={m['gold']} rank={m['rank']}")
        return 0
    if args.cmd == "cpp":
        r = run_cpp(args.quick)
        print(r)
        return 0 if r.get("rc", 1) == 0 else 1
    if args.cmd == "coverage":
        r = run_coverage()
        print(f"coverage: {r['counts']}; unknown test ids: {r['unknown_test_ids']}; unmapped tests: {len(r['unmapped_tests'])}; written reports/coverage.md")
        return 1 if r["unknown_test_ids"] or r["counts"].get("FAILING", 0) else 0
    if args.cmd == "all":
        rc = 0
        print("== selfcheck"); rc |= 0 if selfcheck()["hashlib_ok"] else 1
        print("== cpp battery"); c = run_cpp(args.quick); print(c); rc |= 0 if c.get("rc", 0) == 0 else 1
        print("== sca"); r = run_sca(args.quick, args.seed); print(f"  scenarios: {len(r['scenarios'])}")
        print("== profiled"); r = run_profiled(args.quick, args.seed); print(f"  rows: {len(r['rows'])}")
        print("== distinguish"); _print_distinguish(run_distinguish(args.quick, args.seed))
        print("== rag"); r = run_rag(); print(f"  hybrid+glossary: {r['systems']['hybrid+glossary']['all']}")
        print("== coverage"); r = run_coverage(); print(f"  {r['counts']} unknown={r['unknown_test_ids']}"); rc |= 1 if r["unknown_test_ids"] else 0
        return rc
    return 0


if __name__ == "__main__":
    sys.exit(main())
