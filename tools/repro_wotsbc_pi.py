"""Reproduce the numeric example of the DSAW-pi paper (Section 5) from the extracted text.

Goal: check what the scheme really computes, with no external dependencies.
Usage: python3 -I repro_wotsbc_pi.py /path/to/paper.txt
"""
import re
import struct
import sys

K256 = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2]
STD_IV = [0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19]
M32 = 0xFFFFFFFF


def rotr(x, n):
    return ((x >> n) | (x << (32 - n))) & M32


def compress(h, block):
    w = list(struct.unpack(">16I", block)) + [0] * 48
    for i in range(16, 64):
        s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3)
        s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10)
        w[i] = (w[i - 16] + s0 + w[i - 7] + s1) & M32
    a, b, c, d, e, f, g, hh = h
    for i in range(64):
        s1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25)
        ch = (e & f) ^ (~e & g)
        t1 = (hh + s1 + ch + K256[i] + w[i]) & M32
        s0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22)
        mj = (a & b) ^ (a & c) ^ (b & c)
        t2 = (s0 + mj) & M32
        hh, g, f, e, d, c, b, a = g, f, e, (d + t1) & M32, c, b, a, (t1 + t2) & M32
    return [(x + y) & M32 for x, y in zip(h, [a, b, c, d, e, f, g, hh])]


def sha256_iv(data, iv):
    h = list(iv)
    msg = data + b"\x80" + b"\x00" * ((55 - len(data)) % 64) + struct.pack(">Q", len(data) * 8)
    for i in range(0, len(msg), 64):
        h = compress(h, msg[i:i + 64])
    return struct.pack(">8I", *h)


def pi_fraction_bits(bits):
    """floor(pi * 2^bits) via Machin's formula in integer arithmetic."""
    guard = 64
    one = 1 << (bits + guard)

    def arctan_inv(x):
        total = term = one // x
        x2 = x * x
        n, sign = 1, 1
        while term:
            term //= x2
            n += 2
            sign = -sign
            total += sign * (term // n)
        return total

    pi = 4 * (4 * arctan_inv(5) - arctan_inv(239))
    return pi >> guard


def main(path):
    with open(path, encoding="utf-8", errors="replace") as file:
        txt = file.read().replace("ﬀ", "ff")
    toks = re.findall(r"(?<![0-9a-f])[0-9a-f]{64}(?![0-9a-f])", txt)
    print("64-hex tokens found:", len(toks))
    x, k = toks[0], toks[1]
    ys = toks[2:34]
    z_paper = toks[34]
    a_paper = toks[35:67]
    h_words = re.findall(r"= ([0-9a-f]{8})", txt[txt.find("Regarding the values employed"):txt.find("Regarding the private keys")])
    h_words = h_words[-8:]
    print("H words:", h_words)
    # --- IV from k * pi ---
    pi_bits = pi_fraction_bits(1024)
    prod = int(k, 16) * pi_bits
    frac = prod & ((1 << 1024) - 1)
    iv_int = frac >> (1024 - 256)
    iv_words = [(iv_int >> (32 * (7 - i))) & M32 for i in range(8)]
    print("IV derived from k*pi :", " ".join(f"{w:08x}" for w in iv_words))
    print("IV printed in paper  :", " ".join(h_words))
    ok_iv = [f"{w:08x}" for w in iv_words] == h_words
    print("IV reproduced:", ok_iv)
    iv = [int(w, 16) for w in h_words]  # use the paper's values regardless
    # --- chains ---
    xb = bytes.fromhex(x)
    sig_ok, z_parts = 0, []
    for i in range(32):
        y = bytes.fromhex(ys[i])
        cur = y
        for _ in range(xb[i]):
            cur = sha256_iv(cur, iv)
        if cur.hex() == a_paper[i]:
            sig_ok += 1
        cur = y
        for _ in range(256):
            cur = sha256_iv(cur, iv)
        z_parts.append(cur)
    z = sha256_iv(b"".join(z_parts), iv).hex()
    print(f"signature elements reproduced: {sig_ok} / 32")
    print("public key z reproduced:", z == z_paper, z[:16], z_paper[:16])
    # --- what a verifier (who must know k) can do: forward-extend a chain ---
    # chain extension test: from a_i (b_i steps) to b_i+1 steps equals H(a_i)
    y0 = bytes.fromhex(ys[0])
    cur = y0
    for _ in range(xb[0] + 1):
        cur = sha256_iv(cur, iv)
    ext = sha256_iv(bytes.fromhex(a_paper[0]), iv)
    print("forward extension from the published a_1 gives the chain element b_1+1:", ext == cur)
    # --- the verifier input list of the paper's algorithm ---
    print("Verification needs the secret IV (k): the verifier can therefore always extend chains.")


if __name__ == "__main__":
    main(sys.argv[1])
