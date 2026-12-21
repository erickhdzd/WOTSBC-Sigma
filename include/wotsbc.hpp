// SPDX-License-Identifier: MIT
// wotsbc.hpp - WOTS+BC Sigma reference library (header-only, C++23; builds as C++26 with -std=c++26 / -std=c++2c)
//
// WOTS+BC Sigma = WOTS+ with a *banded* checksum, dual-path checksum verification, parameter-bound tweakable
// hashing, a bounded-use key-derivation tree and a ratchet-account blockchain layer.
// Everything lives in this one header on purpose (few files -> easy to debug and maintain).
//
// Sections:  1 utilities | 2 SHA-256 / SHAKE-256 | 3 parameters | 4 encodings | 5 tweakable hashes
//            6 WOTS+ | 7 stateful index + Merkle | 8 analysis | 9 ledger / wallet / network
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <expected>
#include <filesystem>
#include <format>
#include <functional>
#include <fstream>
#include <initializer_list>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <ranges>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <bcrypt.h>
#include <io.h>
#else
#include <sys/random.h>
#include <unistd.h>
#endif

#if defined(WOTSBC_CTGRIND) && __has_include(<valgrind/memcheck.h>)
#include <valgrind/memcheck.h>
#endif

#define WOTSBC_VERSION "1.0.0"

namespace wotsbc {

using u8 = std::uint8_t;
using u16 = std::uint16_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;
using Bytes = std::vector<u8>;
using ByteView = std::span<const u8>;

// ======================================================================================================
// 1. Utilities: errors, contracts, hex, wiping, constant-time compare, RNGs, fault-injection hooks
// ======================================================================================================
struct WotsbcError : std::runtime_error { using std::runtime_error::runtime_error; };
struct FaultDetected : WotsbcError { using WotsbcError::WotsbcError; };
struct KeyReuseError : WotsbcError { using WotsbcError::WotsbcError; };
struct ContractError : std::logic_error { using std::logic_error::logic_error; };

namespace detail {
[[noreturn]] inline void contract_fail(const char* c, const char* f, int l) {
  throw ContractError(std::string("contract violated: ") + c + " (" + f + ":" + std::to_string(l) + ")");
}
// Copy of v[off, off+len): bounds-checked through span, no iterator/ptrdiff_t arithmetic at call sites.
[[nodiscard]] inline Bytes slice(ByteView v, const size_t off, const size_t len) {
  const auto s = v.subspan(off, len);
  return Bytes(s.begin(), s.end());
}
inline void append(Bytes& out, ByteView v) { out.insert(out.end(), v.begin(), v.end()); }
}  // namespace detail

// C++26 contracts (P2900) are opt-in (-DWOTSBC_USE_CONTRACTS with GCC >= 16 -fcontracts); default = portable check.
#if defined(WOTSBC_USE_CONTRACTS)
#define WOTSBC_EXPECTS(c) contract_assert(c)
#else
#define WOTSBC_EXPECTS(c) \
  do { if (!(c)) ::wotsbc::detail::contract_fail(#c, __FILE__, __LINE__); } while (0)
#endif

inline std::string to_hex(ByteView v) {
  static const char* d = "0123456789abcdef";
  std::string s(v.size() * 2, '0');
  for (size_t i = 0; i < v.size(); ++i) { s[2 * i] = d[v[i] >> 4]; s[2 * i + 1] = d[v[i] & 15]; }
  return s;
}
inline Bytes from_hex(std::string_view s) {
  auto nib = [](char c) -> int {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
  };
  if (s.size() % 2) throw WotsbcError("odd-length hex");
  Bytes out;
  out.reserve(s.size() / 2);
  for (size_t i = 0; i < s.size(); i += 2) {
    const int a = nib(s[i]);
    const int b = nib(s[i + 1]);
    if (a < 0 || b < 0) throw WotsbcError("bad hex digit");
    out.push_back(static_cast<u8>(a << 4 | b));
  }
  return out;
}

inline void secure_wipe(void* p, size_t n) noexcept {
  const auto v = static_cast<volatile u8*>(p);
  for (size_t i = 0; i < n; ++i) v[i] = 0;
  std::atomic_signal_fence(std::memory_order_seq_cst);
}
inline bool ct_equal(ByteView a, ByteView b) noexcept {
  if (a.size() != b.size()) return false;
  volatile u8 acc = 0;
  for (size_t i = 0; i < a.size(); ++i) acc = static_cast<u8>(acc | (a[i] ^ b[i]));
  return acc == 0;
}

inline void store_be32(u8* p, const u32 v) { p[0] = static_cast<u8>(v >> 24); p[1] = static_cast<u8>(v >> 16); p[2] = static_cast<u8>(v >> 8); p[3] = static_cast<u8>(v); }
inline void store_be64(u8* p, const u64 v) { store_be32(p, static_cast<u32>(v >> 32)); store_be32(p + 4, static_cast<u32>(v)); }
inline u32 load_be32(const u8* p) { return (static_cast<u32>(p[0]) << 24) | (static_cast<u32>(p[1]) << 16) | (static_cast<u32>(p[2]) << 8) | static_cast<u32>(p[3]); }
inline u64 load_be64(const u8* p) { return (static_cast<u64>(load_be32(p)) << 32) | load_be32(p + 4); }

// OS entropy: getrandom(2) on Linux, BCryptGenRandom on Windows.
inline void os_random(u8* p, size_t n) {
#if defined(_WIN32)
  if (BCryptGenRandom(nullptr, p, static_cast<ULONG>(n), BCRYPT_USE_SYSTEM_PREFERRED_RNG) != 0)
    throw WotsbcError("BCryptGenRandom failed");
#else
  size_t off = 0;
  while (off < n) {
    ssize_t r = ::getrandom(p + off, n - off, 0);
    if (r < 0) { if (errno == EINTR) continue; throw WotsbcError("getrandom failed"); }
    off += static_cast<size_t>(r);
  }
#endif
}
inline Bytes os_random_bytes(const size_t n) { Bytes b(n); os_random(b.data(), n); return b; }

// Deterministic PRNG for reproducible experiments / tests (NOT for keys).
class Xoshiro256 {
 public:
  explicit Xoshiro256(const u64 seed = 0x9E3779B97F4A7C15ull) {
    u64 x = seed;
    for (auto& v : s_) {
      x += 0x9E3779B97F4A7C15ull;
      u64 z = x;
      z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
      z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
      v = z ^ (z >> 31);
    }
  }
  u64 next() {
    const u64 r = std::rotl(s_[1] * 5, 7) * 9;
    const u64 t = s_[1] << 17;
    s_[2] ^= s_[0]; s_[3] ^= s_[1]; s_[1] ^= s_[2]; s_[0] ^= s_[3];
    s_[2] ^= t; s_[3] = std::rotl(s_[3], 45);
    return r;
  }
  u64 below(const u64 n) {
    WOTSBC_EXPECTS(n > 0);
    const u64 limit = UINT64_MAX - UINT64_MAX % n;
    u64 x;
    do { x = next(); } while (x >= limit);
    return x % n;
  }
  double uniform() { return static_cast<double>(next() >> 11) * (1.0 / 9007199254740992.0); }
  double normal() {
    double u1 = uniform(); if (u1 < 1e-300) u1 = 1e-300;
    return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * uniform());
  }
  void fill(u8* p, const size_t n) {
    size_t i = 0;
    while (i + 8 <= n) { u64 v = next(); std::memcpy(p + i, &v, 8); i += 8; }
    if (i < n) { const u64 v = next(); std::memcpy(p + i, &v, n - i); }
  }
  Bytes bytes(const size_t n) { Bytes b(n); fill(b.data(), n); return b; }
 private:
  u64 s_[4]{};
};

// Fault-injection points (compiled in only with -DWOTSBC_FAULT_INJECTION; no-ops otherwise).
enum FaultPoint : int {
  FP_ACC = 1, FP_ACC2 = 2, FP_FINAL = 3, FP_DIGIT = 4, FP_CLO = 5, FP_CHAIN_STEPS = 6
};
#ifdef WOTSBC_FAULT_INJECTION
struct FaultPlan {
  int point = -1; u32 occurrence = 0; int kind = 0;  // kind: 0 bit flip, 1 stuck-at-zero, 2 +1 (skip/extra step), 3 -1
  u32 bit = 0; u32 seen = 0; bool fired = false;
};
inline thread_local FaultPlan g_fault;   // first fault of a (possibly double-fault) adversary
inline thread_local FaultPlan g_fault2;  // optional second, independent fault
inline u64 apply_fault(FaultPlan& f, const int id, const u64 v) {
  if (f.point == id && !f.fired && f.seen++ == f.occurrence) {
    f.fired = true;
    switch (f.kind) {
      case 0: return v ^ (1ull << (f.bit & 63));
      case 1: return 0;
      case 3: return v - 1;
      default: return v + 1;
    }
  }
  return v;
}
inline u64 fault_point(int id, u64 v) { return apply_fault(g_fault2, id, apply_fault(g_fault, id, v)); }
#else
constexpr u64 fault_point(int, u64 v) noexcept { return v; }
#endif

// Constant-time verification hooks (valgrind "ctgrind" method). With -DWOTSBC_CTGRIND (and valgrind headers) secrets can be marked
// undefined so that memcheck reports any secret-dependent branch or index; public outputs are declassified at the point they are
// published. Without the flag both hooks compile to nothing.
#if defined(WOTSBC_CTGRIND) && __has_include(<valgrind/memcheck.h>)
inline constexpr bool kCtgrind = true;
inline void ct_poison(void* p, size_t n) { VALGRIND_MAKE_MEM_UNDEFINED(p, n); }
inline void ct_declassify(void* p, size_t n) { VALGRIND_MAKE_MEM_DEFINED(p, n); }
inline bool ct_running_on_valgrind() { return RUNNING_ON_VALGRIND != 0; }
#else
inline constexpr bool kCtgrind = false;
inline void ct_poison(void*, size_t) noexcept {}
inline void ct_declassify(void*, size_t) noexcept {}
inline bool ct_running_on_valgrind() noexcept { return false; }
#endif

// Instrumentation (tests / experiments): hash-call counter and per-secret PRF usage recorder.
inline thread_local u64 g_ops = 0;
inline thread_local std::map<std::string, u32>* g_prf_use = nullptr;

// ======================================================================================================
// 2. SHA-256 (with midstate export and a reduced-round lab mode) and SHAKE-256
// ======================================================================================================
class Sha256 {
 public:
  static constexpr size_t kBlock = 64, kDigest = 32;
  using State = std::array<u32, 8>;
  static constexpr State kIV = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                                0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
  Sha256() { reset(); }
  void reset() { h_ = kIV; total_ = 0; blen_ = 0; }
  static Sha256 from_state(const State& s, u64 total_len) {
    WOTSBC_EXPECTS(total_len % kBlock == 0);
    Sha256 x; x.h_ = s; x.total_ = total_len; x.blen_ = 0; return x;
  }
  [[nodiscard]] const State& state() const { return h_; }
  [[nodiscard]] u64 total() const { return total_; }
  void update(const u8* p, size_t n) {
    total_ += n;
    if (blen_ && n) {
      size_t t = std::min(n, kBlock - blen_);
      std::memcpy(buf_ + blen_, p, t); blen_ += t; p += t; n -= t;
      if (blen_ == kBlock) { compress(h_, buf_); blen_ = 0; }
    }
    while (n >= kBlock) { compress(h_, p); p += kBlock; n -= kBlock; }
    if (n) { std::memcpy(buf_, p, n); blen_ = n; }
  }
  void update(const ByteView v) { update(v.data(), v.size()); }
  std::array<u8, 32> finish() {
    const u64 bits = total_ * 8;
    u8 pad[72] = {0x80};
    const size_t padlen = (blen_ < 56) ? (56 - blen_) : (120 - blen_);
    store_be64(pad + padlen, bits);
    update(pad, padlen + 8);
    std::array<u8, 32> out{};
    for (int i = 0; i < 8; ++i) store_be32(out.data() + 4 * i, h_[i]);
    return out;
  }
  static std::array<u8, 32> hash(ByteView v) { Sha256 s; s.update(v); return s.finish(); }
  static void compress(State& h, const u8* block, int rounds = 64) { run<false>(h, block, rounds, nullptr); }
  // Lab: also records a_{r+1}, e_{r+1} after every round (ae has 2*rounds entries). Used by the SCA simulator.
  static void compress_trace(State& h, const u8* block, u32* ae, int rounds = 64) { run<true>(h, block, rounds, ae); }
 private:
  static constexpr std::array<u32, 64> kK = {
      0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
      0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
      0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
      0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
      0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
      0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
      0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
      0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};
  template <bool Trace>
  static void run(State& h, const u8* p, int rounds, u32* ae) {
    u32 w[64];
    for (int i = 0; i < 16; ++i) w[i] = load_be32(p + 4 * i);
    for (int i = 16; i < 64; ++i) {
      const u32 s0 = std::rotr(w[i - 15], 7) ^ std::rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
      const u32 s1 = std::rotr(w[i - 2], 17) ^ std::rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
      w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    u32 a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
    for (int i = 0; i < rounds; ++i) {
      const u32 S1 = std::rotr(e, 6) ^ std::rotr(e, 11) ^ std::rotr(e, 25);
      const u32 ch = (e & f) ^ (~e & g);
      const u32 t1 = hh + S1 + ch + kK[i] + w[i];
      const u32 S0 = std::rotr(a, 2) ^ std::rotr(a, 13) ^ std::rotr(a, 22);
      const u32 mj = (a & b) ^ (a & c) ^ (b & c);
      const u32 t2 = S0 + mj;
      hh = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
      if constexpr (Trace) { ae[2 * i] = a; ae[2 * i + 1] = e; }
    }
    h[0] += a; h[1] += b; h[2] += c; h[3] += d; h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
  }
  State h_{};
  u64 total_ = 0;
  u8 buf_[kBlock]{};
  size_t blen_ = 0;
};

inline std::array<u8, 32> hmac_sha256(const ByteView key, const ByteView msg) {
  u8 k[64] = {0};
  if (key.size() > 64) { auto d = Sha256::hash(key); std::memcpy(k, d.data(), 32); }
  else if (!key.empty()) std::memcpy(k, key.data(), key.size());
  u8 ipad[64], opad[64];
  for (int i = 0; i < 64; ++i) { ipad[i] = k[i] ^ 0x36; opad[i] = k[i] ^ 0x5c; }
  Sha256 in; in.update(ipad, 64); in.update(msg);
  const auto ih = in.finish();
  Sha256 out; out.update(opad, 64); out.update(ih.data(), 32);
  return out.finish();
}

class Shake256 {
 public:
  void absorb(const u8* p, const size_t n) {
    WOTSBC_EXPECTS(!squeezing_);
    for (size_t i = 0; i < n; ++i) {
      st_[pos_ >> 3] ^= static_cast<u64>(p[i]) << (8 * (pos_ & 7));
      if (++pos_ == kRate) { keccakf(st_); pos_ = 0; }
    }
  }
  void absorb(const ByteView v) { absorb(v.data(), v.size()); }
  void squeeze(u8* out, const size_t n) {
    if (!squeezing_) {
      st_[pos_ >> 3] ^= static_cast<u64>(0x1F) << (8 * (pos_ & 7));
      st_[(kRate - 1) >> 3] ^= static_cast<u64>(0x80) << (8 * ((kRate - 1) & 7));
      keccakf(st_); pos_ = 0; squeezing_ = true;
    }
    for (size_t i = 0; i < n; ++i) {
      if (pos_ == kRate) { keccakf(st_); pos_ = 0; }
      out[i] = static_cast<u8>(st_[pos_ >> 3] >> (8 * (pos_ & 7)));
      ++pos_;
    }
  }
  static Bytes xof(const ByteView in, const size_t outlen) {
    Shake256 s; s.absorb(in); Bytes o(outlen); s.squeeze(o.data(), outlen); return o;
  }
 private:
  static constexpr size_t kRate = 136;
  static void keccakf(std::array<u64, 25>& st) {
    static constexpr u64 rndc[24] = {
        0x0000000000000001ull, 0x0000000000008082ull, 0x800000000000808aull, 0x8000000080008000ull,
        0x000000000000808bull, 0x0000000080000001ull, 0x8000000080008081ull, 0x8000000000008009ull,
        0x000000000000008aull, 0x0000000000000088ull, 0x0000000080008009ull, 0x000000008000000aull,
        0x000000008000808bull, 0x800000000000008bull, 0x8000000000008089ull, 0x8000000000008003ull,
        0x8000000000008002ull, 0x8000000000000080ull, 0x000000000000800aull, 0x800000008000000aull,
        0x8000000080008081ull, 0x8000000000008080ull, 0x0000000080000001ull, 0x8000000080008008ull};
    static constexpr int rotc[24] = {1, 3, 6, 10, 15, 21, 28, 36, 45, 55, 2, 14,
                                     27, 41, 56, 8, 25, 43, 62, 18, 39, 61, 20, 44};
    static constexpr int piln[24] = {10, 7, 11, 17, 18, 3, 5, 16, 8, 21, 24, 4,
                                     15, 23, 19, 13, 12, 2, 20, 14, 22, 9, 6, 1};
    u64 bc[5];
    for (const unsigned long r : rndc) {
      for (int i = 0; i < 5; ++i) bc[i] = st[i] ^ st[i + 5] ^ st[i + 10] ^ st[i + 15] ^ st[i + 20];
      for (int i = 0; i < 5; ++i) {
        const u64 t = bc[(i + 4) % 5] ^ std::rotl(bc[(i + 1) % 5], 1);
        for (int j = 0; j < 25; j += 5) st[j + i] ^= t;
      }
      u64 t = st[1];
      for (int i = 0; i < 24; ++i) {
        const int j = piln[i];
        const u64 tmp = st[j];
        st[j] = std::rotl(t, rotc[i]);
        t = tmp;
      }
      for (int j = 0; j < 25; j += 5) {
        for (int i = 0; i < 5; ++i) bc[i] = st[j + i];
        for (int i = 0; i < 5; ++i) st[j + i] ^= (~bc[(i + 1) % 5]) & bc[(i + 2) % 5];
      }
      st[0] ^= r;
    }
  }
  std::array<u64, 25> st_{};
  size_t pos_ = 0;
  bool squeezing_ = false;
};

enum class HashKind : u8 { Sha256 = 0, Shake256 = 1 };
inline const char* hash_name(HashKind k) { return k == HashKind::Sha256 ? "sha256" : "shake256"; }

// Domain bytes: every hash invocation of the scheme starts with exactly one of these (prefix-free separation).
enum Dom : u8 {
  D_TWEAK = 0x00, D_PRFMSG = 0x02, D_HMSG1 = 0x10, D_HMSG2 = 0x11, D_COMMIT = 0x13, D_ADDR = 0x14,
  D_TX = 0x15, D_BLOCK = 0x16, D_MERKLE = 0x17, D_STATE = 0x18
};

// H(domain || parts...) -> 32 bytes. Used for commitments, addresses, Merkle trees, block/tx hashes.
inline std::array<u8, 32> domain_hash(const HashKind k, const u8 domain, const std::initializer_list<ByteView> parts) {
  std::array<u8, 32> out{};
  if (k == HashKind::Sha256) {
    Sha256 h; h.update(&domain, 1);
    for (const auto p : parts) h.update(p);
    return h.finish();
  }
  Shake256 s; s.absorb(&domain, 1);
  for (const auto p : parts) s.absorb(p);
  s.squeeze(out.data(), 32);
  return out;
}

// ======================================================================================================
// 3. Addresses (tweaks) and parameters
// ======================================================================================================
enum class AdrsType : u8 { WotsHash = 0, WotsPk = 1, TreeNode = 2, WotsPrf = 3, SeedTree = 4, TreePrf = 5, Misc = 6 };

struct Adrs {
  u8 layer = 0;
  u64 tree = 0;
  AdrsType type = AdrsType::WotsHash;
  u32 a = 0, b = 0, c = 0;
  [[nodiscard]] std::array<u8, 22> bytes() const {
    std::array<u8, 22> o{};
    o[0] = layer; store_be64(&o[1], tree); o[9] = static_cast<u8>(type);
    store_be32(&o[10], a); store_be32(&o[14], b); store_be32(&o[18], c);
    return o;
  }
  [[nodiscard]] Adrs with(const AdrsType t, const u32 a_, const u32 b_, const u32 c_) const {
    Adrs x = *this; x.type = t; x.a = a_; x.b = b_; x.c = c_; return x;
  }
};
static_assert(sizeof(Adrs{}.bytes()) == 22, "compressed ADRS must be 22 bytes (single SHA-256 block for n<=32)");

struct Params {
  u32 n = 32;            // hash output / element size in bytes (1..32)
  u32 w = 16;            // Winternitz parameter (power of two, 2..256)
  u32 b = 1;             // checksum digits kept: b == len2_full -> plain WOTS+, b < len2_full -> banded (grinds), b == 0 -> constant-sum
  HashKind hash = HashKind::Sha256;
  bool hardened = true;  // dual-path checksum verification (fault resilience)
  bool vas = false;      // verify-after-sign (doubles signing cost; for high-assurance signers)
  bool tree_kdf = true;  // bounded-use key-derivation tree for chain secrets

  [[nodiscard]] u32 logw() const { return static_cast<u32>(std::countr_zero(w)); }
  [[nodiscard]] u32 len1() const { return (8 * n + logw() - 1) / logw(); }
  [[nodiscard]] u64 cmax() const { return static_cast<u64>(len1()) * (w - 1); }
  [[nodiscard]] u32 len2_full() const { u32 d = 0; for (u64 t = cmax(); t > 0; t /= w) ++d; return d; }
  [[nodiscard]] u32 len() const { return len1() + b; }
  [[nodiscard]] bool grinds() const { return b < len2_full(); }
  [[nodiscard]] static Params plain(const u32 n, const u32 w, const HashKind h = HashKind::Sha256) {
    Params p; p.n = n; p.w = w; p.hash = h; p.b = p.len2_full(); return p;
  }
  [[nodiscard]] static Params sigma(u32 n, u32 w, u32 b, HashKind h = HashKind::Sha256);

  void validate() const {
    WOTSBC_EXPECTS(n >= 1 && n <= 32);
    WOTSBC_EXPECTS(w >= 2 && w <= 256 && std::has_single_bit(w));
    WOTSBC_EXPECTS(b <= len2_full());
  }
  [[nodiscard]] std::string label() const {
    const char* kind = !grinds() ? "WOTS+" : (b == 0 ? "ConstSum" : "WOTS+BC Sigma");
    return std::string(kind) + " n=" + std::to_string(n) + " w=" + std::to_string(w) + " b=" + std::to_string(b) + " len=" + std::to_string(len()) + " " + hash_name(hash);
  }
  // 8-byte parameter tag bound into the first hash block (cross-parameter domain separation).
  [[nodiscard]] std::array<u8, 8> tag() const {
    const std::string s = "DSAW-Sigma/1|n=" + std::to_string(n) + "|w=" + std::to_string(w) + "|b=" + std::to_string(b) + "|h=" + hash_name(hash);
    const auto d = Sha256::hash(ByteView(reinterpret_cast<const u8*>(s.data()), s.size()));
    std::array<u8, 8> t{};
    std::memcpy(t.data(), d.data(), 8);
    return t;
  }
};

// base-2^k digit extraction, MSB first (RFC 8391 base_w generalised to w in {2,4,16,256}).
inline void base_w(const ByteView in, const u32 w, const size_t out_len, std::vector<u16>& out) {
  const u32 lg = static_cast<u32>(std::countr_zero(w));
  WOTSBC_EXPECTS(std::has_single_bit(w) && lg <= 8);
  WOTSBC_EXPECTS(out_len * lg <= in.size() * 8);
  out.resize(out_len);
  size_t bits = 0, idx = 0;
  u32 buf = 0;
  for (size_t i = 0; i < out_len; ++i) {
    while (bits < lg) { buf = (buf << 8) | in[idx++]; bits += 8; }
    bits -= lg;
    out[i] = static_cast<u16>((buf >> bits) & (w - 1));
  }
}

// ======================================================================================================
// 4. Encodings. The valid encodings must form an antichain (no vector dominates another): that is the
//    only property the WOTS+ security proof needs from the checksum.
// ======================================================================================================
class Encoder {
 public:
  virtual ~Encoder() = default;
  [[nodiscard]] virtual std::string name() const = 0;
  [[nodiscard]] virtual u32 w() const = 0;
  [[nodiscard]] virtual u32 len1() const = 0;
  [[nodiscard]] virtual u32 len2() const = 0;
  [[nodiscard]] virtual bool grinds() const = 0;
  // Is this message-digit vector in the valid set (e.g. checksum inside the band)?
  [[nodiscard]] virtual bool admissible(std::span<const u16> m) const = 0;
  virtual void checksum_digits(std::span<const u16> m, std::vector<u16>& out) const = 0;
  [[nodiscard]] u32 len() const { return len1() + len2(); }
  // Digest -> message digit vector. Default: plain base-w of the n-byte digest. Layer encoders override it (unranking).
  [[nodiscard]] virtual bool fits(const u32 n) const { return static_cast<size_t>(len1()) * static_cast<u32>(std::countr_zero(w())) <= 8u * n; }
  virtual void digits(const ByteView dg, std::vector<u16>& m) const { base_w(dg, w(), len1(), m); }
  bool encode(std::span<const u16> m, std::vector<u16>& full) const {
    if (!admissible(m)) return false;
    std::vector<u16> c;
    checksum_digits(m, c);
    full.assign(m.begin(), m.end());
    full.insert(full.end(), c.begin(), c.end());
    return true;
  }
};
using EncoderPtr = std::shared_ptr<const Encoder>;

// Top of the hypercube, single layer (TSL; ePrint 2025/889, implemented from a secondary description): the valid digit
// vectors are all x in [0,w-1]^v with sum(w-1-x_i) == d. No checksum chains, no grinding, a single layer is an antichain
// by construction, and every verification costs exactly d hashes. The layer is chosen as the lowest one holding at least
// 2^(8n) vectors, so the n-byte digest is read directly as a rank and unranked (bijectively, injective in the digest).
class TopLayerEncoder final : public Encoder {
 public:
  TopLayerEncoder(const u32 w, const u32 v, const u32 n) : w_(w), v_(v), n_(n) {
    WOTSBC_EXPECTS(w >= 2 && w <= 256 && v >= 1 && n >= 1 && n <= 32);
    const u64 dmax = static_cast<u64>(v) * (w - 1);
    cnt_.assign(static_cast<size_t>(v) + 1, std::vector<Big>(static_cast<size_t>(dmax) + 1));
    cnt_[0][0] = Big::one();
    for (u32 j = 1; j <= v; ++j)
      for (u64 s = 0; s <= dmax; ++s) {
        Big acc;
        for (u32 y = 0; y < w && y <= s; ++y) acc = Big::add_sat(acc, cnt_[j - 1][s - y]);
        cnt_[j][s] = acc;
      }
    const Big need = Big::pow2(8 * n);
    d_ = dmax + 1;
    for (u64 d = 0; d <= dmax; ++d) if (!Big::less(cnt_[v][d], need)) { d_ = d; break; }
    WOTSBC_EXPECTS(d_ <= dmax / 2);  // lower tail of the pmf: counts grow with d, so every sub-count used stays below the layer size
  }
  [[nodiscard]] std::string name() const override { return std::format("top-layer(v={},d={})", v_, d_); }
  [[nodiscard]] u32 w() const override { return w_; }
  [[nodiscard]] u32 len1() const override { return v_; }
  [[nodiscard]] u32 len2() const override { return 0; }
  [[nodiscard]] bool grinds() const override { return false; }
  [[nodiscard]] bool fits(const u32 n) const override { return n == n_; }
  [[nodiscard]] u64 layer() const { return d_; }                    // verification cost: exactly d hashes
  [[nodiscard]] u64 sign_steps() const { return static_cast<u64>(v_) * (w_ - 1) - d_; }
  [[nodiscard]] double layer_bits() const { return cnt_[v_][d_].log2(); }
  [[nodiscard]] bool admissible(std::span<const u16> m) const override {
    if (m.size() != v_) return false;
    u64 c = 0;
    for (const u16 x : m) { if (x >= w_) return false; c += (w_ - 1 - x); }
    return c == d_;
  }
  void checksum_digits(std::span<const u16> m, std::vector<u16>& out) const override { WOTSBC_EXPECTS(m.size() == v_); out.clear(); }
  // rank of a vector inside the layer (inverse of digits()); used by the tests to prove bijectivity on small parameters
  [[nodiscard]] Bytes rank_of(std::span<const u16> m) const {
    WOTSBC_EXPECTS(admissible(m));
    Big r;
    u64 s = d_;
    for (u32 i = 0; i < v_; ++i) {
      const u32 y = w_ - 1 - m[i];
      for (u32 t = 0; t < y; ++t) r = Big::add_sat(r, cnt_[v_ - i - 1][s - t]);
      s -= y;
    }
    return r.to_bytes(n_);
  }
  void digits(const ByteView dg, std::vector<u16>& m) const override {
    WOTSBC_EXPECTS(dg.size() == n_);
    Big r = Big::from_bytes(dg);
    m.assign(v_, 0);
    u64 s = d_;
    for (u32 i = 0; i < v_; ++i) {
      u32 y = 0;
      for (;; ++y) {
        const Big& c = cnt_[v_ - i - 1][s - y];
        if (Big::less(r, c)) break;
        r = Big::sub(r, c);
        WOTSBC_EXPECTS(y + 1 < w_ && y + 1 <= s);
      }
      m[i] = static_cast<u16>(w_ - 1 - y);
      s -= y;
    }
  }
 private:
  // fixed 320-bit unsigned integer with saturating addition (counts above 2^319 are never used, see the constructor)
  struct Big {
    std::array<u64, 5> l{};
    static Big one() { Big b; b.l[0] = 1; return b; }
    static Big pow2(const u32 e) { Big b; b.l[e / 64] = u64{1} << (e % 64); return b; }
    static Big add_sat(const Big& a, const Big& b) {
      Big r; u64 carry = 0;
      for (size_t i = 0; i < 5; ++i) {
        const u64 x = a.l[i] + b.l[i];
        const u64 y = x + carry;
        carry = (x < a.l[i] || y < x) ? 1 : 0;
        r.l[i] = y;
      }
      if (carry) for (auto& x : r.l) x = ~u64{0};
      return r;
    }
    static Big sub(const Big& a, const Big& b) {
      Big r; u64 borrow = 0;
      for (size_t i = 0; i < 5; ++i) {
        const u64 x = a.l[i], y = b.l[i];
        r.l[i] = x - y - borrow;
        borrow = (x < y || (x == y && borrow)) ? 1 : 0;
      }
      return r;
    }
    static bool less(const Big& a, const Big& b) {
      for (size_t i = 5; i-- > 0;) if (a.l[i] != b.l[i]) return a.l[i] < b.l[i];
      return false;
    }
    static Big from_bytes(const ByteView in) {
      WOTSBC_EXPECTS(in.size() <= 40);
      Big r;
      for (const u8 byte : in) {
        for (size_t i = 5; i-- > 1;) r.l[i] = (r.l[i] << 8) | (r.l[i - 1] >> 56);
        r.l[0] = (r.l[0] << 8) | byte;
      }
      return r;
    }
    [[nodiscard]] Bytes to_bytes(const size_t n) const {
      Bytes o(n);
      for (size_t i = 0; i < n; ++i) o[n - 1 - i] = static_cast<u8>(l[i / 8] >> (8 * (i % 8)));
      return o;
    }
    [[nodiscard]] double log2() const {
      for (size_t i = 5; i-- > 0;) if (l[i]) return 64.0 * static_cast<double>(i) + std::log2(static_cast<double>(l[i])) + (i && l[i - 1] ? std::log2(1.0 + static_cast<double>(l[i - 1]) / (static_cast<double>(l[i]) * 18446744073709551616.0)) : 0.0);
      return 0.0;
    }
  };
  u32 w_, v_, n_;
  u64 d_ = 0;
  std::vector<std::vector<Big>> cnt_;
};

// Banded checksum: C = sum(w-1-m_i) must lie in [clo, clo+w^b-1]; only C-clo is encoded in b digits.
// b == len2_full -> classic WOTS+ checksum;  b == 0 -> constant-sum (WOTS+C-like) with no checksum chains.
class BandedEncoder final : public Encoder {
 public:
  BandedEncoder(const u32 w, const u32 len1, u32 b, const bool hardened = true) : w_(w), len1_(len1), b_(b), hardened_(hardened) {
    WOTSBC_EXPECTS(w >= 2 && len1 >= 1);
    cmax_ = static_cast<u64>(len1) * (w - 1);
    len2full_ = 0;
    for (u64 t = cmax_; t > 0; t /= w) ++len2full_;
    WOTSBC_EXPECTS(b <= len2full_);
    plain_ = (b == len2full_);
    if (plain_) { clo_ = 0; width_ = cmax_ + 1; }
    else {
      width_ = 1;
      for (u32 i = 0; i < b; ++i) width_ *= w;
      clo_ = (cmax_ - (width_ - 1)) / 2;  // centred window: integer-only, consensus-safe (pmf is symmetric)
    }
    clo_c_ = ~clo_;
  }
  [[nodiscard]] std::string name() const override {
    return plain_ ? "plain-checksum" : (b_ == 0 ? "constant-sum" : std::format("banded(b={})", b_));
  }
  [[nodiscard]] u32 w() const override { return w_; }
  [[nodiscard]] u32 len1() const override { return len1_; }
  [[nodiscard]] u32 len2() const override { return b_; }
  [[nodiscard]] bool grinds() const override { return !plain_; }
  [[nodiscard]] u64 cmax() const { return cmax_; }
  [[nodiscard]] u64 band_lo() const { return clo_; }
  [[nodiscard]] u64 band_width() const { return width_; }
  [[nodiscard]] u32 len2_full() const { return len2full_; }
  [[nodiscard]] bool admissible(std::span<const u16> m) const override {
    if (m.size() != len1_) return false;
    u64 c = 0;
    for (const u16 d : m) { if (d >= w_) return false; c += (w_ - 1 - d); }
    return c >= clo_ && c < clo_ + width_;
  }
  void checksum_digits(std::span<const u16> m, std::vector<u16>& out) const override {
    WOTSBC_EXPECTS(m.size() == len1_);
    u64 c = 0;
    for (const unsigned short i : m) { c += (w_ - 1 - i); c = fault_point(FP_ACC, c); }
    const u64 clo = fault_point(FP_CLO, clo_);
    u64 v = c - clo;
    v = fault_point(FP_FINAL, v);
    out.assign(b_, 0);
    u64 t = v;
    for (u32 j = b_; j-- > 0;) { out[j] = static_cast<u16>(t % w_); t /= w_; }
    for (u32 j = 0; j < b_; ++j) out[j] = static_cast<u16>(fault_point(FP_DIGIT, out[j]));
    if (hardened_) {
      // Independent second path: sum of the digits themselves, constant copy stored complemented.
      u64 s = 0;
      for (size_t i = m.size(); i-- > 0;) { s += m[i]; s = fault_point(FP_ACC2, s); }
      const u64 clo2 = ~clo_c_;
      if (c + s != cmax_) throw FaultDetected("checksum accumulator mismatch");
      const u64 v2 = cmax_ - s - clo2;
      u64 rec = 0;
      for (u32 j = 0; j < b_; ++j) {
        if (out[j] >= w_) throw FaultDetected("checksum digit out of range");
        rec = rec * w_ + out[j];
      }
      if (rec != v2) throw FaultDetected("checksum digits mismatch");
    }
  }
  // Number of hash evaluations a verifier spends on this (valid) digit vector: sum(w-1-full_i).
  [[nodiscard]] u64 verify_steps(const std::span<const u16> m) const {
    std::vector<u16> full;
    if (!encode(m, full)) return 0;
    u64 s = 0;
    for (const u16 d : full) s += (w_ - 1 - d);
    return s;
  }
 private:
  u32 w_, len1_, b_;
  bool hardened_;
  u64 cmax_ = 0, clo_ = 0, clo_c_ = 0, width_ = 0;
  u32 len2full_ = 0;
  bool plain_ = false;
};

// ======================================================================================================
// 5. Tweakable hash suites (SPHINCS+-style "simple" instantiation with a parameter tag)
// ======================================================================================================
class HashSuite {
 public:
  virtual ~HashSuite() = default;
  [[nodiscard]] virtual u32 n() const = 0;
  [[nodiscard]] virtual std::string name() const = 0;
  virtual void F(const Adrs& a, const u8* in, u8* out) const = 0;                    // n -> n
  virtual void T(const Adrs& a, const u8* in, size_t len, u8* out) const = 0;        // len -> n
  virtual void PRF(const Adrs& a, const u8* sk, u8* out) const = 0;                  // secret n -> n
  virtual void PRFmsg(const u8* sk_prf, ByteView opt, ByteView msg, u8* out) const = 0;
  virtual void Hmsg1(const u8* R, ByteView bind_root, ByteView msg, u8* mh32) const = 0;
  virtual void Hmsg2(const u8* mh32, u32 ctr, u8* out) const = 0;
};

namespace detail {
inline void count_prf(const u8* sk, const u32 n) {
  if (g_prf_use) ++(*g_prf_use)[std::string(reinterpret_cast<const char*>(sk), n)];
}
}  // namespace detail

class Sha256Suite final : public HashSuite {
 public:
  Sha256Suite(u32 n, ByteView pk_seed, const std::array<u8, 8>& tag) : n_(n), pk_seed_(pk_seed.begin(), pk_seed.end()), tag_(tag) {
    WOTSBC_EXPECTS(n >= 1 && n <= 32 && pk_seed.size() == n);
    u8 blk[64] = {0};
    blk[0] = D_TWEAK;
    std::memcpy(blk + 1, pk_seed.data(), n);
    std::memcpy(blk + 1 + n, tag.data(), 8);
    State s = Sha256::kIV;
    Sha256::compress(s, blk);
    mid_ = s;
  }
  [[nodiscard]] u32 n() const override { return n_; }
  [[nodiscard]] std::string name() const override { return "sha256"; }
  void F(const Adrs& a, const u8* in, u8* out) const override { ++g_ops; one_block(a, in, out); }
  void T(const Adrs& a, const u8* in, const size_t len, u8* out) const override {
    Sha256 h = Sha256::from_state(mid_, 64);
    const auto ad = a.bytes();
    h.update(ad.data(), ad.size());
    h.update(in, len);
    const auto d = h.finish();
    std::memcpy(out, d.data(), n_);
  }
  void PRF(const Adrs& a, const u8* sk, u8* out) const override { detail::count_prf(sk, n_); one_block(a, sk, out); }
  void PRFmsg(const u8* sk_prf, ByteView opt, ByteView msg, u8* out) const override {
    Bytes m;
    m.reserve(1 + 8 + opt.size() + msg.size());
    m.push_back(D_PRFMSG);
    m.insert(m.end(), tag_.begin(), tag_.end());
    m.insert(m.end(), opt.begin(), opt.end());
    m.insert(m.end(), msg.begin(), msg.end());
    const auto d = hmac_sha256(ByteView(sk_prf, n_), m);
    std::memcpy(out, d.data(), n_);
  }
  void Hmsg1(const u8* R, ByteView bind_root, ByteView msg, u8* mh32) const override {
    const auto d = domain_hash(HashKind::Sha256, D_HMSG1, {ByteView(tag_), ByteView(pk_seed_), ByteView(R, n_), bind_root, msg});
    std::memcpy(mh32, d.data(), 32);
  }
  void Hmsg2(const u8* mh32, const u32 ctr, u8* out) const override {
    u8 c[4]; store_be32(c, ctr);
    const auto d = domain_hash(HashKind::Sha256, D_HMSG2, {ByteView(tag_), ByteView(mh32, 32), ByteView(c, 4)});
    std::memcpy(out, d.data(), n_);
  }
 private:
  using State = Sha256::State;
  // 22 B ADRS + n B input + 0x80 + 64-bit length fit one block -> exactly one compression per call.
  void one_block(const Adrs& a, const u8* in, u8* out) const {
    u8 blk[64] = {0};
    const auto ad = a.bytes();
    std::memcpy(blk, ad.data(), 22);
    std::memcpy(blk + 22, in, n_);
    blk[22 + n_] = 0x80;
    store_be64(blk + 56, static_cast<u64>(64 + 22 + n_) * 8);
    State s = mid_;
    Sha256::compress(s, blk);
    u8 d[32];
    for (int i = 0; i < 8; ++i) store_be32(d + 4 * i, s[i]);
    std::memcpy(out, d, n_);
  }
  u32 n_;
  Bytes pk_seed_;
  std::array<u8, 8> tag_;
  State mid_{};
};

class Shake256Suite final : public HashSuite {
 public:
  Shake256Suite(u32 n, ByteView pk_seed, const std::array<u8, 8>& tag) : n_(n), pk_seed_(pk_seed.begin(), pk_seed.end()), tag_(tag) {
    WOTSBC_EXPECTS(n >= 1 && n <= 32 && pk_seed.size() == n);
  }
  [[nodiscard]] u32 n() const override { return n_; }
  [[nodiscard]] std::string name() const override { return "shake256"; }
  void F(const Adrs& a, const u8* in, u8* out) const override { ++g_ops; T(a, in, n_, out); }
  void T(const Adrs& a, const u8* in, const size_t len, u8* out) const override {
    Shake256 s;
    constexpr u8 d = D_TWEAK;
    const auto ad = a.bytes();
    s.absorb(&d, 1); s.absorb(pk_seed_); s.absorb(tag_.data(), 8); s.absorb(ad.data(), ad.size()); s.absorb(in, len);
    s.squeeze(out, n_);
  }
  void PRF(const Adrs& a, const u8* sk, u8* out) const override { detail::count_prf(sk, n_); T(a, sk, n_, out); }
  void PRFmsg(const u8* sk_prf, const ByteView opt, const ByteView msg, u8* out) const override {
    Shake256 s;
    constexpr u8 d = D_PRFMSG;
    s.absorb(&d, 1); s.absorb(tag_.data(), 8); s.absorb(sk_prf, n_); s.absorb(opt); s.absorb(msg);
    s.squeeze(out, n_);
  }
  void Hmsg1(const u8* R, ByteView bind_root, ByteView msg, u8* mh32) const override {
    const auto d = domain_hash(HashKind::Shake256, D_HMSG1, {ByteView(tag_), ByteView(pk_seed_), ByteView(R, n_), bind_root, msg});
    std::memcpy(mh32, d.data(), 32);
  }
  void Hmsg2(const u8* mh32, u32 ctr, u8* out) const override {
    u8 c[4]; store_be32(c, ctr);
    const auto d = domain_hash(HashKind::Shake256, D_HMSG2, {ByteView(tag_), ByteView(mh32, 32), ByteView(c, 4)});
    std::memcpy(out, d.data(), n_);
  }
 private:
  u32 n_;
  Bytes pk_seed_;
  std::array<u8, 8> tag_;
};

inline std::unique_ptr<HashSuite> make_suite(const Params& p, ByteView pk_seed) {
  if (p.hash == HashKind::Sha256) return std::make_unique<Sha256Suite>(p.n, pk_seed, p.tag());
  return std::make_unique<Shake256Suite>(p.n, pk_seed, p.tag());
}

// ======================================================================================================
// 6. WOTS+ with pluggable encodings
// ======================================================================================================
struct WotsSig {
  Bytes R;            // message randomiser (n bytes)
  u32 ctr = 0;        // grind counter (serialised only when the encoding grinds)
  Bytes chains;       // len * n bytes
};
struct PublicKey { Bytes pk_seed, root; };
struct SecretKey {
  Bytes sk_seed, sk_prf;
  SecretKey() = default;
  SecretKey(const SecretKey&) = default;
  SecretKey(SecretKey&&) noexcept = default;
  SecretKey& operator=(const SecretKey&) = default;
  SecretKey& operator=(SecretKey&&) noexcept = default;
  ~SecretKey() { secure_wipe(sk_seed.data(), sk_seed.size()); secure_wipe(sk_prf.data(), sk_prf.size()); }
};
struct KeyPair { SecretKey sk; PublicKey pk; };

class Wots {
 public:
  static constexpr u32 kMaxCtr = 1u << 22;
  explicit Wots(Params p, EncoderPtr enc = nullptr)
      : p_(p), enc_(enc ? std::move(enc) : std::make_shared<BandedEncoder>(p.w, p.len1(), p.b, p.hardened)) {
    p_.validate();
    WOTSBC_EXPECTS(enc_->fits(p_.n));
    WOTSBC_EXPECTS(enc_->w() == p_.w);
  }
  [[nodiscard]] const Params& params() const { return p_; }
  [[nodiscard]] const Encoder& encoder() const { return *enc_; }
  [[nodiscard]] u32 len() const { return enc_->len(); }
  [[nodiscard]] size_t sig_size() const { return p_.n + (enc_->grinds() ? 4 : 0) + static_cast<size_t>(len()) * p_.n; }
  [[nodiscard]] std::unique_ptr<HashSuite> suite(ByteView pk_seed) const { return make_suite(p_, pk_seed); }
  [[nodiscard]] u32 kdf_radix() const {
    if (!p_.tree_kdf) return 0;
    u32 r = 2;
    while (r * r < len()) ++r;
    return r;
  }

  // chain secrets: flat PRF(sk_seed, i) or two-level bounded-use tree (each secret used <= radix times)
  void derive_all(const HashSuite& H, const ByteView sk_seed, const Adrs& base, Bytes& out) const {
    const u32 L = len(), n = p_.n, r = kdf_radix();
    out.assign(static_cast<size_t>(L) * n, 0);
    if (r == 0) {
      for (u32 i = 0; i < L; ++i) H.PRF(base.with(AdrsType::WotsPrf, base.a, i, 0), sk_seed.data(), &out[static_cast<size_t>(i) * n]);
      return;
    }
    Bytes sub(n);
    for (u32 g = 0; g * r < L; ++g) {
      H.PRF(base.with(AdrsType::TreePrf, base.a, g, 0), sk_seed.data(), sub.data());
      for (u32 i = g * r; i < std::min(L, (g + 1) * r); ++i)
        H.PRF(base.with(AdrsType::WotsPrf, base.a, i, 0), sub.data(), &out[static_cast<size_t>(i) * n]);
    }
    secure_wipe(sub.data(), sub.size());
  }

  static void chain(const HashSuite& H, Adrs a, u8* x, const u32 start, const u32 steps) {
    for (u32 j = start; j < start + steps; ++j) { a.c = j; H.F(a, x, x); }
  }
  [[nodiscard]] Bytes pk_root(const HashSuite& H, const ByteView sk_seed, const Adrs& base) const {
    const u32 L = len(), n = p_.n;
    Bytes sk;
    derive_all(H, sk_seed, base, sk);
    for (u32 i = 0; i < L; ++i) chain(H, base.with(AdrsType::WotsHash, base.a, i, 0), &sk[static_cast<size_t>(i) * n], 0, p_.w - 1);
    Bytes root(n);
    H.T(base.with(AdrsType::WotsPk, base.a, 0, 0), sk.data(), sk.size(), root.data());
    secure_wipe(sk.data(), sk.size());
    ct_declassify(root.data(), root.size());  // the public key is public by definition
    return root;
  }
  [[nodiscard]] KeyPair keygen(ByteView seed3n, const Adrs& base) const {
    const size_t n = p_.n;
    WOTSBC_EXPECTS(seed3n.size() == 3 * n);
    KeyPair kp;
    kp.sk.sk_seed = detail::slice(seed3n, 0, n);
    kp.sk.sk_prf = detail::slice(seed3n, n, n);
    kp.pk.pk_seed = detail::slice(seed3n, 2 * n, n);
    const auto H = suite(kp.pk.pk_seed);
    kp.pk.root = pk_root(*H, kp.sk.sk_seed, base);
    return kp;
  }

  // Sign msg. bind_root is the root bound into the message hash (the WOTS pk for stand-alone use, the tree root in XMSS-like use).
  [[nodiscard]] WotsSig sign(const SecretKey& sk, const ByteView pk_seed, const ByteView bind_root, const ByteView msg, const Adrs& base, const ByteView opt = {}) const {
    const u32 L = len(), n = p_.n;
    const auto Hs = suite(pk_seed);
    WotsSig sig;
    sig.R.resize(n);
    Hs->PRFmsg(sk.sk_prf.data(), opt.empty() ? pk_seed : opt, msg, sig.R.data());
    ct_declassify(sig.R.data(), sig.R.size());  // R is published inside the signature (PRF output, random-looking)
    u8 mh[32];
    Hs->Hmsg1(sig.R.data(), bind_root, msg, mh);
    std::vector<u16> m, full;
    Bytes dg(n);
    u32 ctr = 0;
    for (;; ++ctr) {
      Hs->Hmsg2(mh, ctr, dg.data());
      enc_->digits(dg, m);
      if (enc_->admissible(m)) break;
      if (ctr >= kMaxCtr) throw WotsbcError("grind counter exhausted");
    }
    sig.ctr = ctr;
    if (!enc_->encode(m, full)) throw WotsbcError("internal: admissible digest failed to encode");
    Bytes sks;
    derive_all(*Hs, sk.sk_seed, base, sks);
    sig.chains.resize(static_cast<size_t>(L) * n);
    for (u32 i = 0; i < L; ++i) {
      u8* x = &sig.chains[static_cast<size_t>(i) * n];
      std::memcpy(x, &sks[static_cast<size_t>(i) * n], n);
      const u32 steps = static_cast<u32>(fault_point(FP_CHAIN_STEPS, full[i]));
      if (steps >= p_.w) throw FaultDetected("chain step count out of range");  // also bounds the loop under a corrupted counter
      chain(*Hs, base.with(AdrsType::WotsHash, base.a, i, 0), x, 0, steps);
    }
    secure_wipe(sks.data(), sks.size());
    ct_declassify(sig.chains.data(), sig.chains.size());  // signature elements are public once published
    if (p_.vas && recover_pk(sig, pk_seed, bind_root, msg, base) != recover_expected(pk_seed, sk, base))
      throw FaultDetected("verify-after-sign failed");
    return sig;
  }
  [[nodiscard]] WotsSig sign(const SecretKey& sk, const PublicKey& pk, const ByteView msg, const Adrs& base, const ByteView opt = {}) const {
    return sign(sk, pk.pk_seed, pk.root, msg, base, opt);
  }

  // Returns the WOTS public root implied by the signature, or an empty vector if malformed / digest not admissible.
  [[nodiscard]] Bytes recover_pk(const WotsSig& s, const ByteView pk_seed, const ByteView bind_root, const ByteView msg, const Adrs& base) const {
    const u32 L = len(), n = p_.n;
    if (s.R.size() != n || s.chains.size() != static_cast<size_t>(L) * n) return {};
    if (!enc_->grinds() && s.ctr != 0) return {};
    const auto Hs = suite(pk_seed);
    u8 mh[32];
    Hs->Hmsg1(s.R.data(), bind_root, msg, mh);
    Bytes dg(n);
    Hs->Hmsg2(mh, s.ctr, dg.data());
    std::vector<u16> m, full;
    enc_->digits(dg, m);
    if (!enc_->admissible(m)) return {};
    try { if (!enc_->encode(m, full)) return {}; } catch (const FaultDetected&) { return {}; }
    Bytes pk = s.chains;
    for (u32 i = 0; i < L; ++i) {
      if (full[i] >= p_.w) return {};
      chain(*Hs, base.with(AdrsType::WotsHash, base.a, i, 0), &pk[static_cast<size_t>(i) * n], full[i], p_.w - 1 - full[i]);
    }
    Bytes root(n);
    Hs->T(base.with(AdrsType::WotsPk, base.a, 0, 0), pk.data(), pk.size(), root.data());
    return root;
  }
  [[nodiscard]] bool verify(const WotsSig& s, const PublicKey& pk, const ByteView msg, const Adrs& base) const {
    const Bytes r = recover_pk(s, pk.pk_seed, pk.root, msg, base);
    return !r.empty() && ct_equal(r, pk.root);
  }
  // Hash evaluations a verifier performs for this signature (chain steps only); nullopt if not admissible.
  [[nodiscard]] std::optional<u64> verify_steps(const WotsSig& s, ByteView pk_seed, ByteView bind_root, ByteView msg) const {
    const auto Hs = suite(pk_seed);
    u8 mh[32];
    Hs->Hmsg1(s.R.data(), bind_root, msg, mh);
    Bytes dg(p_.n);
    Hs->Hmsg2(mh, s.ctr, dg.data());
    std::vector<u16> m, full;
    enc_->digits(dg, m);
    if (!enc_->admissible(m)) return std::nullopt;
    try { if (!enc_->encode(m, full)) return std::nullopt; } catch (const FaultDetected&) { return std::nullopt; }
    u64 st = 0;
    for (const u16 d : full) st += (p_.w - 1 - d);
    return st;
  }

  [[nodiscard]] Bytes serialize(const WotsSig& s) const {
    Bytes o;
    o.reserve(sig_size());
    o.insert(o.end(), s.R.begin(), s.R.end());
    if (enc_->grinds()) { u8 c[4]; store_be32(c, s.ctr); o.insert(o.end(), c, c + 4); }
    o.insert(o.end(), s.chains.begin(), s.chains.end());
    return o;
  }
  [[nodiscard]] std::expected<WotsSig, std::string> parse(ByteView b) const {
    if (b.size() != sig_size()) return std::unexpected(std::format("bad signature length {} (expected {})", b.size(), sig_size()));
    WotsSig s;
    size_t off = 0;
    s.R = detail::slice(b, 0, p_.n); off += p_.n;
    if (enc_->grinds()) { s.ctr = load_be32(b.data() + off); off += 4; }
    s.chains = detail::slice(b, off, b.size() - off);
    return s;
  }
 private:
  [[nodiscard]] Bytes recover_expected(ByteView pk_seed, const SecretKey& sk, const Adrs& base) const {
    auto H = suite(pk_seed);
    return pk_root(*H, sk.sk_seed, base);
  }
  Params p_;
  EncoderPtr enc_;
};

// ======================================================================================================
// 7. Stateful index management and a Merkle (XMSS-like) multi-use mode
// ======================================================================================================
class IndexStore {
 public:
  virtual ~IndexStore() = default;
  virtual u64 reserve() = 0;           // returns the next unused index and persists it BEFORE returning (crash-safe)
  [[nodiscard]] virtual u64 peek() const = 0;
};
class MemoryIndexStore final : public IndexStore {
 public:
  explicit MemoryIndexStore(u64 start = 0) : next_(start) {}
  u64 reserve() override { return next_++; }
  [[nodiscard]] u64 peek() const override { return next_; }
 private:
  u64 next_;
};
class FileIndexStore final : public IndexStore {
 public:
  explicit FileIndexStore(std::filesystem::path p) : path_(std::move(p)) {
    if (!std::filesystem::exists(path_)) durable_write(path_, "0\n");
  }
  u64 reserve() override { const u64 cur = peek(); if (cur == UINT64_MAX) throw WotsbcError("index exhausted"); durable_write(path_, std::to_string(cur + 1) + "\n"); return cur; }
  [[nodiscard]] u64 peek() const override {
    FILE* f = std::fopen(path_.string().c_str(), "rb");
    if (!f) throw WotsbcError("index store: cannot read " + path_.string());
    std::array<char, 32> line{};
    const char* got = std::fgets(line.data(), static_cast<int>(line.size()), f);
    std::fclose(f);
    char* end = nullptr;
    errno = 0;
    const unsigned long long v = got ? std::strtoull(line.data(), &end, 10) : 0;
    if (!got || end == line.data() || line[0] < '0' || line[0] > '9' || *end != '\n' || end[1] != '\0' || errno == ERANGE) throw WotsbcError("index store: corrupt");
    return v;
  }
 public:
  static void durable_write(const std::filesystem::path& p, const std::string& s) {
    std::filesystem::path tmp = p; tmp += ".tmp";
    FILE* f = std::fopen(tmp.string().c_str(), "wb");
    if (!f) throw WotsbcError("index store: cannot write " + tmp.string());
    bool ok = std::fwrite(s.data(), 1, s.size(), f) == s.size();
    ok = (std::fflush(f) == 0) && ok;
#if defined(_WIN32)
    ok = (_commit(_fileno(f)) == 0) && ok;
#else
    ok = (fsync(fileno(f)) == 0) && ok;
#endif
    ok = (std::fclose(f) == 0) && ok;
    if (!ok) throw WotsbcError("index store: write failed");
    std::filesystem::rename(tmp, p);
  }
 private:
  std::filesystem::path path_;
};

class MerkleSigner {
 public:
  struct Sig { u32 index = 0; WotsSig w; Bytes auth; };
  MerkleSigner(const Params& p, u32 height, ByteView seed3n, const u64 tree_id = 0, std::shared_ptr<IndexStore> store = nullptr)
      : wots_(p), h_(height), tree_(tree_id), store_(store ? std::move(store) : std::make_shared<MemoryIndexStore>()) {
    WOTSBC_EXPECTS(height >= 1 && height <= 16 && seed3n.size() == 3 * static_cast<size_t>(p.n));
    const size_t n = p.n;
    sk_.sk_seed = detail::slice(seed3n, 0, n);
    sk_.sk_prf = detail::slice(seed3n, n, n);
    pk_.pk_seed = detail::slice(seed3n, 2 * n, n);
    suite_ = wots_.suite(pk_.pk_seed);
    const u32 leaves = 1u << h_;
    levels_.assign(h_ + 1, {});
    levels_[0].resize(static_cast<size_t>(leaves) * n);
    for (u32 i = 0; i < leaves; ++i) {
      const Bytes r = wots_.pk_root(*suite_, sk_.sk_seed, leaf_adrs(i));
      std::memcpy(&levels_[0][static_cast<size_t>(i) * n], r.data(), n);
    }
    for (u32 lv = 1; lv <= h_; ++lv) {
      const u32 cnt = leaves >> lv;
      levels_[lv].resize(static_cast<size_t>(cnt) * n);
      for (u32 j = 0; j < cnt; ++j) {
        Adrs a; a.tree = tree_; a.type = AdrsType::TreeNode; a.a = lv; a.b = j;
        suite_->T(a, &levels_[lv - 1][static_cast<size_t>(2 * j) * n], 2 * n, &levels_[lv][static_cast<size_t>(j) * n]);
      }
    }
    pk_.root = detail::slice(levels_[h_], 0, n);
  }
  [[nodiscard]] const PublicKey& public_key() const { return pk_; }
  [[nodiscard]] const Wots& wots() const { return wots_; }
  [[nodiscard]] u32 height() const { return h_; }
  [[nodiscard]] u64 remaining() const { return (static_cast<u64>(1) << h_) - std::min<u64>(store_->peek(), static_cast<u64>(1) << h_); }
  [[nodiscard]] Sig sign(const ByteView msg) const {
    const u64 idx = store_->reserve();
    if (idx >= (static_cast<u64>(1) << h_)) throw WotsbcError("one-time keys exhausted");
    return sign_at(static_cast<u32>(idx), msg);
  }
  [[nodiscard]] Sig sign_at(const u32 index, const ByteView msg) const {
    const size_t n = wots_.params().n;
    Sig s;
    s.index = index;
    s.w = wots_.sign(sk_, pk_.pk_seed, pk_.root, bind_msg(index, msg), leaf_adrs(index));
    for (u32 lv = 0; lv < h_; ++lv) {
      const u32 sib = (index >> lv) ^ 1u;
      detail::append(s.auth, ByteView(levels_[lv]).subspan(static_cast<size_t>(sib) * n, n));
    }
    return s;
  }
  static bool verify(const Wots& w, const Sig& s, const PublicKey& pk, const u32 height, const ByteView msg, const u64 tree_id = 0) {
    const size_t n = w.params().n;
    if (s.index >= (1u << height) || s.auth.size() != static_cast<size_t>(height) * n) return false;
    Adrs leaf; leaf.tree = tree_id; leaf.a = s.index;
    Bytes cur = w.recover_pk(s.w, pk.pk_seed, pk.root, bind_msg(s.index, msg), leaf);
    if (cur.empty()) return false;
    auto H = w.suite(pk.pk_seed);
    Bytes buf(2 * n);
    for (u32 lv = 1; lv <= height; ++lv) {
      const u8* sib = &s.auth[static_cast<size_t>(lv - 1) * n];
      const bool cur_is_right = ((s.index >> (lv - 1)) & 1u) != 0;
      std::memcpy(buf.data() + (cur_is_right ? n : 0), cur.data(), n);
      std::memcpy(buf.data() + (cur_is_right ? 0 : n), sib, n);
      Adrs a; a.tree = tree_id; a.type = AdrsType::TreeNode; a.a = lv; a.b = s.index >> lv;
      H->T(a, buf.data(), buf.size(), cur.data());
    }
    return ct_equal(cur, pk.root);
  }
  [[nodiscard]] Bytes serialize(const Sig& s) const {
    Bytes o(4);
    store_be32(o.data(), s.index);
    const Bytes w = wots_.serialize(s.w);
    o.insert(o.end(), w.begin(), w.end());
    o.insert(o.end(), s.auth.begin(), s.auth.end());
    return o;
  }
  [[nodiscard]] size_t sig_size() const { return 4 + wots_.sig_size() + static_cast<size_t>(h_) * wots_.params().n; }
 private:
  static Bytes bind_msg(const u32 index, const ByteView msg) {
    Bytes m(4 + msg.size());
    store_be32(m.data(), index);
    if (!msg.empty()) std::memcpy(m.data() + 4, msg.data(), msg.size());
    return m;
  }
  [[nodiscard]] Adrs leaf_adrs(const u32 i) const { Adrs a; a.tree = tree_; a.type = AdrsType::WotsHash; a.a = i; return a; }
  Wots wots_;
  u32 h_;
  u64 tree_;
  std::shared_ptr<IndexStore> store_;
  SecretKey sk_;
  PublicKey pk_;
  std::unique_ptr<HashSuite> suite_;
  std::vector<Bytes> levels_;
};

// ======================================================================================================
// 8. Analysis: exact checksum distribution, verification-cost statistics, heuristic security estimate
// ======================================================================================================
// pmf of C = sum of len1 iid uniform{0..w-1}: exact DP by direct convolution (no prefix-sum cancellation in the tails).
inline std::vector<long double> checksum_pmf(u32 w, u32 len1) {
  static std::mutex mu;
  static std::map<std::pair<u32, u32>, std::vector<long double>> memo;
  {
    std::lock_guard<std::mutex> lk(mu);
    if (auto it = memo.find({w, len1}); it != memo.end()) return it->second;
  }
  const u64 cmax = static_cast<u64>(len1) * (w - 1);
  std::vector<long double> cur(cmax + 1, 0.0L), nx(cmax + 1, 0.0L);
  cur[0] = 1.0L;
  u64 hi = 0;
  for (u32 i = 0; i < len1; ++i) {
    std::ranges::fill(nx, 0.0L);
    for (u64 s = 0; s <= hi; ++s) {
      const long double v = cur[s] / w;
      for (u32 u = 0; u < w; ++u) nx[s + u] += v;
    }
    hi += (w - 1);
    cur.swap(nx);
  }
  std::lock_guard<std::mutex> lk(mu);
  memo[{w, len1}] = cur;
  return cur;
}
inline u64 digit_sum(u64 v, u32 w, u32 digits) {
  u64 s = 0;
  for (u32 j = 0; j < digits; ++j) { s += v % w; v /= w; }
  return s;
}

struct Analysis {
  u32 len1 = 0, len2 = 0, len = 0;
  u64 cmax = 0, band_lo = 0, band_width = 0;
  double p_band = 1.0, exp_tries = 1.0;
  double verify_mean = 0, verify_sd = 0, verify_min = 0, verify_max = 0;  // chain steps at the verifier
  double sign_mean = 0, sign_sd = 0;                                      // chain steps at the signer
  size_t sig_bytes = 0;
};
inline Analysis analyze(const Params& p) {
  const BandedEncoder enc(p.w, p.len1(), p.b, false);
  const auto pmf = checksum_pmf(p.w, p.len1());
  Analysis a;
  a.len1 = p.len1(); a.len2 = p.b; a.len = p.len();
  a.cmax = enc.cmax(); a.band_lo = enc.band_lo(); a.band_width = enc.band_width();
  struct Pt { long double pr; double vs, ss; };
  std::vector<Pt> pts;
  long double mass = 0;
  double vmin = 1e300, vmax = -1e300, smin = 1e300, smax = -1e300;
  for (u64 c = a.band_lo; c < a.band_lo + a.band_width && c <= a.cmax; ++c) {
    const u64 v = c - a.band_lo;
    const auto ds = static_cast<double>(digit_sum(v, p.w, p.b));
    const double vs = static_cast<double>(c) + static_cast<double>(p.b) * (p.w - 1) - ds;                // verifier chain steps for checksum value c
    const double ss = static_cast<double>(p.len1()) * (p.w - 1) - static_cast<double>(c) + ds;           // signer chain steps
    pts.push_back({.pr = pmf[c], .vs = vs, .ss = ss});
    mass += pmf[c];
    vmin = std::min(vmin, vs); vmax = std::max(vmax, vs);  // worst/best case over ALL admissible digest vectors
    smin = std::min(smin, ss); smax = std::max(smax, ss);
  }
  a.p_band = static_cast<double>(mass);
  a.exp_tries = 1.0 / a.p_band;
  // two-pass moments; exactly constant cost gives exactly zero spread (no floating-point residue)
  long double vm = 0, sm = 0;
  for (const auto& q : pts) { vm += q.pr * q.vs; sm += q.pr * q.ss; }
  vm /= mass; sm /= mass;
  long double v2 = 0, s2 = 0;
  for (const auto&[pr, vs, ss] : pts) { v2 += pr * (vs - vm) * (vs - vm); s2 += pr * (ss - sm) * (ss - sm); }
  a.verify_mean = vmax == vmin ? vmin : static_cast<double>(vm);
  a.verify_sd = vmax == vmin ? 0.0 : std::sqrt(std::max(0.0, static_cast<double>(v2 / mass)));
  a.verify_min = vmin; a.verify_max = vmax;
  a.sign_mean = smax == smin ? smin : static_cast<double>(sm);
  a.sign_sd = smax == smin ? 0.0 : std::sqrt(std::max(0.0, static_cast<double>(s2 / mass)));
  a.sig_bytes = p.n + (p.grinds() ? 4 : 0) + static_cast<size_t>(p.len()) * p.n;
  return a;
}

// Heuristic generic-attack accounting (NOT a proof): bits of work for the cheapest generic attack class.
struct SecEstimate { double chain_classical, chain_quantum, msg_classical, msg_quantum, classical, quantum; };
inline SecEstimate estimate_security(const Params& p, double log2_keys = 0.0) {
  const double nb = 8.0 * p.n;
  const double targets = std::log2(static_cast<double>(p.len()) * (p.w - 1)) + log2_keys;  // multi-target slack over all chain positions
  const double grind_loss = -std::log2(analyze(p).p_band);                    // digest-space shrinkage from banding
  const double cc = nb - targets, cq = nb / 2 - targets / 2, mc = nb - grind_loss, mq = nb / 2 - grind_loss / 2;
  return {.chain_classical = cc, .chain_quantum = cq, .msg_classical = mc, .msg_quantum = mq, .classical = std::min(cc, mc), .quantum = std::min(cq, mq)};
}

// ======================================================================================================
// 9. Blockchain layer: ratchet accounts, ledger, blocks, in-process network, wallet, bounded-use seed tree
// ======================================================================================================
using Addr = std::array<u8, 32>;
using Hash32 = std::array<u8, 32>;

struct ChainConfig {
  u32 chain_id = 1;
  Params params = Params::sigma(32, 16, 1);
  bool freeze_on_equivocation = true;
  u64 max_block_txs = 1000;
};

struct TxBody {
  u32 chain_id = 0;
  Addr from{}, to{};
  u64 amount = 0, fee = 0, nonce = 0;
  Addr next_commit{};  // commitment to the NEXT one-time public key of the sender (the ratchet)
};
struct Tx { TxBody body; PublicKey pk; WotsSig sig; };

inline Bytes tx_message(const TxBody& b) {
  Bytes m;
  static constexpr char kPfx[] = "DSAW-TX1";
  m.insert(m.end(), kPfx, kPfx + 8);
  u8 t[8];
  store_be32(t, b.chain_id); m.insert(m.end(), t, t + 4);
  m.insert(m.end(), b.from.begin(), b.from.end());
  m.insert(m.end(), b.to.begin(), b.to.end());
  store_be64(t, b.amount); m.insert(m.end(), t, t + 8);
  store_be64(t, b.fee); m.insert(m.end(), t, t + 8);
  store_be64(t, b.nonce); m.insert(m.end(), t, t + 8);
  m.insert(m.end(), b.next_commit.begin(), b.next_commit.end());
  return m;
}
inline Hash32 key_commit(const HashKind k, const PublicKey& pk) { return domain_hash(k, D_COMMIT, {ByteView(pk.pk_seed), ByteView(pk.root)}); }
inline Adrs tx_adrs(const u64 nonce) { Adrs a; a.tree = nonce; a.type = AdrsType::WotsHash; return a; }  // key index == nonce

inline Bytes serialize_tx(const Wots& w, const Tx& tx) {
  Bytes o = tx_message(tx.body);
  o.insert(o.end(), tx.pk.pk_seed.begin(), tx.pk.pk_seed.end());
  o.insert(o.end(), tx.pk.root.begin(), tx.pk.root.end());
  const Bytes s = w.serialize(tx.sig);
  o.insert(o.end(), s.begin(), s.end());
  return o;
}
inline std::expected<Tx, std::string> parse_tx(const Wots& w, ByteView b) {
  const size_t n = w.params().n;
  if (constexpr size_t hdr = 8 + 4 + 32 + 32 + 24 + 32; b.size() != hdr + 2 * n + w.sig_size()) return std::unexpected("bad transaction length");
  if (std::memcmp(b.data(), "DSAW-TX1", 8) != 0) return std::unexpected("bad transaction magic");
  Tx tx;
  size_t o = 8;
  tx.body.chain_id = load_be32(&b[o]); o += 4;
  std::memcpy(tx.body.from.data(), &b[o], 32); o += 32;
  std::memcpy(tx.body.to.data(), &b[o], 32); o += 32;
  tx.body.amount = load_be64(&b[o]); o += 8;
  tx.body.fee = load_be64(&b[o]); o += 8;
  tx.body.nonce = load_be64(&b[o]); o += 8;
  std::memcpy(tx.body.next_commit.data(), &b[o], 32); o += 32;
  tx.pk.pk_seed = detail::slice(b, o, n); o += n;
  tx.pk.root = detail::slice(b, o, n); o += n;
  auto s = w.parse(b.subspan(o));
  if (!s) return std::unexpected(s.error());
  tx.sig = std::move(*s);
  return tx;
}

enum class TxError { WrongChain, UnknownAccount, Frozen, BadNonce, BadCommit, Insufficient, BadSignature, Malformed, Overflow };
inline const char* to_string(TxError e) {
  switch (e) {
    case TxError::WrongChain: return "wrong-chain";
    case TxError::UnknownAccount: return "unknown-account";
    case TxError::Frozen: return "frozen";
    case TxError::BadNonce: return "bad-nonce";
    case TxError::BadCommit: return "bad-commit";
    case TxError::Insufficient: return "insufficient-funds";
    case TxError::BadSignature: return "bad-signature";
    case TxError::Malformed: return "malformed";
    case TxError::Overflow: return "overflow";
  }
  return "?";
}

struct Account { Addr commit{}; u64 balance = 0, nonce = 0; bool frozen = false; };

// Binary Merkle tree over 32-byte leaves with the leaf count bound into the root (no shape ambiguity).
inline Hash32 merkle_root(const HashKind k, const std::vector<Hash32>& leaves) {
  u8 cnt[8]; store_be64(cnt, leaves.size());
  if (leaves.empty()) return domain_hash(k, D_MERKLE, {ByteView(cnt, 8)});
  std::vector<Hash32> lv = leaves;
  while (lv.size() > 1) {
    std::vector<Hash32> up;
    for (size_t i = 0; i + 1 < lv.size(); i += 2) up.push_back(domain_hash(k, D_MERKLE, {ByteView(lv[i]), ByteView(lv[i + 1])}));
    if (lv.size() % 2) up.push_back(lv.back());
    lv.swap(up);
  }
  return domain_hash(k, D_MERKLE, {ByteView(cnt, 8), ByteView(lv[0])});
}
inline std::vector<Hash32> merkle_proof(HashKind k, const std::vector<Hash32>& leaves, size_t idx) {
  std::vector<Hash32> proof, lv = leaves;
  while (lv.size() > 1) {
    const size_t sib = idx ^ 1;
    proof.push_back(sib < lv.size() ? lv[sib] : lv[idx]);  // lone node: duplicate marker (sib == self) -> promoted unchanged
    std::vector<Hash32> up;
    for (size_t i = 0; i + 1 < lv.size(); i += 2) up.push_back(domain_hash(k, D_MERKLE, {ByteView(lv[i]), ByteView(lv[i + 1])}));
    if (lv.size() % 2) up.push_back(lv.back());
    lv.swap(up);
    idx >>= 1;
  }
  return proof;
}
inline bool merkle_verify(HashKind k, const Hash32& leaf, const size_t idx, const size_t count, const std::vector<Hash32>& proof, const Hash32& root) {
  if (idx >= count) return false;
  Hash32 cur = leaf;
  size_t width = count, i = idx, step = 0;
  while (width > 1) {
    if (step >= proof.size()) return false;
    if (const bool lone = (i % 2 == 0) && (i + 1 >= width); !lone) {
      const Hash32& sib = proof[step];
      cur = (i % 2 == 0) ? domain_hash(k, D_MERKLE, {ByteView(cur), ByteView(sib)}) : domain_hash(k, D_MERKLE, {ByteView(sib), ByteView(cur)});
    } else if (proof[step] != cur) {
      return false;  // canonical filler for a promoted (unpaired) node: otherwise proofs would be malleable
    }
    ++step; i >>= 1; width = (width + 1) / 2;
  }
  if (step != proof.size()) return false;
  u8 cnt[8]; store_be64(cnt, count);
  return domain_hash(k, D_MERKLE, {ByteView(cnt, 8), ByteView(cur)}) == root;
}

struct Block {
  u64 height = 0;
  Hash32 prev{}, tx_root{}, state_root{};
  u32 proposer = 0;
  std::vector<Tx> txs;
};

// Optional measurement only; inactive in normal execution.
struct LedgerVerifyMetrics { u64 calls = 0, chain_steps = 0; double ms = 0; };
inline thread_local LedgerVerifyMetrics* g_ledger_verify = nullptr;

class Ledger {
 public:
  explicit Ledger(const ChainConfig &cfg) : cfg_(cfg), wots_(cfg_.params) {}
  [[nodiscard]] const ChainConfig& config() const { return cfg_; }
  [[nodiscard]] const Wots& wots() const { return wots_; }
  [[nodiscard]] HashKind kind() const { return cfg_.params.hash; }

  void genesis_credit(const Addr& a, const u64 amount) {
    const auto it = accounts_.try_emplace(a, Account{a, 0, 0, false}).first;
    it->second.balance += amount;
    genesis_supply_ += amount;
  }
  [[nodiscard]] const Account* find(const Addr& a) const { auto it = accounts_.find(a); return it == accounts_.end() ? nullptr : &it->second; }
  [[nodiscard]] u64 treasury() const { return treasury_; }
  [[nodiscard]] u64 total_supply() const { u64 s = treasury_; for (const auto &ac: accounts_ | std::views::values) s += ac.balance; return s; }
  [[nodiscard]] u64 genesis_supply() const { return genesis_supply_; }
  [[nodiscard]] size_t accounts() const { return accounts_.size(); }

  // Cheap (signature-free) admission checks, used by the mempool before spending verification time.
  [[nodiscard]] std::expected<void, TxError> precheck(const Tx& tx) const {
    const TxBody& b = tx.body;
    if (b.chain_id != cfg_.chain_id) return std::unexpected(TxError::WrongChain);
    const Account* ac = find(b.from);
    if (!ac) return std::unexpected(TxError::UnknownAccount);
    if (ac->frozen) return std::unexpected(TxError::Frozen);
    if (b.nonce != ac->nonce) return std::unexpected(TxError::BadNonce);
    if (tx.pk.pk_seed.size() != cfg_.params.n || tx.pk.root.size() != cfg_.params.n) return std::unexpected(TxError::Malformed);
    if (key_commit(kind(), tx.pk) != ac->commit) return std::unexpected(TxError::BadCommit);
    if (b.amount > UINT64_MAX - b.fee) return std::unexpected(TxError::Overflow);
    if (ac->balance < b.amount + b.fee) return std::unexpected(TxError::Insufficient);
    return {};
  }
  std::expected<void, TxError> apply_tx(const Tx& tx) {
    if (auto r = precheck(tx); !r) return r;
    const Bytes msg = tx_message(tx.body);
    bool valid;
    if (g_ledger_verify) {
      const auto before = std::chrono::steady_clock::now();
      const u64 ops = g_ops;
      valid = wots_.verify(tx.sig, tx.pk, msg, tx_adrs(tx.body.nonce));
      g_ledger_verify->ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - before).count();
      ++g_ledger_verify->calls;
      g_ledger_verify->chain_steps += g_ops - ops;
    } else valid = wots_.verify(tx.sig, tx.pk, msg, tx_adrs(tx.body.nonce));
    if (!valid) return std::unexpected(TxError::BadSignature);
    Account& from = accounts_.at(tx.body.from);
    from.balance -= tx.body.amount + tx.body.fee;
    from.nonce += 1;
    from.commit = tx.body.next_commit;
    treasury_ += tx.body.fee;
    auto it = accounts_.try_emplace(tx.body.to, Account{tx.body.to, 0, 0, false}).first;
    it->second.balance += tx.body.amount;
    return {};
  }

  // Equivocation evidence: two distinct messages signed under the SAME one-time key (same commit & nonce).
  // Valid evidence freezes the account (policy knob) - the key is demonstrably forgeable by third parties.
  bool submit_equivocation(const Addr& addr, const Tx& t1, const Tx& t2) {
    const Account* ac = find(addr);
    if (!ac || t1.body.from != addr || t2.body.from != addr) return false;
    if (t1.body.nonce != t2.body.nonce || t1.body.chain_id != cfg_.chain_id || t2.body.chain_id != cfg_.chain_id) return false;
    if (t1.pk.pk_seed != t2.pk.pk_seed || t1.pk.root != t2.pk.root) return false;
    if (key_commit(kind(), t1.pk) != ac->commit || ac->nonce != t1.body.nonce) return false;
    const Bytes m1 = tx_message(t1.body), m2 = tx_message(t2.body);
    if (m1 == m2 && t1.sig.R == t2.sig.R && t1.sig.ctr == t2.sig.ctr) return false;  // identical signature: not equivocation
    if (const Adrs ad = tx_adrs(t1.body.nonce); !wots_.verify(t1.sig, t1.pk, m1, ad) || !wots_.verify(t2.sig, t2.pk, m2, ad)) return false;
    if (cfg_.freeze_on_equivocation) accounts_.at(addr).frozen = true;
    return true;
  }

  [[nodiscard]] Hash32 state_root() const {
    Sha256 h;
    constexpr u8 d = D_STATE;
    h.update(&d, 1);
    for (const auto& [a, ac] : accounts_) {
      h.update(a.data(), 32); h.update(ac.commit.data(), 32);
      u8 t[17]; store_be64(t, ac.balance); store_be64(t + 8, ac.nonce); t[16] = ac.frozen ? 1 : 0;
      h.update(t, 17);
    }
    u8 tr[8]; store_be64(tr, treasury_); h.update(tr, 8);
    return h.finish();
  }
  [[nodiscard]] Hash32 tx_hash(const Tx& tx) const {
    const Bytes s = serialize_tx(wots_, tx);
    return domain_hash(kind(), D_TX, {ByteView(s)});
  }
  [[nodiscard]] Hash32 block_hash(const Block& b) const {
    u8 h8[8], p4[4]; store_be64(h8, b.height); store_be32(p4, b.proposer);
    return domain_hash(kind(), D_BLOCK, {ByteView(h8, 8), ByteView(b.prev), ByteView(b.tx_root), ByteView(b.state_root), ByteView(p4, 4)});
  }
  [[nodiscard]] Hash32 tx_root(const std::vector<Tx>& txs) const {
    std::vector<Hash32> leaves;
    for (const auto& t : txs) leaves.push_back(tx_hash(t));
    return merkle_root(kind(), leaves);
  }
  // Validate a block by re-execution on a copy; on success commit it to this ledger.
  bool apply_block(const Block& blk, const Hash32& expected_prev, const u64 expected_height) {
    if (blk.height != expected_height || blk.prev != expected_prev || blk.txs.size() > cfg_.max_block_txs) return false;
    if (tx_root(blk.txs) != blk.tx_root) return false;
    Ledger scratch = *this;
    for (const auto& t : blk.txs) if (!scratch.apply_tx(t)) return false;
    if (scratch.state_root() != blk.state_root) return false;
    *this = std::move(scratch);
    return true;
  }
 private:
  ChainConfig cfg_;
  Wots wots_;
  std::map<Addr, Account> accounts_;
  u64 treasury_ = 0, genesis_supply_ = 0;
};

// Bounded-use GGM-style seed tree: every internal secret feeds at most `radix` PRF calls (lifetime), which
// bounds the number of power traces an attacker can ever collect per secret.
class SeedTree {
 public:
  SeedTree(const Params& p, ByteView master, const u32 radix = 16, const u32 depth = 4)
      : p_(p), radix_(radix), depth_(depth), suite_(make_suite(p, Bytes(p.n, 0))) {
    WOTSBC_EXPECTS(master.size() == p.n && radix >= 2 && depth >= 1);
    nodes_[{0, 0}] = Node{.secret = Bytes(master.begin(), master.end()), .uses = 0};
  }
  [[nodiscard]] u64 capacity() const { u64 c = 1; for (u32 i = 0; i < depth_; ++i) c *= radix_; return c; }
  // n-byte leaf secret of key `index`
  Bytes leaf(const u64 index) {
    WOTSBC_EXPECTS(index < capacity());
    u64 prefix = 0;
    std::vector<u32> digits(depth_);
    u64 t = index;
    for (u32 i = depth_; i-- > 0;) { digits[i] = static_cast<u32>(t % radix_); t /= radix_; }
    for (u32 lv = 0; lv < depth_; ++lv) {
      const u64 child = prefix * radix_ + digits[lv];
      if (auto it = nodes_.find({lv + 1, child}); it == nodes_.end()) {
        auto&[secret, uses] = nodes_.at({lv, prefix});
        Adrs a; a.type = AdrsType::SeedTree; a.layer = static_cast<u8>(lv); a.tree = prefix; a.a = digits[lv];
        Bytes out(p_.n);
        suite_->PRF(a, secret.data(), out.data());
        uses += 1;
        it = nodes_.emplace(std::pair<u32, u64>{lv + 1, child}, Node{.secret = std::move(out), .uses = 0}).first;
      }
      prefix = child;
    }
    return nodes_.at({depth_, prefix}).secret;
  }
  // Key material (sk_seed || sk_prf || pk_seed) of key `index`: three PRF calls on the leaf secret.
  Bytes key_seed(u64 index) {
    const Bytes lf = leaf(index);
    Bytes out(3 * static_cast<size_t>(p_.n));
    for (u32 k = 0; k < 3; ++k) {
      Adrs a; a.type = AdrsType::SeedTree; a.layer = 0xFF; a.tree = index; a.a = k;
      suite_->PRF(a, lf.data(), &out[static_cast<size_t>(k) * p_.n]);
    }
    nodes_.at({depth_, index}).uses += 3;
    return out;
  }
  [[nodiscard]] u32 max_uses() const { u32 m = 0; for (const auto &[secret, uses]: nodes_ | std::views::values) m = std::max(m, uses); return m; }
 private:
  struct Node { Bytes secret; u32 uses = 0; };
  Params p_;
  u32 radix_, depth_;
  std::unique_ptr<HashSuite> suite_;
  std::map<std::pair<u32, u64>, Node> nodes_;
};

// Single-exposure forward seed tree. Every secret (internal node or leaf) is absorbed by exactly ONE XOF call whose
// output is all of its children (or all the key material of a leaf), and it is wiped as soon as it has been absorbed.
// A secret therefore meets known inputs once, not `radix` times, which is what the byte-resolving CPA in the
// report needs. A child slice is also wiped when it is taken, so no key can be derived twice (forward security).
class ForwardSeedTree {
 public:
  ForwardSeedTree(const Params& p, ByteView master, const u32 radix = 16, const u32 depth = 4)
      : n_(p.n), radix_(radix), depth_(depth), root_(master.begin(), master.end()), kids_(depth), taken_(depth),
        kid_prefix_(depth, kNone) {
    WOTSBC_EXPECTS(master.size() == p.n && radix >= 2 && depth >= 1);
  }
  [[nodiscard]] u64 capacity() const { u64 c = 1; for (u32 i = 0; i < depth_; ++i) c *= radix_; return c; }
  // `bytes` of key material for leaf `index`; the leaf secret is consumed. A second request for the same index,
  // or for an index whose ancestors were already consumed, throws ContractError.
  Bytes key_material(const u64 index, const size_t bytes) {
    WOTSBC_EXPECTS(index < capacity());
    std::vector<u32> digits(depth_);
    u64 t = index;
    for (u32 i = depth_; i-- > 0;) { digits[i] = static_cast<u32>(t % radix_); t /= radix_; }
    Bytes leaf = take(depth_, digits);
    Bytes in = domain_prefix(0xFF, index);
    in.insert(in.end(), leaf.begin(), leaf.end());
    exposures_ += 1;
    Bytes out = Shake256::xof(in, bytes);
    wipe(leaf); wipe(in);
    return out;
  }
  [[nodiscard]] static u32 max_exposures() { return 1; }  // by construction: one XOF absorb per secret
  [[nodiscard]] u64 exposures() const { return exposures_; }
  // test hook: number of secret bytes of already consumed nodes that are still in memory (must be 0)
  [[nodiscard]] size_t consumed_bytes_in_memory() const {
    size_t c = 0;
    for (size_t lv = 0; lv < depth_; ++lv)
      for (size_t k = 0; k < taken_[lv].size(); ++k)
        if (taken_[lv][k])
          for (size_t i = 0; i < n_; ++i) c += kids_[lv][k * n_ + i] != 0;
    return c;
  }
 private:
  static constexpr u64 kNone = ~u64{0};
  static Bytes domain_prefix(const u32 layer, const u64 id) {
    Bytes b{'D', 'S', 'A', 'W', '-', 'F', 'S', 'T', static_cast<u8>(layer)};
    for (u32 i = 0; i < 8; ++i) b.push_back(static_cast<u8>(id >> (8 * i)));
    return b;
  }
  static void wipe(Bytes& b) { secure_wipe(b.data(), b.size()); }
  // secret of the node at level `lv` (0 = master) on the path `digits`, consumed
  Bytes take(const u32 lv, const std::vector<u32>& digits) {
    if (lv == 0) {
      WOTSBC_EXPECTS(!root_.empty() && !root_taken_);
      root_taken_ = true;
      Bytes r = root_;
      wipe(root_);
      return r;
    }
    u64 prefix = 0;
    for (u32 i = 0; i + 1 < lv; ++i) prefix = prefix * radix_ + digits[i];
    const u32 L = lv - 1;
    if (kid_prefix_[L] != prefix) {  // children of this parent not expanded yet (or a different parent is cached)
      Bytes parent = take(L, digits);
      Bytes in = domain_prefix(L, prefix);
      in.insert(in.end(), parent.begin(), parent.end());
      exposures_ += 1;
      kids_[L] = Shake256::xof(in, static_cast<size_t>(radix_) * n_);
      taken_[L].assign(radix_, false);
      kid_prefix_[L] = prefix;
      wipe(parent); wipe(in);
    }
    const u32 d = digits[L];
    WOTSBC_EXPECTS(!taken_[L][d]);
    taken_[L][d] = true;
    const size_t off = static_cast<size_t>(d) * n_;
    Bytes out = detail::slice(kids_[L], off, n_);
    secure_wipe(kids_[L].data() + off, n_);
    return out;
  }
  u32 n_, radix_, depth_;
  Bytes root_;
  bool root_taken_ = false;
  std::vector<Bytes> kids_;
  std::vector<std::vector<bool>> taken_;
  std::vector<u64> kid_prefix_;
  u64 exposures_ = 0;
};

// Wallet: one-time key per transaction (key index == account nonce), refuses to sign two different messages
// with the same key, re-signing the identical message returns the identical (deterministic) signature.
class Wallet {
 public:
  Wallet(const ChainConfig& cfg, const ByteView master, const u32 radix = 16, const u32 depth = 4,
         std::shared_ptr<IndexStore> store = nullptr, std::filesystem::path journal = {})
      : cfg_(cfg), wots_(cfg.params), tree_(cfg.params, master, radix, depth), store_(std::move(store)), journal_(std::move(journal)) {
    if (!journal_.empty()) restore_pending();
  }  // forward tree: every key is derived once, in increasing index order
  Wallet(const Wallet&) = delete;
  Wallet& operator=(const Wallet&) = delete;
  Wallet(Wallet&&) noexcept = default;
  Wallet& operator=(Wallet&&) = delete;
  [[nodiscard]] Addr address() {
    if (!addr_) addr_ = key_commit(cfg_.params.hash, key_at(0).pk);
    return *addr_;
  }
  [[nodiscard]] u64 key_index() const { return idx_; }
  Tx make_tx(const Addr& to, const u64 amount, const u64 fee) {
    return make_tx_for(address(), to, amount, fee, idx_);
  }
  Tx make_tx_for(const Addr& from, const Addr& to, const u64 amount, const u64 fee, const u64 nonce) {
    WOTSBC_EXPECTS(nonce == idx_ && from == address());
    WOTSBC_EXPECTS(nonce < tree_.capacity() - 1);
    // A signed message burns its one-time key: never sign something that can never become valid.
    WOTSBC_EXPECTS(amount <= UINT64_MAX - fee);
    TxBody b;
    b.chain_id = cfg_.chain_id; b.from = from; b.to = to; b.amount = amount; b.fee = fee; b.nonce = nonce;
    b.next_commit = key_commit(cfg_.params.hash, key_at(nonce + 1).pk);
    const Bytes msg = tx_message(b);
    if (signed_) {
      if (signed_->msg != msg) throw KeyReuseError("wallet refuses to sign a second, different message with the same one-time key");
      return signed_->tx;
    }
    if (burned_) throw KeyReuseError("one-time signing attempt already consumed");
    auto&[sk, pk] = key_at(nonce);
    Tx tx;
    tx.body = b; tx.pk = pk;
    burned_ = true;
    try {
      if (store_ && (store_->peek() != nonce || store_->reserve() != nonce))
        throw KeyReuseError("persistent index mismatch: signing refused");
      tx.sig = wots_.sign(sk, pk, msg, tx_adrs(nonce));
    } catch (...) {
      cache_.erase(nonce);
      throw;
    }
    cache_.erase(nonce);
    if (!journal_.empty()) FileIndexStore::durable_write(journal_, to_hex(serialize_tx(wots_, tx)));
    signed_ = Signed{msg, tx};
    return tx;
  }
  void confirm() {
    WOTSBC_EXPECTS(journal_.empty());
    advance();
  }  // caller must establish finality
  void confirm(const Account& finalized) {
    WOTSBC_EXPECTS(signed_.has_value() && finalized.nonce == idx_ + 1 &&
                 finalized.commit == signed_->tx.body.next_commit);
    advance();
  }
  [[nodiscard]] static u32 seed_tree_max_uses() { return ForwardSeedTree::max_exposures(); }  // one XOF absorb per secret, by construction
 private:
  struct Signed { Bytes msg; Tx tx; };
  void advance() {
    WOTSBC_EXPECTS(signed_.has_value());
    signed_.reset(); burned_ = false; ++idx_;
  }
  void restore_pending() {
    WOTSBC_EXPECTS(store_ != nullptr);
    const u64 reserved = store_->peek();
    if (!std::filesystem::exists(journal_)) {
      if (reserved != 0) throw KeyReuseError("reserved index without journal");
      return;
    }
    std::ifstream input(journal_, std::ios::binary);
    const size_t length = 2 * (8 + 4 + 32 + 32 + 24 + 32 + 2 * static_cast<size_t>(cfg_.params.n) + wots_.sig_size());
    std::string hex(length, '\0');
    if (!input.read(hex.data(), static_cast<std::streamsize>(length)) || input.peek() != std::char_traits<char>::eof())
      throw KeyReuseError("invalid journal length");
    const auto tx = parse_tx(wots_, from_hex(hex));
    if (!tx || reserved == 0 || tx->body.nonce != reserved - 1 || reserved >= tree_.capacity() || tx->body.chain_id != cfg_.chain_id)
      throw KeyReuseError("journal/index mismatch");
    const Addr from = address();
    for (u64 i = 0; i < tx->body.nonce; ++i) {
      (void)key_at(i); cache_.erase(i);
    }
    idx_ = tx->body.nonce;
    const auto msg = tx_message(tx->body);
    if (tx->body.from != from || key_commit(cfg_.params.hash, key_at(idx_).pk) != key_commit(cfg_.params.hash, tx->pk) ||
        tx->body.next_commit != key_commit(cfg_.params.hash, key_at(idx_ + 1).pk) ||
        !wots_.verify(tx->sig, tx->pk, msg, tx_adrs(idx_)))
      throw KeyReuseError("journal authentication failed");
    cache_.erase(idx_);
    burned_ = true;
    signed_ = Signed{msg, *tx};
  }
  KeyPair& key_at(u64 i) {
    if (auto it = cache_.find(i); it != cache_.end()) return it->second;
    return cache_.emplace(i, wots_.keygen(tree_.key_material(i, 3 * static_cast<size_t>(cfg_.params.n)), tx_adrs(i))).first->second;
  }
  ChainConfig cfg_;
  Wots wots_;
  ForwardSeedTree tree_;
  std::shared_ptr<IndexStore> store_;
  std::filesystem::path journal_;
  u64 idx_ = 0;
  std::optional<Addr> addr_;
  std::optional<Signed> signed_;
  bool burned_ = false;
  std::map<u64, KeyPair> cache_;
};

// In-process network of K nodes with round-robin proposers and full re-execution validation.
class Network {
 public:
  struct Node { Ledger ledger; std::vector<Tx> mempool; std::vector<Block> chain; Hash32 tip{}; };
  Network(const ChainConfig &cfg, const u32 nodes) {
    for (u32 i = 0; i < nodes; ++i) nodes_.push_back(Node{Ledger(cfg), {}, {}, Hash32{}});
  }
  void genesis(const Addr& a, u64 amount);

  [[nodiscard]] Node& node(const u32 i) { return nodes_.at(i); }
  [[nodiscard]] size_t size() const { return nodes_.size(); }
  // Gossip: every node admits the tx to its mempool if it passes the cheap checks.
  size_t submit(const Tx& tx) {
    size_t acc = 0;
    for (auto& n : nodes_) if (n.ledger.precheck(tx)) { n.mempool.push_back(tx); ++acc; }
    return acc;
  }
  // Honest proposer builds a block from its mempool (first valid tx per sender wins), all nodes validate+apply.
  struct StepStats { u64 bad_signatures = 0, other_rejections = 0; };
  std::optional<Block> step(StepStats* stats = nullptr) {
    const u32 prop = static_cast<u32>(nodes_.front().chain.size() % nodes_.size());
    auto&[ledger, mempool, chain, tip] = nodes_[prop];
    Block blk;
    blk.height = chain.size(); blk.prev = tip; blk.proposer = prop;
    Ledger scratch = ledger;
    std::vector<Tx> pool = mempool;
    std::ranges::stable_sort(pool, [](const Tx& a, const Tx& b) { return a.body.fee > b.body.fee; });
    for (const auto& t : pool) {
      if (blk.txs.size() >= ledger.config().max_block_txs) break;
      if (const auto result = scratch.apply_tx(t); result) blk.txs.push_back(t);
      else if (stats) {
        if (result.error() == TxError::BadSignature) ++stats->bad_signatures;
        else ++stats->other_rejections;
      }
    }
    blk.tx_root = scratch.tx_root(blk.txs);
    blk.state_root = scratch.state_root();
    if (!broadcast(blk)) return std::nullopt;
    return blk;
  }
  // Every node validates the block independently; the block is final only if ALL honest nodes accept it.
  bool broadcast(const Block& blk) {
    std::vector<Ledger> next;
    for (auto& n : nodes_) {
      Ledger l = n.ledger;
      if (!l.apply_block(blk, n.tip, n.chain.size())) return false;
      next.push_back(std::move(l));
    }
    const Hash32 h = nodes_.front().ledger.block_hash(blk);
    for (size_t i = 0; i < nodes_.size(); ++i) {
      nodes_[i].ledger = std::move(next[i]);
      nodes_[i].chain.push_back(blk);
      nodes_[i].tip = h;
      auto& mp = nodes_[i].mempool;
      mp.erase(std::ranges::remove_if(mp, [&](const Tx& t) { return nodes_[i].ledger.precheck(t) ? false : true; }).begin(), mp.end());
    }
    return true;
  }
  [[nodiscard]] bool consistent() const {
    for (size_t i = 1; i < nodes_.size(); ++i)
      if (nodes_[i].ledger.state_root() != nodes_[0].ledger.state_root() || nodes_[i].tip != nodes_[0].tip) return false;
    return true;
  }
 private:
  std::vector<Node> nodes_;
};

inline Params Params::sigma(u32 n, u32 w, u32 b, HashKind h) {
  Params p; p.n = n; p.w = w; p.hash = h; p.b = b; p.validate(); return p;
}

inline void Network::genesis(const Addr &a, const u64 amount) { for (auto& n : nodes_) n.ledger.genesis_credit(a, amount); }
}  // namespace wotsbc
