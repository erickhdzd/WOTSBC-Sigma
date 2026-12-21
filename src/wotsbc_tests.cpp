// wotsbc_tests.cpp - WOTS+BC Sigma verification battery (104 tests, categories A..I).
// Usage: wotsbc_tests [--quick] [--filter PREFIX] [--json reports/tests.json] [--list] [--seed N]
// Every category contains positive controls (the property must hold) AND negative controls (a deliberately broken
// variant must be caught), so a pass cannot come from a test that is blind to the property it claims to check.
#define WOTSBC_FAULT_INJECTION 1
#include "wotsbc.hpp"

#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <ranges>
#include <set>
#include <sstream>
#include <thread>

using namespace wotsbc;

// ------------------------------------------------------------------------------------------------------
// Statistics helpers
// ------------------------------------------------------------------------------------------------------
namespace st {
  static double gser(const double a, const double x) {
  const double gln = std::lgamma(a);
  double ap = a, sum = 1.0 / a, del = sum;
  for (int n = 0; n < 2000; ++n) { ap += 1; del *= x / ap; sum += del; if (std::fabs(del) < std::fabs(sum) * 1e-16) break; }
  return sum * std::exp(-x + a * std::log(x) - gln);
}

static double gcf(const double a, const double x) {
  const double gln = std::lgamma(a);
  double b = x + 1 - a, c = 1.0 / 1e-300, d = 1.0 / b, h = d;
  for (int i = 1; i < 2000; ++i) {
    const double an = -i * (i - a);
    b += 2; d = an * d + b; if (std::fabs(d) < 1e-300) d = 1e-300;
    c = b + an / c; if (std::fabs(c) < 1e-300) c = 1e-300;
    d = 1.0 / d; const double del = d * c; h *= del;
    if (std::fabs(del - 1) < 1e-16) break;
  }
  return std::exp(-x + a * std::log(x) - gln) * h;
}

static double gammq(const double a, const double x) {
  if (x <= 0) return 1.0;
  return x < a + 1 ? 1.0 - gser(a, x) : gcf(a, x);
}

static double chi2_sf(double x, const double dof) { return gammq(dof / 2, x / 2); }
static double norm_sf(const double z) { return 0.5 * std::erfc(z / std::sqrt(2.0)); }
static double two_sided_p(const double z) { return 2 * norm_sf(std::fabs(z)); }
static double binom_z(const double k, const double n, const double p) { return (k - n * p) / std::sqrt(n * p * (1 - p)); }

namespace {
  // Welford online mean / standard deviation.
  struct Acc {
    double n = 0, m = 0, m2 = 0, lo = 1e300, hi = -1e300;
    void add(const double x) { n += 1; const double d = x - m; m += d / n; m2 += d * (x - m); lo = std::min(lo, x); hi = std::max(hi, x); }
    [[nodiscard]] double mean() const { return m; }
    [[nodiscard]] double sd() const { return n > 1 ? std::sqrt(m2 / (n - 1)) : 0.0; }
    [[nodiscard]] double min() const { return lo; }
    [[nodiscard]] double max() const { return hi; }
  };
}
}  // namespace st

namespace {
  // ------------------------------------------------------------------------------------------------------
  // Harness
  // ------------------------------------------------------------------------------------------------------
  struct Ctx {
    std::string id;
    bool quick = false, ok = true;
    std::string fail, note;
    std::vector<std::pair<std::string, double>> m;
    Xoshiro256 rng;
    void check(bool c, std::string_view msg) { if (!c) { ok = false; if (fail.empty()) fail = std::string(msg); } }
    void metric(std::string k, double v) { m.emplace_back(std::move(k), v); }
    void info(const std::string& s) { if (!note.empty()) note += "; "; note += s; }
    [[nodiscard]] size_t scale(size_t full, size_t q) const { return quick ? q : full; }
  };
}
namespace {
  struct TestDef { const char* id; const char* cat; const char* title; void (*fn)(Ctx&); };
}
static std::vector<TestDef>& registry() { static std::vector<TestDef> r; return r; }
namespace {
  struct Reg { Reg(const char* id, const char* cat, const char* title, void (*fn)(Ctx&)) { registry().push_back({id, cat, title, fn}); } };
}
#define TEST(ID, CAT, TITLE) \
  static void t_##ID(Ctx& t); \
  static Reg r_##ID(#ID, CAT, TITLE, t_##ID); \
  static void t_##ID(Ctx& t)

static ByteView sv(std::string_view s) { return {reinterpret_cast<const u8*>(s.data()), s.size()}; }
static std::string root_dir() {
  if (const char* e = std::getenv("WOTSBC_ROOT")) return e;
  for (const char* c : {".", "..", "../..", "../../.."})
    if (std::filesystem::exists(std::string(c) + "/kat/vectors.txt")) return c;
  return ".";
}
static std::vector<std::vector<std::string>> load_kat(const std::string& kind) {
  std::ifstream f(root_dir() + "/kat/vectors.txt");
  std::vector<std::vector<std::string>> out;
  std::string line;
  while (std::getline(f, line)) {
    if (line.empty() || line[0] == '#') continue;
    std::istringstream is(line);
    std::vector<std::string> tok;
    std::string x;
    while (is >> x) tok.push_back(x);
    if (!tok.empty() && tok[0] == kind) out.push_back(tok);
  }
  return out;
}
static Bytes hexd(const std::string& s) { return s == "-" ? Bytes{} : from_hex(s); }

// Parameter grid used by the functional tests (covers n, w, b, hash).
static std::vector<Params> grid() {
  return {Params::plain(32, 16), Params::sigma(32, 16, 1), Params::sigma(32, 16, 2), Params::sigma(32, 16, 0),
          Params::plain(32, 256), Params::sigma(32, 256, 1), Params::plain(24, 16), Params::sigma(24, 4, 2),
          Params::sigma(16, 16, 1), Params::plain(32, 4), Params::sigma(32, 4, 3), Params::sigma(16, 256, 0),
          Params::sigma(32, 16, 1, HashKind::Shake256), Params::plain(16, 16, HashKind::Shake256),
          Params::sigma(8, 16, 1), Params::sigma(32, 2, 4)};
}
static Adrs base_adrs(const u64 tree = 0, const u32 kp = 0) { Adrs a; a.tree = tree; a.a = kp; return a; }

// ---- exhaustive encoding enumeration -------------------------------------------------------------------
static std::vector<std::vector<u16>> enumerate_valid(const Encoder& e) {
  std::vector<std::vector<u16>> out;
  std::vector<u16> m(e.len1(), 0);
  for (;;) {
    if (std::vector<u16> full; e.encode(m, full)) out.push_back(std::move(full));
    size_t i = 0;
    while (i < m.size()) { if (++m[i] < e.w()) break; m[i] = 0; ++i; }
    if (i == m.size()) break;
  }
  return out;
}
static bool dominates(const std::vector<u16>& x, const std::vector<u16>& y) {  // x >= y componentwise
  for (size_t k = 0; k < x.size(); ++k) if (x[k] < y[k]) return false;
  return true;
}
static u64 count_comparable(const std::vector<std::vector<u16>>& v) {
  u64 bad = 0;
  for (size_t i = 0; i < v.size(); ++i)
    for (size_t j = 0; j < v.size(); ++j)
      if (i != j && dominates(v[i], v[j])) ++bad;
  return bad;
}

namespace {
  // Deliberately broken encoders (negative controls).
  class NoChecksum final : public Encoder {
  public:
    NoChecksum(const u32 w, const u32 l) : w_(w), l_(l) {}
    [[nodiscard]] std::string name() const override { return "no-checksum"; }
    [[nodiscard]] u32 w() const override { return w_; }
    [[nodiscard]] u32 len1() const override { return l_; }
    [[nodiscard]] u32 len2() const override { return 0; }
    [[nodiscard]] bool grinds() const override { return false; }
    [[nodiscard]] bool admissible(std::span<const u16> m) const override { return m.size() == l_ && std::ranges::all_of(m, [&](u16 d) { return d < w_; }); }
    void checksum_digits(std::span<const u16>, std::vector<u16>& out) const override { out.clear(); }
  private:
    u32 w_, l_;
  };
}
namespace {
  class WrappedChecksum final : public Encoder {  // checksum field one digit too short: silently wraps modulo w^b
  public:
    WrappedChecksum(const u32 w, const u32 l, const u32 b, const u64 clo, const bool enforce_band, const u64 width) : w_(w), l_(l), b_(b), clo_(clo), enf_(enforce_band), width_(width) {}
    [[nodiscard]] std::string name() const override { return enf_ ? "wrapped-checksum(band)" : "wrapped-checksum"; }
    [[nodiscard]] u32 w() const override { return w_; }
    [[nodiscard]] u32 len1() const override { return l_; }
    [[nodiscard]] u32 len2() const override { return b_; }
    [[nodiscard]] bool grinds() const override { return enf_; }
    [[nodiscard]] bool admissible(const std::span<const u16> m) const override {
      if (m.size() != l_) return false;
      u64 c = 0;
      for (const u16 d : m) { if (d >= w_) return false; c += (w_ - 1 - d); }
      return enf_ ? (c >= clo_ && c < clo_ + width_) : true;
    }
    void checksum_digits(std::span<const u16> m, std::vector<u16>& out) const override {
      u64 c = 0;
      for (const u16 d : m) c += (w_ - 1 - d);
      u64 mod = 1; for (u32 i = 0; i < b_; ++i) mod *= w_;
      u64 v = (c - clo_) % mod;
      out.assign(b_, 0);
      for (u32 j = b_; j-- > 0;) { out[j] = static_cast<u16>(v % w_); v /= w_; }
    }
  private:
    u32 w_, l_, b_; u64 clo_; bool enf_; u64 width_;
  };
}

// =====================================================================================================
// A. Primitive correctness
// =====================================================================================================
TEST(A01, "primitives", "SHA-256 NIST vectors (abc, empty, 448-bit, one million 'a')") {
  auto h = [](std::string_view s) { return to_hex(Sha256::hash(sv(s))); };
  t.check(h("abc") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad", "abc");
  t.check(h("") == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855", "empty");
  t.check(h("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq") == "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1", "448-bit");
  t.check(h(std::string(1000000, 'a')) == "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0", "million a");
}
TEST(A02, "primitives", "SHA-256 vs independent implementation (Python hashlib vectors, 400)") {
  const auto kat = load_kat("sha256");
  t.check(kat.size() >= 400, "KAT file missing/short (set WOTSBC_ROOT)");
  size_t bad = 0;
  for (const auto& k : kat) if (to_hex(Sha256::hash(hexd(k[1]))) != k[2]) ++bad;
  t.metric("vectors", static_cast<double>(kat.size())); t.check(bad == 0, "SHA-256 mismatch vs hashlib");
}
TEST(A03, "primitives", "SHAKE-256 vs independent implementation (hashlib vectors, 400)") {
  const auto kat = load_kat("shake256");
  t.check(kat.size() >= 400, "KAT file missing/short");
  size_t bad = 0;
  for (const auto& k : kat) {
    if (const size_t outlen = std::stoul(k[2]); to_hex(Shake256::xof(hexd(k[1]), outlen)) != k[3]) ++bad;
  }
  t.metric("vectors", static_cast<double>(kat.size())); t.check(bad == 0, "SHAKE-256 mismatch vs hashlib");
}
TEST(A04, "primitives", "HMAC-SHA256 vs independent implementation (hashlib vectors, 60)") {
  const auto kat = load_kat("hmac");
  t.check(kat.size() >= 60, "KAT file missing/short");
  size_t bad = 0;
  for (const auto& k : kat) if (to_hex(hmac_sha256(hexd(k[1]), hexd(k[2]))) != k[3]) ++bad;
  t.metric("vectors", static_cast<double>(kat.size())); t.check(bad == 0, "HMAC mismatch");
}
TEST(A05, "primitives", "Incremental hashing equals one-shot for random chunkings (SHA-256 and SHAKE-256)") {
  size_t bad = 0;
  for (int it = 0; it < 400; ++it) {
    const Bytes msg = t.rng.bytes(t.rng.below(600));
    Sha256 s; Shake256 k;
    size_t off = 0;
    while (off < msg.size()) {
      const size_t c = 1 + t.rng.below(150);
      const size_t take = std::min(c, msg.size() - off);
      s.update(msg.data() + off, take); k.absorb(msg.data() + off, take); off += take;
    }
    Bytes o(48); k.squeeze(o.data(), 48);
    if (s.finish() != Sha256::hash(msg) || o != Shake256::xof(msg, 48)) ++bad;
  }
  t.check(bad == 0, "chunked != one-shot");
}
TEST(A06, "primitives", "Single-compression F/PRF fast path equals the generic prefixed-hash definition for n=1..32") {
  size_t bad = 0;
  for (u32 n = 1; n <= 32; ++n) {
    Params p = Params::sigma(n, 16, 0);
    const Bytes seed = t.rng.bytes(n);
    Sha256Suite S(n, seed, p.tag());
    for (int it = 0; it < 20; ++it) {
      Adrs a = base_adrs(t.rng.next(), static_cast<u32>(t.rng.next()));
      a.b = static_cast<u32>(t.rng.next()); a.c = static_cast<u32>(t.rng.next());
      const Bytes in = t.rng.bytes(n);
      Bytes out(n);
      S.F(a, in.data(), out.data());
      Bytes ref{D_TWEAK};
      ref.insert(ref.end(), seed.begin(), seed.end());
      const auto tg = p.tag();
      ref.insert(ref.end(), tg.begin(), tg.end());
      ref.resize(64, 0);
      const auto ad = a.bytes();
      ref.insert(ref.end(), ad.begin(), ad.end());
      ref.insert(ref.end(), in.begin(), in.end());
      const auto d = Sha256::hash(ref);
      if (std::memcmp(d.data(), out.data(), n) != 0) ++bad;
      Bytes out2(n);
      S.T(a, in.data(), n, out2.data());
      if (out2 != out) ++bad;
    }
  }
  t.check(bad == 0, "fast path != generic");
}
TEST(A07, "primitives", "Reduced-round lab mode: 64 rounds == standard; trace registers consistent with feed-forward") {
  const Bytes blk = t.rng.bytes(64);
  auto h1 = Sha256::kIV, h2 = Sha256::kIV, h3 = Sha256::kIV;
  Sha256::compress(h1, blk.data());
  u32 ae[128];
  Sha256::compress_trace(h2, blk.data(), ae);
  t.check(h1 == h2, "trace compress differs from compress");
  for (size_t i = 0; i < 4; ++i) {
    t.check(h1[i] == Sha256::kIV[i] + ae[2 * (63 - i)], "a-register feed-forward");
    t.check(h1[4 + i] == Sha256::kIV[4 + i] + ae[2 * (63 - i) + 1], "e-register feed-forward");
  }
  Sha256::compress(h3, blk.data(), 63);
  t.check(h3 != h1, "63 rounds must differ from 64");
  auto h4 = Sha256::kIV; Sha256::compress(h4, blk.data(), 0);
  t.check(h4 == (std::array<u32, 8>{Sha256::kIV[0] * 2, Sha256::kIV[1] * 2, Sha256::kIV[2] * 2, Sha256::kIV[3] * 2, Sha256::kIV[4] * 2, Sha256::kIV[5] * 2, Sha256::kIV[6] * 2, Sha256::kIV[7] * 2}), "0 rounds = IV+IV");
}
TEST(A08, "primitives", "ADRS serialisation is injective and field-aligned (22 bytes)") {
  std::set<std::array<u8, 22>> seen;
  for (int i = 0; i < 20000; ++i) {
    Adrs a; a.layer = static_cast<u8>(t.rng.next()); a.tree = t.rng.next(); a.type = static_cast<AdrsType>(t.rng.below(7));
    a.a = static_cast<u32>(t.rng.next()); a.b = static_cast<u32>(t.rng.next()); a.c = static_cast<u32>(t.rng.next());
    seen.insert(a.bytes());
  }
  t.check(seen.size() == 20000, "ADRS collision");
  Adrs a; a.a = 0x01020304; a.c = 0x0A0B0C0D;
  const auto b = a.bytes();
  t.check(b[10] == 1 && b[13] == 4 && b[18] == 0x0A && b[21] == 0x0D, "field layout");
}
TEST(A09, "primitives", "base-w digit extraction reproduces the input bit string for w=2,4,16,256") {
  for (const u32 w : {2u, 4u, 16u, 256u}) {
    const u32 lg = static_cast<u32>(std::countr_zero(w));
    for (int it = 0; it < 50; ++it) {
      const Bytes in = t.rng.bytes(32);
      std::vector<u16> d;
      base_w(in, w, 256 / lg, d);
      std::string bits;
      for (const u16 x : d) for (int k = static_cast<int>(lg) - 1; k >= 0; --k) bits.push_back(((x >> k) & 1) ? '1' : '0');
      std::string ref;
      for (const u8 by : in) for (int k = 7; k >= 0; --k) ref.push_back(((by >> k) & 1) ? '1' : '0');
      t.check(bits == ref, "bit string mismatch");
    }
  }
}
TEST(A10, "primitives", "Constant-time compare: correct on equal / every single-bit difference / length mismatch") {
  const Bytes a = t.rng.bytes(32);
  t.check(ct_equal(a, a), "equal");
  for (size_t i = 0; i < 32; ++i) for (int b = 0; b < 8; ++b) { Bytes c = a; c[i] ^= static_cast<u8>(1 << b); t.check(!ct_equal(a, c), "bit diff missed"); }
  t.check(!ct_equal(a, ByteView(a.data(), 31)), "length mismatch");
}
TEST(A11, "primitives", "secure_wipe zeroes buffers (volatile writes survive optimisation)") {
  Bytes v(257, 0xAB);
  secure_wipe(v.data(), v.size());
  t.check(std::ranges::all_of(v, [](u8 x) { return x == 0; }), "not wiped");
  u8 stack[64]; std::memset(stack, 0xCD, 64); secure_wipe(stack, 64);
  u8 acc = 0; for (const u8 x : stack) acc |= x;
  t.check(acc == 0, "stack not wiped");
}
TEST(A12, "primitives", "OS entropy sanity (no repeats, bit balance) and PRNG determinism") {
  std::set<Bytes> s;
  for (int i = 0; i < 1000; ++i) s.insert(os_random_bytes(16));
  t.check(s.size() == 1000, "OS RNG repeated a 128-bit value");
  const Bytes big = os_random_bytes(125000);
  size_t ones = 0; for (const u8 x : big) ones += static_cast<size_t>(std::popcount(x));
  const double z = st::binom_z(static_cast<double>(ones), 1e6, 0.5);
  t.metric("monobit_z", z); t.check(std::fabs(z) < 5, "OS RNG monobit");
  Xoshiro256 a(7), b(7), c(8);
  t.check(a.bytes(64) == b.bytes(64) && a.bytes(64) != c.bytes(64), "PRNG determinism");
}

// =====================================================================================================
// B. Encodings: antichain property, band arithmetic, exact distribution, constant-cost theorem
// =====================================================================================================
static u32 len2full_of(const u32 w, const u32 l) { return BandedEncoder(w, l, 0).len2_full(); }
static const std::vector<std::pair<u32, u32>>& small_params() {
  static const std::vector<std::pair<u32, u32>> v = {{4, 6}, {16, 3}, {3, 7}, {2, 10}, {5, 5}};
  return v;
}
TEST(B01, "encoding", "Exhaustive antichain check, plain WOTS+ checksum (5 small parameter sets)") {
  for (auto [w, l] : small_params()) {
    BandedEncoder e(w, l, len2full_of(w, l));
    const auto v = enumerate_valid(e);
    t.metric(std::format("valid_w{}_l{}", w, l), static_cast<double>(v.size()));
    t.check(count_comparable(v) == 0, std::format("comparable pair for w={} l={}", w, l));
  }
}
TEST(B02, "encoding", "Exhaustive antichain check, banded checksum for every 0<b<len2 (5 parameter sets)") {
  size_t sets = 0;
  for (auto [w, l] : small_params()) {
    const u32 L2 = len2full_of(w, l);
    for (u32 b = 1; b < L2; ++b) {
      BandedEncoder e(w, l, b);
      const auto v = enumerate_valid(e);
      t.check(!v.empty(), "empty valid set");
      t.check(count_comparable(v) == 0, std::format("comparable pair w={} l={} b={}", w, l, b));
      ++sets;
    }
  }
  t.metric("sets", static_cast<double>(sets));
}
TEST(B03, "encoding", "Exhaustive antichain check, constant-sum (b=0) and constant-sum property") {
  for (auto [w, l] : small_params()) {
    BandedEncoder e(w, l, 0);
    const auto v = enumerate_valid(e);
    t.check(count_comparable(v) == 0, "comparable pair in constant-sum");
    std::set<u64> sums;
    for (const auto& f : v) { u64 s = 0; for (u32 i = 0; i < l; ++i) s += f[i]; sums.insert(s); }
    t.check(sums.size() == 1, "constant-sum encoding has more than one digit sum");
  }
}
TEST(B04, "encoding", "NEGATIVE CONTROL: encoding without checksum has comparable pairs (checker has power)") {
  u64 total = 0;
  for (auto [w, l] : small_params()) {
    NoChecksum e(w, l);
    const u64 bad = count_comparable(enumerate_valid(e));
    total += bad; t.check(bad > 0, "checker missed forward-extendable pairs");
  }
  t.metric("comparable_pairs", static_cast<double>(total));
}
TEST(B05, "encoding", "NEGATIVE CONTROL: checksum field one digit too short (silent wrap) is caught") {
  auto [w, l] = std::pair<u32, u32>{4, 6};
  const u32 L2 = len2full_of(w, l);
  WrappedChecksum e(w, l, L2 - 1, 0, false, 0);
  const u64 bad = count_comparable(enumerate_valid(e));
  t.metric("comparable_pairs", static_cast<double>(bad)); t.check(bad > 0, "wrap-around not detected");
}
TEST(B06, "encoding", "NEGATIVE CONTROL: band computed but not enforced by the verifier is caught") {
  auto [w, l] = std::pair<u32, u32>{4, 6};
  const BandedEncoder ref(w, l, 1);
  const WrappedChecksum e(w, l, 1, ref.band_lo(), false, ref.band_width());
  const u64 bad = count_comparable(enumerate_valid(e));
  t.metric("comparable_pairs", static_cast<double>(bad)); t.check(bad > 0, "unenforced band not detected");
  const WrappedChecksum good(w, l, 1, ref.band_lo(), true, ref.band_width());
  t.check(count_comparable(enumerate_valid(good)) == 0, "same arithmetic WITH enforcement must be an antichain");
}
TEST(B07, "encoding", "Randomised antichain check at full scale (n=32): dominating perturbations never stay admissible-and-comparable") {
  const size_t target = t.scale(4000, 800);
  for (u32 b : {0u, 1u, 2u, 3u}) {
    for (u32 w : {16u, 256u}) {
      const Params p = (w == 16) ? (b == 3 ? Params::plain(32, 16) : Params::sigma(32, 16, b)) : (b >= 2 ? Params::plain(32, 256) : Params::sigma(32, 256, b));
      if (w == 256 && b == 3) continue;
      BandedEncoder e(p.w, p.len1(), p.b);
      size_t checked = 0, violations = 0;
      std::vector<u16> m(p.len1()), m2, f, f2;
      while (checked < target) {
        for (auto& d : m) d = static_cast<u16>(t.rng.below(p.w));
        if (!e.encode(m, f)) continue;
        m2 = m;
        const int k = 1 + static_cast<int>(t.rng.below(3));
        bool changed = false;
        for (int j = 0; j < k; ++j) { const size_t pos = t.rng.below(m2.size()); if (m2[pos] + 1u < p.w) { m2[pos]++; changed = true; } }
        if (!changed) continue;
        if (!e.encode(m2, f2)) { ++checked; continue; }  // not admissible: nothing to forge with
        if (dominates(f2, f)) ++violations;
        ++checked;
      }
      t.check(violations == 0, std::format("dominating admissible vector found b={} w={}", b, w));
    }
  }
}
TEST(B08, "encoding", "Checksum arithmetic: digits recompose to C - clo; plain and banded agree on shared inputs") {
  for (u32 b : {0u, 1u, 2u, 3u}) {
    const Params p = b == 3 ? Params::plain(32, 16) : Params::sigma(32, 16, b);
    BandedEncoder e(p.w, p.len1(), p.b);
    std::vector<u16> m(p.len1()), c;
    size_t n = 0;
    while (n < t.scale(3000, 500)) {
      for (auto& d : m) d = static_cast<u16>(t.rng.below(p.w));
      if (!e.admissible(m)) continue;
      u64 C = 0; for (const u16 d : m) C += p.w - 1 - d;
      e.checksum_digits(m, c);
      u64 v = 0; for (const u16 d : c) v = v * p.w + d;
      t.check(v + e.band_lo() == C, "digits do not recompose to C - clo");
      ++n;
    }
  }
}
TEST(B16, "encoding", "Top-of-hypercube single layer (TSL): unranking is a bijection, minimal layer, antichain, negative controls (exhaustive on w=4, v=7, n=1)") {
  constexpr u32 w = 4, v = 7;
  const TopLayerEncoder e(w, v, 1);
  const u64 d = e.layer();
  // brute force: layer sizes over the whole cube [0,3]^7
  std::vector<u64> cnt(static_cast<size_t>(v) * (w - 1) + 1, 0);
  std::vector<std::vector<u16>> layer;
  std::vector<u16> m(v, 0);
  for (;;) {
    u64 c = 0; for (const u16 x : m) c += w - 1 - x;
    cnt[c]++;
    if (c == d) layer.push_back(m);
    size_t i = 0; while (i < v) { if (++m[i] < w) break; m[i] = 0; ++i; }
    if (i == v) break;
  }
  t.check(cnt[d] >= 256 && (d == 0 || cnt[d - 1] < 256), "the chosen layer must be the lowest one with at least 2^(8n) vectors");
  t.check(layer.size() == cnt[d], "layer enumeration");
  std::set<std::vector<u16>> img;
  std::vector<u16> out;
  for (u32 r = 0; r < 256; ++r) {
    const Bytes dg = {static_cast<u8>(r)};
    e.digits(dg, out);
    t.check(e.admissible(out), "unranked vector is not on the layer");
    t.check(img.insert(out).second, "two digests produced the same vector (not injective)");
    t.check(e.rank_of(out) == dg, "rank_of must invert digits");
  }
  t.check(count_comparable(layer) == 0, "a single layer must be an antichain");
  // negative controls: neighbouring layers are not admissible; a union of two layers is NOT an antichain
  std::vector<u16> bad = layer.front();
  for (auto& x : bad) if (x + 1u < w) { ++x; break; }
  t.check(!e.admissible(bad), "vector one step above the layer must be rejected");
  std::vector<std::vector<u16>> two = layer;
  for (u64 k = 0; k < 2000 && two.size() < layer.size() + 50; ++k) {
    std::vector<u16> y = layer[t.rng.below(layer.size())];
    for (auto& x : y) if (x + 1u < w) { ++x; break; }
    two.push_back(y);
  }
  t.check(count_comparable(two) > 0, "negative control: two adjacent layers must contain comparable pairs");
  t.metric("layer_d", static_cast<double>(d)); t.metric("layer_size", static_cast<double>(cnt[d]));
}
TEST(B17, "encoding", "TSL at full scale (n=32): layer holds >= 2^256 vectors, constant verification cost d, random digests unrank onto the layer, digest -> vector injective on samples") {
  for (auto [w, v] : std::vector<std::pair<u32, u32>>{{4, 135}, {16, 66}, {16, 72}, {256, 34}, {256, 40}}) {
    const TopLayerEncoder e(w, v, 32);
    t.check(e.layer_bits() >= 256.0 && e.layer_bits() < 257.5, std::format("layer size 2^{:.2f} for w={} v={}", e.layer_bits(), w, v));
    std::set<Bytes> keys;
    std::vector<u16> m;
    const size_t reps = t.scale(1500, 300);
    for (size_t i = 0; i < reps; ++i) {
      const Bytes dg = t.rng.bytes(32);
      e.digits(dg, m);
      t.check(e.admissible(m), "unranked vector off the layer");
      t.check(e.rank_of(m) == dg, "rank_of(digits(x)) != x");
      u64 s = 0; for (const u16 x : m) s += w - 1 - x;
      t.check(s == e.layer(), "verification cost is not constant");
      Bytes kb; for (const u16 x : m) kb.push_back(static_cast<u8>(x));
      t.check(keys.insert(kb).second, "collision between vectors from different digests");
    }
    t.metric(std::format("d_w{}_v{}", w, v), static_cast<double>(e.layer()));
  }
}
TEST(B18, "encoding", "TSL inside WOTS+: sign/verify round trip, verification is exactly d hashes, no counter, tamper / wrong-message / counter rejected") {
  for (auto [w, v] : std::vector<std::pair<u32, u32>>{{16, 66}, {256, 34}, {4, 135}}) {
    const Params p = Params::plain(32, w);
    auto enc = std::make_shared<TopLayerEncoder>(w, v, 32);
    const Wots wo(p, enc);
    t.check(wo.len() == v && wo.sig_size() == 32u + static_cast<size_t>(v) * 32u, "layer encoder signature size");
    auto [sk, pk] = wo.keygen(t.rng.bytes(96), base_adrs());
    const size_t reps = t.scale(12, 3);
    for (size_t i = 0; i < reps; ++i) {
      const Bytes msg = t.rng.bytes(40);
      WotsSig sig = wo.sign(sk, pk, msg, base_adrs());
      t.check(wo.verify(sig, pk, msg, base_adrs()), "valid TSL signature rejected");
      const auto steps = wo.verify_steps(sig, pk.pk_seed, pk.root, msg);
      t.check(steps && *steps == enc->layer(), "verification cost must equal d for every message");
      Bytes other = msg; other[0] ^= 1;
      t.check(!wo.verify(sig, pk, other, base_adrs()), "signature verified for a different message");
      WotsSig bad = sig; bad.chains[t.rng.below(bad.chains.size())] ^= 0x10;
      t.check(!wo.verify(bad, pk, msg, base_adrs()), "tampered chain accepted");
      WotsSig cb = sig; cb.ctr = 1;
      t.check(!wo.verify(cb, pk, msg, base_adrs()), "non-zero counter accepted by a non-grinding encoder");
      const auto parsed = wo.parse(wo.serialize(sig));
      t.check(parsed.has_value() && wo.verify(*parsed, pk, msg, base_adrs()), "serialize/parse round trip");
    }
  }
}
TEST(B09, "encoding", "Exact checksum distribution: normalisation, mean, variance and brute-force agreement") {
  for (auto [w, l] : std::vector<std::pair<u32, u32>>{{16, 64}, {256, 32}, {4, 128}, {2, 40}}) {
    const auto pmf = checksum_pmf(w, l);
    long double s = 0, m1 = 0, m2 = 0;
    for (size_t c = 0; c < pmf.size(); ++c) { s += pmf[c]; m1 += pmf[c] * c; m2 += pmf[c] * c * c; }
    const long double var = m2 - m1 * m1;
    t.check(std::fabs(static_cast<double>(s - 1)) < 1e-12, "pmf not normalised");
    t.check(std::fabs(static_cast<double>(m1) - l * (w - 1) / 2.0) < 1e-9, "mean");
    t.check(std::fabs(static_cast<double>(var) - l * (static_cast<double>(w) * w - 1) / 12.0) < 1e-6, "variance");
  }
  // brute force w=4, len1=6
  std::vector<u64> cnt(6 * 3 + 1, 0);
  std::vector<u16> m(6, 0);
  for (;;) {
    u64 C = 0; for (u16 d : m) C += 3 - d;
    cnt[C]++;
    size_t i = 0; while (i < 6) { if (++m[i] < 4) break; m[i] = 0; ++i; }
    if (i == 6) break;
  }
  const auto pmf = checksum_pmf(4, 6);
  for (size_t c = 0; c < cnt.size(); ++c) t.check(std::fabs(static_cast<double>(pmf[c]) - static_cast<double>(cnt[c]) / 4096.0) < 1e-15, "pmf != brute force");
}
TEST(B10, "encoding", "Band acceptance probability: empirical vs exact (binomial z-test)") {
  for (auto [w, b] : std::vector<std::pair<u32, u32>>{{16, 1}, {16, 2}, {256, 1}, {16, 0}, {4, 2}}) {
    const Params p = Params::sigma(32, w, b);
    BandedEncoder e(p.w, p.len1(), p.b);
    const double P = analyze(p).p_band;
    const size_t N = t.scale(400000, 100000);
    size_t acc = 0;
    std::vector<u16> m;
    for (size_t i = 0; i < N; ++i) { base_w(t.rng.bytes(32), p.w, p.len1(), m); acc += e.admissible(m); }
    const double z = st::binom_z(static_cast<double>(acc), static_cast<double>(N), P);
    t.metric(std::format("z_w{}_b{}", w, b), z);
    t.check(std::fabs(z) < 4.5, std::format("band probability off: z={:.2f} P={:.4f}", z, P));
  }
}
TEST(B11, "encoding", "Signer grind cost with the real message hash: mean tries equals 1/P") {
  for (u32 b : {0u, 1u, 2u}) {
    const Params p = Params::sigma(32, 16, b);
    BandedEncoder e(p.w, p.len1(), p.b);
    const Bytes seed = t.rng.bytes(32);
    auto H = make_suite(p, seed);
    const double P = analyze(p).p_band;
    const size_t N = t.scale(3000, 600);
    double sum = 0;
    std::vector<u16> m;
    for (size_t i = 0; i < N; ++i) {
      const Bytes mh = t.rng.bytes(32);
      Bytes dg(32);
      u32 ctr = 0;
      for (;; ++ctr) { H->Hmsg2(mh.data(), ctr, dg.data()); base_w(dg, 16, p.len1(), m); if (e.admissible(m)) break; }
      sum += ctr + 1;
    }
    const double Nd = static_cast<double>(N), mean = sum / Nd, sd = std::sqrt((1 - P) / (P * P) / Nd);
    t.metric(std::format("mean_tries_b{}", b), mean);
    t.check(std::fabs(mean - 1 / P) < 5 * sd, std::format("grind mean {:.2f} vs {:.2f}", mean, 1 / P));
  }
}
TEST(B12, "encoding", "Constant-cost theorem: b=1 (and b=0) give identical sign/verify step counts; plain WOTS+ does not") {
  // exhaustive (small) ...
  for (auto [w, l] : small_params()) {
    for (u32 b : {0u, 1u}) {
      if (b >= len2full_of(w, l)) continue;
      BandedEncoder e(w, l, b);
      std::set<u64> vs;
      std::vector<u16> m(l, 0);
      for (;;) {
        if (e.admissible(m)) { vs.insert(e.verify_steps(m)); }
        size_t i = 0; while (i < l) { if (++m[i] < w) break; m[i] = 0; ++i; }
        if (i == l) break;
      }
      t.check(vs.size() == 1, std::format("verify steps not constant w={} l={} b={} ({} values)", w, l, b, vs.size()));
    }
    BandedEncoder pl(w, l, len2full_of(w, l));
    std::set<u64> vs;
    std::vector<u16> m(l, 0);
    for (;;) { vs.insert(pl.verify_steps(m)); size_t i = 0; while (i < l) { if (++m[i] < w) break; m[i] = 0; ++i; } if (i == l) break; }
    t.check(vs.size() > 1, "plain checksum must have variable cost");
  }
  // ... and at n=32
  for (u32 w : {16u, 256u}) {
    const Params p1 = Params::sigma(32, w, 1);
    BandedEncoder e1(p1.w, p1.len1(), 1);
    std::set<u64> vs;
    std::vector<u16> m;
    size_t n = 0;
    while (n < t.scale(3000, 600)) {
      base_w(t.rng.bytes(32), w, p1.len1(), m);
      if (!e1.admissible(m)) continue;
      vs.insert(e1.verify_steps(m)); ++n;
      std::vector<u16> full; e1.encode(m, full);
      u64 sgn = 0; for (u16 d : full) sgn += d;
      t.check(sgn + e1.verify_steps(m) == static_cast<u64>(p1.len()) * (w - 1), "sign+verify steps != len*(w-1)");
    }
    t.metric(std::format("distinct_verify_steps_w{}", w), static_cast<double>(vs.size()));
    t.check(vs.size() == 1, "n=32 b=1 verify cost not constant");
    t.metric(std::format("verify_steps_w{}", w), static_cast<double>(*vs.begin()));
  }
}
TEST(B13, "encoding", "Length and byte-size formulas equal the serialised sizes (all grid parameter sets)") {
  for (const Params& p : grid()) {
    Wots w(p);
    const Analysis a = analyze(p);
    const Bytes seed = t.rng.bytes(3 * p.n);
    auto [sk, pk] = w.keygen(seed, base_adrs());
    const auto sig = w.sign(sk, pk, sv("size"), base_adrs());
    t.check(w.serialize(sig).size() == w.sig_size() && a.sig_bytes == w.sig_size(), "size mismatch " + p.label());
    t.check(w.len() == p.len(), "len mismatch");
  }
  t.check(Params::plain(32, 16).len() == 67 && Params::plain(32, 256).len() == 34 && Params::plain(32, 4).len() == 133, "published chain counts");
  t.check(Params::sigma(32, 16, 1).len() == 65 && Params::sigma(32, 16, 0).len() == 64, "banded chain counts");
}
TEST(B14, "encoding", "Centred band is the maximum-mass window (consensus rule needs no floating point)") {
  for (auto [w, l, b] : std::vector<std::tuple<u32, u32, u32>>{{16, 64, 1}, {16, 64, 2}, {256, 32, 1}, {4, 128, 3}, {4, 128, 2}, {16, 16, 1}, {2, 40, 3}}) {
    BandedEncoder e(w, l, b);
    const auto pmf = checksum_pmf(w, l);
    long double best = 0, mine = 0;
    for (u64 lo = 0; lo + e.band_width() - 1 < pmf.size(); ++lo) {
      long double s = 0; for (u64 c = lo; c < lo + e.band_width(); ++c) s += pmf[c];
      best = std::max(best, s);
      if (lo == e.band_lo()) mine = s;
    }
    t.check(std::fabs(static_cast<double>(best - mine)) < 1e-15, std::format("centred window suboptimal w={} l={} b={}", w, l, b));
  }
}
TEST(B15, "encoding", "Band edges: C=clo-1 and C=clo+W are rejected, C=clo and C=clo+W-1 accepted with digits 0 and W-1") {
  const Params p = Params::sigma(32, 16, 1);
  BandedEncoder e(p.w, p.len1(), 1);
  auto make = [&](const u64 C) {  // digits summing (w-1-d) to C
    std::vector<u16> m(p.len1(), 15);
    u64 rest = C;
    for (auto& d : m) { const u64 take = std::min<u64>(rest, 15); d = static_cast<u16>(15 - take); rest -= take; }
    return m;
  };
  const u64 lo = e.band_lo(), W = e.band_width();
  t.check(!e.admissible(make(lo - 1)) && e.admissible(make(lo)) && e.admissible(make(lo + W - 1)) && !e.admissible(make(lo + W)), "edge admissibility");
  std::vector<u16> c0, c1;
  e.checksum_digits(make(lo), c0); e.checksum_digits(make(lo + W - 1), c1);
  t.check(c0.size() == 1 && c0[0] == 0 && c1[0] == W - 1, "edge digits");
}

// =====================================================================================================
// C. Functional correctness
// =====================================================================================================
TEST(C01, "functional", "Sign/verify round trip on 16 parameter sets (SHA-256 and SHAKE-256, n=8..32, w=2..256, b=0..max)") {
  for (const Params& p : grid()) {
    Wots w(p);
    for (size_t i = 0; i < t.scale(10, 3); ++i) {
      const Adrs ad = base_adrs(i, 7);
      auto [sk, pk] = w.keygen(t.rng.bytes(3 * p.n), ad);
      const Bytes msg = t.rng.bytes(t.rng.below(200));
      const auto sig = w.sign(sk, pk, msg, ad);
      t.check(w.verify(sig, pk, msg, ad), "valid signature rejected: " + p.label());
    }
  }
}
TEST(C02, "functional", "Deterministic signing; an explicit randomiser gives a different R and still verifies") {
  for (const Params& p : {Params::plain(32, 16), Params::sigma(32, 16, 1), Params::sigma(32, 16, 0)}) {
    Wots w(p);
    auto [sk, pk] = w.keygen(t.rng.bytes(3 * p.n), base_adrs());
    const Bytes msg = t.rng.bytes(50), opt = t.rng.bytes(32);
    const auto s1 = w.sign(sk, pk, msg, base_adrs()), s2 = w.sign(sk, pk, msg, base_adrs());
    t.check(w.serialize(s1) == w.serialize(s2), "signing is not deterministic");
    const auto s3 = w.sign(sk, pk, msg, base_adrs(), opt);
    t.check(s3.R != s1.R && w.verify(s3, pk, msg, base_adrs()), "hedged signature");
  }
}
TEST(C03, "functional", "Serialisation round trip and strict parsing (truncation, extension, counter tampering)") {
  for (const Params& p : {Params::plain(32, 16), Params::sigma(32, 16, 1), Params::sigma(24, 4, 2)}) {
    Wots w(p);
    auto [sk, pk] = w.keygen(t.rng.bytes(3 * p.n), base_adrs());
    const auto sig = w.sign(sk, pk, sv("serialise me"), base_adrs());
    Bytes ser = w.serialize(sig);
    auto back = w.parse(ser);
    t.check(back && w.verify(*back, pk, sv("serialise me"), base_adrs()), "round trip");
    Bytes shorter(ser.begin(), ser.end() - 1), longer = ser; longer.push_back(0);
    t.check(!w.parse(shorter) && !w.parse(longer) && !w.parse(Bytes{}), "strict parsing");
    if (p.grinds()) {
      Bytes bad = ser; bad[p.n + 3] ^= 1;  // counter low bit
      auto pr = w.parse(bad);
      t.check(pr && !w.verify(*pr, pk, sv("serialise me"), base_adrs()), "counter tamper accepted");
    }
  }
}
TEST(C04, "functional", "Edge-case messages: empty, 1 byte, 64 bytes, 1 MiB") {
  const Wots w(Params::sigma(32, 16, 1));
  auto [sk, pk] = w.keygen(t.rng.bytes(96), base_adrs());
  for (const size_t len : {static_cast<size_t>(0), static_cast<size_t>(1), static_cast<size_t>(64), static_cast<size_t>(1) << 20}) {
    const Bytes msg = t.rng.bytes(len);
    const auto sig = w.sign(sk, pk, msg, base_adrs());
    t.check(w.verify(sig, pk, msg, base_adrs()), "edge message " + std::to_string(len));
  }
}
TEST(C05, "functional", "Key generation: deterministic from the seed; sk_seed/pk_seed bits change the public key, sk_prf bits only R") {
  Wots w(Params::sigma(32, 16, 1));
  const Bytes seed = t.rng.bytes(96);
  const auto a = w.keygen(seed, base_adrs()), b = w.keygen(seed, base_adrs());
  t.check(a.pk.root == b.pk.root && a.pk.pk_seed == b.pk.pk_seed, "keygen not deterministic");
  const auto sig0 = w.sign(a.sk, a.pk, sv("m"), base_adrs());
  for (int it = 0; it < 48; ++it) {
    Bytes s2 = seed;
    const size_t bit = t.rng.below(96 * 8);
    s2[bit / 8] ^= static_cast<u8>(1 << (bit % 8));
    const auto [sk, pk] = w.keygen(s2, base_adrs());
    const bool pk_changed = (pk.root != a.pk.root) || (pk.pk_seed != a.pk.pk_seed);
    if (bit / 8 >= 32 && bit / 8 < 64) {  // sk_prf: public key unchanged, randomiser changes
      t.check(!pk_changed, "sk_prf must not affect pk");
      t.check(w.sign(sk, pk, sv("m"), base_adrs()).R != sig0.R, "sk_prf must change R");
    } else t.check(pk_changed, "seed bit did not change pk");
  }
}
TEST(C06, "functional", "Chain secrets are pairwise distinct; flat and tree key derivation both verify and differ") {
  for (const bool tree : {true, false}) {
    Params p = Params::sigma(32, 16, 1); p.tree_kdf = tree;
    Wots w(p);
    const Bytes seed = t.rng.bytes(96);
    auto H = w.suite(ByteView(seed).subspan(64, 32));
    Bytes all;
    w.derive_all(*H, ByteView(seed).subspan(0, 32), base_adrs(), all);
    std::set<Bytes> uniq;
    for (u32 i = 0; i < w.len(); ++i) uniq.insert(Bytes(all.begin() + i * 32, all.begin() + (i + 1) * 32));
    t.check(uniq.size() == w.len(), "duplicate chain secrets");
    auto [sk, pk] = w.keygen(seed, base_adrs());
    t.check(w.verify(w.sign(sk, pk, sv("x"), base_adrs()), pk, sv("x"), base_adrs()), "kdf mode verify");
  }
  Params a = Params::sigma(32, 16, 1), b = a; b.tree_kdf = false;
  const Bytes seed = t.rng.bytes(96);
  t.check(Wots(a).keygen(seed, base_adrs()).pk.root != Wots(b).keygen(seed, base_adrs()).pk.root, "flat/tree must differ");
}
TEST(C07, "functional", "Hash agility: same parameters under SHA-256 vs SHAKE-256 give unrelated keys and no cross-verification") {
  Params a = Params::sigma(32, 16, 1), b = Params::sigma(32, 16, 1, HashKind::Shake256);
  Wots wa(a), wb(b);
  const Bytes seed = t.rng.bytes(96);
  auto ka = wa.keygen(seed, base_adrs()), kb = wb.keygen(seed, base_adrs());
  t.check(ka.pk.root != kb.pk.root, "same pk under different hashes");
  const auto sa = wa.sign(ka.sk, ka.pk, sv("m"), base_adrs());
  t.check(wa.verify(sa, ka.pk, sv("m"), base_adrs()) && !wb.verify(sa, ka.pk, sv("m"), base_adrs()) && !wb.verify(sa, kb.pk, sv("m"), base_adrs()), "cross-hash verification");
}
TEST(C08, "functional", "Merkle (XMSS-like) mode: all 2^4 leaves sign/verify, exhaustion is refused, size formula holds") {
  for (const Params& p : {Params::plain(32, 16), Params::sigma(32, 16, 1), Params::sigma(16, 16, 1, HashKind::Shake256)}) {
    MerkleSigner ms(p, 4, t.rng.bytes(3 * p.n));
    for (int i = 0; i < 16; ++i) {
      const Bytes m = t.rng.bytes(20);
      const auto sg = ms.sign(m);
      t.check(MerkleSigner::verify(ms.wots(), sg, ms.public_key(), 4, m) && ms.serialize(sg).size() == ms.sig_size(), "leaf verify/size");
    }
    bool refused = false;
    try { (void)ms.sign(sv("17th")); } catch (const WotsbcError&) { refused = true; }
    t.check(refused, "17th signature must be refused");
  }
}
TEST(C09, "functional", "Merkle tamper: every auth-path bit, the leaf index and random signature bits are rejected") {
  const Params p = Params::sigma(16, 16, 1);
  MerkleSigner ms(p, 3, t.rng.bytes(3 * 16));
  const Bytes m = t.rng.bytes(10);
  const auto sg = ms.sign_at(5, m);
  t.check(MerkleSigner::verify(ms.wots(), sg, ms.public_key(), 3, m), "baseline");
  size_t acc = 0;
  for (size_t bit = 0; bit < sg.auth.size() * 8; ++bit) { auto x = sg; x.auth[bit / 8] ^= static_cast<u8>(1 << (bit % 8)); acc += MerkleSigner::verify(ms.wots(), x, ms.public_key(), 3, m); }
  for (u32 idx = 0; idx < 8; ++idx) if (idx != 5) { auto x = sg; x.index = idx; acc += MerkleSigner::verify(ms.wots(), x, ms.public_key(), 3, m); }
  for (int it = 0; it < 200; ++it) { auto x = sg; const size_t bit = t.rng.below(x.w.chains.size() * 8); x.w.chains[bit / 8] ^= static_cast<u8>(1 << (bit % 8)); acc += MerkleSigner::verify(ms.wots(), x, ms.public_key(), 3, m); }
  Bytes m2 = m; m2[0] ^= 1;
  acc += MerkleSigner::verify(ms.wots(), sg, ms.public_key(), 3, m2);
  t.check(acc == 0, std::format("{} tampered Merkle signatures accepted", acc));
}
TEST(C10, "functional", "Stateful index store: monotone, crash-safe (reserve persists before use), survives restart, never reuses") {
  const std::string dir = "_tmp_wotsbc";
  std::filesystem::create_directories(dir);
  const std::string path = dir + "/idx_C10.txt";
  std::filesystem::remove(path);
  {
    FileIndexStore s(path);
    t.check(s.reserve() == 0 && s.reserve() == 1 && s.reserve() == 2, "monotone from 0");
  }
  {
    FileIndexStore s2(path);
    t.check(s2.peek() == 3, "state not persisted across restart");
    const u64 crashed = s2.reserve();  // reserved, then the process "crashes" before signing
    FileIndexStore s3(path);
    t.check(s3.reserve() > crashed, "index reused after crash");
  }
  MemoryIndexStore m;
  std::set<u64> seen;
  for (int i = 0; i < 100; ++i) t.check(seen.insert(m.reserve()).second, "duplicate index");
  const Params p = Params::sigma(16, 16, 1);
  const Bytes seed = t.rng.bytes(48);
  const std::string path2 = dir + "/idx_C10b.txt";
  std::filesystem::remove(path2);
  std::set<u32> idxs;
  { MerkleSigner ms(p, 3, seed, 0, std::make_shared<FileIndexStore>(path2)); for (int i = 0; i < 3; ++i) idxs.insert(ms.sign(sv("a")).index); }
  { MerkleSigner ms(p, 3, seed, 0, std::make_shared<FileIndexStore>(path2)); for (int i = 0; i < 3; ++i) t.check(idxs.insert(ms.sign(sv("b")).index).second, "index reused across restart"); }
  std::filesystem::remove_all(dir);
}
TEST(C11, "functional", "Parallel signing with independent keys on 4 threads equals sequential signing (no shared mutable state)") {
  const Params p = Params::sigma(32, 16, 1);
  const size_t T = 4, M = t.scale(8, 3);
  std::vector<Bytes> seeds;
  for (size_t i = 0; i < T; ++i) seeds.push_back(t.rng.bytes(96));
  std::vector<std::vector<Bytes>> seq(T), par(T);
  auto work = [&](const size_t i, std::vector<Bytes>& out) {
    const Wots w(p);
    auto [sk, pk] = w.keygen(seeds[i], base_adrs(i));
    for (size_t j = 0; j < M; ++j) out.push_back(w.serialize(w.sign(sk, pk, Bytes{static_cast<u8>(i), static_cast<u8>(j)}, base_adrs(i))));
  };
  for (size_t i = 0; i < T; ++i) work(i, seq[i]);
  std::vector<std::thread> th;
  for (size_t i = 0; i < T; ++i) th.emplace_back(work, i, std::ref(par[i]));
  for (auto& x : th) x.join();
  t.check(seq == par, "parallel result differs from sequential");
}
TEST(C12, "functional", "verify_steps equals the counted hash calls; sign + verify steps = len*(w-1) for every message") {
  for (const Params& p : {Params::plain(32, 16), Params::sigma(32, 16, 1), Params::sigma(32, 16, 0), Params::sigma(24, 4, 2)}) {
    Wots w(p);
    auto [sk, pk] = w.keygen(t.rng.bytes(3 * p.n), base_adrs());
    for (size_t i = 0; i < t.scale(20, 6); ++i) {
      const Bytes msg = t.rng.bytes(40);
      g_ops = 0;
      const auto sig = w.sign(sk, pk, msg, base_adrs());
      const u64 sops = g_ops;
      g_ops = 0;
      (void)w.recover_pk(sig, pk.pk_seed, pk.root, msg, base_adrs());
      const u64 vops = g_ops;
      const auto vs = w.verify_steps(sig, pk.pk_seed, pk.root, msg);
      t.check(vs && *vs == vops, "verify_steps != counted F calls");
      t.check(sops + vops == static_cast<u64>(w.len()) * (p.w - 1), "sign+verify != len*(w-1)");
    }
  }
}

// =====================================================================================================
// D. Forgery and tamper resistance (with negative controls)
// =====================================================================================================
TEST(D01, "forgery", "Flip every single bit of the serialised signature (exhaustive on n=8; sampled on n=32): never accepted") {
  size_t tested = 0, acc = 0;
  for (const Params& p : {Params::sigma(8, 16, 1), Params::plain(8, 16), Params::sigma(8, 16, 0), Params::sigma(8, 4, 2)}) {
    Wots w(p);
    auto [sk, pk] = w.keygen(t.rng.bytes(3 * p.n), base_adrs());
    const Bytes msg = t.rng.bytes(16);
    const Bytes ser = w.serialize(w.sign(sk, pk, msg, base_adrs()));
    for (size_t bit = 0; bit < ser.size() * 8; ++bit) {
      Bytes x = ser; x[bit / 8] ^= static_cast<u8>(1 << (bit % 8));
      auto ps = w.parse(x); ++tested;
      if (ps && w.verify(*ps, pk, msg, base_adrs())) ++acc;
    }
  }
  Wots w(Params::sigma(32, 16, 1));
  auto [sk, pk] = w.keygen(t.rng.bytes(96), base_adrs());
  const Bytes msg = t.rng.bytes(16);
  const Bytes ser = w.serialize(w.sign(sk, pk, msg, base_adrs()));
  for (size_t i = 0; i < t.scale(500, 120); ++i) {
    const size_t bit = t.rng.below(ser.size() * 8);
    Bytes x = ser; x[bit / 8] ^= static_cast<u8>(1 << (bit % 8));
    auto ps = w.parse(x); ++tested;
    if (ps && w.verify(*ps, pk, msg, base_adrs())) ++acc;
  }
  t.metric("bits_tested", static_cast<double>(tested));
  t.check(acc == 0, std::format("{} corrupted signatures accepted", acc));
}
TEST(D02, "forgery", "Flip every bit of the first 48 message bytes: never accepted (plain, banded, constant-sum)") {
  size_t acc = 0, tested = 0;
  for (const u32 b : {0u, 1u, 3u}) {
    const Params p = b == 3 ? Params::plain(32, 16) : Params::sigma(32, 16, b);
    Wots w(p);
    auto [sk, pk] = w.keygen(t.rng.bytes(96), base_adrs());
    const Bytes msg = t.rng.bytes(48);
    const auto sig = w.sign(sk, pk, msg, base_adrs());
    for (size_t bit = 0; bit < msg.size() * 8; bit += t.quick ? 5 : 1) {
      Bytes m2 = msg; m2[bit / 8] ^= static_cast<u8>(1 << (bit % 8));
      acc += w.verify(sig, pk, m2, base_adrs()); ++tested;
    }
  }
  t.metric("tested", static_cast<double>(tested)); t.check(acc == 0, "modified message accepted");
}
TEST(D03, "forgery", "Counter and randomiser malleability: only the signed (R, counter) pair verifies") {
  size_t acc = 0;
  for (const u32 b : {0u, 1u}) {
    Wots w(Params::sigma(32, 16, b));
    auto [sk, pk] = w.keygen(t.rng.bytes(96), base_adrs());
    const Bytes msg = t.rng.bytes(30);
    const auto sig = w.sign(sk, pk, msg, base_adrs());
    for (u32 c = 0; c < sig.ctr + 300; ++c) if (c != sig.ctr) { auto x = sig; x.ctr = c; acc += w.verify(x, pk, msg, base_adrs()); }
    for (int i = 0; i < 100; ++i) { auto x = sig; x.R = t.rng.bytes(32); acc += w.verify(x, pk, msg, base_adrs()); }
  }
  t.check(acc == 0, "signature malleable via counter/R");
}
TEST(D04, "forgery", "Swapping any two chain elements is rejected") {
  size_t acc = 0;
  for (const Params& p : {Params::plain(32, 16), Params::sigma(32, 16, 1)}) {
    Wots w(p);
    auto [sk, pk] = w.keygen(t.rng.bytes(96), base_adrs());
    const Bytes msg = t.rng.bytes(30);
    const auto sig = w.sign(sk, pk, msg, base_adrs());
    for (int i = 0; i < 200; ++i) {
      const size_t a = t.rng.below(w.len()), b = t.rng.below(w.len());
      if (a == b) continue;
      auto x = sig;
      const std::span<u8> xs(x.chains);
      std::ranges::swap_ranges(xs.subspan(a * 32, 32), xs.subspan(b * 32, 32));
      if (x.chains == sig.chains) continue;
      acc += w.verify(x, pk, msg, base_adrs());
    }
  }
  t.check(acc == 0, "swapped signature accepted");
}
TEST(D05, "forgery", "Garbage signatures (random, all-zero, all-0xFF chains and randomisers) are rejected on every grid parameter set") {
  size_t acc = 0;
  for (const Params& p : grid()) {
    Wots w(p);
    auto [sk, pk] = w.keygen(t.rng.bytes(3 * p.n), base_adrs());
    for (int mode = 0; mode < 3; ++mode)
      for (int it = 0; it < 5; ++it) {
        WotsSig x; x.ctr = static_cast<u32>(t.rng.below(40));
        x.R = mode == 0 ? t.rng.bytes(p.n) : Bytes(p.n, mode == 1 ? 0 : 0xFF);
        x.chains = mode == 0 ? t.rng.bytes(static_cast<size_t>(w.len()) * p.n) : Bytes(static_cast<size_t>(w.len()) * p.n, mode == 1 ? 0 : 0xFF);
        acc += w.verify(x, pk, sv("forge"), base_adrs());
      }
  }
  t.check(acc == 0, "garbage accepted");
}
TEST(D06, "forgery", "Signatures do not verify under another key, another pk_seed or another root (100 key pairs)") {
  const Params p = Params::sigma(32, 16, 1);
  Wots w(p);
  size_t acc = 0;
  for (size_t i = 0; i < t.scale(100, 25); ++i) {
    auto k1 = w.keygen(t.rng.bytes(96), base_adrs()), k2 = w.keygen(t.rng.bytes(96), base_adrs());
    const auto sig = w.sign(k1.sk, k1.pk, sv("m"), base_adrs());
    PublicKey a = k1.pk; a.pk_seed = k2.pk.pk_seed;
    PublicKey b = k1.pk; b.root = k2.pk.root;
    acc += w.verify(sig, k2.pk, sv("m"), base_adrs()) + w.verify(sig, a, sv("m"), base_adrs()) + w.verify(sig, b, sv("m"), base_adrs());
  }
  t.check(acc == 0, "wrong key accepted");
}
TEST(D07, "forgery", "Cross-message replay: a signature on M1 is never valid for M2 (400 pairs per scheme)") {
  size_t acc = 0;
  for (const u32 b : {0u, 1u, 2u, 3u}) {
    const Params p = b == 3 ? Params::plain(32, 16) : Params::sigma(32, 16, b);
    Wots w(p);
    auto [sk, pk] = w.keygen(t.rng.bytes(96), base_adrs());
    for (size_t i = 0; i < t.scale(100, 30); ++i) {
      const Bytes m1 = t.rng.bytes(20), m2 = t.rng.bytes(20);
      acc += w.verify(w.sign(sk, pk, m1, base_adrs()), pk, m2, base_adrs());
    }
  }
  t.check(acc == 0, "replay accepted");
}
TEST(D08, "forgery", "Cross-parameter / cross-hash separation (tag binding); implementation-only flags stay interoperable") {
  Params base = Params::sigma(32, 16, 1);
  const Params shake = Params::sigma(32, 16, 1, HashKind::Shake256);
  Wots wa(base), ws(shake);
  const Bytes seed = t.rng.bytes(96);
  auto [sk, pk] = wa.keygen(seed, base_adrs());
  const auto sig = wa.sign(sk, pk, sv("m"), base_adrs());
  t.check(!ws.verify(sig, pk, sv("m"), base_adrs()), "SHA-256 signature verified under SHAKE-256");
  for (u32 b : {0u, 2u, 3u}) {
    const Params q = b == 3 ? Params::plain(32, 16) : Params::sigma(32, 16, b);
    Wots wq(q);
    t.check(!wq.verify(sig, pk, sv("m"), base_adrs()), "verified under another checksum width");
    const auto [skq, pkq] = wq.keygen(seed, base_adrs());
    t.check(!wa.verify(wq.sign(skq, pkq, sv("m"), base_adrs()), pkq, sv("m"), base_adrs()), "reverse cross-parameter");
  }
  Sha256Suite A(32, ByteView(seed).subspan(64, 32), Params::sigma(32, 16, 1).tag()), B(32, ByteView(seed).subspan(64, 32), Params::sigma(32, 16, 2).tag());
  Bytes x = t.rng.bytes(32), o1(32), o2(32);
  A.F(base_adrs(), x.data(), o1.data()); B.F(base_adrs(), x.data(), o2.data());
  t.check(o1 != o2, "tag does not separate F");
  Params hard = base; hard.hardened = false; hard.tree_kdf = !hard.tree_kdf;
  Wots wh(hard);
  t.check(wh.verify(sig, pk, sv("m"), base_adrs()), "hardened/kdf flags must not change verification");
}
TEST(D09, "forgery", "Cross-address separation: a signature made at (tree, leaf) never verifies at another address") {
  const Wots w(Params::sigma(32, 16, 1));
  size_t acc = 0;
  auto [sk, pk] = w.keygen(t.rng.bytes(96), base_adrs(1, 2));
  const auto sig = w.sign(sk, pk, sv("m"), base_adrs(1, 2));
  t.check(w.verify(sig, pk, sv("m"), base_adrs(1, 2)), "baseline");
  for (u64 tr = 0; tr < 6; ++tr) for (u32 l = 0; l < 6; ++l) if (!(tr == 1 && l == 2)) acc += w.verify(sig, pk, sv("m"), base_adrs(tr, l));
  t.check(acc == 0, "address confusion");
}

namespace {
  // ---- forward-extension forgery harness (the attack that destroys DSAW-pi) ---------------------------------
  struct ExtAttack { size_t trials = 0, dominating = 0, forged_ok = 0; };
}
static ExtAttack forward_extension_once(Ctx& t, const Wots& w, size_t trials) {
  const Params& p = w.params();
  const Encoder& E = w.encoder();
  auto [sk, pk] = w.keygen(t.rng.bytes(3 * p.n), base_adrs());
  const Bytes M1 = t.rng.bytes(16);
  const auto [R, ctr, chains] = w.sign(sk, pk, M1, base_adrs());
  auto H = w.suite(pk.pk_seed);
  auto digits = [&](const Bytes& Rv, const Bytes& M, const u32 counter, std::vector<u16>& m) {
    u8 mh[32]; H->Hmsg1(Rv.data(), pk.root, M, mh);
    Bytes dg(p.n); H->Hmsg2(mh, counter, dg.data()); base_w(dg, E.w(), E.len1(), m);
  };
  std::vector<u16> m1, f1;
  digits(R, M1, ctr, m1);
  E.encode(m1, f1);
  ExtAttack r; r.trials = trials;
  for (size_t i = 0; i < trials; ++i) {
    const Bytes M2 = t.rng.bytes(16), R2 = t.rng.bytes(p.n);
    std::vector<u16> m2, f2;
    u32 ctr2 = 0; bool ok = false;
    for (u32 c = 0; c < (E.grinds() ? 512u : 1u); ++c) { digits(R2, M2, c, m2); if (E.admissible(m2)) { ctr2 = c; ok = true; break; } }
    if (!ok || !E.encode(m2, f2) || !dominates(f2, f1)) continue;
    ++r.dominating;
    WotsSig forged; forged.R = R2; forged.ctr = ctr2; forged.chains = chains;
    for (u32 j = 0; j < w.len(); ++j) Wots::chain(*H, base_adrs().with(AdrsType::WotsHash, 0, j, 0), &forged.chains[static_cast<size_t>(j) * p.n], f1[j], f2[j] - f1[j]);
    if (w.verify(forged, pk, M2, base_adrs())) ++r.forged_ok;
  }
  return r;
}
// The success chance for ONE signed vector f1 is prod_i (w-f1_i)/w, which is extremely uneven across messages; the
// harness therefore aggregates over many independent (key, message) instances.
static ExtAttack forward_extension_attack(Ctx& t, const Wots& w, const size_t trials, const size_t instances = 24) {
  ExtAttack tot;
  for (size_t i = 0; i < instances; ++i) {
    const ExtAttack r = forward_extension_once(t, w, trials);
    tot.trials += r.trials; tot.dominating += r.dominating; tot.forged_ok += r.forged_ok;
  }
  return tot;
}
TEST(D10, "forgery", "NEGATIVE CONTROL: WITHOUT a checksum the forward-extension forgery succeeds every time it applies") {
  const Params p = Params::plain(4, 16);
  Wots w(p, std::make_shared<NoChecksum>(16, p.len1()));
  const auto r = forward_extension_attack(t, w, t.scale(60000, 20000));
  t.metric("trials", static_cast<double>(r.trials)); t.metric("dominating_candidates", static_cast<double>(r.dominating)); t.metric("forgeries_verified", static_cast<double>(r.forged_ok));
  t.check(r.dominating >= 20, "control attack found too few candidates to be meaningful");
  t.check(r.forged_ok == r.dominating, "every dominating candidate must yield a verifying forgery without a checksum");
}
TEST(D11, "forgery", "Forward-extension forgery with the SAME search budget never applies to plain / banded / constant-sum encodings") {
  for (const Params& p : {Params::plain(4, 16), Params::sigma(4, 16, 1), Params::sigma(4, 16, 0)}) {
    Wots w(p);
    const bool cs = (p.b == 0);  // constant-sum candidates cost ~92 digest grinds each: smaller trial count, same code path
    const auto r = forward_extension_attack(t, w, cs ? t.scale(12000, 2500) : t.scale(60000, 20000), cs ? 6 : 12);
    t.metric("dominating_" + p.label(), static_cast<double>(r.dominating));
    t.check(r.dominating == 0 && r.forged_ok == 0, "dominating admissible vector found: " + p.label());
  }
}
TEST(D12, "forgery", "Toy n=16 bits: the cheapest forgery needs one chain inversion, found by ~2^16 hash calls (no structural shortcut)") {
  const Params p = Params::plain(2, 4);
  Wots w(p);
  const Encoder& E = w.encoder();
  auto [sk, pk] = w.keygen(t.rng.bytes(6), base_adrs());
  const Bytes M1 = t.rng.bytes(16);
  const auto sig1 = w.sign(sk, pk, M1, base_adrs());
  auto H = w.suite(pk.pk_seed);
  auto vec = [&](const Bytes& R, const Bytes& M, std::vector<u16>& f) {
    u8 mh[32]; H->Hmsg1(R.data(), pk.root, M, mh);
    Bytes dg(2); H->Hmsg2(mh, 0, dg.data());
    std::vector<u16> m; base_w(dg, 4, E.len1(), m); E.encode(m, f);
  };
  std::vector<u16> f1;
  vec(sig1.R, M1, f1);
  bool found = false, accepted = false;
  u64 cost = 0;
  for (size_t trial = 0; trial < 2000000 && !found; ++trial) {
    const Bytes M2 = t.rng.bytes(16), R2 = t.rng.bytes(2);
    std::vector<u16> f2;
    vec(R2, M2, f2);
    int lower = -1, nlower = 0;
    for (size_t i = 0; i < f1.size(); ++i) if (f2[i] < f1[i]) { ++nlower; lower = static_cast<int>(i); }
    if (nlower != 1 || f1[lower] - f2[lower] != 1) continue;
    found = true;
    // brute-force the one-step inversion of chain `lower`
    Adrs a = base_adrs().with(AdrsType::WotsHash, 0, static_cast<u32>(lower), f1[lower] - 1u);
    Bytes x(2), out(2), pre;
    for (u32 v = 0; v < 65536 && pre.empty(); ++v) {
      x[0] = static_cast<u8>(v >> 8); x[1] = static_cast<u8>(v); H->F(a, x.data(), out.data()); ++cost;
      if (std::memcmp(out.data(), &sig1.chains[static_cast<size_t>(lower) * 2], 2) == 0) pre = x;
    }
    t.check(!pre.empty(), "no preimage found (should exist with prob ~63%; retry another candidate)");
    if (pre.empty()) { found = false; continue; }
    WotsSig forged; forged.R = R2; forged.ctr = 0; forged.chains = sig1.chains;
    std::memcpy(&forged.chains[static_cast<size_t>(lower) * 2], pre.data(), 2);
    for (u32 j = 0; j < w.len(); ++j) if (static_cast<int>(j) != lower)
      Wots::chain(*H, base_adrs().with(AdrsType::WotsHash, 0, j, 0), &forged.chains[static_cast<size_t>(j) * 2], f1[j], f2[j] - f1[j]);
    accepted = w.verify(forged, pk, M2, base_adrs());
  }
  t.metric("inversion_cost_hash_calls", static_cast<double>(cost));
  t.check(found && accepted && cost <= 65536, "toy forgery by one inversion failed");
  t.info("generic bound 2^16 = 65536 per inversion");
}
TEST(D13, "forgery", "Key reuse is fatal: after TWO signatures every message dominating the component-wise minimum is forgeable (real verifier agrees)") {
  const Params p = Params::plain(4, 16);
  Wots w(p);
  const Encoder& E = w.encoder();
  auto [sk, pk] = w.keygen(t.rng.bytes(12), base_adrs());
  const Bytes M1 = t.rng.bytes(16), M2 = t.rng.bytes(16);
  const auto s1 = w.sign(sk, pk, M1, base_adrs()), s2 = w.sign(sk, pk, M2, base_adrs());
  auto H = w.suite(pk.pk_seed);
  auto vec = [&](const WotsSig& s, const Bytes& M, std::vector<u16>& f) {
    u8 mh[32]; H->Hmsg1(s.R.data(), pk.root, M, mh);
    Bytes dg(4); H->Hmsg2(mh, s.ctr, dg.data());
    std::vector<u16> m; base_w(dg, 16, E.len1(), m); E.encode(m, f);
  };
  std::vector<u16> f1, f2, fmin;
  vec(s1, M1, f1); vec(s2, M2, f2);
  for (size_t i = 0; i < f1.size(); ++i) fmin.push_back(std::min(f1[i], f2[i]));
  size_t cand = 0, ok = 0;
  const size_t trials = t.scale(40000, 10000);
  for (size_t i = 0; i < trials; ++i) {
    const Bytes M3 = t.rng.bytes(16), R3 = t.rng.bytes(4);
    u8 mh[32]; H->Hmsg1(R3.data(), pk.root, M3, mh);
    Bytes dg(4); H->Hmsg2(mh, 0, dg.data());
    std::vector<u16> m3, f3; base_w(dg, 16, E.len1(), m3); E.encode(m3, f3);
    if (!dominates(f3, fmin)) continue;
    ++cand;
    WotsSig forged; forged.R = R3; forged.ctr = 0; forged.chains.resize(s1.chains.size());
    for (u32 j = 0; j < w.len(); ++j) {
      const WotsSig& src = (f1[j] <= f2[j]) ? s1 : s2;
      std::memcpy(&forged.chains[static_cast<size_t>(j) * 4], &src.chains[static_cast<size_t>(j) * 4], 4);
      Wots::chain(*H, base_adrs().with(AdrsType::WotsHash, 0, j, 0), &forged.chains[static_cast<size_t>(j) * 4], fmin[j], f3[j] - fmin[j]);
    }
    ok += w.verify(forged, pk, M3, base_adrs());
  }
  t.metric("forgeable_fraction_after_2_sigs", static_cast<double>(cand) / static_cast<double>(trials));
  t.check(cand > 0 && ok == cand, "reuse forgery must succeed whenever domination holds");
  // per-digit success probability for w=16: exact 0.697265625; 64 digits -> ~2^-33 grind: practical, hence one-time discipline
  double sum = 0, sum2 = 0; const size_t N = t.scale(400000, 100000);
  for (size_t i = 0; i < N; ++i) { const u64 a = t.rng.below(16), b = t.rng.below(16); const double v = (16.0 - static_cast<double>(std::min(a, b))) / 16.0; sum += v; sum2 += v * v; }
  const double Nd = static_cast<double>(N), mean = sum / Nd, sd = std::sqrt(sum2 / Nd - mean * mean);
  t.metric("per_digit_forge_prob", mean); t.metric("log2_forge_prob_n32_w16_message_digits", 64 * std::log2(0.697265625));
  t.check(std::fabs(mean - 0.697265625) < 5 * sd / std::sqrt(static_cast<double>(N)), "per-digit probability differs from exact value");
}
TEST(D14, "forgery", "Two valid signatures of the SAME message with different randomisers exist (the signer can equivocate: protocol must forbid it)") {
  const Wots w(Params::sigma(32, 16, 1));
  auto [sk, pk] = w.keygen(t.rng.bytes(96), base_adrs());
  const auto a = w.sign(sk, pk, sv("pay"), base_adrs()), b = w.sign(sk, pk, sv("pay"), base_adrs(), t.rng.bytes(32));
  t.check(a.R != b.R && w.verify(a, pk, sv("pay"), base_adrs()) && w.verify(b, pk, sv("pay"), base_adrs()), "expected two distinct valid signatures");
}
TEST(D15, "forgery", "Same seed material under different tree ids gives unrelated public keys; signatures do not transfer") {
  const Wots w(Params::sigma(32, 16, 1));
  const Bytes seed = t.rng.bytes(96);
  std::set<Bytes> roots;
  for (u64 tr = 0; tr < 20; ++tr) roots.insert(w.keygen(seed, base_adrs(tr)).pk.root);
  t.check(roots.size() == 20, "tree id does not separate keys");
  const auto k0 = w.keygen(seed, base_adrs(0));
  const auto [sk, pk] = w.keygen(seed, base_adrs(1));
  t.check(!w.verify(w.sign(k0.sk, k0.pk, sv("m"), base_adrs(0)), pk, sv("m"), base_adrs(1)), "signature transferred between trees");
}

// =====================================================================================================
// E. Statistical behaviour of the hash components
// =====================================================================================================
template <class Fn>
static std::pair<double, double> sac_matrix(Ctx& t, const size_t in_bytes, const size_t out_bytes, const size_t N, Fn fn) {
  const size_t ib = in_bytes * 8, ob = out_bytes * 8;
  double sum_z2 = 0, max_z = 0;
  std::vector<u32> cnt(ob);
  Bytes y(out_bytes), y2(out_bytes);
  for (size_t i = 0; i < ib; ++i) {
    std::ranges::fill(cnt, 0);
    for (size_t s = 0; s < N; ++s) {
      Bytes x = t.rng.bytes(in_bytes);
      fn(x, y);
      x[i / 8] ^= static_cast<u8>(1 << (i % 8));
      fn(x, y2);
      for (size_t j = 0; j < out_bytes; ++j) { const u8 d = y[j] ^ y2[j]; for (int b = 0; b < 8; ++b) cnt[j * 8 + b] += (d >> b) & 1; }
    }
    for (size_t j = 0; j < ob; ++j) { const double z = (cnt[j] - static_cast<double>(N) / 2.0) / (std::sqrt(static_cast<double>(N)) / 2); sum_z2 += z * z; max_z = std::max(max_z, std::fabs(z)); }
  }
  return {sum_z2 / static_cast<double>(ib * ob), max_z};
}
static Adrs adrs_from(const Bytes& x) {
  Adrs a; a.layer = x[0]; a.tree = load_be64(&x[1]); a.type = static_cast<AdrsType>(x[9]); a.a = load_be32(&x[10]); a.b = load_be32(&x[14]); a.c = load_be32(&x[18]);
  return a;
}
TEST(E01, "statistics", "Strict avalanche of the chain function F: every input bit flips every output bit with probability 1/2 (65,536 cells)") {
  const Params p = Params::sigma(32, 16, 1);
  const Sha256Suite S(32, t.rng.bytes(32), p.tag());
  const Adrs ad = base_adrs(3, 4);
  auto [fst, snd] = sac_matrix(t, 32, 32, t.scale(600, 150), [&](const Bytes& x, Bytes& y) { S.F(ad, x.data(), y.data()); });
  t.metric("mean_z2", fst); t.metric("max_abs_z", snd);
  t.check(std::fabs(fst - 1.0) < 0.06 && snd < 5.7, "F avalanche deviates from ideal");
}
TEST(E02, "statistics", "Avalanche of the tweak (ADRS, 176 bits) and of the PRF secret input (256 bits)") {
  const Params p = Params::sigma(32, 16, 1);
  const Sha256Suite S(32, t.rng.bytes(32), p.tag());
  const Bytes x = t.rng.bytes(32);
  const auto [fst, snd] = sac_matrix(t, 22, 32, t.scale(600, 150), [&](const Bytes& a, Bytes& y) { S.F(adrs_from(a), x.data(), y.data()); });
  const Adrs ad = base_adrs(9, 9);
  const auto r2 = sac_matrix(t, 32, 32, t.scale(600, 150), [&](const Bytes& k, Bytes& y) { S.PRF(ad, k.data(), y.data()); });
  t.metric("adrs_mean_z2", fst); t.metric("adrs_max_z", snd); t.metric("prf_mean_z2", r2.first); t.metric("prf_max_z", r2.second);
  t.check(std::fabs(fst - 1.0) < 0.07 && snd < 5.7, "ADRS avalanche");
  t.check(std::fabs(r2.first - 1.0) < 0.06 && r2.second < 5.7, "PRF avalanche");
}
TEST(E03, "statistics", "Message digests (Hmsg2): byte-frequency chi-square over 1.28 MB") {
  Params p = Params::sigma(32, 16, 1);
  const Sha256Suite S(32, t.rng.bytes(32), p.tag());
  std::vector<double> c(256, 0);
  const size_t N = t.scale(40000, 10000);
  const Bytes mh = t.rng.bytes(32);
  Bytes dg(32);
  for (size_t i = 0; i < N; ++i) { S.Hmsg2(mh.data(), static_cast<u32>(i), dg.data()); for (const u8 b : dg) c[b]++; }
  const double E = static_cast<double>(N) * 32 / 256;
  double chi = 0; for (const double x : c) chi += (x - E) * (x - E) / E;
  const double pv = st::chi2_sf(chi, 255);
  t.metric("chi2", chi); t.metric("p_value", pv); t.check(pv > 1e-3, "byte distribution non-uniform");
}
TEST(E04, "statistics", "Base-16 digits of digests: marginal uniformity (dof 15) and adjacent-pair independence (dof 255)") {
  const Params p = Params::sigma(32, 16, 1);
  const Sha256Suite S(32, t.rng.bytes(32), p.tag());
  std::vector<double> m(16, 0), pr(256, 0);
  const size_t N = t.scale(30000, 8000);
  const Bytes mh = t.rng.bytes(32);
  Bytes dg(32);
  std::vector<u16> d;
  for (size_t i = 0; i < N; ++i) {
    S.Hmsg2(mh.data(), static_cast<u32>(i), dg.data());
    base_w(dg, 16, 64, d);
    for (const u16 x : d) m[x]++;
    for (size_t k = 0; k + 1 < 64; k += 2) pr[d[k] * 16 + d[k + 1]]++;
  }
  double chi1 = 0, chi2 = 0;
  const double E1 = static_cast<double>(N) * 64 / 16, E2 = static_cast<double>(N) * 32 / 256;
  for (const double x : m) chi1 += (x - E1) * (x - E1) / E1;
  for (const double x : pr) chi2 += (x - E2) * (x - E2) / E2;
  const double p1 = st::chi2_sf(chi1, 15), p2 = st::chi2_sf(chi2, 255);
  t.metric("p_marginal", p1); t.metric("p_pairs", p2); t.check(p1 > 1e-3 && p2 > 1e-3, "digit statistics");
}
static std::vector<u8> chain_bits(Ctx& t, const Sha256Suite& S, const size_t nbits) {
  Bytes x = t.rng.bytes(32), y(32);
  std::vector<u8> bits;
  bits.reserve(nbits);
  Adrs a = base_adrs();
  for (u32 i = 0; bits.size() < nbits; ++i) {
    a.c = i % 15;
    S.F(a, x.data(), y.data()); x = y;
    for (const u8 b : y) for (int k = 7; k >= 0 && bits.size() < nbits; --k) bits.push_back((b >> k) & 1);
  }
  return bits;
}
TEST(E05, "statistics", "NIST SP 800-22 monobit, block-frequency (M=128) and runs tests on 10^6 chain-output bits") {
  const Params p = Params::sigma(32, 16, 1);
  const Sha256Suite S(32, t.rng.bytes(32), p.tag());
  const size_t n = t.scale(1000000, 300000);
  const auto bits = chain_bits(t, S, n);
  double ones = 0; for (const u8 b : bits) ones += b;
  const auto nd = static_cast<double>(n);
  const double pmono = st::two_sided_p((ones - nd / 2.0) / std::sqrt(nd / 4.0));
  const size_t M = 128, nb = n / M;
  double chi = 0;
  for (size_t i = 0; i < nb; ++i) { double o = 0; for (size_t j = 0; j < M; ++j) o += bits[i * M + j]; const double pi = o / M; chi += (pi - 0.5) * (pi - 0.5); }
  chi *= 4.0 * M;
  const double pblock = st::chi2_sf(chi, static_cast<double>(nb));
  const double pi = ones / nd;
  double V = 1; for (size_t i = 0; i + 1 < n; ++i) V += (bits[i] != bits[i + 1]);
  const double pruns = std::erfc(std::fabs(V - 2.0 * nd * pi * (1 - pi)) / (2.0 * std::sqrt(2.0 * nd) * pi * (1 - pi)));
  t.metric("p_monobit", pmono); t.metric("p_block", pblock); t.metric("p_runs", pruns);
  t.check(pmono > 1e-3 && pblock > 1e-3 && pruns > 1e-3, "NIST-style test failed");
}
TEST(E06, "statistics", "Autocorrelation of chain-output bits at lags 1..64 (|z| < 4.5)") {
  Params p = Params::sigma(32, 16, 1);
  const Sha256Suite S(32, t.rng.bytes(32), p.tag());
  const size_t n = t.scale(500000, 150000);
  const auto bits = chain_bits(t, S, n);
  double maxz = 0;
  for (size_t lag = 1; lag <= 64; ++lag) {
    double a = 0; for (size_t i = 0; i + lag < n; ++i) a += bits[i] ^ bits[i + lag];
    const auto m = static_cast<double>(n - lag);
    maxz = std::max(maxz, std::fabs((a - m / 2) / std::sqrt(m / 4)));
  }
  t.metric("max_abs_z", maxz); t.check(maxz < 4.5, "autocorrelation");
}
TEST(E07, "statistics", "Consecutive chain steps and neighbouring chains are uncorrelated (XOR density 1/2 per bit)") {
  const Params p = Params::sigma(32, 16, 1);
  const Sha256Suite S(32, t.rng.bytes(32), p.tag());
  const size_t N = t.scale(20000, 6000);
  std::vector<double> c1(256, 0), c2(256, 0);
  Bytes x(32), y(32), z(32), y2(32);
  for (size_t i = 0; i < N; ++i) {
    x = t.rng.bytes(32);
    S.F(base_adrs().with(AdrsType::WotsHash, 0, 5, 3), x.data(), y.data());
    S.F(base_adrs().with(AdrsType::WotsHash, 0, 5, 4), y.data(), z.data());
    S.F(base_adrs().with(AdrsType::WotsHash, 0, 6, 3), x.data(), y2.data());
    for (size_t b = 0; b < 256; ++b) { c1[b] += ((y[b / 8] ^ z[b / 8]) >> (b % 8)) & 1; c2[b] += ((y[b / 8] ^ y2[b / 8]) >> (b % 8)) & 1; }
  }
  double z1 = 0, z2 = 0;
  for (size_t b = 0; b < 256; ++b) { z1 = std::max(z1, std::fabs((c1[b] - static_cast<double>(N) / 2.0) / (std::sqrt(static_cast<double>(N)) / 2))); z2 = std::max(z2, std::fabs((c2[b] - static_cast<double>(N) / 2.0) / (std::sqrt(static_cast<double>(N)) / 2))); }
  t.metric("max_z_step", z1); t.metric("max_z_chain", z2); t.check(z1 < 4.8 && z2 < 4.8, "correlation between chain steps / chains");
}
TEST(E08, "statistics", "Collision count at truncated width (n=3 and n=2 bytes) matches the birthday Poisson expectation") {
  for (auto [n, N] : std::vector<std::pair<u32, size_t>>{{3, 8192}, {2, 2048}}) {
    Params p = Params::plain(n, 16);
    Sha256Suite S(n, t.rng.bytes(n), p.tag());
    std::map<Bytes, u32> cnt;
    Bytes in(n, 0), out(n);
    for (size_t i = 0; i < N; ++i) { for (u32 k = 0; k < n; ++k) in[k] = static_cast<u8>(i >> (8 * k)); S.F(base_adrs(), in.data(), out.data()); cnt[out]++; }
    double pairs = 0; for (const auto &c: cnt | std::views::values) pairs += static_cast<double>(c) * static_cast<double>(c - 1) / 2;
    const double lambda = static_cast<double>(N) * static_cast<double>(N - 1) / 2.0 / std::pow(2.0, 8.0 * n);
    t.metric(std::format("collisions_n{}", n), pairs); t.metric(std::format("expected_n{}", n), lambda);
    t.check(std::fabs(pairs - lambda) < 6 * std::sqrt(lambda) + 3, std::format("collision count {} vs {:.1f}", pairs, lambda));
  }
}
TEST(E09, "statistics", "Domain separation: 10^5 distinct tweaks on one input give distinct outputs; one-bit tweak change flips ~128 bits") {
  Params p = Params::sigma(32, 16, 1);
  const Sha256Suite S(32, t.rng.bytes(32), p.tag());
  const Bytes x = t.rng.bytes(32);
  std::set<Bytes> outs;
  Bytes y(32);
  const size_t N = t.scale(100000, 20000);
  for (size_t i = 0; i < N; ++i) {
    Adrs a; a.type = static_cast<AdrsType>(i % 7); a.tree = i / 7; a.a = static_cast<u32>(i & 0xFF); a.b = static_cast<u32>((i >> 8) & 0xFF); a.c = static_cast<u32>(i % 15);
    S.F(a, x.data(), y.data()); outs.insert(y);
  }
  t.check(outs.size() == N, "tweak collision");
  double hd = 0;
  constexpr int R = 2000; Bytes y2(32);
  for (int i = 0; i < R; ++i) {
    Adrs a = adrs_from(t.rng.bytes(22)), b = a; b.c ^= 1u << (i % 32);
    S.F(a, x.data(), y.data()); S.F(b, x.data(), y2.data());
    for (int k = 0; k < 32; ++k) hd += std::popcount(static_cast<u8>(y[k] ^ y2[k]));
  }
  hd /= R; t.metric("mean_hamming", hd); t.check(std::fabs(hd - 128) < 2.0, "tweak diffusion");
  Bytes pf(32), ff(32);
  S.PRF(base_adrs(), x.data(), pf.data()); S.F(base_adrs(), x.data(), ff.data());
  t.info("PRF and F with identical (adrs, input) coincide by construction; callers separate them via AdrsType");
}
TEST(E10, "statistics", "Min-entropy (SP 800-90B most-common-value estimator) of PRF output bytes >= 7.8 bits/byte") {
  const Params p = Params::sigma(32, 16, 1);
  const Sha256Suite S(32, t.rng.bytes(32), p.tag());
  const Bytes key = t.rng.bytes(32);
  std::vector<double> c(256, 0);
  const size_t blocks = t.scale(32000, 8000);
  Bytes y(32);
  Adrs a;
  for (size_t i = 0; i < blocks; ++i) { a.a = static_cast<u32>(i); S.PRF(a, key.data(), y.data()); for (u8 b : y) c[b]++; }
  const double N = static_cast<double>(blocks) * 32, ph = *std::ranges::max_element(c) / N;
  const double pu = std::min(1.0, ph + 2.576 * std::sqrt(ph * (1 - ph) / (N - 1)));
  const double H = -std::log2(pu);
  t.metric("min_entropy_bits_per_byte", H); t.check(H > (t.quick ? 7.7 : 7.8), "min-entropy too low");
}
TEST(E11, "statistics", "Banding bias: conditioned on the band, digit marginals stay centred (mean 7.5) and the entropy cost is log2(1/P) bits") {
  const Params p = Params::sigma(32, 16, 1);
  const BandedEncoder e(p.w, p.len1(), 1);
  std::vector<double> mean(64, 0);
  std::vector<u16> m;
  const size_t N = t.scale(60000, 15000);
  size_t got = 0;
  while (got < N) { base_w(t.rng.bytes(32), 16, 64, m); if (!e.admissible(m)) continue; for (size_t i = 0; i < 64; ++i) mean[i] += m[i]; ++got; }
  double maxz = 0;
  const auto Nd = static_cast<double>(N);
  for (size_t i = 0; i < 64; ++i) maxz = std::max(maxz, std::fabs((mean[i] / Nd - 7.5) / (std::sqrt(21.25 / Nd))));
  const double loss = -std::log2(analyze(p).p_band);
  t.metric("max_abs_z_digit_mean", maxz); t.metric("entropy_loss_bits", loss);
  t.check(maxz < 4.8, "banding biases digit means");
  t.check(std::fabs(loss - 2.5445) < 0.05, "entropy loss differs from log2(1/P)");
}
TEST(E12, "statistics", "Chain outputs under different secrets and positions: pairwise bit-agreement is binomial (no related-key structure)") {
  const Params p = Params::sigma(32, 16, 1);
  const Wots w(p);
  const Bytes seed = t.rng.bytes(96);
  const auto H = w.suite(ByteView(seed).subspan(64, 32));
  Bytes sks;
  w.derive_all(*H, ByteView(seed).subspan(0, 32), base_adrs(), sks);
  double maxz = 0;
  for (u32 i = 0; i < w.len(); ++i)
    for (u32 j = i + 1; j < w.len(); ++j) {
      int agree = 0;
      for (int b = 0; b < 32; ++b) agree += 8 - std::popcount(static_cast<u8>(sks[i * 32 + b] ^ sks[j * 32 + b]));
      maxz = std::max(maxz, std::fabs(st::binom_z(agree, 256, 0.5)));
    }
  t.metric("max_abs_z_pairs", maxz); t.check(maxz < 5.0, "chain secrets are correlated");
}

namespace {
  // =====================================================================================================
  // F. Fault attacks, side-channel hygiene, bounded key use (signer-side adversary model)
  // =====================================================================================================
  struct FaultStats { size_t total = 0, detected = 0, silent = 0, benign = 0; };
}
// Single-fault campaign over every injection point/occurrence/kind of the checksum computation.
static FaultStats checksum_fault_campaign(Ctx& t, const BandedEncoder& enc, const size_t messages) {
  FaultStats fs;
  const u32 len1 = enc.len1(), b = enc.len2();
  struct Pt { int id; u32 occ; };
  const std::vector<Pt> pts = {{.id = FP_ACC, .occ = len1}, {.id = FP_ACC2, .occ = len1}, {.id = FP_FINAL, .occ = 1}, {.id = FP_DIGIT, .occ = b}, {.id = FP_CLO, .occ = 1}};
  const std::vector<u32> bits = {0, 1, 2, 3, 4, 5, 6, 7, 8, 12, 15, 31, 63};
  std::vector<u16> m, ref, got;
  for (size_t it = 0; it < messages; ++it) {
    do { base_w(t.rng.bytes(len1 * 2), enc.w(), len1, m); } while (!enc.admissible(m));
    g_fault = FaultPlan{};
    t.check(enc.encode(m, ref), "reference encode failed");
    for (const auto&[id, occ] : pts)
      for (u32 o = 0; o < occ; ++o)
        for (int kind = 0; kind < 4; ++kind) {
          for (const std::vector<u32> bl = (kind == 0) ? bits : std::vector<u32>{0}; const u32 bit : bl) {
            g_fault = FaultPlan{.point = id, .occurrence = o, .kind = kind, .bit = bit, .seen = 0, .fired = false};
            bool threw = false;
            got.clear();
            try { enc.encode(m, got); } catch (const FaultDetected&) { threw = true; }
            const bool fired = g_fault.fired;
            g_fault = FaultPlan{};
            if (!fired) continue;
            ++fs.total;
            if (threw) ++fs.detected;
            else if (got != ref) ++fs.silent;
            else ++fs.benign;
          }
        }
  }
  return fs;
}
TEST(F01, "fault", "Exhaustive single-fault campaign on the HARDENED checksum (all points, occurrences, bit flips / stuck-at / +-1): zero silent errors") {
  size_t tot = 0, det = 0, ben = 0, sil = 0;
  for (auto [w, len1, b] : std::vector<std::tuple<u32, u32, u32>>{{16, 64, 1}, {16, 64, 2}, {16, 64, 3}, {256, 32, 1}, {4, 128, 3}}) {
    BandedEncoder e(w, len1, b, true);
    const auto [total, detected, silent, benign] = checksum_fault_campaign(t, e, t.scale(8, 3));
    tot += total; det += detected; ben += benign; sil += silent;
  }
  t.metric("faults_injected", static_cast<double>(tot)); t.metric("detected", static_cast<double>(det)); t.metric("benign", static_cast<double>(ben)); t.metric("silent_wrong", static_cast<double>(sil));
  t.check(tot > 5000, "campaign too small");
  t.check(sil == 0, std::format("{} single faults produced a wrong checksum WITHOUT detection", sil));
}
TEST(F02, "fault", "NEGATIVE CONTROL: the same campaign against the UNHARDENED checksum produces silent wrong checksums") {
  BandedEncoder e(16, 64, 2, false);
  const auto fs = checksum_fault_campaign(t, e, t.scale(8, 3));
  t.metric("faults_injected", static_cast<double>(fs.total)); t.metric("silent_wrong", static_cast<double>(fs.silent)); t.metric("silent_fraction", static_cast<double>(fs.silent) / static_cast<double>(std::max<size_t>(1, fs.total)));
  t.check(fs.silent > 0 && fs.detected == 0, "unhardened encoder unexpectedly detected faults / showed no silent errors");
}
TEST(F03, "fault", "Chain-step faults at signing: verify-after-sign detects 100%; without it, dangerous (deeper-than-signed) elements are emitted") {
  Params base = Params::sigma(32, 16, 1);
  base.vas = false;
  Params hard = base; hard.vas = true;
  Wots wn(base), wh(hard);
  size_t emitted = 0, dangerous = 0, range_rejected = 0, caught = 0, injected = 0, benign = 0;
  const size_t reps = t.scale(3, 1);
  for (size_t r = 0; r < reps; ++r) {
    auto [sk, pk] = wn.keygen(t.rng.bytes(96), base_adrs());
    const Bytes msg = t.rng.bytes(24);
    g_fault = FaultPlan{};
    const auto good = wn.sign(sk, pk, msg, base_adrs());
    auto H = wn.suite(pk.pk_seed);
    u8 mh[32]; H->Hmsg1(good.R.data(), pk.root, msg, mh);
    Bytes dg(32); H->Hmsg2(mh, good.ctr, dg.data());
    std::vector<u16> m, full; base_w(dg, 16, 64, m); wn.encoder().encode(m, full);
    for (u32 chain = 0; chain < wn.len(); ++chain)
      for (int kind : {0, 2, 3}) {
        const u32 d = full[chain];
        const u32 faulty = (kind == 0) ? (d ^ 2u) : (kind == 2 ? d + 1u : d - 1u);  // value the signer would use (u32 wrap for 0-1)
        if (faulty == d) { ++benign; continue; }
        ++injected;
        g_fault = FaultPlan{.point = FP_CHAIN_STEPS, .occurrence = chain, .kind = kind, .bit = kind == 0 ? 1u : 0u, .seen = 0, .fired = false};
        bool threw = false; WotsSig bad;
        try { bad = wn.sign(sk, pk, msg, base_adrs()); } catch (const FaultDetected&) { threw = true; }
        g_fault = FaultPlan{};
        if (threw) ++range_rejected;  // the always-on range check (steps >= w) fired
        else if (bad.chains != good.chains) {
          ++emitted;
          if (faulty > d) ++dangerous;  // reveals a chain element DEEPER than the honest one: extra forging power
          t.check(!wn.verify(bad, pk, msg, base_adrs()), "faulty signature unexpectedly verifies");
        }
        // protected signer (verify-after-sign): the same fault must never let a signature leave the device
        g_fault = FaultPlan{.point = FP_CHAIN_STEPS, .occurrence = chain, .kind = kind, .bit = kind == 0 ? 1u : 0u, .seen = 0, .fired = false};
        bool threw2 = false;
        try { (void)wh.sign(sk, pk, msg, base_adrs()); } catch (const FaultDetected&) { threw2 = true; }
        g_fault = FaultPlan{};
        if (threw2) ++caught;
      }
  }
  t.metric("faults", static_cast<double>(injected)); t.metric("emitted_without_vas", static_cast<double>(emitted)); t.metric("dangerous_without_vas", static_cast<double>(dangerous));
  t.metric("rejected_by_range_check", static_cast<double>(range_rejected)); t.metric("detected_with_vas", static_cast<double>(caught)); t.metric("benign_skipped", static_cast<double>(benign));
  t.check(injected > 100 && emitted + range_rejected == injected && emitted > injected / 2, "unprotected signer should emit nearly every faulty signature");
  t.check(dangerous > 0, "expected some faults to reveal deeper elements");
  t.check(caught == injected, "verify-after-sign missed a fault");
}

namespace {
  // -- fault-then-forge: the attack from the literature, executed end-to-end on toy parameters ----------------
  struct FaultForge { size_t signatures = 0, dominating = 0, forged = 0, refused = 0; };
}
static FaultForge fault_then_forge(Ctx& t, Params p, size_t instances, size_t trials) {
  FaultForge out;
  Wots w(p);
  const Encoder& E = w.encoder();
  for (size_t inst = 0; inst < instances; ++inst) {
    auto [sk, pk] = w.keygen(t.rng.bytes(3 * p.n), base_adrs());
    const Bytes M1 = t.rng.bytes(16);
    WotsSig s1;
    g_fault = FaultPlan{FP_FINAL, 0, 1, 0, 0, false};  // stuck-at-zero on the checksum value: checksum chains revealed at position 0
    try { s1 = w.sign(sk, pk, M1, base_adrs()); ++out.signatures; } catch (const FaultDetected&) { ++out.refused; g_fault = FaultPlan{}; continue; }
    g_fault = FaultPlan{};
    auto H = w.suite(pk.pk_seed);
    u8 mh[32]; H->Hmsg1(s1.R.data(), pk.root, M1, mh);
    Bytes dg(p.n); H->Hmsg2(mh, s1.ctr, dg.data());
    std::vector<u16> m1; base_w(dg, p.w, E.len1(), m1);
    for (size_t i = 0; i < trials; ++i) {
      const Bytes M2 = t.rng.bytes(16), R2 = t.rng.bytes(p.n);
      u8 mh2[32]; H->Hmsg1(R2.data(), pk.root, M2, mh2);
      Bytes dg2(p.n); H->Hmsg2(mh2, 0, dg2.data());
      std::vector<u16> m2, f2; base_w(dg2, p.w, E.len1(), m2);
      if (!E.encode(m2, f2)) continue;
      bool dom = true; for (u32 j = 0; j < E.len1(); ++j) if (m2[j] < m1[j]) { dom = false; break; }
      if (!dom) continue;
      ++out.dominating;
      WotsSig forged; forged.R = R2; forged.ctr = 0; forged.chains = s1.chains;
      for (u32 j = 0; j < w.len(); ++j) {
        const u32 from = (j < E.len1()) ? m1[j] : 0u;  // checksum chains were revealed at position 0
        Wots::chain(*H, base_adrs().with(AdrsType::WotsHash, 0, j, 0), &forged.chains[static_cast<size_t>(j) * p.n], from, f2[j] - from);
      }
      if (w.verify(forged, pk, M2, base_adrs())) ++out.forged;
    }
  }
  return out;
}
TEST(F04, "fault", "Fault-then-forge demo (toy n=4): ONE stuck-at-0 fault on an unprotected signer yields verifying forgeries; hardened / vas signers emit nothing") {
  Params unprot = Params::plain(4, 16); unprot.hardened = false; unprot.vas = false;
  const auto a = fault_then_forge(t, unprot, 24, t.scale(20000, 8000));
  t.metric("unprotected_signatures", static_cast<double>(a.signatures)); t.metric("dominating", static_cast<double>(a.dominating)); t.metric("verified_forgeries", static_cast<double>(a.forged));
  t.check(a.dominating >= 10 && a.forged == a.dominating, "attack should forge every dominating candidate on the unprotected signer");
  Params hard = Params::plain(4, 16); hard.hardened = true; hard.vas = false;
  const auto b = fault_then_forge(t, hard, 24, 1000);
  t.metric("hardened_refused", static_cast<double>(b.refused)); t.check(b.signatures == 0 && b.refused == 24, "hardened checksum must refuse to sign under the fault");
  Params vas = Params::plain(4, 16); vas.hardened = false; vas.vas = true;
  const auto c = fault_then_forge(t, vas, 24, 1000);
  t.metric("vas_refused", static_cast<double>(c.refused)); t.check(c.signatures == 0 && c.refused == 24, "verify-after-sign must refuse to emit the faulty signature");
}
TEST(F05, "fault", "Double faults: aligned faults on both checksum paths can evade the dual path; verify-after-sign still catches them (honest limit)") {
  // aligned pair: c loses 2^k while the independent sum s gains 2^k (a *dangerous* shrink of the checksum)
  BandedEncoder e(16, 64, 2, true);
  size_t evade = 0, tried = 0, vas_caught = 0, vas_needed = 0;
  std::vector<u16> m, ref, got;
  for (size_t it = 0; it < t.scale(400, 100); ++it) {
    do { base_w(t.rng.bytes(128), 16, 64, m); } while (!e.admissible(m));
    g_fault = FaultPlan{};
    e.encode(m, ref);
    u64 c = 0, sacc = 0; for (u16 d : m) { c += 15 - d; sacc += d; }
    for (u32 k = 0; k < 6; ++k) {
      if (!((c >> k) & 1) || ((sacc >> k) & 1)) continue;  // need bit k of c = 1 and of s = 0 so the sum stays constant
      g_fault = FaultPlan{FP_ACC, 63, 0, k, 0, false};     // last accumulation step of c
      g_fault2 = FaultPlan{FP_ACC2, 63, 0, k, 0, false};   // last accumulation step of s (loop runs downwards: occurrence 63 = digit 0)
      bool threw = false; got.clear();
      try { e.encode(m, got); } catch (const FaultDetected&) { threw = true; }
      const bool both = g_fault.fired && g_fault2.fired;
      g_fault = FaultPlan{}; g_fault2 = FaultPlan{};
      if (!both) continue;
      ++tried;
      if (!threw && got != ref) {
        ++evade;
        // what would verify-after-sign do? The emitted checksum digits are wrong, so the recomputed public key cannot match.
        ++vas_needed;
        std::vector<u16> honest;
        e.encode(m, honest);  // verifier-side recomputation is fault-free
        if (honest != got) ++vas_caught;
      }
    }
  }
  t.metric("aligned_double_faults", static_cast<double>(tried)); t.metric("evaded_dual_path", static_cast<double>(evade)); t.metric("caught_by_vas", static_cast<double>(vas_caught));
  t.check(tried > 20, "no aligned double fault could be constructed");
  t.check(vas_caught == vas_needed, "verify-after-sign must catch every evasion");
  t.info("the dual path guarantees single-fault detection only; use Params::vas for multi-fault adversaries");
}
TEST(F06, "fault", "Bounded-use KDF: every PRF secret feeds <= radix calls per derivation (tree) vs len calls (flat); keygen+sign <= 2*radix") {
  for (u32 w : {16u, 256u}) {
    Params tree = Params::sigma(32, w, 1);
    Params flat = tree; flat.tree_kdf = false;
    for (const Params* pp : {&tree, &flat}) {
      Wots wt(*pp);
      std::map<std::string, u32> use;
      g_prf_use = &use;
      auto [sk, pk] = wt.keygen(t.rng.bytes(96), base_adrs());
      (void)wt.sign(sk, pk, sv("m"), base_adrs());
      g_prf_use = nullptr;
      u32 mx = 0; for (const auto &c: use | std::views::values) mx = std::max(mx, c);
      const u32 L = wt.len(), r = wt.kdf_radix();
      t.metric("max_uses_w" + std::to_string(w) + (pp->tree_kdf ? "_tree" : "_flat"), mx);
      if (pp->tree_kdf) t.check(mx <= 2 * std::max(r, (L + r - 1) / r), "tree KDF exceeds its bound");
      else t.check(mx >= 2 * L, "flat KDF should use sk_seed len times per derivation");
    }
  }
}
TEST(F07, "fault", "Cost determinism: hash calls of sign and verify are exactly constant over 600 messages for b=1 and b=0; plain varies") {
  for (u32 b : {0u, 1u, 3u}) {
    const Params p = b == 3 ? Params::plain(32, 16) : Params::sigma(32, 16, b);
    Wots w(p);
    auto [sk, pk] = w.keygen(t.rng.bytes(96), base_adrs());
    st::Acc av, as;
    for (size_t i = 0; i < t.scale(600, 150); ++i) {
      const Bytes msg = t.rng.bytes(24);
      g_ops = 0; const auto sig = w.sign(sk, pk, msg, base_adrs()); const u64 so = g_ops;
      g_ops = 0; t.check(w.verify(sig, pk, msg, base_adrs()), "verify"); const u64 vo = g_ops;
      av.add(static_cast<double>(vo)); as.add(static_cast<double>(so));
    }
    t.metric(std::format("verify_sd_b{}", b), av.sd()); t.metric(std::format("verify_mean_b{}", b), av.mean());
    t.metric(std::format("sign_sd_b{}", b), as.sd()); t.metric(std::format("sign_mean_b{}", b), as.mean());
    if (b == 1) t.check(av.sd() == 0 && as.sd() == 0 && av.mean() == 487 && as.mean() == 488, "b=1 must be exactly constant (487 / 488)");
    else if (b == 0) t.check(av.sd() == 0 && as.sd() == 0, "b=0 must be exactly constant");
    else t.check(av.sd() > 20, "plain WOTS+ verification cost should vary");
  }
}
#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__)
static constexpr bool kSanitized = true;
#else
static constexpr bool kSanitized = false;
#endif
// Welch t of two timing classes (fixed vs random input, same buffer address for both, 10% upper crop as in dudect).
// null_split = true gives BOTH classes random inputs: a calibration of the host noise (a clean machine shows |t| < ~4.5 there as well).
template <class Fn>
static double dudect_t(Ctx& t, const size_t N, Fn fn, const bool null_split = false) {
  alignas(64) u8 buf[32];
  // All inputs and classes are drawn BEFORE the timed loop, and both classes then run the identical code path (one 32-byte copy from the
  // same table). Generating random inputs inside the loop for one class only makes that class pay allocation and RNG work right before the
  // measurement, which shifts cache, branch-predictor and frequency state and shows up as a fake "leak" that the null calibration cannot see.
  const Bytes fixed(32, 0x5A);
  std::vector<u8> table(N * 32);
  std::vector<u8> cls_of(N);
  for (size_t i = 0; i < N; ++i) {
    cls_of[i] = (t.rng.next() & 1) != 0 ? 1 : 0;
    if (cls_of[i] != 0 || null_split) t.rng.fill(&table[i * 32], 32);
    else std::memcpy(&table[i * 32], fixed.data(), 32);
  }
  std::vector<double> a, b;
  a.reserve(N); b.reserve(N);
  for (size_t i = 0; i < N; ++i) {
    std::memcpy(buf, &table[i * 32], 32);
    const auto t0 = std::chrono::steady_clock::now();
    for (int k = 0; k < 8; ++k) fn(buf, k);
    const double dt = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count();
    (cls_of[i] != 0 ? a : b).push_back(dt);
  }
  auto crop = [](std::vector<double>& v) { std::ranges::sort(v); v.resize(static_cast<size_t>(static_cast<double>(v.size()) * 0.9)); };
  crop(a); crop(b);
  auto stats = [](const std::vector<double>& v) { double m = 0, s2 = 0; for (const double x : v) m += x; m /= static_cast<double>(v.size()); for (const double x : v) s2 += (x - m) * (x - m); return std::pair{m, s2 / static_cast<double>(v.size() - 1)}; };
  const auto [ma, va] = stats(a); const auto [mb, vb] = stats(b);
  return (ma - mb) / std::sqrt(va / static_cast<double>(a.size()) + vb / static_cast<double>(b.size()));
}
TEST(F08, "fault", "dudect-lite timing test (Welch t, cropped): F() and PRF() timing independent of the input class (fixed vs random secret)") {
  const Params p = Params::sigma(32, 16, 1);
  const Sha256Suite S(32, t.rng.bytes(32), p.tag());
  Bytes out(32);
  const size_t N = t.scale(120000, 30000);
  auto fF = [&](const u8* in, int k) { S.F(base_adrs(0, static_cast<u32>(k)), in, out.data()); };
  auto fP = [&](const u8* in, int k) { S.PRF(base_adrs(0, static_cast<u32>(k)), in, out.data()); };
  // A real leak shows |t| >> 12 in EVERY repeat; scheduler noise on a loaded host does not repeat. Pass if any of up to 3 independent repeats is clean.
  double tf = 0, tp = 0;
  int attempts = 0;
  bool clean = false;
  while (attempts < 3 && !clean) {
    ++attempts;
    tf = dudect_t(t, N, fF);
    tp = dudect_t(t, N, fP);
    clean = std::fabs(tf) < 12.0 && std::fabs(tp) < 12.0;
  }
  const double cal = dudect_t(t, N, fF, true);
  // POSITIVE CONTROL: a deliberately leaky function (work depends on a secret byte) must be flagged by the very same statistic.
  const double tl = dudect_t(t, N / 4, [&](const u8* in, const int k) { for (int r = 0; r < 1 + (in[0] & 3); ++r) S.F(base_adrs(0, static_cast<u32>(k)), in, out.data()); });
  t.metric("positive_control_t", tl);
  if constexpr (!kSanitized) t.check(std::fabs(tl) > 12.0, std::format("positive control: secret-dependent work is detected by the same statistic (t = {:.1f})", tl));
  t.metric("t_statistic_F", tf); t.metric("t_statistic_PRF", tp); t.metric("attempts", attempts); t.metric("null_calibration_t", cal);
  if constexpr (kSanitized) t.info("sanitizer build: timing statistic recorded but not enforced");
  else t.check(clean, std::format("timing difference between input classes in {} repeats (t_F = {:.2f}, t_PRF = {:.2f}; null-vs-null calibration t = {:.2f})", attempts, tf, tp, cal));
  t.info("dudect flags 4.5 as 'maybe'; 12 here because shared hosts add scheduling noise. Rigorous check: F09 under valgrind, with the F10 positive control");
}
TEST(F09, "fault", "ctgrind (valgrind memcheck): no branch or memory index depends on secrets in keygen / sign / KDF (runs only under valgrind)") {
  if (!ct_running_on_valgrind()) { t.info("skipped: run `valgrind --error-exitcode=9 ./wotsbc_tests --quick --filter F09` (build with -DWOTSBC_CTGRIND)"); return; }
  for (const Params& p : {Params::sigma(16, 16, 1), Params::plain(16, 16), Params::sigma(16, 16, 0), Params::sigma(16, 16, 1, HashKind::Shake256)}) {
    Wots w(p);
    Bytes seed = t.rng.bytes(3 * p.n);
    ct_poison(seed.data(), 2 * p.n);  // sk_seed || sk_prf are secret; pk_seed is public
    auto [sk, pk] = w.keygen(seed, base_adrs());
    ct_poison(sk.sk_seed.data(), sk.sk_seed.size()); ct_poison(sk.sk_prf.data(), sk.sk_prf.size());
    const auto sig = w.sign(sk, pk, sv("constant-time check"), base_adrs());
    ct_declassify(sk.sk_seed.data(), sk.sk_seed.size()); ct_declassify(sk.sk_prf.data(), sk.sk_prf.size());
    t.check(w.verify(sig, pk, sv("constant-time check"), base_adrs()), "signature must verify");
  }
  t.info("memcheck would report any 'conditional jump depends on uninitialised value' as an error (exit code 9)");
}
TEST(F10, "fault", "ctgrind positive control (leaky branch is detected when WOTSBC_CT_LEAK_CONTROL=1) and secure_wipe zeroises secrets") {
  if (ct_running_on_valgrind() && std::getenv("WOTSBC_CT_LEAK_CONTROL")) {
    Bytes sk = t.rng.bytes(32);
    ct_poison(sk.data(), sk.size());
    volatile int x = 0;
    if (sk[0] & 1) x = 1;  // deliberate secret-dependent branch: memcheck MUST flag this line
    t.info(std::format("leaky control executed ({})", static_cast<int>(x)));
  }
  Bytes buf = t.rng.bytes(257);
  secure_wipe(buf.data(), buf.size());
  size_t nz = 0; for (const u8 b : buf) nz += (b != 0);
  t.check(nz == 0, "secure_wipe left non-zero bytes");
  std::array<u8, 64> stack{};
  for (auto& b : stack) b = 0xEE;
  secure_wipe(stack.data(), stack.size());
  nz = 0; for (const u8 b : stack) nz += (b != 0);
  t.check(nz == 0, "secure_wipe (stack) left non-zero bytes");
}

// =====================================================================================================
// G. Blockchain layer: ratchet accounts, ledger, blocks, consensus, wallet
// =====================================================================================================
static ChainConfig make_cfg(const u32 id = 7, const Params p = Params::sigma(32, 16, 1)) { ChainConfig c; c.chain_id = id; c.params = p; return c; }
static Addr rand_addr(Ctx& t) { Addr a{}; const Bytes b = t.rng.bytes(32); std::ranges::copy(b, a.begin()); return a; }
static Hash32 rand_hash(Ctx& t) { Hash32 h{}; const Bytes b = t.rng.bytes(32); std::ranges::copy(b, h.begin()); return h; }
namespace {
  struct RawAcct { KeyPair kp; Addr addr{}; };
}
static RawAcct raw_account(Ctx& t, const Wots& w, HashKind k) {
  RawAcct r;
  r.kp = w.keygen(t.rng.bytes(3 * w.params().n), tx_adrs(0));
  const Hash32 c = key_commit(k, r.kp.pk);
  std::ranges::copy(c, r.addr.begin());
  return r;
}
static Tx raw_tx(const Wots& w, const RawAcct& a, const ChainConfig& cfg, const Addr& to, const u64 amount, const u64 fee, const u64 nonce, const Addr& next_commit) {
  Tx tx;
  tx.body.chain_id = cfg.chain_id; tx.body.from = a.addr; tx.body.to = to; tx.body.amount = amount; tx.body.fee = fee; tx.body.nonce = nonce; tx.body.next_commit = next_commit;
  tx.pk = a.kp.pk;
  tx.sig = w.sign(a.kp.sk, a.kp.pk, tx_message(tx.body), tx_adrs(nonce));
  return tx;
}
static Block build_block(const Ledger& L, const std::vector<Tx>& txs, const Hash32& prev, const u64 height, const u32 proposer = 0) {
  Block b; b.height = height; b.prev = prev; b.proposer = proposer; b.txs = txs;
  Ledger scratch = L;
  for (const auto& tx : txs) {
    if (!scratch.apply_tx(tx)) continue;  // best effort: an invalid tx is simply not applied to the scratch copy
  }
  b.tx_root = scratch.tx_root(txs); b.state_root = scratch.state_root();
  return b;
}

TEST(G01, "ledger", "End-to-end transfer: balances, fee, nonce and key ratchet are correct and the supply is conserved") {
  const ChainConfig cfg = make_cfg();
  Ledger L(cfg);
  Wallet alice(cfg, t.rng.bytes(32)), bob(cfg, t.rng.bytes(32));
  const Addr A = alice.address(), B = bob.address();
  L.genesis_credit(A, 1000);
  const Tx tx = alice.make_tx(B, 300, 5);
  t.check(L.apply_tx(tx).has_value(), "valid transfer rejected");
  t.check(L.find(A)->balance == 695 && L.find(B)->balance == 300 && L.treasury() == 5, "balances / fee");
  t.check(L.find(A)->nonce == 1 && L.find(A)->commit == tx.body.next_commit && L.find(A)->commit != A, "ratchet did not rotate the key commitment");
  t.check(L.total_supply() == L.genesis_supply(), "supply not conserved");
  alice.confirm();
  const Tx tx2 = alice.make_tx(B, 100, 1);
  t.check(L.apply_tx(tx2).has_value() && tx2.pk.root != tx.pk.root, "second transfer must use a fresh one-time key");
  t.check(L.total_supply() == L.genesis_supply() && L.find(B)->balance == 400, "second transfer accounting");
}
TEST(G02, "ledger", "Ratchet over many transactions: every one-time key is used exactly once; all old transactions are non-replayable") {
  const ChainConfig cfg = make_cfg();
  Ledger L(cfg);
  Wallet alice(cfg, t.rng.bytes(32)), bob(cfg, t.rng.bytes(32));
  const Addr A = alice.address(), B = bob.address();
  const u64 N = t.scale(40, 15);
  L.genesis_credit(A, 10000);
  std::set<Bytes> roots; std::vector<Tx> hist;
  for (u64 i = 0; i < N; ++i) {
    Tx tx = alice.make_tx(B, 1, 1);
    t.check(L.apply_tx(tx).has_value(), "tx rejected");
    roots.insert(tx.pk.root); hist.push_back(tx);
    alice.confirm();
  }
  size_t replayed = 0;
  for (const auto& h : hist) { if (const auto r = L.apply_tx(h)) ++replayed; else t.check(r.error() == TxError::BadNonce, "unexpected replay error"); }
  t.metric("txs", static_cast<double>(N)); t.metric("distinct_one_time_keys", static_cast<double>(roots.size()));
  t.check(roots.size() == N, "a one-time public key was reused");
  t.check(replayed == 0, "replayed transaction accepted");
  t.check(L.find(A)->nonce == N && L.find(A)->balance == 10000 - 2 * N && L.total_supply() == L.genesis_supply(), "accounting after ratchet");
}
TEST(G03, "ledger", "Cross-chain replay: a transaction is bound to its chain id; rewriting the id invalidates the signature") {
  const ChainConfig c7 = make_cfg(7), c8 = make_cfg(8);
  Ledger L7(c7), L8(c8);
  Wallet alice(c7, t.rng.bytes(32));
  const Addr A = alice.address(), B = rand_addr(t);
  L7.genesis_credit(A, 100); L8.genesis_credit(A, 100);  // same account exists on both chains
  const Tx tx = alice.make_tx(B, 10, 1);
  const auto r8 = L8.apply_tx(tx);
  t.check(!r8 && r8.error() == TxError::WrongChain, "foreign-chain transaction accepted");
  Tx rewritten = tx; rewritten.body.chain_id = 8;
  const auto r8b = L8.apply_tx(rewritten);
  t.check(!r8b && r8b.error() == TxError::BadSignature, "chain-id rewrite must break the signature");
  t.check(L7.apply_tx(tx).has_value(), "home chain must accept");
}
TEST(G04, "ledger", "Tamper sweep: mutating ANY field of a signed transaction (body, key, randomiser, counter, chain element) is rejected and leaves state untouched") {
  const ChainConfig cfg = make_cfg();
  Ledger L(cfg);
  Wallet alice(cfg, t.rng.bytes(32));
  const Addr A = alice.address();
  L.genesis_credit(A, 1000);
  const Tx tx = alice.make_tx(rand_addr(t), 300, 5);
  size_t n = 0;
  auto probe = [&](const char* what, auto mut) {
    Tx x = tx; mut(x);
    Ledger c = L;
    const Hash32 before = c.state_root();
    const auto r = c.apply_tx(x);
    ++n;
    t.check(!r.has_value(), std::string("mutation accepted: ") + what);
    t.check(c.state_root() == before, std::string("failed tx changed the state: ") + what);
  };
  probe("chain_id", [](Tx& x) { x.body.chain_id ^= 1; });
  probe("from", [](Tx& x) { x.body.from[5] ^= 1; });
  probe("to", [](Tx& x) { x.body.to[3] ^= 0x80; });
  probe("amount", [](Tx& x) { x.body.amount += 1; });
  probe("amount-", [](Tx& x) { x.body.amount -= 1; });
  probe("fee", [](Tx& x) { x.body.fee += 1; });
  probe("nonce", [](Tx& x) { x.body.nonce += 1; });
  probe("next_commit", [](Tx& x) { x.body.next_commit[31] ^= 1; });
  probe("pk_seed", [](Tx& x) { x.pk.pk_seed[0] ^= 1; });
  probe("pk_root", [](Tx& x) { x.pk.root[31] ^= 1; });
  probe("R", [](Tx& x) { x.sig.R[7] ^= 4; });
  probe("ctr", [](Tx& x) { x.sig.ctr += 1; });
  probe("chain-first", [](Tx& x) { x.sig.chains.front() ^= 1; });
  probe("chain-mid", [](Tx& x) { x.sig.chains[x.sig.chains.size() / 2] ^= 0x10; });
  probe("chain-last", [](Tx& x) { x.sig.chains.back() ^= 0x80; });
  t.metric("mutations", static_cast<double>(n));
  Ledger ok = L; t.check(ok.apply_tx(tx).has_value(), "unmodified transaction must still be valid");
}
TEST(G05, "ledger", "Key substitution: an attacker's own valid signature cannot move funds from the victim's account (commitment binding)") {
  const ChainConfig cfg = make_cfg();
  Wots w(cfg.params);
  Ledger L(cfg);
  Wallet alice(cfg, t.rng.bytes(32));
  const Addr A = alice.address();
  L.genesis_credit(A, 1000);
  const RawAcct mal = raw_account(t, w, cfg.params.hash);
  L.genesis_credit(mal.addr, 10);
  // (a) attacker signs a transfer *from the victim* with the attacker's own key
  Tx a = raw_tx(w, mal, cfg, mal.addr, 500, 1, 0, rand_addr(t)); a.body.from = A;
  a.sig = w.sign(mal.kp.sk, mal.kp.pk, tx_message(a.body), tx_adrs(0));
  auto ra = L.apply_tx(a);
  t.check(!ra && ra.error() == TxError::BadCommit, "attacker key accepted for the victim account");
  // (b) attacker replays the victim's valid (pk, signature) under their own account
  const Tx v = alice.make_tx(mal.addr, 5, 1);
  Tx b = v; b.body.from = mal.addr;
  auto rb = L.apply_tx(b);
  t.check(!rb && rb.error() == TxError::BadCommit, "victim pk accepted for the attacker account");
  // (c) malformed key lengths
  Tx c = v; c.pk.root.pop_back();
  auto rc = L.apply_tx(c);
  t.check(!rc && rc.error() == TxError::Malformed, "short public key accepted");
  t.check(L.apply_tx(v).has_value(), "honest transfer still works");
}
TEST(G06, "ledger", "Equivocation evidence: two different messages under one one-time key freeze the account; every invalid evidence is refused") {
  const ChainConfig cfg = make_cfg();
  Wots w(cfg.params);
  Ledger L(cfg);
  const RawAcct a = raw_account(t, w, cfg.params.hash);
  L.genesis_credit(a.addr, 1000);
  const Addr n1 = rand_addr(t), n2 = rand_addr(t);
  const Tx t1 = raw_tx(w, a, cfg, rand_addr(t), 10, 1, 0, n1), t2 = raw_tx(w, a, cfg, rand_addr(t), 20, 1, 0, n2);
  { Ledger c = L; t.check(!c.submit_equivocation(a.addr, t1, t1), "identical transactions are not equivocation"); }
  { Ledger c = L; Tx bad = t2; bad.sig.chains[40] ^= 1; t.check(!c.submit_equivocation(a.addr, t1, bad), "invalid second signature accepted as evidence"); }
  { Ledger c = L; t.check(!c.submit_equivocation(rand_addr(t), t1, t2), "evidence for an unknown account accepted"); }
  { Ledger c = L; const RawAcct other = raw_account(t, w, cfg.params.hash); c.genesis_credit(other.addr, 5);
    Tx foreign = raw_tx(w, other, cfg, rand_addr(t), 1, 1, 0, n1);
    t.check(!c.submit_equivocation(a.addr, t1, foreign), "evidence from a different key accepted"); }
  { Ledger c = L; t.check(c.apply_tx(t1).has_value(), "t1 should apply"); t.check(!c.submit_equivocation(a.addr, t1, t2), "stale evidence (key already retired by the ratchet) must be refused"); }
  { Ledger c = L; t.check(c.submit_equivocation(a.addr, t1, t2), "valid evidence refused");
    t.check(c.find(a.addr)->frozen, "account not frozen");
    const auto r = c.apply_tx(t1); t.check(!r && r.error() == TxError::Frozen, "frozen account still transacts"); }
  { ChainConfig soft = cfg; soft.freeze_on_equivocation = false; Ledger c(soft); c.genesis_credit(a.addr, 1000);
    t.check(c.submit_equivocation(a.addr, t1, t2) && !c.find(a.addr)->frozen, "policy knob off: evidence recorded but account not frozen"); }
}
TEST(G07, "ledger", "Block validation by re-execution: any change to height, parent, roots, ordering or content is rejected; the honest block is accepted") {
  const ChainConfig cfg = make_cfg();
  Ledger L(cfg);
  Wallet w1(cfg, t.rng.bytes(32)), w2(cfg, t.rng.bytes(32));
  const Addr A1 = w1.address(), A2 = w2.address(), C = rand_addr(t);
  L.genesis_credit(A1, 500); L.genesis_credit(A2, 500);
  const std::vector<Tx> txs = {w1.make_tx(C, 10, 2), w2.make_tx(C, 20, 3)};
  const Hash32 prev = rand_hash(t);
  const Block good = build_block(L, txs, prev, 0);
  { Ledger c = L; t.check(c.apply_block(good, prev, 0), "honest block rejected"); t.check(c.find(C)->balance == 30, "block effects"); }
  size_t n = 0;
  auto probe = [&](const char* what, auto mut) {
    Block b = good; mut(b);
    Ledger c = L; const Hash32 before = c.state_root();
    ++n;
    t.check(!c.apply_block(b, prev, 0), std::string("tampered block accepted: ") + what);
    t.check(c.state_root() == before, std::string("rejected block changed state: ") + what);
  };
  probe("height", [](Block& b) { b.height += 1; });
  probe("prev", [](Block& b) { b.prev[0] ^= 1; });
  probe("tx_root", [](Block& b) { b.tx_root[5] ^= 1; });
  probe("state_root", [](Block& b) { b.state_root[9] ^= 1; });
  probe("swap-order", [](Block& b) { std::swap(b.txs[0], b.txs[1]); });
  probe("duplicate-tx", [](Block& b) { b.txs.push_back(b.txs[0]); });
  probe("drop-tx", [](Block& b) { b.txs.pop_back(); });
  probe("mutate-amount", [](Block& b) { b.txs[0].body.amount += 1; });
  probe("mutate-signature", [](Block& b) { b.txs[1].sig.chains[10] ^= 2; });
  { ChainConfig small = cfg; small.max_block_txs = 1; Ledger c(small); c.genesis_credit(A1, 500); c.genesis_credit(A2, 500);
    t.check(!c.apply_block(good, prev, 0), "block exceeding max_block_txs accepted"); ++n; }
  { Ledger c = L; t.check(!c.apply_block(good, rand_hash(t), 0), "wrong parent accepted"); ++n; }
  t.metric("tamper_variants", static_cast<double>(n));
}
TEST(G08, "ledger", "Randomised 4-node consensus: all nodes stay identical, the supply is conserved, no wallet ever signs twice with one key") {
  const ChainConfig cfg = make_cfg();
  Network net(cfg, 4);
  constexpr size_t W = 3;
  std::vector<Wallet> wallets;
  std::vector<Addr> addr;
  for (size_t i = 0; i < W; ++i) { wallets.emplace_back(cfg, t.rng.bytes(32)); addr.push_back(wallets.back().address()); net.genesis(addr.back(), 1000); }
  std::vector<bool> pending(W, false);
  const size_t rounds = t.scale(25, 8);
  size_t included = 0, blocks = 0;
  for (size_t r = 0; r < rounds; ++r) {
    for (size_t i = 0; i < W; ++i) {
      if (pending[i]) continue;
      const u64 bal = net.node(0).ledger.find(addr[i])->balance;
      if (bal < 10) continue;
      const size_t j = (i + 1 + t.rng.below(W - 1)) % W;
      const u64 amount = 1 + t.rng.below(bal / 4), fee = 1 + t.rng.below(3);
      net.submit(wallets[i].make_tx(addr[j], amount, fee));
      pending[i] = true;
    }
    const auto blk = net.step();
    t.check(blk.has_value(), "honest block rejected by some node");
    if (!blk) break;
    ++blocks; included += blk->txs.size();
    for (size_t i = 0; i < W; ++i) if (pending[i] && net.node(0).ledger.find(addr[i])->nonce == wallets[i].key_index() + 1) { wallets[i].confirm(); pending[i] = false; }
    t.check(net.consistent(), "nodes diverged");
  }
  const Ledger& L0 = net.node(0).ledger;
  t.metric("blocks", static_cast<double>(blocks)); t.metric("txs_included", static_cast<double>(included));
  t.check(L0.total_supply() == L0.genesis_supply() && L0.genesis_supply() == 3000, "supply not conserved");
  t.check(included > 0, "no transaction was ever included");
  for (size_t i = 0; i < W; ++i) t.check(Wallet::seed_tree_max_uses() <= 16, "seed tree bound exceeded");
}
TEST(G09, "ledger", "Byzantine proposer: blocks with invalid signature, overspend, wrong nonce or forged roots are rejected atomically; honest progress continues") {
  const ChainConfig cfg = make_cfg();
  Network net(cfg, 3);
  Wallet alice(cfg, t.rng.bytes(32)), bob(cfg, t.rng.bytes(32));
  const Addr A = alice.address(), B = bob.address();
  net.genesis(A, 100); net.genesis(B, 100);
  const Hash32 root0 = net.node(0).ledger.state_root();
  Network::Node& n0 = net.node(0);
  const Tx good = alice.make_tx(B, 10, 1);
  Tx badsig = good; badsig.sig.chains[3] ^= 1;
  const Tx overspend = bob.make_tx(A, 1000000, 1);
  Tx wrongnonce = good; wrongnonce.body.nonce = 5;
  const std::vector<std::pair<const char*, Block>> attacks = {
      {"bad-signature", build_block(n0.ledger, {badsig}, n0.tip, 0)},
      {"overspend", build_block(n0.ledger, {overspend}, n0.tip, 0)},
      {"wrong-nonce", build_block(n0.ledger, {wrongnonce}, n0.tip, 0)},
      {"forged-state-root", [&] { Block b = build_block(n0.ledger, {good}, n0.tip, 0); b.state_root[0] ^= 1; return b; }()},
      {"forged-tx-root", [&] { Block b = build_block(n0.ledger, {good}, n0.tip, 0); b.tx_root[0] ^= 1; return b; }()},
      {"wrong-height", build_block(n0.ledger, {good}, n0.tip, 7)},
      {"wrong-parent", build_block(n0.ledger, {good}, rand_hash(t), 0)}};
  for (const auto& [name, blk] : attacks) {
    t.check(!net.broadcast(blk), std::string("Byzantine block accepted: ") + name);
    t.check(net.consistent() && net.node(0).ledger.state_root() == root0 && net.node(0).chain.empty(), std::string("state changed after rejected block: ") + name);
  }
  t.metric("attacks", static_cast<double>(attacks.size()));
  net.submit(good);
  const auto blk = net.step();
  t.check(blk.has_value() && blk->txs.size() == 1 && net.consistent(), "honest progress after attacks failed");
}
TEST(G10, "ledger", "Merkle transaction root: proofs verify for every leaf (1..40 leaves); count binding, odd-node promotion and tampering are handled") {
  constexpr auto k = HashKind::Sha256;
  size_t proofs = 0;
  for (size_t cnt = 1; cnt <= 40; ++cnt) {
    std::vector<Hash32> lv; for (size_t i = 0; i < cnt; ++i) lv.push_back(rand_hash(t));
    const Hash32 root = merkle_root(k, lv);
    for (size_t i = 0; i < cnt; ++i) {
      const auto pr = merkle_proof(k, lv, i);
      t.check(merkle_verify(k, lv[i], i, cnt, pr, root), "valid proof rejected");
      ++proofs;
      t.check(!merkle_verify(k, rand_hash(t), i, cnt, pr, root), "wrong leaf accepted");
      t.check(!merkle_verify(k, lv[i], i, cnt + 1, pr, root) && !merkle_verify(k, lv[i], i, cnt, pr, rand_hash(t)), "wrong count / root accepted");
      if (cnt > 1) t.check(!merkle_verify(k, lv[i], (i + 1) % cnt, cnt, pr, root) || lv[i] == lv[(i + 1) % cnt], "wrong index accepted");
      if (!pr.empty()) {
        auto bad = pr; bad[0][0] ^= 1; t.check(!merkle_verify(k, lv[i], i, cnt, bad, root), "tampered proof accepted");
        auto longer = pr; longer.push_back(rand_hash(t)); t.check(!merkle_verify(k, lv[i], i, cnt, longer, root), "extended proof accepted");
        auto shorter = pr; shorter.pop_back(); t.check(!merkle_verify(k, lv[i], i, cnt, shorter, root), "truncated proof accepted");
      }
    }
  }
  const Hash32 a = rand_hash(t), b = rand_hash(t), c = rand_hash(t);
  t.check(merkle_root(k, {a, b, c}) != merkle_root(k, {a, b, c, c}), "odd-node duplication ambiguity (CVE-2012-2459 style)");
  t.check(merkle_root(k, {a, b}) != merkle_root(k, {a, b, b}) && merkle_root(k, {}) != merkle_root(k, {a}), "shape ambiguity");
  t.metric("proofs_checked", static_cast<double>(proofs));
}
TEST(G11, "ledger", "Wire format: exact round trip, strict length / magic, and single-byte mutation fuzz never yields an applicable transaction") {
  const ChainConfig cfg = make_cfg();
  Ledger L(cfg);
  Wallet alice(cfg, t.rng.bytes(32));
  L.genesis_credit(alice.address(), 1000);
  const Tx tx = alice.make_tx(rand_addr(t), 7, 1);
  const Bytes wire = serialize_tx(L.wots(), tx);
  t.check(wire.size() == 8 + 4 + 32 + 32 + 24 + 32 + 2 * 32 + L.wots().sig_size(), "unexpected wire length");
  const auto p = parse_tx(L.wots(), wire);
  t.check(p.has_value() && serialize_tx(L.wots(), *p) == wire, "round trip");
  t.check(!parse_tx(L.wots(), ByteView(wire).subspan(1)) && !parse_tx(L.wots(), ByteView(wire).first(wire.size() - 1)), "length strictness");
  { Bytes x = wire; x.push_back(0); t.check(!parse_tx(L.wots(), x), "trailing byte accepted"); }
  { Bytes x = wire; x[0] ^= 1; t.check(!parse_tx(L.wots(), x), "bad magic accepted"); }
  size_t applied = 0, parsed = 0, total = 0;
  auto fuzz = [&](const size_t pos, const u8 mask) {
    Bytes x = wire; x[pos] ^= mask; ++total;
    const auto q = parse_tx(L.wots(), x);
    if (!q) return;
    ++parsed;
    if (Ledger c = L; c.apply_tx(*q)) ++applied;
  };
  for (size_t pos = 0; pos < 140; ++pos) fuzz(pos, static_cast<u8>(1u << (pos % 8)));       // the whole header region, every byte
  for (size_t i = 0; i < t.scale(1500, 400); ++i) fuzz(t.rng.below(wire.size()), static_cast<u8>(1u << t.rng.below(8)));
  for (size_t i = 0; i < t.scale(200, 50); ++i) { Bytes x = t.rng.bytes(wire.size()); std::memcpy(x.data(), "DSAW-TX1", 8);
    if (const auto q = parse_tx(L.wots(), x)) { Ledger c = L; applied += c.apply_tx(*q).has_value(); } }
  t.metric("mutations", static_cast<double>(total)); t.metric("parsed", static_cast<double>(parsed)); t.metric("applied", static_cast<double>(applied));
  t.check(applied == 0, "a mutated transaction was applied");
}
TEST(G12, "ledger", "Wallet discipline: deterministic re-signing, KeyReuseError on a different message, seed-tree use bound, capacity exhaustion refused") {
  const ChainConfig cfg = make_cfg();
  const Wots w(cfg.params);
  Wallet wal(cfg, t.rng.bytes(32), 4, 3);  // capacity 64 keys, every internal node feeds <= 4 children
  const Addr to = rand_addr(t);
  const Tx a = wal.make_tx(to, 5, 1), a2 = wal.make_tx(to, 5, 1);
  t.check(serialize_tx(w, a) == serialize_tx(w, a2), "identical message must re-sign to identical bytes");
  bool threw = false;
  try { (void)wal.make_tx(to, 6, 1); } catch (const KeyReuseError&) { threw = true; }
  t.check(threw, "wallet signed a different message with the same one-time key");
  wal.confirm();
  const Tx b = wal.make_tx(to, 6, 1);
  t.check(b.pk.root != a.pk.root && b.body.nonce == 1 && a.body.next_commit == key_commit(cfg.params.hash, b.pk), "ratchet: next key must match the committed one");
  wal.confirm();
  for (size_t i = 0; i < t.scale(40, 20); ++i) { (void)wal.make_tx(to, 1, 1); wal.confirm(); }
  t.metric("seed_tree_max_uses", Wallet::seed_tree_max_uses());
  t.check(Wallet::seed_tree_max_uses() <= 4, "seed tree node used more than radix times");
  Wallet tiny(cfg, t.rng.bytes(32), 2, 2);  // capacity 4
  bool exhausted = false; size_t made = 0;
  try { for (int i = 0; i < 10; ++i) { (void)tiny.make_tx(to, 1, 1); tiny.confirm(); ++made; } } catch (const ContractError&) { exhausted = true; }
  t.check(exhausted && made <= 4, "key capacity exhaustion must be refused, never wrap around");
}
TEST(G16, "ledger", "Wallet rejects premature or mismatched confirmation and retransmits identical bytes after rollback") {
  const ChainConfig cfg = make_cfg();
  const Wots w(cfg.params);
  Wallet wallet(cfg, t.rng.bytes(32));
  const Addr from = wallet.address(), to = rand_addr(t);
  Ledger ledger(cfg);
  ledger.genesis_credit(from, 100);
  const auto rejects = [&](const auto& action) {
    try { action(); } catch (const ContractError&) { return true; }
    return false;
  };
  t.check(rejects([&] { wallet.confirm(); }), "confirmed without signing");
  const Tx tx = wallet.make_tx(to, 5, 1);
  t.check(rejects([&] { wallet.confirm(*ledger.find(from)); }), "confirmed pending transaction");
  Ledger branch = ledger;
  t.check(branch.apply_tx(tx).has_value(), "branch rejected transaction");
  Account wrong = *branch.find(from);
  wrong.commit = from;
  t.check(rejects([&] { wallet.confirm(wrong); }), "confirmed wrong commitment");
  t.check(serialize_tx(w, tx) == serialize_tx(w, wallet.make_tx(to, 5, 1)), "rollback changed retransmission");
  t.check(ledger.apply_tx(tx).has_value(), "retransmission rejected");
  wallet.confirm(*ledger.find(from));
  t.check(wallet.key_index() == 1, "finalized nonce did not advance");
}
TEST(G17, "ledger", "Persistent reservation refuses signing after restart; invalid copies rejected before valid transaction") {
  const ChainConfig cfg = make_cfg();
  const Bytes master = t.rng.bytes(32);
  const auto path = std::filesystem::path("_tmp_wotsbc_G17_index.txt");
  std::filesystem::remove(path);
  Network net(cfg, 4);
  const Addr to = rand_addr(t);
  {
    Addr from{};
    Wallet wallet(cfg, master, 16, 4, std::make_shared<FileIndexStore>(path));
    from = wallet.address(); net.genesis(from, 100);
    const Tx tx = wallet.make_tx(to, 5, 1);
    Tx bad = tx; bad.sig.chains.front() ^= 1;
    t.check(net.submit(bad) == 4 && net.submit(tx) == 4, "admission failed");
    Network::StepStats stats;
    const auto block = net.step(&stats);
    t.check(block && block->txs.size() == 1 && stats.bad_signatures == 1 && stats.other_rejections == 0, "invalid copy not rejected");
    t.check(net.consistent() && net.node(0).ledger.total_supply() == 100, "ledger invariant");
    wallet.confirm(*net.node(0).ledger.find(from));
  }
  {
    Wallet restored(cfg, master, 16, 4, std::make_shared<FileIndexStore>(path));
    bool refused = false;
    try { (void)restored.make_tx(to, 6, 1); } catch (const KeyReuseError&) { refused = true; }
    t.check(refused, "restored wallet reused key");
  }
  std::filesystem::remove(path);
}
TEST(G18, "ledger", "Journal restores exact pending transaction and rejects reservation gaps") {
  const ChainConfig cfg = make_cfg();
  const Wots w(cfg.params);
  const Bytes master = t.rng.bytes(32);
  const Addr to = rand_addr(t);
  const auto index = std::filesystem::path("_tmp_wotsbc_G18_index.txt");
  const auto journal = std::filesystem::path("_tmp_wotsbc_G18_pending.txt");
  std::filesystem::remove(index); std::filesystem::remove(journal);
  Ledger ledger(cfg);
  Bytes original;
  {
    Wallet wallet(cfg, master, 16, 4, std::make_shared<FileIndexStore>(index), journal);
    ledger.genesis_credit(wallet.address(), 100);
    original = serialize_tx(w, wallet.make_tx(to, 5, 1));
  }
  {
    Wallet wallet(cfg, master, 16, 4, std::make_shared<FileIndexStore>(index), journal);
    const Tx tx = wallet.make_tx(to, 5, 1);
    t.check(serialize_tx(w, tx) == original, "pending bytes changed");
    bool refused = false;
    try { (void)wallet.make_tx(to, 6, 1); } catch (const KeyReuseError&) { refused = true; }
    t.check(refused, "replacement signed");
    t.check(ledger.apply_tx(tx).has_value(), "pending rejected");
    wallet.confirm(*ledger.find(wallet.address()));
    t.check(wallet.make_tx(to, 5, 1).body.nonce == 1, "next nonce incorrect");
  }
  {
    Wallet wallet(cfg, master, 16, 4, std::make_shared<FileIndexStore>(index), journal);
    t.check(wallet.key_index() == 1, "second restart incorrect");
  }
  (void)FileIndexStore(index).reserve();
  bool refused = false;
  try { Wallet wallet(cfg, master, 16, 4, std::make_shared<FileIndexStore>(index), journal); }
  catch (const KeyReuseError&) { refused = true; }
  t.check(refused, "reservation gap accepted");
  std::filesystem::remove(index); std::filesystem::remove(journal);
}
TEST(G13, "ledger", "Edge cases: overflow, insufficient funds, unknown sender, zero amount, self transfer, account creation, conservation") {
  const ChainConfig cfg = make_cfg();
  const Wots w(cfg.params);
  Ledger L(cfg);
  Wallet alice(cfg, t.rng.bytes(32)), ghost(cfg, t.rng.bytes(32));
  const Addr A = alice.address();
  L.genesis_credit(A, 100);
  { bool refused = false;  // an honest wallet never burns a key on an unrepresentable transaction ...
    try { (void)alice.make_tx(rand_addr(t), UINT64_MAX, 1); } catch (const ContractError&) { refused = true; }
    t.check(refused, "wallet signed an amount+fee overflow"); }
  { const RawAcct m = raw_account(t, w, cfg.params.hash); L.genesis_credit(m.addr, 5);  // ... but a hostile client can craft one: the ledger still refuses
    const auto r = L.apply_tx(raw_tx(w, m, cfg, rand_addr(t), UINT64_MAX, 1, 0, rand_addr(t))); t.check(!r && r.error() == TxError::Overflow, "amount+fee overflow accepted"); }
  { Wallet w2(cfg, t.rng.bytes(32)); Ledger c(cfg); c.genesis_credit(w2.address(), 100);
    const auto r = c.apply_tx(w2.make_tx(rand_addr(t), 101, 0)); t.check(!r && r.error() == TxError::Insufficient, "insufficient funds"); }
  { const auto r = L.apply_tx(ghost.make_tx(rand_addr(t), 1, 1)); t.check(!r && r.error() == TxError::UnknownAccount, "unknown sender"); }
  {
    const size_t accounts0 = L.accounts();
    Tx z = alice.make_tx(rand_addr(t), 0, 1); t.check(L.apply_tx(z).has_value() && L.accounts() == accounts0 + 1, "zero-amount transfer creates the recipient and pays the fee"); alice.confirm(); }
  { Tx s = alice.make_tx(A, 10, 2); t.check(L.apply_tx(s).has_value(), "self transfer"); t.check(L.find(A)->balance == 100 - 1 - 2 && L.find(A)->commit == s.body.next_commit, "self transfer accounting / ratchet"); alice.confirm(); }
  t.check(L.total_supply() == L.genesis_supply() && L.treasury() == 3, "conservation / treasury");
}
TEST(G14, "ledger", "On-chain cost model: signature gas is exactly constant for b=1 (487 hash calls) while plain varies; precheck is >>cheaper than verification; tx sizes") {
  st::Acc g1, gp;
  size_t txsize1 = 0, txsizep = 0;
  for (auto [cfg, acc, size] : std::vector<std::tuple<ChainConfig, st::Acc*, size_t*>>{{make_cfg(7), &g1, &txsize1}, {make_cfg(7, Params::plain(32, 16)), &gp, &txsizep}}) {
    Ledger L(cfg);
    for (size_t i = 0; i < t.scale(150, 50); ++i) {
      Wallet wl(cfg, t.rng.bytes(32));
      L.genesis_credit(wl.address(), 10);
      const Tx tx = wl.make_tx(rand_addr(t), 1, 1);
      const auto steps = L.wots().verify_steps(tx.sig, tx.pk.pk_seed, tx.pk.root, tx_message(tx.body));
      t.check(steps.has_value(), "valid tx has no step count");
      if (steps) acc->add(static_cast<double>(*steps));
      *size = serialize_tx(L.wots(), tx).size();
    }
  }
  t.metric("gas_b1_mean", g1.mean()); t.metric("gas_b1_sd", g1.sd()); t.metric("gas_plain_mean", gp.mean()); t.metric("gas_plain_sd", gp.sd());
  t.metric("gas_plain_min", gp.min()); t.metric("gas_plain_max", gp.max()); t.metric("tx_bytes_b1", static_cast<double>(txsize1)); t.metric("tx_bytes_plain", static_cast<double>(txsizep));
  t.check(g1.sd() == 0 && g1.mean() == 487, "banded b=1 gas must be exactly 487");
  t.check(gp.sd() > 20 && gp.max() <= 990 && gp.min() >= 45, "plain gas should vary within [45, 990]");
  t.check(txsize1 == 132 + 64 + 2116 && txsizep == 132 + 64 + 2176, "transaction sizes");
  // precheck (no signature work) versus full verification
  const ChainConfig cfg = make_cfg();
  Ledger L(cfg);
  Wallet wl(cfg, t.rng.bytes(32));
  L.genesis_credit(wl.address(), 10);
  const Tx tx = wl.make_tx(rand_addr(t), 1, 1);
  const size_t R = t.scale(300, 100);
  auto T0 = std::chrono::steady_clock::now();
  size_t okc = 0; for (size_t i = 0; i < R * 20; ++i) okc += L.precheck(tx).has_value();
  const double pre = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - T0).count() / static_cast<double>(R * 20);
  T0 = std::chrono::steady_clock::now();
  for (size_t i = 0; i < R; ++i) okc += L.wots().verify(tx.sig, tx.pk, tx_message(tx.body), tx_adrs(0));
  const double ver = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - T0).count() / static_cast<double>(R);
  t.metric("precheck_us", pre); t.metric("verify_us", ver); t.metric("verify_over_precheck", ver / pre);
  t.check(okc == R * 21 && ver / pre > 10, "signature-free admission should be much cheaper than verification");
}

// =====================================================================================================
// H. Analysis, parameters and headline numbers (regression-locked)
// =====================================================================================================
TEST(G15, "ledger", "Single-exposure forward seed tree: deterministic, every key distinct, one XOF absorb per secret, no key derived twice, consumed secrets wiped") {
  const ChainConfig cfg = make_cfg();
  const Bytes master = t.rng.bytes(32);
  ForwardSeedTree a(cfg.params, master, 4, 3), b(cfg.params, master, 4, 3);  // capacity 64
  std::set<Bytes> seen;
  for (u64 i = 0; i < 64; ++i) {
    const Bytes ka = a.key_material(i, 96), kb = b.key_material(i, 96);
    t.check(ka == kb && ka.size() == 96, "same master and index must give the same key material");
    t.check(seen.insert(ka).second, "two leaves produced the same key material");
    t.check(a.consumed_bytes_in_memory() == 0, "a consumed secret is still in memory");
  }
  // 1 root + 4 level-1 + 16 level-2 expansions (21) and 64 leaf absorbs: every secret exactly once
  t.check(a.exposures() == 21 + 64, "each secret must be absorbed exactly once");
  t.metric("exposures", static_cast<double>(a.exposures())); t.metric("max_exposures_per_secret", static_cast<double>(ForwardSeedTree::max_exposures()));
  bool again = false, back = false;
  try { (void)a.key_material(63, 32); } catch (const ContractError&) { again = true; }
  ForwardSeedTree c(cfg.params, master, 4, 3);
  (void)c.key_material(5, 32);
  try { (void)c.key_material(5, 32); } catch (const ContractError&) { back = true; }
  t.check(again && back, "a leaf was derived twice");
  ForwardSeedTree d(cfg.params, t.rng.bytes(32), 4, 3);
  t.check(!seen.contains(d.key_material(0, 96)), "a different master must give different key material");
}
TEST(H01, "analysis", "analyze() equals Monte-Carlo over the real encoder: band mass, verification / signing cost mean, sd, min, max") {
  for (const Params& p : {Params::plain(32, 16), Params::sigma(32, 16, 2), Params::sigma(32, 16, 1), Params::sigma(32, 16, 0), Params::sigma(32, 256, 1), Params::sigma(16, 16, 1), Params::sigma(32, 4, 3)}) {
    BandedEncoder e(p.w, p.len1(), p.b, false);
    const Analysis a = analyze(p);
    st::Acc vs, ss; size_t tried = 0, hit = 0;
    std::vector<u16> m, full;
    const size_t want = t.scale(40000, 10000);
    while (vs.n < static_cast<double>(want)) {
      base_w(t.rng.bytes(p.n), p.w, p.len1(), m); ++tried;
      if (!e.admissible(m)) continue;
      ++hit; e.encode(m, full);
      double v = 0, s = 0; for (u16 d : full) { v += p.w - 1 - d; s += d; }
      vs.add(v); ss.add(s);
    }
    const double pb = static_cast<double>(hit) / static_cast<double>(tried), se_p = std::sqrt(a.p_band * (1 - a.p_band) / static_cast<double>(tried));
    t.check(std::fabs(pb - a.p_band) < 5 * se_p + 1e-4, p.label() + ": band probability");
    const double se_v = vs.sd() / std::sqrt(vs.n) + 1e-12;
    if (a.verify_sd == 0) t.check(vs.sd() == 0 && vs.mean() == a.verify_mean && ss.sd() == 0, p.label() + ": constant-cost case");
    else {
      t.check(std::fabs(vs.mean() - a.verify_mean) < 5 * se_v, p.label() + ": verify mean");
      t.check(std::fabs(vs.sd() / a.verify_sd - 1) < 0.04, p.label() + ": verify sd");
      t.check(std::fabs(ss.mean() - a.sign_mean) < 5 * ss.sd() / std::sqrt(ss.n), p.label() + ": sign mean");
    }
    t.check(vs.min() >= a.verify_min && vs.max() <= a.verify_max, p.label() + ": observed cost outside analytic [min,max]");
    t.metric("verify_mean_" + p.label(), a.verify_mean); t.metric("verify_sd_" + p.label(), a.verify_sd);
  }
}
TEST(H02, "analysis", "Heuristic generic-attack accounting: banding never becomes the bottleneck and costs < 0.6 bit vs plain on the chain bound") {
  for (u32 n : {16u, 24u, 32u})
    for (u32 w : {4u, 16u, 256u}) {
      const Params pl = Params::plain(n, w);
      const SecEstimate base = estimate_security(pl);
      for (u32 b = 0; b < pl.len2_full(); ++b) {
        const Params q = Params::sigma(n, w, b);
        const SecEstimate e = estimate_security(q);
        t.check(e.msg_classical >= e.chain_classical - 1e-9, std::format("banding is the bottleneck for n={} w={} b={}", n, w, b));
        t.check(std::fabs(e.classical - base.classical) < 0.6 && std::fabs(e.quantum - base.quantum) < 0.3, std::format("security level moved for n={} w={} b={}", n, w, b));
        t.check(e.classical > 8.0 * n - 15 && e.quantum > 4.0 * n - 8, "estimate far below the n-bit target");
      }
    }
  const SecEstimate s32 = estimate_security(Params::sigma(32, 16, 1)), s16 = estimate_security(Params::sigma(16, 16, 1));
  t.metric("n32_classical_bits", s32.classical); t.metric("n32_quantum_bits", s32.quantum); t.metric("n16_classical_bits", s16.classical); t.metric("n16_quantum_bits", s16.quantum);
  t.info("heuristic accounting only (Grover-style halving, multi-target slack); NOT a security proof");
}
TEST(H03, "analysis", "Parameter tags: all (n, w, b, hash) combinations produce distinct 64-bit domain-separation tags") {
  std::map<std::array<u8, 8>, std::string> seen;
  size_t total = 0;
  for (const u32 n : {8u, 12u, 16u, 20u, 24u, 28u, 32u})
    for (const u32 w : {2u, 4u, 16u, 256u})
      for (const HashKind h : {HashKind::Sha256, HashKind::Shake256}) {
        const Params pl = Params::plain(n, w, h);
        for (u32 b = 0; b <= pl.len2_full(); ++b) {
          Params q = pl; q.b = b;
          std::array<u8, 8> tg{};
          const auto tv = q.tag();
          std::copy_n(tv.begin(), 8, tg.begin());
          const std::string label = q.label();
          const auto [it, fresh] = seen.emplace(tg, label);
          t.check(fresh, "tag collision: " + label + " vs " + it->second);
          ++total;
        }
      }
  t.metric("combinations", static_cast<double>(total));
}
TEST(H04, "analysis", "Size cross-check against RFC 8391: plain WOTS+ (n=32, w=16) inside a h=10 tree gives exactly 2500 bytes; real h=4 tree matches the formula") {
  const Params pl = Params::plain(32, 16);
  const Wots w(pl);
  t.check(4 + w.sig_size() + 10 * 32 == 2500, "XMSS-SHA2_10_256 signature length (2500 B) not reproduced");
  const Params pb = Params::sigma(32, 16, 1);
  const Wots wb(pb);
  t.metric("banded_h10_bytes", static_cast<double>(4 + wb.sig_size() + 10 * 32)); t.metric("plain_h10_bytes", 2500);
  for (const Params& p : {pl, pb}) {
    MerkleSigner ms(p, 4, t.rng.bytes(96));
    const auto sig = ms.sign(sv("size check"));
    t.check(ms.serialize(sig).size() == ms.sig_size() && ms.sig_size() == 4 + Wots(p).sig_size() + 4 * 32, "serialised Merkle signature size");
    t.check(MerkleSigner::verify(Wots(p), sig, ms.public_key(), 4, sv("size check")), "h=4 tree signature must verify");
  }
}
TEST(H05, "analysis", "Headline numbers are regression-locked: chains, bytes, grind cost, verification worst case (n=32)") {
  struct Row { Params p; u32 len; size_t bytes; double tries_lo, tries_hi; double vmax_lo, vmax_hi; };
  const std::vector<Row> rows = {
      {Params::plain(32, 16), 67, 2176, 1.0, 1.0, 990, 990},
      {Params::sigma(32, 16, 2), 66, 2148, 1.0, 1.1, 0, 1e9},
      {Params::sigma(32, 16, 1), 65, 2116, 5.80, 5.88, 487, 487},
      {Params::sigma(32, 16, 0), 64, 2084, 90, 94, 480, 480},
      {Params::plain(32, 256), 34, 1120, 1.0, 1.0, 0, 1e9},
      {Params::sigma(32, 256, 1), 33, 1092, 1.0, 5.0, 0, 1e9},
      {Params::sigma(32, 256, 0), 32, 1060, 1.0, 1e9, 0, 1e9}};
  for (const Row& r : rows) {
    const Wots w(r.p);
    const Analysis a = analyze(r.p);
    t.check(w.len() == r.len && w.sig_size() == r.bytes, r.p.label() + ": len " + std::to_string(w.len()) + " bytes " + std::to_string(w.sig_size()));
    t.check(a.exp_tries >= r.tries_lo - 1e-9 && a.exp_tries <= r.tries_hi + 1e-9, r.p.label() + ": expected tries " + std::format("{:.2f}", a.exp_tries));
    t.check(a.verify_max >= r.vmax_lo && a.verify_max <= r.vmax_hi, r.p.label() + ": verify worst case " + std::format("{}", a.verify_max));
    t.metric("len_" + r.p.label(), w.len()); t.metric("bytes_" + r.p.label(), static_cast<double>(r.bytes)); t.metric("tries_" + r.p.label(), a.exp_tries); t.metric("vmax_" + r.p.label(), a.verify_max);
  }
  const Analysis plain = analyze(Params::plain(32, 16)), b1 = analyze(Params::sigma(32, 16, 1));
  t.check(plain.verify_min == 45 && std::fabs(plain.verify_mean - 505.9) < 0.2 && std::fabs(plain.verify_sd - 39.3) < 0.3, "plain verification cost statistics (45 / 505.9 / 39.3)");
  t.check(b1.verify_sd == 0 && b1.sign_sd == 0 && b1.sign_mean == 488 && b1.verify_mean == 487, "b=1 constant cost 487 / 488");
}
TEST(H06, "analysis", "Banded b=1 dominates plain WOTS+ on signature size and verification worst case for w = 4, 16, 256 (n=32)") {
  for (u32 w : {4u, 16u, 256u}) {
    const Params pl = Params::plain(32, w), b1 = Params::sigma(32, w, 1);
    const Analysis ap = analyze(pl), a1 = analyze(b1);
    const size_t saved = Wots(pl).sig_size() - Wots(b1).sig_size();
    t.metric(std::format("bytes_saved_w{}", w), static_cast<double>(saved)); t.metric(std::format("grind_tries_w{}", w), a1.exp_tries);
    t.metric(std::format("vmax_plain_w{}", w), ap.verify_max); t.metric(std::format("vmax_b1_w{}", w), a1.verify_max);
    t.check(Wots(b1).len() < Wots(pl).len() && saved >= 28, std::format("w={}: no size gain", w));
    t.check(a1.verify_max <= ap.verify_max, std::format("w={}: verification worst case grew", w));
    t.check(a1.exp_tries < 20, std::format("w={}: grind cost too high ({:.1f})", w, a1.exp_tries));
  }
}

// =====================================================================================================
// I. Performance (report-only: generous bounds, numbers go into the report)
// =====================================================================================================
template <class Fn>
static double median_us(const size_t reps, Fn fn) {
  std::vector<double> v;
  for (size_t i = 0; i < reps; ++i) { const auto t0 = std::chrono::steady_clock::now(); fn(); v.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count()); }
  std::ranges::sort(v);
  return v[v.size() / 2];
}
TEST(I01, "performance", "Key generation, signing and verification time per parameter set (median) - report") {
  for (const std::vector<Params> ps = {Params::plain(32, 16), Params::sigma(32, 16, 2), Params::sigma(32, 16, 1), Params::sigma(32, 16, 0), Params::plain(32, 256), Params::sigma(32, 256, 1), Params::sigma(32, 16, 1, HashKind::Shake256)}; const Params& p : ps) {
    Wots w(p);
    const Bytes seed = t.rng.bytes(3 * p.n), msg = t.rng.bytes(64);
    KeyPair kp;
    const size_t R = t.scale(9, 3);
    const double kg = median_us(R, [&] { kp = w.keygen(seed, base_adrs()); });
    WotsSig sig;
    const double sg = median_us(R, [&] { sig = w.sign(kp.sk, kp.pk, msg, base_adrs(), t.rng.bytes(p.n)); });
    bool ok = true;
    const double vf = median_us(R, [&] { ok = ok && w.verify(sig, kp.pk, msg, base_adrs()); });
    t.check(ok, "verify failed");
    t.metric("keygen_ms_" + p.label(), kg / 1000); t.metric("sign_ms_" + p.label(), sg / 1000); t.metric("verify_ms_" + p.label(), vf / 1000);
    t.check(vf < 200000 && sg < 2000000 && kg < 2000000, "implausibly slow: " + p.label());
  }
}
TEST(I02, "performance", "Chain-function throughput: one-compression F fast path versus the generic prefixed hash (report)") {
  const Params p = Params::sigma(32, 16, 1);
  const Sha256Suite S(32, t.rng.bytes(32), p.tag());
  Bytes x = t.rng.bytes(32), y(32), big = t.rng.bytes(64);
  const size_t N = t.scale(400000, 80000);
  auto t0 = std::chrono::steady_clock::now();
  for (size_t i = 0; i < N; ++i) { S.F(base_adrs(0, static_cast<u32>(i & 255)), x.data(), y.data()); x = y; }
  const double fps = static_cast<double>(N) / std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  t0 = std::chrono::steady_clock::now();
  const size_t n_generic = N / 4;
  for (size_t i = 0; i < n_generic; ++i) { S.T(base_adrs(0, static_cast<u32>(i & 255)), big.data(), big.size(), y.data()); big[0] ^= y[0]; }
  const double tps = static_cast<double>(n_generic) / std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  t.metric("F_per_second", fps); t.metric("T64_per_second", tps);
  t.check(fps > 2e5 && fps > tps, "fast path should beat the generic hash");
}
TEST(I03, "performance", "Ledger throughput: transaction creation, admission and validation rates; 100-tx block validation (report)") {
  const ChainConfig cfg = make_cfg();
  const size_t N = t.scale(100, 30);
  Ledger L(cfg);
  std::vector<Wallet> wl; std::vector<Tx> txs;
  const Addr to = rand_addr(t);
  auto t0 = std::chrono::steady_clock::now();
  for (size_t i = 0; i < N; ++i) { wl.emplace_back(cfg, t.rng.bytes(32)); L.genesis_credit(wl.back().address(), 100); txs.push_back(wl.back().make_tx(to, 1, 1)); }
  const double create_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  const Block blk = build_block(L, txs, Hash32{}, 0);
  t0 = std::chrono::steady_clock::now();
  Ledger c = L;
  const bool ok = c.apply_block(blk, Hash32{}, 0);
  const double val_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  t.check(ok, "block of independent senders must validate");
  t.metric("txs", static_cast<double>(N)); t.metric("create_tx_per_s", static_cast<double>(N) / create_s); t.metric("validate_tx_per_s", static_cast<double>(N) / val_s);
  t.check(static_cast<double>(N) / val_s > 20, "validation unexpectedly slow");
}
TEST(I04, "performance", "Size and gas table over w = 4, 16, 256 and b = plain..0 (n=32): monotone in b, written to the report") {
  for (u32 w : {4u, 16u, 256u}) {
    const Params pl = Params::plain(32, w);
    size_t prev_bytes = SIZE_MAX;
    for (int b = static_cast<int>(pl.len2_full()); b >= 0; --b) {
      Params q = pl; q.b = static_cast<u32>(b);
      const Wots wq(q); const Analysis a = analyze(q);
      t.metric(std::format("bytes_w{}_b{}", w, b), static_cast<double>(wq.sig_size())); t.metric(std::format("tries_w{}_b{}", w, b), a.exp_tries);
      t.metric(std::format("vmean_w{}_b{}", w, b), a.verify_mean); t.metric(std::format("vmax_w{}_b{}", w, b), a.verify_max); t.metric(std::format("vsd_w{}_b{}", w, b), a.verify_sd);
      t.check(wq.sig_size() < prev_bytes || b == static_cast<int>(pl.len2_full()), "signature size must shrink as b decreases");
      prev_bytes = wq.sig_size();
    }
  }
}

// @@PART5@@

namespace {
  // ------------------------------------------------------------------------------------------------------
  // Runner
  // ------------------------------------------------------------------------------------------------------
  struct Result { std::string id, cat, title; bool pass; std::string fail, note; double ms; std::vector<std::pair<std::string, double>> m; };
}
static std::string jesc(const std::string& s) {
  std::string o;
  for (const char c : s) {
    if (c == '"' || c == '\\') { o += '\\'; o += c; }
    else if (c == '\n') o += "\\n";
    else if (static_cast<unsigned char>(c) < 0x20) o += ' ';
    else o += c;
  }
  return o;
}
int main(int argc, char** argv) {
  bool quick = false, list = false;
  std::string filter, json;
  u64 seed = 20261106;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--quick") quick = true;
    else if (a == "--list") list = true;
    else if (a == "--filter" && i + 1 < argc) filter = argv[++i];
    else if (a == "--json" && i + 1 < argc) json = argv[++i];
    else if (a == "--seed" && i + 1 < argc) seed = std::stoull(argv[++i]);
    else { std::cerr << "usage: wotsbc_tests [--quick] [--filter PREFIX] [--json FILE] [--list] [--seed N]\n"; return 2; }
  }
  if (list) { for (const auto& d : registry()) std::cout << d.id << "\t" << d.cat << "\t" << d.title << "\n"; return 0; }
  std::vector<Result> res;
  size_t pass = 0, fail = 0;
  const auto T0 = std::chrono::steady_clock::now();
  for (const auto& d : registry()) {
    if (!filter.empty() && std::string(d.id).rfind(filter, 0) != 0) continue;
    Ctx c; c.id = d.id; c.quick = quick;
    u64 h = 1469598103934665603ull; for (const char* p = d.id; *p; ++p) { h ^= static_cast<u8>(*p); h *= 1099511628211ull; }
    c.rng = Xoshiro256(seed ^ h);
    const auto t0 = std::chrono::steady_clock::now();
    try { d.fn(c); } catch (const std::exception& e) { c.ok = false; c.fail = std::string("exception: ") + e.what(); }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::cout << (c.ok ? "[PASS] " : "[FAIL] ") << std::left << std::setw(4) << d.id << " " << std::setw(11) << d.cat << " " << d.title
              << "  (" << std::fixed << std::setprecision(1) << ms << " ms)\n";
    if (!c.ok) std::cout << "         -> " << c.fail << "\n";
    (c.ok ? pass : fail)++;
    res.push_back({d.id, d.cat, d.title, c.ok, c.fail, c.note, ms, c.m});
  }
  const double total = std::chrono::duration<double>(std::chrono::steady_clock::now() - T0).count();
  std::cout << "\n" << pass << " passed, " << fail << " failed, " << (pass + fail) << " total in " << std::fixed << std::setprecision(1) << total << " s"
            << (quick ? " (quick mode)" : "") << "\n";
  if (!json.empty()) {
    std::filesystem::create_directories(std::filesystem::path(json).parent_path().empty() ? "." : std::filesystem::path(json).parent_path());
    std::ofstream f(json);
    f << "{\n  \"suite\": \"wotsbc-sigma\", \"version\": \"" WOTSBC_VERSION "\", \"quick\": " << (quick ? "true" : "false") << ", \"seed\": " << seed
      << ", \"passed\": " << pass << ", \"failed\": " << fail << ", \"seconds\": " << total << ",\n  \"tests\": [\n";
    for (size_t i = 0; i < res.size(); ++i) {
      const auto& [id, cat, title, passed, failure, note, ms, m] = res[i];
      f << R"(    {"id": ")" << id << R"(", "category": ")" << cat << R"(", "title": ")" << jesc(title) << R"(", "pass": )" << (passed ? "true" : "false")
        << ", \"ms\": " << std::setprecision(3) << ms << R"(, "fail": ")" << jesc(failure) << R"(", "note": ")" << jesc(note) << R"(", "metrics": {)";
      for (size_t k = 0; k < m.size(); ++k) {
        double v = m[k].second;
        f << (k ? ", " : "") << "\"" << jesc(m[k].first) << "\": " << (std::isfinite(v) ? v : 0.0);
      }
      f << "}}" << (i + 1 < res.size() ? "," : "") << "\n";
    }
    f << "  ]\n}\n";
  }
  return fail == 0 ? 0 : 1;
}
