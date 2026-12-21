// wotsbc_cli.cpp - command line front end for WOTS+BC Sigma (keygen / sign / verify / bench / compare / trace / ledger-sim / fault-demo).
// Output is JSON or plain text on stdout so the Python side (ai/wotsbc_ai.py) can consume it without any binding layer.
#define WOTSBC_FAULT_INJECTION 1
#include "wotsbc.hpp"
#include <iomanip>
#include <iostream>
#ifdef WOTSBC_OPENSSL
#include <openssl/evp.h>
#endif

using namespace wotsbc;

namespace {

Bytes os_rand(const size_t n) { Bytes b(n); os_random(b.data(), n); return b; }
struct Args {
  std::string cmd;
  std::map<std::string, std::string> kv;
  [[nodiscard]] std::string get(const std::string& k, const std::string& d = "") const {const auto it = kv.find(k); return it == kv.end() ? d : it->second; }
  [[nodiscard]] u64 num(const std::string& k, const u64 d) const {const auto it = kv.find(k); return it == kv.end() ? d : std::stoull(it->second); }
};
Args parse(const int argc, char** argv) {
  Args a;
  if (argc >= 2) a.cmd = argv[1];
  for (int i = 2; i < argc; ++i) {
    std::string k = argv[i];
    if (k.rfind("--", 0) != 0) throw std::runtime_error("unexpected argument: " + k);
    k = k.substr(2);
    if (i + 1 < argc && std::string(argv[i + 1]).rfind("--", 0) != 0) a.kv[k] = argv[++i]; else a.kv[k] = "1";
  }
  return a;
}
Params params_of(const Args& a) {
  const u32 n = static_cast<u32>(a.num("n", 32)), w = static_cast<u32>(a.num("w", 16));
  const HashKind h = a.get("hash", "sha256") == "shake" ? HashKind::Shake256 : HashKind::Sha256;
  Params p = Params::plain(n, w, h);
  if (a.kv.contains("b")) p.b = static_cast<u32>(a.num("b", 1));
  if (a.kv.contains("plain")) p.b = p.len2_full();
  if (!a.kv.contains("b") && !a.kv.contains("plain")) p.b = 1;
  p.hardened = a.num("hardened", 1) != 0;
  p.vas = a.num("vas", 0) != 0;
  p.tree_kdf = a.num("tree-kdf", 1) != 0;
  p.validate();
  return p;
}
Bytes seed_of(const Args& a, const size_t n) {
  if (a.kv.contains("seed")) { Bytes s = from_hex(a.get("seed")); if (s.size() != 3 * n) throw std::runtime_error("--seed must be 3n bytes of hex"); return s; }
  return os_rand(3 * n);
}
Bytes message_of(const Args& a) {
  if (a.kv.contains("msg-hex")) return from_hex(a.get("msg-hex"));
  const auto text = a.get("msg", "hello");
  return Bytes(text.begin(), text.end());
}
std::string jstr(const std::string& s) { return "\"" + s + "\""; }
double now_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
struct Timing { double median, p95, p99; std::vector<double> samples; };
template <class Fn> Timing measure_ms(const int reps, Fn fn) {
  if (reps < 1) throw std::invalid_argument("reps must be positive");
  std::vector<double> v;
  v.reserve(static_cast<size_t>(reps));
  for (int i = 0; i < reps; ++i) { const double t0 = now_ms(); fn(); v.push_back(now_ms() - t0); }
  auto sorted = v;
  std::ranges::sort(sorted);
  const auto quantile = [&](const double q) { return sorted[static_cast<size_t>(std::ceil(q * static_cast<double>(sorted.size()))) - 1]; };
  return {.median = quantile(0.5), .p95 = quantile(0.95), .p99 = quantile(0.99), .samples = std::move(v)};
}
void emit_samples(const char* name, const Timing& timing) {
    std::cout << ", \"" << name << "\": [" << std::setprecision(9);
    bool first_sample = true;
    for (const double value : timing.samples) { std::cout << (first_sample ? "" : ",") << value; first_sample = false; }
    std::cout << "]";
}
std::string label(const Params& p) { return p.label(); }

int cmd_selftest() {
  int bad = 0;
  for (u32 n : {16u, 24u, 32u})
    for (u32 w : {4u, 16u, 256u})
      for (HashKind h : {HashKind::Sha256, HashKind::Shake256}) {
        Params pl = Params::plain(n, w, h);
        for (u32 b = 0; b <= pl.len2_full(); ++b) {
          Params p = pl; p.b = b;
          Wots wt(p);
          auto [sk, pk] = wt.keygen(os_rand(3 * n), Adrs{});
          const Bytes msg = os_rand(37);
          const auto sig = wt.sign(sk, pk, msg, Adrs{});
          const bool ok = wt.verify(sig, pk, msg, Adrs{}) && !wt.verify(sig, pk, os_rand(37), Adrs{});
          const auto ser = wt.serialize(sig);
          const auto back = wt.parse(ser);
          if (const bool ok2 = back && wt.verify(*back, pk, msg, Adrs{}) && ser.size() == wt.sig_size(); !ok || !ok2) { ++bad; std::cout << "FAIL " << p.label() << "\n"; }
        }
      }
  std::cout << (bad == 0 ? "selftest OK" : "selftest FAILED") << "\n";
  return bad == 0 ? 0 : 1;
}

int cmd_keygen(const Args& a) {
  const Params p = params_of(a);
  const Wots w(p);
  const Bytes seed = seed_of(a, p.n);
  const auto [sk, pk] = w.keygen(seed, Adrs{});
  std::cout << "{\"params\": " << jstr(label(p)) << ", \"seed\": " << jstr(to_hex(seed)) << ", \"pk_seed\": " << jstr(to_hex(pk.pk_seed))
            << ", \"root\": " << jstr(to_hex(pk.root)) << "}\n";
  return 0;
}
int cmd_sign(const Args& a) {
  const Params p = params_of(a);
  const Wots w(p);
  const Bytes seed = seed_of(a, p.n);
  const auto [sk, pk] = w.keygen(seed, Adrs{});
  const Bytes msg = message_of(a);
  const auto sig = w.sign(sk, pk, msg, Adrs{});
  std::cout << "{\"params\": " << jstr(label(p)) << ", \"pk_seed\": " << jstr(to_hex(pk.pk_seed)) << ", \"root\": " << jstr(to_hex(pk.root))
            << ", \"ctr\": " << sig.ctr << ", \"bytes\": " << w.sig_size() << ", \"signature\": " << jstr(to_hex(w.serialize(sig))) << "}\n";
  return 0;
}
int cmd_verify(const Args& a) {
  const Params p = params_of(a);
  Wots w(p);
  const PublicKey pk{from_hex(a.get("pk-seed")), from_hex(a.get("root"))};
  const Bytes msg = message_of(a);
  const auto sig = w.parse(from_hex(a.get("sig")));
  if (!sig) { std::cout << R"({"valid": false, "error": )" << jstr(sig.error()) << "}\n"; return 1; }
  const bool ok = w.verify(*sig, pk, msg, Adrs{});
  std::cout << "{\"valid\": " << (ok ? "true" : "false") << "}\n";
  return ok ? 0 : 1;
}

// compare: analytic table (sizes, grind cost, verification cost distribution) for plain vs banded vs constant-sum.
int cmd_compare(const Args& a) {
  const u32 n = static_cast<u32>(a.num("n", 32));
  std::cout << "{\"n\": " << n << ", \"rows\": [\n";
  bool first = true;
  for (const u32 w : {4u, 16u, 256u}) {
    const Params pl = Params::plain(n, w);
    for (int b = static_cast<int>(pl.len2_full()); b >= 0; --b) {
      Params p = pl; p.b = static_cast<u32>(b);
      const Analysis an = analyze(p);
      const SecEstimate se = estimate_security(p);
      std::cout << (first ? "" : ",\n") << "  {\"w\": " << w << ", \"b\": " << b << ", \"kind\": " << jstr(b == static_cast<int>(pl.len2_full()) ? "plain" : (b == 0 ? "constant-sum" : "banded"))
                << ", \"len\": " << p.len() << ", \"sig_bytes\": " << an.sig_bytes << ", \"grind_tries\": " << std::fixed << std::setprecision(3) << an.exp_tries
                << ", \"verify_mean\": " << an.verify_mean << ", \"verify_sd\": " << an.verify_sd << ", \"verify_min\": " << an.verify_min << ", \"verify_max\": " << an.verify_max
                << ", \"sign_mean\": " << an.sign_mean << ", \"sign_sd\": " << an.sign_sd << ", \"classical_bits\": " << se.classical << ", \"quantum_bits\": " << se.quantum << "}";
      first = false;
    }
  }
  std::cout << "\n], \"merkle_h10_bytes\": {";
  first = true;
  for (const u32 b : {Params::plain(n, 16).len2_full(), 2u, 1u, 0u}) {
    Params p = Params::plain(n, 16); p.b = b;
    std::cout << (first ? "" : ", ") << jstr("b" + std::to_string(b)) << ": " << (4 + Wots(p).sig_size() + 10 * n);
    first = false;
  }
  std::cout << "}}\n";
  return 0;
}

// hypercube: single-layer top-of-hypercube encoding (TSL) against plain / banded / constant-sum, same n and w.
int cmd_hypercube(const Args& a) {
  const u32 n = static_cast<u32>(a.num("n", 32));
  std::cout << "{\"n\": " << n << ", \"rows\": [\n";
  bool first = true;
  const auto emit = [&](const std::string& kind, const u32 w, const u32 len, const size_t bytes, const double tries, const double vmean, const double vmax, const double smean) {
    std::cout << (first ? "" : ",\n") << "  {\"kind\": " << jstr(kind) << ", \"w\": " << w << ", \"len\": " << len << ", \"sig_bytes\": " << bytes
              << ", \"grind_tries\": " << std::fixed << std::setprecision(2) << tries << ", \"verify_mean\": " << vmean << ", \"verify_max\": " << vmax << ", \"sign_mean\": " << smean << "}";
    first = false;
  };
  for (const u32 w : {4u, 16u, 256u}) {
    const Params pl = Params::plain(n, w);
    for (const u32 b : {pl.len2_full(), 1u, 0u}) {
      Params p = pl; p.b = b;
      const Analysis an = analyze(p);
      emit(b == pl.len2_full() ? "plain" : (b == 1 ? "banded b=1" : "constant-sum b=0"), w, p.len(), an.sig_bytes, an.exp_tries, an.verify_mean, an.verify_max, an.sign_mean);
    }
    const auto layer_reachable = [&](const u32 v_try) {  // do the lower layers reach 2^(8n) inside the lower half of the pmf?
      try { return TopLayerEncoder(w, v_try, n).layer() <= static_cast<u64>(v_try) * (w - 1); } catch (const ContractError&) { return false; }
    };
    u32 v = 8;
    while (!layer_reachable(v)) ++v;
    for (u32 k = 0; k < 6; ++k, v += (w == 256 ? 2 : (w == 16 ? 3 : 4))) {
      const TopLayerEncoder e(w, v, n);
      emit("top-layer v=" + std::to_string(v), w, v, n + static_cast<size_t>(v) * n, 1.0, static_cast<double>(e.layer()), static_cast<double>(e.layer()), static_cast<double>(e.sign_steps()));
    }
  }
  std::cout << "\n]}\n";
  return 0;
}

int cmd_bench(const Args& a) {
  const u64 requested = a.num("reps", 15);
  if (requested == 0 || requested > static_cast<u64>(std::numeric_limits<int>::max())) throw std::invalid_argument("invalid reps");
  const int reps = static_cast<int>(requested);
  const u64 order_seed = a.num("order-seed", 42);
  std::cout << "{\"reps\": " << reps << ", \"order_seed\": " << order_seed << ", \"rows\": [\n";
  bool first = true;
  std::vector<Params> ps;
  for (const u32 w : {16u, 256u}) {
    const Params pl = Params::plain(32, w);
    for (int b = static_cast<int>(pl.len2_full()); b >= 0; --b) { Params p = pl; p.b = static_cast<u32>(b); ps.push_back(p); }
  }
  ps.push_back(Params::sigma(32, 16, 1, HashKind::Shake256));
  Xoshiro256 order(order_seed);
  for (size_t j = ps.size(); j > 1; --j) std::swap(ps[j - 1], ps[static_cast<size_t>(order.below(j))]);
  for (const Params& p : ps) {
    Wots w(p);
    std::vector<Bytes> messages, randomizers, seeds;
    for (int i = 0; i < reps; ++i) { seeds.push_back(os_rand(3 * p.n)); messages.push_back(os_rand(64)); randomizers.push_back(os_rand(p.n)); }
    std::vector<KeyPair> keys(static_cast<size_t>(reps));
    size_t k = 0;
    const Timing kg = measure_ms(reps, [&] { keys[k] = w.keygen(seeds[k], tx_adrs(k)); ++k; });
    std::vector<WotsSig> signatures(static_cast<size_t>(reps));
    size_t i = 0;
    const Timing sg = measure_ms(reps, [&] { signatures[i] = w.sign(keys[i].sk, keys[i].pk, messages[i], tx_adrs(i), randomizers[i]); ++i; });
    bool ok = true;
    i = 0;
    const Timing vf = measure_ms(reps, [&] { const bool valid = w.verify(signatures[i], keys[i].pk, messages[i], tx_adrs(i)); ok = valid && ok; ++i; });
    std::cout << (first ? "" : ",\n") << "  {\"params\": " << jstr(label(p)) << ", \"w\": " << p.w << ", \"b\": " << p.b << ", \"hash\": " << jstr(p.hash == HashKind::Sha256 ? "sha256" : "shake256")
              << ", \"sig_bytes\": " << w.sig_size() << ", \"keygen_ms\": " << std::fixed << std::setprecision(4) << kg.median << ", \"sign_ms\": " << sg.median << ", \"verify_ms\": " << vf.median
              << ", \"verify_p95_ms\": " << vf.p95 << ", \"verify_p99_ms\": " << vf.p99
              << ", \"ok\": " << (ok ? "true" : "false");
    if (a.num("raw", 0) != 0) {
      emit_samples("keygen_samples_ms", kg);
      emit_samples("sign_samples_ms", sg);
      emit_samples("verify_samples_ms", vf);
    }
    std::cout << "}";
    first = false;
  }
  std::cout << "\n]}\n";
  return 0;
}

#ifdef WOTSBC_OPENSSL
int cmd_external(const Args& a) {
  const auto requested = a.num("reps", 100);
  if (requested == 0 || requested > 10000) throw std::invalid_argument("invalid reps");
  const int reps = static_cast<int>(requested);
  using Key = std::unique_ptr<EVP_PKEY, decltype(&EVP_PKEY_free)>;
  using Context = std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)>;
  const auto require = [](const bool ok) { if (!ok) throw std::runtime_error("OpenSSL operation failed"); };
  std::vector<std::string> algorithms{"ED25519", "ML-DSA-44", "ML-DSA-87", "SLH-DSA-SHA2-128f", "SLH-DSA-SHA2-256f"};
  Xoshiro256 order(a.num("order-seed", 42));
  for (size_t j = algorithms.size(); j > 1; --j) std::swap(algorithms[j-1], algorithms[static_cast<size_t>(order.below(j))]);
  std::cout << "{\"reps\":" << reps << ",\"order_seed\":" << a.num("order-seed",42) << ",\"openssl\":" << jstr(OpenSSL_version(OPENSSL_VERSION)) << ",\"rows\":[";
  bool first = true;
  for (const auto& name : algorithms) {
    Key warm(EVP_PKEY_Q_keygen(nullptr, nullptr, name.c_str()), EVP_PKEY_free);
    require(warm != nullptr);
    std::vector<Key> keys;
    std::vector<Bytes> messages, signatures(static_cast<size_t>(reps));
    keys.reserve(static_cast<size_t>(reps));
    for (int j = 0; j < reps; ++j) messages.push_back(os_rand(64));
    const auto kg = measure_ms(reps, [&] { keys.emplace_back(EVP_PKEY_Q_keygen(nullptr, nullptr, name.c_str()), EVP_PKEY_free); require(keys.back() != nullptr); });
    size_t i = 0;
    const auto sg = measure_ms(reps, [&] {
      Context ctx(EVP_MD_CTX_new(), EVP_MD_CTX_free);
      require(ctx && EVP_DigestSignInit(ctx.get(), nullptr, nullptr, nullptr, keys[i].get()) == 1);
      size_t len = static_cast<size_t>(EVP_PKEY_get_size(keys[i].get()));
      signatures[i].resize(len);
      require(EVP_DigestSign(ctx.get(), signatures[i].data(), &len, messages[i].data(), messages[i].size()) == 1);
      signatures[i++].resize(len);
    });
    i = 0;
    const auto verify = [&](const Bytes& msg, const size_t j) {
      Context ctx(EVP_MD_CTX_new(), EVP_MD_CTX_free);
      require(ctx && EVP_DigestVerifyInit(ctx.get(), nullptr, nullptr, nullptr, keys[j].get()) == 1);
      return EVP_DigestVerify(ctx.get(), signatures[j].data(), signatures[j].size(), msg.data(), msg.size());
    };
    const auto vf = measure_ms(reps, [&] { require(verify(messages[i], i) == 1); ++i; });
    for (size_t j = 0; j < messages.size(); ++j) { messages[j][0] ^= 1; require(verify(messages[j], j) == 0); require(signatures[j].size() == signatures.front().size()); }
    std::cout << (first ? "" : ",") << "{\"algorithm\":" << jstr(name) << ",\"sig_bytes\":" << signatures.front().size() << ",\"ok\":true";
    emit_samples("keygen_samples_ms", kg); emit_samples("sign_samples_ms", sg); emit_samples("verify_samples_ms", vf);
    std::cout << "}"; first = false;
  }
  std::cout << "]}\n";
  return 0;
}
#endif

// trace: SHA-256 compression traces of the real PRF block layout, for validating the Python side-channel simulator.
//   block = ADRS(22) || secret(32) || 0x80 || 0.. || bitlen(64+22+32 = 118 bytes)   (second block after the cached pk_seed block)
int cmd_trace(const Args& a) {
  const Params p = Params::sigma(32, 16, 1);
  const Bytes pk_seed = from_hex(a.get("pk-seed", std::string(64, '0')));
  const Bytes sk = from_hex(a.get("secret", std::string(64, '1')));
  const u64 count = a.num("count", 4);
  Bytes block0(64, 0);
  std::ranges::copy(pk_seed, block0.begin() + 1);
  const auto tg = p.tag();
  std::copy_n(tg.begin(), 8, block0.begin() + 33);
  Sha256::State st = Sha256::kIV;
  Sha256::compress(st, block0.data(), 64);
  std::cout << "{\"midstate\": [";
  for (int i = 0; i < 8; ++i) std::cout << (i ? ", " : "") << st[i];
  std::cout << "], \"traces\": [\n";
  for (u64 k = 0; k < count; ++k) {
    Adrs ad; ad.type = AdrsType::WotsPrf; ad.a = 0; ad.b = static_cast<u32>(k); ad.c = 0;
    Bytes blk(64, 0);
    const auto ab = ad.bytes();
    std::ranges::copy(ab, blk.begin());
    std::ranges::copy(sk, blk.begin() + 22);
    blk[54] = 0x80;
    store_be64(&blk[56], (64 + 22 + 32) * 8);
    Sha256::State s2 = st;
    u32 ae[2 * 64 + 2];
    Sha256::compress_trace(s2, blk.data(), ae, 64);
    Bytes prf(32);
    Sha256Suite(32, pk_seed, p.tag()).PRF(ad, sk.data(), prf.data());  // the real library output, to validate the simulator against
    std::cout << (k ? ",\n" : "") << "  {\"adrs_b\": " << k << ", \"prf\": " << jstr(to_hex(prf)) << ", \"block\": " << jstr(to_hex(blk)) << ", \"ae\": [";
    for (int i = 0; i < 128; ++i) std::cout << (i ? ", " : "") << ae[i];
    std::cout << "], \"digest\": [";
    for (int i = 0; i < 8; ++i) std::cout << (i ? ", " : "") << s2[i];
    std::cout << "]}";
  }
  std::cout << "\n]}\n";
  return 0;
}

// ledger-sim: K nodes, W wallets, R rounds of random transfers; prints throughput and invariants.
int cmd_ledger(const Args& a) {
  ChainConfig cfg; cfg.chain_id = 7; cfg.params = params_of(a);
  const u64 nodes = a.num("nodes", 4), wallets = a.num("wallets", 8), rounds = a.num("rounds", 20);
  const u64 invalid = a.num("invalid-percent", 0), seed = a.num("seed", 1);
  if (nodes < 1 || nodes > 128 || wallets < 2 || wallets > cfg.max_block_txs ||
      rounds < 1 || rounds > 1000 || invalid > 50) throw std::invalid_argument("invalid ledger workload");
  const auto K = static_cast<u32>(nodes), W = static_cast<u32>(wallets);
  Network net(cfg, K);
  std::vector<Wallet> wal; std::vector<Addr> addr;
  for (u32 i = 0; i < W; ++i) { wal.emplace_back(cfg, os_rand(cfg.params.n)); addr.push_back(wal.back().address()); net.genesis(addr.back(), 100000); }
  Xoshiro256 rng(seed);
  u64 txs = 0, offered_bad = 0, admitted_bad = 0, bytes = 0, blocks = 0;
  Network::StepStats stats;
  LedgerVerifyMetrics metrics;
  const bool instrument = a.num("instrument", 0) != 0;
  double sign_ms = 0, admission_ms = 0, serialize_ms = 0, step_ms = 0, confirm_ms = 0;
  const double t0 = now_ms();
  const Timing timing = measure_ms(static_cast<int>(rounds), [&] {
    for (u32 i = 0; i < W; ++i) {
      const u32 j = (i + 1 + static_cast<u32>(rng.below(W - 1))) % W;
      double phase = instrument ? now_ms() : 0;
      const Tx tx = wal[i].make_tx(addr[j], 1 + rng.below(50), 1);
      if (instrument) sign_ms += now_ms() - phase;
      phase = instrument ? now_ms() : 0;
      // Invalid copies precede the valid original, with the same fee and admissible body.
      const u64 target = (txs + i + 1) * invalid / (100 - invalid);
      while (offered_bad < target) {
        Tx bad = tx;
        bad.sig.chains.front() ^= 1;
        admitted_bad += net.submit(bad);
        ++offered_bad;
      }
      if (net.submit(tx) != K) throw std::runtime_error("valid admission failed");
      if (instrument) admission_ms += now_ms() - phase;
      phase = instrument ? now_ms() : 0;
      bytes += serialize_tx(net.node(0).ledger.wots(), tx).size();
      if (instrument) serialize_ms += now_ms() - phase;
    }
    double phase = instrument ? now_ms() : 0;
    if (instrument) g_ledger_verify = &metrics;
    const auto blk = net.step(&stats);
    g_ledger_verify = nullptr;
    if (instrument) step_ms += now_ms() - phase;
    if (!blk || blk->txs.size() != W) throw std::runtime_error("unexpected block contents");
    ++blocks; txs += blk->txs.size();
    phase = instrument ? now_ms() : 0;
    for (u32 i = 0; i < W; ++i) wal[i].confirm(*net.node(0).ledger.find(addr[i]));
    if (instrument) confirm_ms += now_ms() - phase;
  });
  const double sec = (now_ms() - t0) / 1000.0;
  const Ledger& L = net.node(0).ledger;
  const bool consistent = net.consistent(), conserved = L.total_supply() == L.genesis_supply();
  std::cout << "{\"params\": " << jstr(label(cfg.params)) << ", \"nodes\": " << K << ", \"wallets\": " << W << ", \"blocks\": " << blocks << ", \"txs\": " << txs
            << ", \"seed\": " << seed << ", \"invalid_percent\": " << invalid << ", \"invalid_offered\": " << offered_bad
            << ", \"invalid_admissions\": " << admitted_bad << ", \"bad_signature_rejections\": " << stats.bad_signatures
            << ", \"other_rejections\": " << stats.other_rejections << ", \"valid_payload_bytes\": " << bytes
            << ", \"seconds\": " << std::fixed << std::setprecision(6) << sec << ", \"tx_per_s_end_to_end\": " << static_cast<double>(txs) / sec
            << ", \"round_p50_ms\": " << timing.median << ", \"round_p95_ms\": " << timing.p95 << ", \"round_p99_ms\": " << timing.p99
            << ", \"consistent\": " << (consistent ? "true" : "false") << ", \"supply_conserved\": " << (conserved ? "true" : "false");
  std::cout << ", \"instrumented\": " << (instrument ? "true" : "false")
            << ", \"sign_ms\": " << sign_ms << ", \"admission_ms\": " << admission_ms
            << ", \"serialize_ms\": " << serialize_ms << ", \"step_ms\": " << step_ms
            << ", \"confirm_ms\": " << confirm_ms << ", \"verify_ms\": " << metrics.ms
            << ", \"verify_calls\": " << metrics.calls << ", \"verify_chain_steps\": " << metrics.chain_steps;
  emit_samples("round_samples_ms", timing);
  std::cout << "}\n";
  return consistent && conserved && stats.bad_signatures == offered_bad && admitted_bad == offered_bad * K ? 0 : 1;
}

// fault-demo: one stuck-at-zero fault on the checksum of an unprotected signer vs the hardened signer.
int cmd_fault() {
  constexpr struct { const char* name; bool hardened, vas; } cfgs[] = {{.name = "unprotected", .hardened = false, .vas = false}, {"dual-path", true, false}, {.name = "verify-after-sign", .hardened = false, .vas = true}, {.name = "both", .hardened = true, .vas = true}};
  std::cout << "{\"rows\": [\n";
  bool first = true;
  for (const auto&[name, hardened, vas] : cfgs) {
    Params p = Params::plain(32, 16); p.hardened = hardened; p.vas = vas;
    Wots w(p);
    auto [sk, pk] = w.keygen(os_rand(96), Adrs{});
    g_fault = FaultPlan{.point = FP_FINAL, .occurrence = 0, .kind = 1, .bit = 0, .seen = 0, .fired = false};
    std::string outcome;
    try {
      const auto msg = os_rand(32);
      const auto sig = w.sign(sk, pk, msg, Adrs{});
      outcome = "signature emitted (invalid: " + std::string(w.verify(sig, pk, msg, Adrs{}) ? "accepted?!" : "does not verify") + ")";
    } catch (const FaultDetected& e) { outcome = std::string("refused: ") + e.what(); }
    g_fault = FaultPlan{};
    std::cout << (first ? "" : ",\n") << "  {\"config\": " << jstr(name) << ", \"outcome\": " << jstr(outcome) << "}";
    first = false;
  }
  std::cout << "\n]}\n";
  return 0;
}

void usage() {
  std::cerr << "wotsbc_cli <selftest|keygen|sign|verify|compare|bench|external-bench|trace|ledger-sim|fault-demo> [--n 32 --w 16 --b 1|--plain --hash sha256|shake --seed HEX --msg TEXT]\n";
}

}  // namespace

int main(const int argc, char** argv) {
  try {
    const Args a = parse(argc, argv);
    if (a.cmd == "selftest") return cmd_selftest();
    if (a.cmd == "keygen") return cmd_keygen(a);
    if (a.cmd == "sign") return cmd_sign(a);
    if (a.cmd == "verify") return cmd_verify(a);
    if (a.cmd == "compare") return cmd_compare(a);
    if (a.cmd == "hypercube") return cmd_hypercube(a);
    if (a.cmd == "bench") return cmd_bench(a);
#ifdef WOTSBC_OPENSSL
    if (a.cmd == "external-bench") return cmd_external(a);
#endif
    if (a.cmd == "trace") return cmd_trace(a);
    if (a.cmd == "ledger-sim") return cmd_ledger(a);
    if (a.cmd == "fault-demo") return cmd_fault();
    usage();
    return 2;
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << "\n";
    return 2;
  }
}