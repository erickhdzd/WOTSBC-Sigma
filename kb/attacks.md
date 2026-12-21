# WOTS+BC Sigma attack knowledge base

Each entry: `class`, `summary`, `defence` (what the design does), `tests` (IDs of the C++ battery in `src/wotsbc_tests.cpp`), `ai` (experiments of
`ai/wotsbc_ai.py`) and `refs` (names only; check the originals). Entries marked `status: limit` are *not* covered and are listed on purpose.
Ranges such as `E01-E07` are expanded by the coverage tool. This file is the corpus of the RAG module.

## ATK-01 | Forward-extension forgery on a WOTS variant without checksum
- class: forgery
- summary: with no checksum a signed digit vector m can be advanced to any componentwise larger vector m', so a signature on one message yields signatures on every message whose digits dominate it. Probability about (17/32)^len1 per random message for w=16. This is the flaw of the rejected WOTSBC pi scheme.
- defence: checksum or constant-sum encoding makes the set of valid vectors an antichain; banded checksum keeps the antichain property.
- tests: B01-B07, D10, D11
- ai: distinguish
- refs: Merkle 1989 one-time signatures; Bos-Chaum 1992; Huelsing 2013 (WOTS+)

## ATK-02 | Checksum truncation or silent wrap-around
- class: forgery
- summary: a checksum field with too few digits wraps modulo w^b and breaks the antichain property, enabling a forgery with a smaller true checksum.
- defence: checksum width derived from the band, digits recomposed and compared, out-of-range digits rejected.
- tests: B05, B08, A09
- refs: WOTS checksum analyses in XMSS RFC 8391

## ATK-03 | Band or acceptance window not enforced by the verifier
- class: forgery
- summary: in the banded variant a verifier that recomputes the checksum digits but does not check that the checksum lies in the admissible band accepts non-admissible digests and loses the encoding guarantees.
- defence: band membership is part of admissibility, checked by signer and verifier; edge cases C=clo-1 and C=clo+W tested.
- tests: B06, B14, B15
- refs: WOTS+C and constant-sum encodings (eprint 2022/778, 2023/850)

## ATK-04 | Chain pre-image inversion (one-wayness of F)
- class: forgery
- summary: the cheapest forgery against a correct encoding needs inverting one chain step, generic cost 2^(8n) classically; toy parameters show the exact 2^16 hash calls for n=2.
- defence: tweakable hash F with address and parameter tag, one compression per step.
- tests: D12, E01, E02
- refs: Huelsing 2013; Kudinov-Kiktenko-Fedorov security bound correction

## ATK-05 | Key reuse across two signatures
- class: forgery
- summary: after two signatures under one one-time key every message dominating the componentwise minimum of the two digit vectors is forgeable; per digit survival is about 0.697 for w=16.
- defence: ratchet account (key index equals nonce, commitment to the next key), wallet refuses a second different message, equivocation evidence freezes the account, stateful index store for Merkle mode.
- tests: D13, G02, G12, C10, C08
- refs: Bruinderink-Huelsing key reuse in XMSS; Fluhrer 2023 (eprint 2023/1905)

## ATK-06 | Equivocation or double spend with one one-time key
- class: protocol
- summary: a signer produces two valid signatures on different transactions with the same nonce; if both circulate the key becomes forgeable and funds can be redirected.
- defence: deterministic signing, wallet guard, ledger accepts the first valid transaction per nonce and retires the key via the ratchet, submit_equivocation freezes the account while the key is still current.
- tests: D14, G06, G08
- refs: WOTS+BC Sigma ledger design

## ATK-07 | Signature malleability through randomiser or counter
- class: malleability
- summary: if the randomiser R or the grind counter is not bound into the digest, a third party can create a different valid signature for the same message.
- defence: R and counter enter Hmsg; only the signed pair verifies; transactions are identified by the hash of the full serialisation.
- tests: D03, D04, D07, G04, G11
- refs: general malleability literature

## ATK-08 | Cross-parameter or cross-hash confusion
- class: forgery
- summary: a signature valid under one parameter set (n, w, b, hash) is accepted under another one, or keys of different sets collide in domain separation.
- defence: 8-byte parameter tag bound into the first hash block; tags are unique over the whole parameter grid.
- tests: D08, H03, C07
- refs: SPHINCS+ tweakable hash and domain separation, FIPS 205

## ATK-09 | Cross-address, multi-user and tweak confusion
- class: forgery
- summary: reusing hash inputs across chains, positions, key pairs or trees lets an attacker transplant chain elements between contexts.
- defence: every call carries a 22-byte address with layer, tree, type, key pair, chain, step; keys under different trees are unrelated.
- tests: D09, D15, E09, A08, C06
- refs: SPHINCS+ ADRS; multi-target second-preimage resistance analyses

## ATK-10 | Multi-target attack over chains and keys
- class: generic
- summary: an attacker who targets any of len*(w-1) chain positions across many keys gains a factor equal to the number of targets.
- defence: n=32 leaves a large margin; the security accounting subtracts log2 of the target count; per-key addresses avoid shared targets.
- tests: H02
- refs: Huelsing 2013; SPHINCS+ multi-target analyses

## ATK-11 | Quantum generic attacks (Grover, collision finding)
- class: generic
- summary: Grover halves the exponent of pre-image search; chain inversion costs about 2^(4n) quantum queries; n=16 is not a 128-bit quantum level.
- defence: n=32 recommended for blockchain use; estimates reported as heuristic accounting only.
- tests: H02
- refs: Grover 1996; NIST post-quantum security categories

## ATK-12 | Collisions at truncated width
- class: generic
- summary: truncating hash outputs to n bytes gives birthday collisions at 2^(4n); small-n experiments must match the Poisson expectation.
- defence: n >= 24 for authentication chains; collision counts at n=2 and n=3 validated against theory.
- tests: E08
- refs: birthday bound

## ATK-13 | Statistical weakness of the hash components
- class: statistical
- summary: bias in avalanche, byte frequency, runs, autocorrelation or min-entropy would reveal structure that cryptanalysis could use.
- defence: SHA-256 and SHAKE-256 outputs tested for strict avalanche, chi-square, NIST SP 800-22 style tests, autocorrelation and SP 800-90B min-entropy.
- tests: E01-E07, E10-E12
- ai: distinguish
- refs: NIST SP 800-22, SP 800-90B

## ATK-14 | Fault in the checksum computation
- class: fault
- summary: a single fault that makes the signer compute a smaller checksum reveals chain elements deeper than allowed; a stuck-at-zero fault reveals the checksum chain secrets and degrades the scheme to the checksum-free case (forward extension succeeds).
- defence: dual-path checksum (independent digit sum, complemented constant) throws FaultDetected on every single fault; optional verify-after-sign.
- tests: F01, F02, F04
- refs: fault attack on the WOTS checksum (eprint 2023/1572)

## ATK-15 | Fault in chain step counts or skipped hash steps
- class: fault
- summary: faulty step counts emit signature elements at wrong positions; deeper elements give the attacker extra forging power.
- defence: range check on the step counter, verify-after-sign (recompute public key) before releasing a signature.
- tests: F03
- refs: fault attacks on hash-based signatures (eprint 2023/1572 and related)

## ATK-16 | Multi-fault adversary
- class: fault
- summary: two aligned faults (c loses 2^k while the independent sum s gains 2^k) can evade a dual-path check that detects every single fault.
- defence: verify-after-sign catches all emitted wrong signatures; the limitation of the dual path alone is documented.
- tests: F05
- refs: honest limitation

## ATK-17 | Differential or correlation power analysis of seed and PRF
- class: side-channel
- summary: repeated PRF calls on the same secret with known varying inputs allow first-order CPA on the SHA-256 compression; XMSS and SPHINCS+ master seeds are exposed because they are reused for every leaf.
- defence: bounded-use key derivation tree (each secret feeds at most radix calls) and the wallet seed tree (every node used at most radix times in its lifetime); one-time keys retire after one transaction.
- tests: F06, G12
- ai: sca, profiled
- refs: Kannwischer et al., DPA of XMSS and SPHINCS (eprint 2018/673)

## ATK-18 | Profiled and deep-learning side-channel attacks
- class: side-channel
- summary: templates, MLP, CNN and transformer models learn an unknown leakage function from a clone device and can beat Hamming-weight CPA with fewer traces.
- defence: trace cap per secret, noise and masking are required in hardware; the simulation reports the remaining enumeration effort, not immunity.
- tests: F06
- ai: profiled
- refs: ASCAD (Prouff et al. 2018); deep learning SCA surveys

## ATK-19 | Timing side channels
- class: side-channel
- summary: secret-dependent branches, table indices or variable-time comparisons leak through execution time.
- defence: no secret-dependent branch or index (checked with valgrind ctgrind), constant-time comparison, chain step counts depend only on public data; dudect-style test.
- tests: A10, F07, F08, F09
- refs: dudect (Reparaz et al. 2017); ctgrind (Langley)

## ATK-20 | Cache attacks on table lookups
- class: side-channel
- summary: secret-indexed S-box or lookup tables leak through cache state.
- defence: SHA-256 compression uses no secret-indexed tables; the ctgrind run would flag secret-dependent memory indices.
- tests: F09
- refs: cache-timing literature

## ATK-21 | Memory remanence and key leakage in memory
- class: implementation
- summary: secrets left in freed memory or copied buffers can be recovered after use.
- defence: secure_wipe with volatile writes, SecretKey destructor wipes seeds, temporary chain secrets wiped.
- tests: A11, F10
- refs: cold-boot and memory-disclosure literature

## ATK-22 | Weak randomness for seeds and randomiser
- class: implementation
- summary: biased or repeating seeds break one-time signatures; a biased randomiser lowers grind diversity.
- defence: OS entropy (getrandom, BCryptGenRandom), deterministic hedged signing derived with PRFmsg, sanity tests for repeats and bit balance.
- tests: A12, C02, C05
- refs: NIST SP 800-90A/B

## ATK-23 | Transaction replay on the same chain
- class: protocol
- summary: rebroadcasting an old valid transaction.
- defence: nonce equals key index; the ratchet retires the key after use; replays fail with bad-nonce.
- tests: G02
- refs: general blockchain replay literature

## ATK-24 | Cross-chain replay
- class: protocol
- summary: a transaction valid on one chain is replayed on a fork or sibling chain.
- defence: chain id inside the signed message; rewriting the id breaks the signature.
- tests: G03
- refs: EIP-155 style replay protection

## ATK-25 | Transaction tampering and malleability
- class: protocol
- summary: modifying amount, recipient, fee, nonce, next-key commitment or signature bytes.
- defence: all body fields signed, commitment binding, strict length and magic in the wire format, mutation fuzz.
- tests: G04, G11, D01, D02
- refs: general

## ATK-26 | Key substitution and rogue keys
- class: protocol
- summary: an attacker presents their own valid key and signature for the victim account.
- defence: address is a commitment to the current one-time key, checked before signature verification.
- tests: G05, D06
- refs: general

## ATK-27 | Byzantine proposer and invalid block
- class: protocol
- summary: a proposer includes invalid transactions, wrong roots, wrong parent or height.
- defence: every node re-executes the block on a copy; acceptance is all-or-nothing.
- tests: G07, G09, G08
- refs: general consensus validation

## ATK-28 | Merkle root second-preimage and odd-node duplication
- class: protocol
- summary: duplicating the last odd node, or confusing leaves with inner nodes, lets two different transaction lists share a root (Bitcoin CVE-2012-2459 style).
- defence: leaf count bound into the root, unpaired nodes promoted unchanged, canonical filler in proofs.
- tests: G10, C09
- refs: Bitcoin CVE-2012-2459

## ATK-29 | Denial of service through expensive verification
- class: availability
- summary: flooding the mempool with garbage signatures that cost a full verification each.
- defence: signature-free precheck (chain id, account, nonce, commitment, balance) rejects most garbage at about one hash cost.
- tests: G14, D05
- refs: general

## ATK-30 | Verification cost jitter and gas griefing
- class: availability
- summary: variable verification cost makes gas estimation and worst-case provisioning hard; an adversary picks the expensive messages.
- defence: banded b=1 gives exactly constant verification cost (487 hash calls for n=32, w=16) against 45 to 990 for plain WOTS+.
- tests: B12, B11, C12, F07, G14, H05, H01
- refs: WOTS+BC Sigma constant-cost property

## ATK-31 | Malformed input and parser bugs
- class: implementation
- summary: truncated, extended or garbage encodings crash or confuse parsers.
- defence: strict length and magic checks, std::expected error paths, random garbage and bit-flip fuzz; sanitizer builds clean.
- tests: C03, C04, D05, G11, D01
- refs: general

## ATK-32 | Machine-learning distinguishers on the hash
- class: statistical
- summary: neural or boosted classifiers try to separate round-reduced SHA-256 outputs from random, find differential biases or predict input bits.
- defence: positive controls at few rounds prove the harness has power; the full 64-round null is reported with confidence intervals; this is negative evidence only.
- tests: E01-E07
- ai: distinguish
- refs: Gohr 2019 neural differential distinguishers

## ATK-33 | State loss and index reuse in stateful mode
- class: implementation
- summary: crashing or restoring a backup can reuse a Merkle leaf index.
- defence: index reserved and persisted (fsync plus atomic rename) before signing; skipped indices are never reused.
- tests: C10, C08
- refs: XMSS RFC 8391 state management

## ATK-34 | Seed tree exhaustion or reuse
- class: implementation
- summary: deriving more keys than the tree capacity wraps around or reuses internal secrets.
- defence: capacity check throws; every internal node used at most radix times.
- tests: G12, F06
- refs: WOTS+BC Sigma wallet design

## ATK-35 | Compiler, undefined behaviour and portability bugs
- class: implementation
- summary: UB, signed overflow or platform differences change results.
- defence: known-answer tests against independent implementations, ASan and UBSan runs of the entire battery, valgrind.
- tests: A01-A07
- refs: general

## ATK-36 | Invasive and microarchitectural attacks (laser, EM probing, Rowhammer, speculative execution)
- class: limit
- status: limit
- summary: physical fault injection with precision beyond the single and double fault models, electromagnetic probing and microarchitectural leakage are outside this software-level evaluation.
- defence: none claimed; hardware countermeasures and certification are required for such threat models.
- tests: none
- refs: honest limitation

## ATK-37 | Balance accounting errors (overflow, underflow, zero or self transfer, unknown sender)
- class: protocol
- summary: integer overflow of amount plus fee, spending more than the balance, sending from an unknown account or creating supply from nothing corrupts the ledger even when every signature is valid.
- defence: checked arithmetic in wallet and ledger, strict precheck, supply-conservation invariant asserted after every randomised round.
- tests: G01, G13, G08
- refs: classic integer-overflow incidents in token contracts
