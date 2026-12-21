# WOTS+BC Sigma (WOTS+Blockchain Sigma)

Research artifact accompanying the study of resource-aware hash-based transaction authentication for blockchain. The prototype evaluates a banded Winternitz checksum, bounded verification work, wallet state management and synthetic adversarial leakage. It is not production software or a certified cryptographic primitive.

## Reviewer entry points

- `TECHNICAL_SPECIFICATION.docx`: encoding, state model, conditional and ideal-oracle security arguments, finite-domain reference encoders and scope.
- `SUPPLEMENTARY_EVALUATION.docx`: benchmark evidence, ledger simulation, synthetic profiling, statistical contrasts and limitations.
- `REPRODUCIBILITY.md`: build, analysis and replication instructions.
- `CAMPAIGN_PROTOCOL.md`, `FINAL_CONTROLS_PROTOCOL.md` and `LEAKAGE_CONTROLS_PROTOCOL.md`: immutable protocol inputs required by the campaign runners; not additional narrative manuals.

The full repository contains `include/wotsbc.hpp`, `src/wotsbc_cli.cpp`, `src/wotsbc_tests.cpp`, `ai/`, `tools/`, `reports/`, `kat/` and `kb/`. The latter contains the RAG corpus `attacks.md`, which is a runtime input rather than redundant documentation. This release includes the complete source and stored evidence.

## Main findings and scope

For n=32, w=16, b=1, the local signature occupies 2116 bytes and requires 487 verification chain steps, versus 2176 bytes and variable chain work for the local full-checksum baseline. Timing improvements are workload-dependent; the contemporary w256/b1 p99 result is adverse in aggregate. The 540-job ledger campaign is an in-process simulation. Its five-block primary contrasts are descriptive. Historical binary-output experiments favor shift-aware statistical templates; augmentation improves Transformer robustness. The subsequent categorical-output controls materially improve recovery and show that the historical ranking does not generalize to CE256. Native reduced-checksum tags lie within the alternative-tag range; this is not evidence of intrinsic checksum vulnerability.

The security argument is classical and idealized, not a concrete-hash or QROM proof. No physical leakage, production wallet durability, deployed consensus or security-equivalent competitor performance is established.

## Naming and evidence

Historical wire/domain bytes, source hashes and raw evidence remain unchanged. DSAW-pi identifies a separate historical construction. Do not rewrite provenance to match renamed sources. Retired narrative documents and superseded scripts are excluded from this reviewer release and retained in the private V5 archive. The exact seven historical campaign inputs are in `reports/historical/campaign20_sources.zip`; the audit checks those bytes against the original provenance.

Additional leakage diagnostics are specified in `LEAKAGE_CONTROLS_PROTOCOL.md` and executed as described in `REPRODUCIBILITY.md`. The full results are included; earlier evidence is unchanged.

## Completed leakage controls

The full seeds 200–219 are archived in `reports/leakage_controls/`. Run `python tools/analyze_leakage_controls.py` to reproduce five fixed contrasts and verify source provenance without retraining. The positive control passed; CE256 improved all three architectures in aligned evaluation. Domain-tag sensitivity is specific to the synthetic generator. See the supplementary evaluation for results.


## Cross-campaign interpretation (V5)

The aligned b1 template success of 50.0% in Table 16c and 59.6% in Table 16i is not a matched cross-campaign contrast. The former uses 30,000 profiles sampled from addresses 0–66 and the first 65 of 67 generated attack observations; the latter uses 60,000 profiles sampled from addresses 0–64 and generates 65 attack observations directly. Seed identifiers and random streams for the device and profiling data also differ. These simultaneous changes preclude attributing the 9.6-percentage-point difference to any single factor.

The native reduced-checksum tags fall within the alternative-tag range. Historical BCE and categorical CE256 results must not be conflated. No new experiments were conducted for V5. Public DOI and author declarations remain pending.

## Evidence layout

Primary raw results and analyzers remain at their original paths. Historical preliminary reports and protocol snapshots are retained for provenance; `reports/historical/campaign20_sources.zip` is required for the campaign audit. `reports/coverage.md` and `reports/coverage.json` describe a historical 104-test battery, not the later 107-test suite. The latter has its own stored reports. No historical results are rewritten.

## New executions

Campaign launchers isolate new results outside this repository, support explicit CPU/CUDA selection and epoch-boundary neural checkpoints. See the reproducibility guide. Original source snapshots for all three confirmatory protocols are retained under `reports/historical/`. Local reproduction and smoke directories are not part of the canonical release.

## Repository file inventory

See [FILE_INVENTORY.md](FILE_INVENTORY.md) for a complete
file-level inventory of the research artifact, including
source code, execution tools, mathematical audits,
experimental evidence and historical provenance records.

## Scientific attribution and citation

**Author:** Erick Armando Hernández Díaz

**Affiliation:** Instituto Politécnico Nacional,
Centro de Innovación y Desarrollo Tecnológico en Cómputo (CIDETEC), Mexico.

**ORCID:** https://orcid.org/0000-0001-5651-6290

**Repository:** https://github.com/erickhdzd/WOTSBC-Sigma

**Release:** v1.0.0

Citation metadata is provided in `CITATION.cff`.

The version-specific archival DOI will be assigned through Zenodo.
The corresponding scientific manuscript describes the mathematical
foundations, implementation, experimental methodology, results,
and limitations of this research artifact.

## License and research-use notice

The original software is distributed under the MIT License.
External dependencies retain their respective licenses.

WOTS+BC Sigma is a research prototype. It is not a standardized
cryptographic primitive or a production-ready authentication system.
The synthetic side-channel experiments do not establish physical
side-channel resistance, and the conditional ideal-function security
argument does not establish a concrete-hash or quantum-model guarantee.
