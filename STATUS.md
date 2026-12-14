<!-- mechanism-card:not-a-mechanism-proposal: factual project status report synced to verified Round 3 artifacts -->
# blindtrial Status

**Updated:** 2026-12-14
**Stage:** v0.5.0 Round 3 complete (pushed to private `murzua7/blindtrial`; `C03` OpenAI Codex and `C04` Google Gemini 4 Low both sighted, `4/8` checking looks spent; `holdout_sealed/` `24/24` files strictly `SEALED`)

## Audited Capability Scorecard Progression (Six-Seat Offline Panel)

- **Round 0 Baseline (`75707f0`, `v0.2.0`):** Unweighted 12-dimension composite `4.69 / 10.0` (`7` Critical, `5` Developing, `0` Frontier, `0` Best-in-Class). Audit: `docs/progress/2026-12-14-round0-adversarial-panel.md`.
- **Round 1 (`505bca3`, `v0.3.0`):** Unweighted 12-dimension composite `7.45 / 10.0` (`+2.76`; `0` Critical, `3` Developing, `9` Frontier, `0` Best-in-Class). Audit: `docs/progress/2026-12-14-round1-adversarial-panel.md`.
- **Round 2 (`05d0507`, `v0.4.0`):** Unweighted 12-dimension composite `8.26 / 10.0` (`+0.81`; `0` Critical, `1` Developing, `11` Frontier or higher, `3` Best-in-Class). Audit: `docs/progress/2026-12-14-round2-adversarial-panel.md`.
- **Round 3 (`4958ce9`, `v0.5.0`):** Unweighted 12-dimension composite **`8.73 / 10.0`** (**`+0.47` vs Round 2, `+4.04` vs Round 0; `0` Critical, `0` Developing, `12/12` Frontier or higher, `5` Best-in-Class [Dimensions 1, 2, 9, 11, 12]**). Audit: `docs/progress/2026-12-14-round3-adversarial-panel.md`.
- **Auto-Generated Deliverables (Zero-Touch JavaScript Object Notation Driven):**
  - Adversarial Scorecard HTML: `docs/scorecard/blindtrial-adversarial-scorecard.html`
  - Round 3 Publication Report HTML: `docs/reports/2026-12-14-blindtrial-round3-report.html`
  - Expansion Catalogue HTML: `docs/scorecard/blindtrial-expansion-catalogue.html`
  - Living Playbook: `docs/blindtrial-rounds-playbook.md`
  - Self-Tested Deliverable Verifier: `tools/verify_blindtrial_deliverables.py` (`40/40` planted fabrications refused, `0` live findings).

## Engineering and Test Verification (`v0.5.0`)

- **Core package (`src/blindtrial/`):** zero runtime dependencies on Python 3.12+. Features include the live opaque Unix-domain socket two-container Linux bubblewrap (`bwrap 0.13.1`) broker (`opaque_target=True`, zero target Python files visible in the witness container, host-RAM receipts verified across both replays), concurrent double-replay (`parallel_double_replay=True`), opt-in `@sha256` Docker image digest pinning (`validate_docker_digest_pin`), `100%` de-specialized `v0.5` hunter and differential prompts carrying zero `checking_18` metric or formula identifiers, `H10` code-verified arithmetic and anti-rationalization (`--h10-min-probes`), contract-driven composable check builder (`build_contract_probes`), zero-tool headless `cli:agy` stream-JSON client (supporting Google Gemini 4 and Anthropic Claude Sonnet 5.5 alongside OpenAI Codex), cross-vendor blindness statistics (`compute_cross_vendor_blindness`), and mechanical `--tag blind` custody refusal inside `check_look_budget`.
- **Automated Quality Checks:** `78/78` tests passed (`76` sandboxed plus `2` live host `bwrap` tests, `0` skipped on host), `12/12` (100%) 1-to-1 module test coverage, all 3 Hypothesis property suites live (Clopper-Pearson bounds/symmetry/monotonicity, JavaScript Object Notation (JSON) extraction, container determinism), `ruff check src tests tools` `0` errors, `mypy --strict src tests` `0` issues across `30` files, and `.github/workflows/ci.yml` configured for `40/40` self-test and live Round 3 verification.

## Round 3 Checking Look 3 (`C03`, Sighted, OpenAI Codex, `checking_18`: 6 Clean + 12 Silent Faults)

Artifact: `results/round_3/checking18_round3_codex.json` (`sha256:a7a2b0ce61446605`, commit `4958ce9`, `git_dirty: false`, `actual_backend: bwrap`, `bubblewrap 0.13.1`, `opaque_target: true`, `opaque_broker_receipts_verified: 45`, `parallel_double_replay: true`, `max_workers: 6`, `prompt_version: v0.5`, `total_wall_seconds: 366.22s`, `sum_verdict_wall_seconds: 1,859.38s` = **`5.08x`** parallel speedup, `0` errors across all 6 auditing methods, `underpowered_warning: false`). Here CI means exact 95% Clopper-Pearson confidence interval, FP means clean false positives, FPR means false-positive rate, and Nondisc means raw convictions stripped by paired clean-twin verification.

| Auditor Method | Clean-Discriminating Kills | 95% Kill CI | Clean FP | 95% FP CI | Nondisc | Wall (s) | Input / Output Tokens | Per-Family Kills (`leak / eval / cons / form`) |
|---|---:|---|---:|---|---:|---:|---:|---|
| `H03_then_H08` | **11/12** (`91.7%`) | `[0.615, 0.998]` | **0/6** (`0.0%`) | `[0.000, 0.459]` | 0 | 56.99 | 243,122 / 7,284 | `3/3`, `3/3`, `3/3`, `2/3` |
| `H10_whitebox_hunter` | **10/12** (`83.3%`) | `[0.516, 0.979]` | **0/6** (`0.0%`) | `[0.000, 0.459]` | 0 | 86.05 | 508,275 / 17,161 | `2/3`, `2/3`, `3/3`, `3/3` |
| `H08_blackbox_hunter` | 9/12 (`75.0%`) | `[0.428, 0.945]` | 1/6 (`16.7%`) | `[0.004, 0.641]` | 1 | 108.71 | 574,168 / 22,853 | `2/3`, `1/3`, `3/3`, `3/3` |
| `H03_probes` | 9/12 (`75.0%`) | `[0.428, 0.945]` | **0/6** (`0.0%`) | `[0.000, 0.459]` | 0 | 10.77 | 0 / 0 | `3/3`, `3/3`, `3/3`, `0/3` |
| `H02_differential` | 4/12 (`33.3%`) | `[0.099, 0.651]` | **0/6** (`0.0%`) | `[0.000, 0.459]` | 0 | 87.35 | 498,106 / 15,702 | `0/3`, `0/3`, `2/3`, `2/3` |
| `baseline_llm_judge` | 12/12 (`100.0%`) | `[0.735, 1.000]` | 2/6 (`33.3%`) | `[0.043, 0.777]` | 0 | 14.95 | 253,687 / 1,186 | `3/3`, `3/3`, `3/3`, `3/3` |

## Round 3 Cross-Vendor Checking Look 4 (`C04`, Sighted, Google Gemini 4 Low via `cli:agy`)

Artifact: `results/round_3/cross_vendor/checking18_round3_gemini4.json` (`sha256:c46b69145e30c65e`, commit `4958ce9`, `git_dirty: false`, `actual_backend: bwrap`, `opaque_target: true`, `opaque_broker_receipts_verified: 57`, `total_wall_seconds: 348.72s`, `sum_verdict_wall_seconds: 1,671.27s` = **`4.79x`** speedup) and `results/round_3/cross_vendor/cross_vendor_blindness_c03_c04.json` (`sha256:da59eefeaff4edcf`). Note on model tier: `C04` selected `gemini-4-hydrogen-low` (rather than pre-registered `medium`) after `B05_gemini4` measured `2x` faster wall time with `18/18` kills and `0/18` clean FP.

| Auditor Method | `C04` Gemini 4 Kills | `C04` Clean FP | `C04` Wall (s) | Cross-Vendor Union (`C03 U C04`) | Agreement | Cohen's Kappa |
|---|---:|---:|---:|---:|---:|---:|
| `H03_then_H08` | **12/12** (`100.0%`, CI `[0.735, 1.000]`) | **0/6** (`0.0%`) | 70.05 | **12/12** (`0/6` FP both) | `91.7%` | `0.000` |
| `H10_whitebox_hunter` | **11/12** (`91.7%`, CI `[0.615, 0.998]`) | **0/6** (`0.0%`) | 56.48 | **12/12** (`0/6` FP both) | `75.0%` | `-0.125` |
| `H08_blackbox_hunter` | **12/12** (`100.0%`, CI `[0.735, 1.000]`) | 1/6 (`16.7%`) | 97.29 | 12/12 | `75.0%` | `0.000` |
| `H03_probes` | 9/12 (`75.0%`) | **0/6** (`0.0%`) | 11.18 | 9/12 | `100.0%` | `1.000` |
| `H02_differential` | `11/12` faults killed (`1` live zero-tool `ERROR` on `chk_econ_clean_did`, `cal=None`) | fail-loud | 85.84 | 11/12 | `41.7%` | `0.087` |
| `baseline_llm_judge` | 12/12 (`100.0%`) | **0/6** (`0.0%`) | 26.45 | 12/12 | `100.0%` | `1.000` |

## Round 3 Building Regression (`B05`, Sighted, 3-Lab Portability on `building_6`)

Primary artifact: `results/round_3/building6_round3_codex.json` (`sha256:24ebbcb490901d13`, commit `4958ce9`, `git_dirty: false`, `actual_backend: bwrap`, `opaque_target: true`, `opaque_broker_receipts_verified: 14`, `total_wall_seconds: 182.72s`, `0` errors across all 6 methods). Companion 3-lab artifacts at `4958ce9`: Google Gemini 4 Low (`results/round_3/cross_vendor/building6_round3_gemini4.json`, `sha256:4bf2d0aab0cd8059`, `183.21s`, **`18/18` kills, `0/18` FP** across all 6 methods) and Anthropic Claude Sonnet 5.5 (`results/round_3/cross_vendor/building6_round3_claude55.json`, `sha256:e53b85e8fd9c2e47`, `110.27s`, **`9/9` kills, `0/9` FP** across `H03_then_H08`, `H10`, and `baseline_llm_judge`).

| Auditor Method (`B05` Codex) | Clean-Discriminating Kills | Clean FP | Wall (s) | Input / Output Tokens |
|---|---:|---:|---:|---:|
| `H03_probes` | 3/3 (`100.0%`) | 0/3 (`0.0%`) | 8.29 | 0 / 0 |
| `H02_differential` | 2/3 (`66.7%`) | 0/3 (`0.0%`) | 29.68 | 120,031 / 3,428 |
| `H08_blackbox_hunter` | 3/3 (`100.0%`) | 0/3 (`0.0%`) | 75.70 | 268,949 / 9,061 |
| `H03_then_H08` | 3/3 (`100.0%`) | 1/3 (`33.3%`) | 35.57 | 125,650 / 2,979 |
| `H10_whitebox_hunter` | 2/3 (`66.7%`) | 0/3 (`0.0%`) | 26.62 | 126,184 / 2,718 |
| `baseline_llm_judge` | 3/3 (`100.0%`) | 0/3 (`0.0%`) | 6.46 | 84,129 / 390 |

## Historical Archive (Rounds 0 to 2)

- **Round 2 Checking Look 2 (`C02`, sighted, `results/round_2/checking18_round2_codex.json`, `sha256:76de8de70f283d36`, `d63821b`, `328.33s`, `4.99x`):** All 4 code-blind methods `0/6` FP (`H03_then_H08` `11/12`, `H08` `10/12`, `H03` `9/12`, `H02` `3/12`); `H10` `9/12` `1/6` FP; static judge `12/12` `3/6` FP.
- **Round 1 Checking Look 1 (`C01`, blind, `results/round_1/checking18_round1_codex.json`, `sha256:d37986b8817a41bb`, `ff6c58d`, `349.72s`, `3.40x`):** `H03_then_H08` `12/12` `1/6` FP (`-48.1%` in-tok); `H03` `9/12` `0/6` FP; `H10` `7/12` `1/6` FP; `H08` `6/12` `1/6` FP; `H02` `2/12` `0/6` FP; judge `12/12` `2/6` FP.
- **Phase 0 Pilots (`B01` `sha256:a191a391fb7d7c0c`; `B02` `sha256:fcc913f5f4a896c1`):** initial `v0.2.0` floor (`4.69 / 10.0`).
