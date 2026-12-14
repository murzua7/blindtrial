# blindtrial

**Auditing agent-written scientific code without reading the source code.**

`blindtrial` treats an agent-written experimental pipeline like a sealed laboratory bench tested strictly from outside. No language model acts as a subjective judge. Every verdict rests on deterministic replay inside a read-only network-isolated container, causal-collapse and positive-control checks run directly on the scored script, and pipeline-level semantic fault calibration.

## Design provenance

The architecture follows a three-generation Co-Scientist design loop (16 candidates, 36 head-to-head matchups, independent subagent critics and rankers in rounds 2 and 3) archived in `knowledge-vault/wiki/ideation/2026-12-13-auditing-agent-written-academic-code/shortlist.md`, evolved under our Recursive Engineering and Empirical Rounds protocol ([protocol/rounds-config.yaml](protocol/rounds-config.yaml), [protocol/evaluation_protocol.md](protocol/evaluation_protocol.md), and the project status log [STATUS.md](STATUS.md)):

- **Clean isolated witness replay (`H08`, rank 1):** code-blind red-team hunters propose minimal standalone falsification scripts, and a read-only network-isolated container (`bwrap --unshare-net` or `docker --network=none`) convicts only when a declared failure reproduces identically across two independent clean runs with verified target executions.
- **Pipeline-level semantic fault calibration (`H05`, rank 2):** every auditor method is graded by its kill rate and clean false-positive rate (with exact Clopper-Pearson binomial confidence bounds and per-family intervals) across disjoint Building (`building_6`), Checking (`checking_18`), and Sealed Holdout (`holdout_sealed/`) banks.
- **White-box hunting (`H10`, rank 3), cross-paradigm differential execution (`H02`, rank 4), and deterministic perturbation checks (`H03`, baseline floor):** compared head-to-head alongside an adaptive stacked pipeline (`H03_then_H08`) and a static language-model code-review baseline (`baseline_llm_judge`, zero execution).

## Package layout

- `src/blindtrial/spec.py`: pure domain contracts, witness schemas, bounded metric-key and non-finite guards, Secure Hash Algorithm 256 content hashing, and `AuditCertificate`.
- `src/blindtrial/sandbox.py`: read-only network-isolated execution backends (`bwrap --unshare-net`, `docker --network=none`, and explicitly non-strict `subprocess_clean` for nested development sandboxes) with double-replay determinism checks and target execution receipt bluff guards.
- `src/blindtrial/probes.py`: deterministic perturbation checks (`+1e6` held-out poisoning, future-tail look-ahead poisoning, clustered Student-t calibrated label permutation, pure noise, row permutation, scale invariance, seed stability, synthetic positive control, and independent conservation balance).
- `src/blindtrial/semantic_faults.py`: non-crashing non-equivalent silent-fault validator, paired witness-discriminability check, and exact Clopper-Pearson binomial calibration reporting.
- `src/blindtrial/auditors/`: swappable pure-stdlib `ModelClient` adapters (OpenAI-compatible, Anthropic, and Gemini web interfaces plus isolated headless `claude`, `gemini`, and `codex` command-line tools), `H08` black-box hunter, `H10` white-box hunter, `H02` code-blind differential oracle, static language-model code-review baseline, and bounded-parallel comparison runner.
- `src/blindtrial/benchmark/`: post-cutoff cross-domain Building (`building_6`, `starter.py`) and Checking (`checking_18`, `checking.py`) banks covering machine learning, econometrics, and multi-agent accounting models across all four fault families.
- `src/blindtrial/cli.py`: command-line runner (`demo`, `verify-witness`, and `compare`).
- `tools/verify_blindtrial_deliverables.py`: self-tested mechanical verifier gating raw results (`results/`), scorecards (`docs/scorecard/`), playbook (`docs/`), and `STATUS.md`.

## Quickstart

```bash
# Install editable with development tools (or set PYTHONPATH=src)
pip install -e ".[dev]"

# Run deterministic checks on the 6-pipeline building bank inside strict containers
PYTHONPATH=src python3 -m blindtrial.cli demo

# Run parallel multi-arm comparison on checking_18 (strict containers, anti-bluff + calibrated null)
PYTHONPATH=src python3 -m blindtrial.cli compare \
  --bank checking_18 --provider cli:codex --workers 4 --max-turns 3 \
  --prompt-version v0.3 --require-target-execution --fail-loud-on-zero-valid-probes \
  --calibrated-null-guard --check-discriminability --out results/round_1/checking18_codex.json

# Development checks and self-tested deliverable verifier
PYTHONPATH=src pytest
ruff check src tests tools
mypy --strict src tests
python3 tools/verify_blindtrial_deliverables.py --self-test
```
