# blindtrial

**Auditing agent-written scientific code without reading the source code.**

`blindtrial` treats an agent-written experimental pipeline like a sealed laboratory bench tested strictly from outside. No language model acts as a subjective judge. Every verdict rests on deterministic replay inside an isolated clean container, causal-collapse and positive-control probes run directly on the scored script, and pipeline-level semantic fault calibration.

## Design provenance

The architecture follows a three-generation Co-Scientist design loop (16 candidates, 36 head-to-head matchups, independent subagent critics and rankers in rounds 2 and 3) archived in `knowledge-vault/wiki/ideation/2026-12-13-auditing-agent-written-academic-code/shortlist.md`:

- **Clean isolated witness replay (`H08`, rank 1):** code-blind red-team hunters propose minimal standalone falsification scripts, and an isolated clean container (`bwrap --unshare-net` or `docker`) convicts only when a declared failure reproduces identically across two independent clean runs.
- **Pipeline-level semantic fault calibration (`H05`, rank 2):** every auditor arm is graded by its kill rate (with exact Clopper-Pearson binomial confidence bounds) and clean false-positive rate on verified, non-crashing methodological faults.
- **White-box hunting (`H10`, rank 3) and deterministic probes (`H03`, baseline floor):** head-to-head comparison arms alongside a static language-model code-review baseline (`baseline_llm_judge`, zero execution).

## Package layout

- `src/blindtrial/spec.py` — Pure domain contracts, witness schemas, strict non-finite number guards, Secure Hash Algorithm 256 content hashing, and `AuditCertificate`.
- `src/blindtrial/sandbox.py` — Isolated execution backends (`docker`, `bwrap --unshare-net`, and explicitly non-strict `subprocess_clean` for nested dev environments) with double-replay determinism verification.
- `src/blindtrial/probes.py` — Deterministic perturbation probes (`+1e6` held-out poisoning, label permutation, pure noise, synthetic positive control, conservation identity).
- `src/blindtrial/semantic_faults.py` — Self-tested silent pipeline fault validator and exact Clopper-Pearson binomial calibration reporting.
- `src/blindtrial/auditors/` — Swappable pure-stdlib `ModelClient` adapters (OpenAI-compatible, Anthropic, and Gemini web interfaces plus isolated headless `claude`, `gemini`, and `codex` command-line tools), `H08` black-box hunter, `H10` white-box hunter, static language-model code-review baseline, and multi-arm comparison runner.
- `src/blindtrial/benchmark/` — Post-cutoff cross-domain starter benchmark (machine learning, econometrics, and multi-agent double-entry accounting models).
- `src/blindtrial/cli.py` — Command-line runner (`demo`, `verify-witness`, and `compare`).

## Quickstart

```bash
# Run deterministic probes on the 6-pipeline starter benchmark inside strict containers
python3 -m blindtrial.cli demo

# Run full 4-arm comparison (H03, H08 black-box, H10 white-box, static LLM judge)
python3 -m blindtrial.cli compare --provider cli:codex --max-turns 3 --out results/compare.json

# Development checks
pytest
ruff check src tests
mypy --strict src tests
```
