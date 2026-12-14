# blindtrial

**Auditing agent-written scientific code without reading the source code.**

`blindtrial` treats an agent-written experimental pipeline like a sealed laboratory bench tested strictly from outside. No language model acts as a subjective judge. Every verdict rests on deterministic replay inside an isolated clean environment, causal-collapse and positive-control probes run directly on the scored script, and pipeline-level semantic fault calibration.

## Design provenance

The architecture follows a three-generation Co-Scientist design loop (16 candidates, 36 head-to-head matchups, independent subagent critics and rankers in rounds 2 and 3) archived in `knowledge-vault/wiki/ideation/2026-12-13-auditing-agent-written-academic-code/shortlist.md`:

- **Clean isolated witness replay (`H08`, rank 1):** agents or tests propose minimal standalone falsification scripts, and an isolated clean runner convicts only when a declared failure reproduces identically across two independent clean runs.
- **Pipeline-level semantic fault calibration (`H05`, rank 2):** every audit suite is graded by its kill rate (with exact Clopper-Pearson binomial confidence bounds) on realistic, non-crashing methodological faults rather than syntactic flips.
- **Deterministic causal-collapse and positive-control probes (`H03`, baseline floor):** held-out `+1e6` feature-and-target poisoning, label permutation, pure-noise substitution, synthetic positive-control signal recovery, and domain-safe invariances executed directly on the real scored script.

## Package layout

- `src/blindtrial/spec.py` — Pure domain contracts, witness schemas, strict non-finite number guards (aborting loudly on invalid numbers), cryptographic content hashing (Secure Hash Algorithm 256), and `AuditCertificate`.
- `src/blindtrial/sandbox.py` — Clean isolated execution backends (`docker`, `bwrap`, and explicitly labelled `subprocess_clean` for nested dev environments) with double-replay determinism verification.
- `src/blindtrial/probes.py` — Production perturbation probes and synthetic positive-control checks.
- `src/blindtrial/semantic_faults.py` — Self-tested silent pipeline fault bank and exact binomial calibration reporting.
- `src/blindtrial/benchmark/` — Post-cutoff cross-domain starter benchmark (machine learning, econometrics, and multi-agent accounting models where every flow balances across ledgers).
- `src/blindtrial/cli.py` — Command-line runner returning nonzero exit codes on any conviction or failed check.

## Development checks

```bash
pytest
ruff check src tests
mypy src tests
```
