# blindtrial

**Catch silent scientific bugs inside isolated containers, with replayable failing proofs instead of subjective code reviews.**

`blindtrial` treats a research pipeline like a sealed laboratory bench tested from outside. No language model gets a subjective vote. A repository is convicted only when a standalone witness script proves a contract violation identically across two clean replays inside a read-only, network-isolated container (`bwrap --unshare-net` or `docker --network=none`).

## Sixty-Second Researcher Quickstart

`blindtrial` has zero runtime dependencies (pure Python 3.12 standard library) and works with Python scripts, Python functions (`module:function`), R, Julia, or any custom command without rewriting your codebase.

```bash
# 1. Install
pip install -e .

# 2. Auto-discover your target script, dataset, and baseline metrics
blindtrial init /path/to/your-paper

# 3. Verify container isolation, contract clarity, and 2-run baseline determinism
blindtrial doctor /path/to/your-paper

# 4. Run zero-token deterministic probes (0 API cost, 0/57 historical clean false alarms)
blindtrial audit /path/to/your-paper \
  --out blindtrial-certificate.json \
  --html-out blindtrial-report.html \
  --save-witness failing_witness.py

# 5. Optional: run two-stage blind discovery + source confirmation before submission
export GEMINI_API_KEY="your-key"
blindtrial audit /path/to/your-paper --mode standard --html-out blindtrial-report.html
```

Drop automated Linux container auditing into any repository (including for macOS and Windows contributors) with one command:

```bash
blindtrial init /path/to/your-paper --github-action
```

Full onboarding examples for Python `module:function` entrypoints, R (`Rscript`), Julia (`julia`), fast micro-slice `env` overrides for long training runs, Docker, and GitHub Actions live in [docs/adoption-guide.md](docs/adoption-guide.md).

## Example `blindtrial.toml`

```toml
[project]
name = "my_paper"
domain = "machine_learning"
primary_metric = "auc"
methods_summary = "Train logistic regression on the training split and compute trapezoidal ROC AUC on the held-out test split."

[target]
script = "run.py"           # Or: entrypoint = "my_pkg.eval:run"
data = "data.csv"           # Or: command = ["Rscript", "run.R", "{data}", "{out}", "{seed}"]

[invariants]
is_time_series = false
is_row_order_invariant = true
metric_bounds = [{ metric = "auc", min = 0.0, max = 1.0 }]
disambiguated_rules = [
  "Test split is strictly held out from preprocessing and scaling.",
]
```

## Empirical Track Record (`v0.9.0`)

Audited across six independent read-only review seats at **9.36 / 10.0** (`0` Critical, `0` Developing, `12/12` Frontier or higher, `9/12` Best-in-Class; `535/535` verified opaque Linux `bwrap 0.13.1` broker receipts; full interactive report in [docs/reports/2026-12-15-blindtrial-v0.9.0-report.html](docs/reports/2026-12-15-blindtrial-v0.9.0-report.html) and the project status log [STATUS.md](STATUS.md)):

- **Real published bugs found in the wild:** `5 / 40` (`12.5%`) unmodified public GitHub replication packages contained genuine upstream bugs (`3/20` human-authored, `2/20` AI-authored), including one caught at zero tokens by `H03`.
- **Zero-token deterministic probes (`H03`):** `0 / 57` (`0.0%`) clean false positives and `0` errors across all 64 real academic papers, while catching `21 / 64` planted faults (`7/12` on the unseen Round 5 blind holdout, `5/12` on the prior blind holdout, `9/40` on the 40-paper bank).
- **Two-stage blind discovery plus source confirmation (`H08_confirm_H10`):** `0 / 23` clean false positives on OpenAI Codex and `0 / 22` runnable on Google Gemini 4 Low across 24 strictly unseen blind papers (`23/24` discriminating / `24/24` raw cross-vendor union), and `1 / 56` (`1.8%`) runnable clean false positives on Google Gemini 4 Low across all 64 real papers.

## Package Layout

- `src/blindtrial/spec.py`: domain contracts, witness schemas, strict numeric guards that raise on non-finite values, Secure Hash Algorithm 256 content hashing, and `AuditCertificate`.
- `src/blindtrial/config.py`: pure-stdlib `blindtrial.toml` loader, serializer, and contract linter.
- `src/blindtrial/adapter.py`: temporary container bridge connecting Python scripts, `module:function` entrypoints, R, Julia, and custom command-line tools plus micro-slice `env` overrides.
- `src/blindtrial/audit.py`: single-repository `init`, `doctor`, and layered `audit` workflow with HTML certificate rendering and replayable witness export.
- `src/blindtrial/sandbox.py`: read-only network-isolated execution (`bwrap --unshare-net`, `docker --network=none`, and opt-in non-strict `subprocess_clean`), opaque Unix-socket target broker, and concurrent double-replay verification.
- `src/blindtrial/probes.py`: deterministic zero-token probes (fixed-seed determinism, metric bounds, future-tail look-ahead causality, row permutation, feature scale invariance, seed stability, held-out poisoning, and conservation checks).
- `src/blindtrial/auditors/`: pure-stdlib `ModelClient` web and command-line clients (Gemini, OpenAI, and Anthropic web interfaces plus isolated `agy`, `codex`, `claude`, and `gemini` command-line tools), `H08` black-box hunter, `H08_confirm_H10` two-stage auditor, `H10` white-box hunter, `H02` differential oracle, and multi-method comparison runner.
- `src/blindtrial/cli.py`: command-line interface (`init`, `doctor`, `audit`, `verify-witness`, `demo`, `compare`).
- `.github/workflows/reusable-audit.yml` and `docker/Dockerfile`: plug-and-play continuous integration and portable container templates.
- `tools/verify_blindtrial_deliverables.py`: self-tested deliverable verifier (`66/66` planted fabrications refused, `0` live findings).

## Development Checks

```bash
pip install -e ".[dev]"
PYTHONPATH=src pytest -q tests
ruff check src tests tools
mypy --strict src tests
python3 tools/verify_blindtrial_deliverables.py --self-test
```
