<p align="center">
  <img src="docs/assets/banner.svg" alt="blindtrial logo and title" width="100%">
</p>

<p align="center">
  <a href="https://github.com/murzua7/blindtrial/actions/workflows/ci.yml"><img alt="Continuous integration" src="https://github.com/murzua7/blindtrial/actions/workflows/ci.yml/badge.svg?branch=main"></a>
  <a href="https://github.com/murzua7/mads-jax/actions/workflows/blindtrial.yml"><img alt="Live demo on mads-jax" src="https://github.com/murzua7/mads-jax/actions/workflows/blindtrial.yml/badge.svg?branch=main"></a>
  <a href="https://murzua7.github.io/blindtrial/"><img alt="Docs site" src="https://img.shields.io/badge/docs-GitHub%20Pages-0ea5e9"></a>
  <a href="https://github.com/murzua7/blindtrial/releases/tag/v1.0.0"><img alt="Version 1.0.0" src="https://img.shields.io/badge/version-1.0.0-0284c7"></a>
  <img alt="Python 3.12+" src="https://img.shields.io/badge/python-3.12%2B-3776ab?logo=python&logoColor=white">
  <img alt="Zero runtime dependencies" src="https://img.shields.io/badge/runtime%20deps-0%20(stdlib)-10b981">
  <img alt="Linux, macOS, Windows" src="https://img.shields.io/badge/platforms-Linux%20%7C%20macOS%20%7C%20Windows-6366f1">
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-blue"></a>
</p>

<p align="center">
  <a href="https://murzua7.github.io/blindtrial/"><b>Docs Site</b></a> ·
  <a href="docs/handbook.md"><b>Handbook (PDF)</b></a> ·
  <a href="#sixty-second-quickstart"><b>Quickstart</b></a> ·
  <a href="docs/benchmarks.md"><b>Benchmarks (54 Repos + Wild-500)</b></a> ·
  <a href="https://github.com/murzua7/mads-jax/actions/workflows/blindtrial.yml"><b>Live Demo</b></a> ·
  <a href="docs/reports/2026-12-27-blindtrial-wild500-public-report.html"><b>Wild-500 Report</b></a>
</p>

---

Scientific software rarely fails by crashing. When a data scaler fits across a held-out test split, a running filter resets at zero, or a conditional branch leaks not-a-number gradients, the script still finishes with exit code `0` and prints plausible numbers. **`blindtrial`** audits research pipelines from outside using standalone witness scripts inside read-only, network-isolated environments. A repository is convicted only when a minimal failing proof reproduces **identically across two clean replays**, giving you a replayable bug script instead of a subjective code review.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/workflow-dark.svg">
  <img alt="The five blindtrial steps: declare contract, isolate copy, run zero-token and blind probes, verify two clean identical replays, and emit certificate and cure proof" src="docs/assets/workflow-light.svg">
</picture>

## Key Capabilities

- **Zero runtime dependencies, pure Python 3.12 standard library.** Install cleanly into any research environment without dependency conflicts. Works with Python scripts, Python callables (`module:function`), multi-target `[[targets]]` suites, R (`Rscript`), Julia, or custom commands without rewriting your pipeline.
- **Native cross-platform isolation (Linux, macOS, and Windows).** Runs with `bwrap --unshare-net` on Linux, built-in Apple Seatbelt (`sandbox-exec`, zero extra install) on macOS, rootless Podman or Docker containers on any desktop, and honest zero-container `--isolation local` mode on Windows.
- **Zero-token deterministic, static, and automatic-differentiation checks.** Catches temporal look-ahead leakage, row-order sensitivity, metric-bound violations, conservation failures, five differentiable-programming defects directly on JAX (Google's array computing and automatic-differentiation library), PyTorch, and NumPy functions via `blindtrial audit-module`, plus `18` Gold-Tier (`80` Clean-Tier) pure-stdlib static abstract-syntax-tree (AST) detectors in `blindtrial.static_detectors`.
- **Two-stage code-blind auditing with tamper-proof execution receipts.** Optional language-model auditing hides your source code behind an opaque broker during Stage 1, requires two identical container failures with verified execution receipts, and runs a cold Stage-2 source review to overturn false alarms before certifying a defect.
- **Declarative custody guards (`forbidden_globs`).** Exclude sealed holdout splits or licensed micro-data before staging, reject symlink escapes, and verify that zero forbidden files entered the audit sandbox.
- **Batch courtrooms and signed patch proofs.** Replay whole directories of witnesses in parallel with `blindtrial replay-suite`, and prove that a bug fix clears `N/N` convictions to `0/N` cleanly with `blindtrial verify-cure`.

## Sixty-Second Quickstart

```bash
# 1. Install (pure Python 3.12+ standard library, zero runtime dependencies)
pip install "git+https://github.com/murzua7/blindtrial.git@v1"

# 2. Auto-discover your target script, dataset, and baseline metrics
blindtrial init /path/to/your-paper

# 3. Verify isolation backend, contract lint, and 2x baseline determinism
blindtrial doctor /path/to/your-paper

# 4. Run 18 zero-token static Python bug detectors (or add to .pre-commit-config.yaml)
blindtrial scan /path/to/your-paper --tier gold --fail-on-findings

# 5. Run zero-token deterministic probes (0 API cost, 0/69 clean false positives)
blindtrial audit /path/to/your-paper \
  --out blindtrial-certificate.json \
  --html-out blindtrial-report.html \
  --save-witness failing_witness.py

# 6. Audit any JAX, PyTorch, or NumPy function directly without writing a wrapper
blindtrial audit-module /path/to/your-library my_pkg.losses:smooth_hinge --framework jax

# 7. Certify a patch once fixed (proves N/N CONVICT before -> 0/N PASS after)
blindtrial verify-cure ./repo-before ./repo-after ./failing_witness.py --out cure-certificate.json
```

For optional two-stage code-blind auditing before paper submission, set an API key and pass `--mode standard`:

```bash
export GEMINI_API_KEY="your-key"
blindtrial audit /path/to/your-paper --mode standard --html-out blindtrial-report.html
```

## Works Without Linux (macOS and Windows)

| Platform | Default Backend | Extra Software Needed | Network Isolation |
|---|---|---|---|
| **Linux** | `bwrap` (`--unshare-net`) | `bubblewrap` (standard package) | Kernel namespaces |
| **macOS** | `seatbelt` (`sandbox-exec`) | **None** (built into macOS) | Kernel `(deny network*)` |
| **Linux / macOS / Windows** | `docker` or `podman` | Docker Desktop or rootless Podman | Container `--network=none` |
| **Windows (zero container)** | `--isolation local` | **None** (pure Python 3.12) | Explicit `network_isolated: false` |
| **Any platform on GitHub** | `murzua7/blindtrial@v1` | **None** (runs on GitHub runners) | Linux `bwrap` in GitHub Actions |

## GitHub Action

Add automated isolated verification to every pull request in six lines (or run `blindtrial init . --github-action`):

```yaml
name: BlindTrial Audit
on: [pull_request]
jobs:
  audit:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: murzua7/blindtrial@v1
        with:
          mode: fast
```

The action checks your contract, executes isolated double-replayed probes, prints a verdict summary right inside the pull-request Step Summary, and uploads the JavaScript Object Notation (JSON) certificate, HTML report, and any failing witness script as workflow artifacts.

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
forbidden_globs = ["holdout_sealed/**", "*.parquet"]

[invariants]
is_time_series = false
is_row_order_invariant = true
metric_bounds = [{ metric = "auc", min = 0.0, max = 1.0 }]
disambiguated_rules = [
  "Test split is strictly held out from preprocessing and scaling.",
]
```

Multi-pipeline repositories can declare multiple `[[targets]]` tables inside one `blindtrial.toml`. See [docs/adoption-guide.md](docs/adoption-guide.md) for Python `module:function`, R, Julia, fast micro-slice `env` overrides, and Docker templates.

## Empirical Validation

`blindtrial` is validated on **`76` published academic replication packages (`54` open-licensed repositories)** and an anonymized **`500`-repository empirical audit (`1,966,838` combined GitHub stars)**. See the complete named 54-repository catalog and responsible-disclosure policy in [**docs/benchmarks.md**](docs/benchmarks.md).

| Evaluation Study | Scope | Headline Result | Report |
|---|---|---|---|
| **Zero-token deterministic probes** | `76` real academic papers (`69` clean, `54` public repos) | **`0 / 69` (`0.0%`, exact 95% CI `0.0%` to `5.2%`)** clean false positives; **`27 / 76` (`35.5%`)** catches at zero model cost | [Benchmarks](docs/benchmarks.md) |
| **Unseen two-stage code-blind audit** | `36` strictly unseen papers (`35` clean) | **`35 / 36` (`97.2%`)** cross-vendor catches (`36 / 36` raw); **`0.0%`** clean false positives on Gemini 4, **`2.9%`** on Codex | [Benchmarks](docs/benchmarks.md) |
| **Static language-model review baseline** | Same `35` unseen clean papers | **`13 / 35` (`37.1%`)** clean false positives on Codex (`50.0%` on zero-tell holdout); Gemini 4 missed an AlphaTensor sign flip caught by containers | [Benchmarks](docs/benchmarks.md) |
| **Genuine bugs in published code** | Controlled academic corpus | **`6` genuine upstream bugs** in unmodified public repos, including `online-ml/river@40c3190` (`EWMean.update` resets at `0.0`) | [Benchmarks](docs/benchmarks.md) |
| **Wild-500 public Python audit** | `500` disjoint OSI-licensed repos (`1.97M` stars) | **`736` confirmed silent bugs** (`302` severe, `381` moderate, `53` edge-case) in **`387 / 500` repos (`77.40%`)**, **`95.34%`** confirmation precision; **`38 / 46` (`82.6%`)** flagship repos (`>10k` stars) | [HTML](docs/reports/2026-12-27-blindtrial-wild500-public-report.html) · [PDF](docs/reports/2026-12-27-blindtrial-wild500-public-report.pdf) |

Wild-500 individual repository names remain anonymized while private maintainer outreach proceeds. The `54` open-licensed controlled benchmark repositories (including `scikit-learn`, `statsmodels`, `TorchMetrics`, `Darts`, `Mesa`, `River`, `Optax`, `QuantEcon`, `AlphaTensor`, `AlphaEvolve`, and `FunSearch`) are listed publicly in [docs/benchmarks.md](docs/benchmarks.md) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Handbook and Documentation

- [**Live Documentation Site**](https://murzua7.github.io/blindtrial/): searchable MkDocs Material website automatically published from `docs/`.
- [**Live GitHub Actions Demo (`mads-jax`)**](https://github.com/murzua7/mads-jax/actions/workflows/blindtrial.yml): real public workflow running `uses: murzua7/blindtrial@v1` and JAX `audit-module` on a conserving multi-agent simulator.
- [**The BlindTrial Handbook (PDF)**](docs/handbook/blindtrial-handbook.pdf) ([overview & LaTeX source](docs/handbook.md)): standalone technical guide covering architecture, contracts, Linux/macOS/Windows isolation, deterministic and autodiff probes, batch courtrooms, cure certificates, and empirical validation.
- [**Adoption Guide**](docs/adoption-guide.md): onboarding examples for Python, R, Julia, micro-slice environment variables, Docker, and continuous integration.
- [**Validated Benchmarks & Audited Corpus**](docs/benchmarks.md): full 54-repository public benchmark catalog, Wild-500 summary, and responsible-disclosure policy.
- [**Wild-500 Public Report**](docs/reports/2026-12-27-blindtrial-wild500-public-report.html) ([PDF](docs/reports/2026-12-27-blindtrial-wild500-public-report.pdf)): large-scale anonymized study of silent scientific bugs across 500 scientific Python repositories.

## Development

```bash
pip install -e ".[dev]"
PYTHONPATH=src pytest -q tests
ruff check src tests tools
mypy --strict src tests
python3 tools/verify_blindtrial_deliverables.py --self-test
```

## Citation and License

All original `blindtrial` code, tests, tools, documentation, container definitions, and synthetic benchmarks are released under the [MIT License](LICENSE). Third-party academic replication snapshots stored under `benchmarks_real*/` retain their respective upstream licenses and are excluded from the installable Python wheel. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for the complete 54-repository inventory.

To cite `blindtrial`, see [CITATION.cff](CITATION.cff). For contribution guidelines and responsible security or bug disclosures, see [CONTRIBUTING.md](CONTRIBUTING.md) and [SECURITY.md](SECURITY.md).
