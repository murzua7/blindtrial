# blindtrial

**Catch silent scientific bugs inside isolated containers, with replayable failing proofs instead of subjective code reviews.**

`blindtrial` treats a research pipeline like a sealed laboratory bench tested from outside. No language model gets a subjective vote. A repository is convicted only when a standalone witness script proves a contract violation identically across two clean replays inside a read-only, network-isolated container (`bwrap --unshare-net` or `docker --network=none`).

## Sixty-Second Researcher Quickstart

`blindtrial` has zero runtime dependencies (pure Python 3.12 standard library) and works with Python scripts, Python functions (`module:function`), R, Julia, or any custom command without rewriting your codebase.

```bash
# 1. Install (pure Python 3.12+ standard library, zero runtime dependencies)
pip install .
# Or directly from GitHub:
# pip install "git+https://github.com/murzua7/blindtrial.git@v1.0.0"

# 2. Auto-discover your target script, dataset, and baseline metrics
blindtrial init /path/to/your-paper

# 3. Verify container isolation, contract clarity, and 2-run baseline determinism
blindtrial doctor /path/to/your-paper

# 4. Run zero-token deterministic probes (0 API cost, 0/69 clean false alarms across 76 real papers)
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

## Empirical Track Record (`v1.0.0`)

Audited across six independent read-only review seats plus an open-source release seat at **9.57 / 10.0** (`0` Critical, `0` Developing, **`12/12` Best-in-Class**; `76` real open-licensed academic papers / `152` real pipelines / `188` total benchmarks; `427/427` new `v1.0.0` opaque Linux `bwrap 0.13.1` broker receipts; full interactive report in [docs/reports/2026-12-15-blindtrial-v1.0.0-report.html](docs/reports/2026-12-15-blindtrial-v1.0.0-report.html) and project log [STATUS.md](STATUS.md)):

- **Executable witnesses beat static LLM review in both directions:** Across `36` strictly unseen first-pass blind real academic papers (`3` disjoint banks, `35` clean), two-stage `H08_confirm_H10` held **`0 / 34` (`0.0%`, 95% CI `[0.0%, 10.3%]`)** clean false positives on Google Gemini 4 Low (`33/35` runnable catches) and **`1 / 35` (`2.9%`, CI `[0.1%, 14.9%]`)** on OpenAI Codex (`32/36` catches), for a **`35 / 36` (`97.2%`) discriminating / `36 / 36` (`100.0%`) raw** cross-vendor union. Over the same unseen papers, OpenAI Codex static LLM-as-a-judge false-positived on **`13 / 35` (`37.1%`)** clean papers (`6/12 = 50.0%` on the Round 6 zero-tell holdout), while static Google Gemini 4 **missed** a single-sign flip in DeepMind's 49-column AlphaTensor factorization caught by every container auditor.
- **Six genuine upstream bugs found in published code:** BlindTrial surfaced `5 / 40` (`12.5%`) genuine upstream bugs in unmodified public GitHub replication packages (`3/20` human-authored, `2/20` AI-authored) plus a 6th genuine upstream bug in `online-ml/river@40c3190` (`EWMean.update` line 52 resets filter state whenever the running mean hits `0.0`), independently proved by Google Gemini 4 (`H10`) and Anthropic Claude Sonnet 5.5 (strictly code-blind `H08` and `H08_confirm_H10`).
- **Zero-token deterministic probes (`H03`):** **`0 / 69` (`0.0%`, exact 95% CI `[0.0%, 5.2%]`)** clean false positives and `0` errors across all `76` real academic papers (`4` disjoint banks), catching `27 / 76` (`35.5%`) discriminating (`29 / 76` raw, plus genuine wild bug `a10`) at zero API tokens.
- **Real-world multi-repository dogfooding:** Audited `16 / 16` live scientific computing, econometrics, and differentiable simulation repositories (`0 / 18` clean false positives across `80 / 80` isolated verdicts).
- **Wild-400 large-scale empirical audit (anonymized under coordinated disclosure):** Across `400` non-overlapping, Open Source Initiative-licensed scientific Python repositories (`1,813,248` combined GitHub stars, median `1,491`, four balanced 100-repository domains), BlindTrial executed `684` double-replayed network-isolated reproducers (`598` bitwise-identical convictions) and confirmed **`572` silent scientific bugs (`211` severe, `317` moderate, `44` edge-case; `26` overturned, `95.65%` cold confirmation precision)** across **`301 / 400` repositories (`75.25%`, exact 95% CI `[70.72%, 79.40%]`)**, including **`155 / 400` (`38.75%`)** with severe defects and **`37 / 45` (`82.2%`)** among flagship repositories above `10,000` stars. Individual repository identities, source locations, and reproducers are anonymized while private maintainer outreach proceeds; see [docs/reports/2026-12-27-blindtrial-wild400-public-report.html](docs/reports/2026-12-27-blindtrial-wild400-public-report.html) ([PDF](docs/reports/2026-12-27-blindtrial-wild400-public-report.pdf)) and [docs/paper_dropin/wild400_section.tex](docs/paper_dropin/wild400_section.tex).

## Package Layout

- `src/blindtrial/spec.py`: domain contracts, witness schemas, strict numeric guards that raise on non-finite values, Secure Hash Algorithm 256 content hashing, and `AuditCertificate`.
- `src/blindtrial/config.py`: pure-stdlib `blindtrial.toml` loader, serializer, and contract linter.
- `src/blindtrial/adapter.py`: temporary container bridge connecting Python scripts, `module:function` entrypoints, R, Julia, and custom command-line tools plus micro-slice `env` overrides.
- `src/blindtrial/audit.py`: single-repository `init`, `doctor`, and layered `audit` workflow with HTML certificate rendering, explicit Stage-2 overturned-witness labels, and replayable witness export.
- `src/blindtrial/sandbox.py`: read-only network-isolated execution (`bwrap --unshare-net`, `docker --network=none`, and opt-in non-strict `subprocess_clean`), opaque Unix-socket target broker with deterministic BLAS thread pinning, and concurrent double-replay verification.
- `src/blindtrial/probes.py`: deterministic zero-token probes (fixed-seed determinism, metric bounds, future-tail look-ahead causality, row permutation, feature scale invariance, seed stability, held-out poisoning, and conservation checks).
- `src/blindtrial/auditors/`: pure-stdlib `ModelClient` web and command-line clients (Gemini, OpenAI, and Anthropic web interfaces plus isolated `agy`, `codex`, `claude`, and `gemini` command-line tools), `H08` black-box hunter, `H08_confirm_H10` two-stage auditor, `H10` white-box hunter, `H02` differential oracle, and multi-method comparison runner.
- `src/blindtrial/cli.py`: command-line interface (`init`, `doctor`, `audit`, `verify-witness`, `demo`, `compare`).
- `.github/workflows/reusable-audit.yml` and `docker/Dockerfile`: plug-and-play continuous integration and portable container templates.
- `tools/verify_blindtrial_deliverables.py`: self-tested deliverable and open-source release verifier (`74/74` planted fabrications refused, `0` live findings).

## Development Checks

```bash
pip install -e ".[dev]"
PYTHONPATH=src pytest -q tests
ruff check src tests tools
mypy --strict src tests
python3 tools/verify_blindtrial_deliverables.py --self-test
```

## License, Third-Party Notices, and Citation

All original `blindtrial` code, tests, tools, documentation, container definitions, and synthetic benchmark suites are released under the [MIT License](LICENSE). Third-party academic replication snapshots stored under `benchmarks_real*/` for empirical reproducibility remain governed by their respective upstream licenses and attribution terms (none are packaged in the installable Python wheel); see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for the complete 54-repository inventory and upstream scope notices.

To cite `blindtrial`, see [CITATION.cff](CITATION.cff). For contribution guidelines and security disclosures, see [CONTRIBUTING.md](CONTRIBUTING.md) and [SECURITY.md](SECURITY.md).
