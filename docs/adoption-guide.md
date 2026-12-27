<!-- mechanism-card:not-a-mechanism-proposal: researcher onboarding and usage guide for blindtrial.toml, command-line workflows, multi-language bridges, Docker, and GitHub Actions -->
# BlindTrial Researcher Adoption Guide

This guide shows how to add BlindTrial to any scientific repository in under two minutes, with zero runtime dependencies and no rewrite of your existing code.

## 1. Sixty-Second Quickstart

Install BlindTrial (Python 3.12 or newer; pure standard library):

```bash
pip install -e .
```

Generate a starter configuration by pointing `blindtrial init` at your repository:

```bash
blindtrial init /path/to/your-paper
```

`blindtrial init` scans your repository for a target script and dataset, runs a single isolated baseline check to read your real metric names, suggests mathematically indisputable bounds, and writes `blindtrial.toml`.

Review `blindtrial.toml`, write one or two exact sentences in `methods_summary`, and verify your setup:

```bash
blindtrial doctor /path/to/your-paper
```

`blindtrial doctor` confirms your isolation container works, lints your contract for vague phrasing or missing files, and runs your pipeline twice with the same seed to prove fixed-seed determinism.

Run the zero-token deterministic audit (zero application programming interface (API) key required, 0 out of 69 historical clean false alarms across 76 published papers):

```bash
blindtrial audit /path/to/your-paper \
  --out blindtrial-certificate.json \
  --html-out blindtrial-report.html \
  --save-witness failing_witness.py
```

Exit codes are built for automation:

- `0`: pass (all executed probes and auditors passed cleanly).
- `42`: convicted (a replayable failing witness script proved a contract violation across two independent isolated runs).
- `1`: error (configuration error, broken baseline, or missing backend).

## 2. Deep Two-Stage Auditing (`--mode standard` and `--mode deep`)

Once your zero-token probes pass, run the two-stage code-blind discovery plus source-confirmation auditor (`H08_confirm_H10`) before a paper freeze or submission:

```bash
export GEMINI_API_KEY="your-key"
blindtrial audit /path/to/your-paper \
  --mode standard \
  --out blindtrial-certificate.json \
  --html-out blindtrial-report.html \
  --save-witness failing_witness.py
```

`blindtrial audit` runs `H03` zero-token probes first. If `H03` already catches a bug, it stops immediately at zero tokens. Otherwise it passes the list of cleared probes to `H08_confirm_H10` so the language model focuses strictly on uncovered formulas, lags, and cross-metric identities. If you do not pass `--provider`, BlindTrial checks `GEMINI_API_KEY`, `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, and local headless tools (`agy`, `codex`, `claude`, `gemini`) in order.

Pass `--mode deep` to also run the cross-paradigm differential oracle (`H02`) whenever `H08_confirm_H10` passes.

## 3. Zero-Rewrite Bridges for Any Language or Codebase

You do not have to rewrite your research script to accept `--data`, `--out`, and `--seed`. BlindTrial supports three target styles inside `[target]` in `blindtrial.toml`, staging a temporary bridge script inside an isolated container copy so your working tree stays clean.

### Option A: Standard Python Script

```toml
[target]
script = "run.py"
data = "data.csv"
```

### Option B: Existing Python Function (`module:function`)

Point directly at an existing Python function that accepts a data path (and optional `seed`) and returns a Python dictionary of finite numbers:

```toml
[target]
entrypoint = "my_paper.evaluate:run_experiment"
data = "data/sample.csv"
```

BlindTrial inspects the function signature, passes the perturbed dataset path and seed automatically, and writes the returned dictionary to JavaScript Object Notation (JSON) inside the container.

### Option C: R, Julia, Shell, or Custom Python Command

Use `command` with `{data}`, `{out}`, `{seed}`, and `{repo}` placeholders. Commands run without a shell (`shell=False`) inside the isolated container. If your script prints a single JSON object on its final standard-output line instead of writing `{out}`, BlindTrial captures it automatically:

```toml
[target]
command = ["Rscript", "estimate.R", "--input", "{data}", "--out", "{out}", "--seed", "{seed}"]
data = "panel.csv"
```

```toml
[target]
command = ["julia", "simulate.jl", "{data}", "{seed}"]
data = "initial_state.csv"
```

### Option D: Fast Micro-Slice Mode for Long Graphics-Card or Cluster Jobs

If your full training run takes hours on a graphics processing unit (GPU), declare fast deterministic micro-slice environment variables in `[target].env`:

```toml
[target]
script = "train_and_eval.py"
data = "mini_sample.csv"
env = { FAST_AUDIT = "1", MAX_EPOCHS = "2", DEVICE = "cpu" }
```

This tests the exact same data pipeline, loss, conservation identities, and evaluation logic in seconds inside the container.

### Option E: Realistic Time-Series Cutoffs and Multi-Metric Contracts

When your time-series dataset has an 80/20 or 85/15 train/test split rather than a 50/50 split, tell BlindTrial where the held-out future tail begins inside `[invariants]` using either `prefix_cutoff_row` (0-based index of the first future data row) or `future_tail_fraction` (fraction of trailing rows to perturb, strictly between `0` and `1`):

```toml
[invariants]
is_time_series = true
prefix_invariant_metrics = ["train_fit_metric", "n_obs"]
prefix_cutoff_row = 56
```

If one entrypoint tests several mechanisms and returns multiple metrics, name each secondary output metric key explicitly in `metric_bounds` or `disambiguated_rules`. Contracts with two or more rules automatically require at least two blind probes before stopping, and every passing probe is recorded in both the JSON certificate and HTML report.

## 4. macOS and Windows Users (Zero Linux Required)

BlindTrial runs natively across Linux, macOS, and Windows with pure Python 3.12 standard library code:

1. **macOS native isolation (zero Docker, zero Linux):** Every Mac ships with Apple's built-in `sandbox-exec` (Seatbelt) kernel sandbox. `blindtrial audit .` automatically selects `seatbelt`, enforcing kernel `(deny network*)`, read-only target directories, and directory-based opaque target isolation with no extra software to install.
2. **Windows and macOS container isolation (Docker or Podman Desktop):** If Docker Desktop or Podman Desktop is running, `blindtrial audit .` automatically selects `--network=none --read-only` containers and uses directory-based inter-process communication (avoiding Unix-socket mount failures across virtual machine boundaries).
3. **Windows zero-container local mode (pure Python 3.12, zero Docker or Windows Subsystem for Linux):** Pass `--isolation local` to run clean temporary-directory double-replayed verification natively on Windows:

```bash
blindtrial doctor . --isolation local
blindtrial audit . --isolation local --out blindtrial-certificate.json --html-out blindtrial-report.html
```

Local mode still verifies host directory Secure Hash Algorithm 256 immutability and bitwise-identical double replay, while honestly recording `network_isolated: false` in the audit certificate.
4. **Automatic GitHub Actions continuous integration (CI):** Run `blindtrial init . --github-action` to drop `uses: murzua7/blindtrial@v1` into `.github/workflows/blindtrial.yml`. Every pull request audits inside kernel network isolation, posts a verdict table to the GitHub Step Summary, and uploads the certificate, HTML report, and failing witness script.

## 5. Replaying a Saved Failing Witness

Whenever BlindTrial convicts a repository (exit code `42`), `--save-witness failing_witness.py` saves the exact minimal standalone Python script that proved the bug. You can inspect it and replay it at any time:

```bash
blindtrial verify-witness /path/to/your-paper failing_witness.py --opaque-target --require-target-execution
```

Fix the bug in your repository and re-run `blindtrial verify-witness` until exit code `0` confirms the bug is gone.

## 6. Zero-Token Static Scanning and Pre-Commit Hooks

Run BlindTrial's pure-stdlib static scientific bug detectors (18 Gold-Tier default rules or 80 Clean-Tier rules) with zero model tokens and no container setup:

```bash
# Default high-precision 18-rule scan (exit 42 if findings occur)
blindtrial scan /path/to/your-repo --tier gold --fail-on-findings

# Full 80-rule clean-tier scan with JSON output
blindtrial scan /path/to/your-repo --tier clean --json --out static-findings.json
```

Add BlindTrial directly to `.pre-commit-config.yaml` so every commit runs the 18 Gold-Tier rules automatically:

```yaml
repos:
  - repo: https://github.com/murzua7/blindtrial
    rev: v1
    hooks:
      - id: blindtrial-scan
```

Use `id: blindtrial-scan-clean` to run all 80 Clean-Tier detectors on every commit.
