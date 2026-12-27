<!-- mechanism-card:not-a-mechanism-proposal: public MkDocs documentation home page for blindtrial -->
# blindtrial

<p align="center">
  <img src="assets/banner.svg" alt="blindtrial logo and title" width="100%">
</p>

Scientific software rarely fails by crashing. When a data scaler fits across a held-out test split, a running filter resets at zero, or a conditional branch leaks not-a-number gradients, the script still finishes with exit code `0` and prints plausible numbers. **`blindtrial`** audits research pipelines from outside using standalone witness scripts inside read-only, network-isolated environments. A repository is convicted only when a minimal failing proof reproduces **identically across two clean replays**, giving you a replayable bug script instead of a subjective code review.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/workflow-dark.svg">
  <img alt="The five blindtrial steps: declare contract, isolate copy, run zero-token and blind checks, verify two clean identical replays, and emit certificate and cure proof" src="assets/workflow-light.svg">
</picture>

## Quick Links

- **[Adoption Guide](adoption-guide.md):** sixty-second onboarding for Python scripts, Python callables, R, Julia, Docker, and GitHub Actions.
- **[The BlindTrial Handbook](handbook.md)** ([Download PDF](handbook/blindtrial-handbook.pdf)): standalone six-page guide covering architecture, cross-platform isolation, deterministic and autodiff probes, batch courtrooms, and empirical validation.
- **[Validated Benchmarks](benchmarks.md):** all `54` publicly named benchmark repositories (`76` academic papers), `6` verified upstream bugs, and the anonymized `500`-repository Wild-500 study.
- **[Wild-500 Public Report (HTML)](reports/2026-12-27-blindtrial-wild500-public-report.html)** ([PDF](reports/2026-12-27-blindtrial-wild500-public-report.pdf)): large-scale anonymized study confirming `736` silent scientific bugs across `387 / 500` open-source Python repositories (`95.34%` confirmation precision).
- **[Live GitHub Actions Demo on `mads-jax`](https://github.com/murzua7/mads-jax/actions/workflows/blindtrial.yml):** see `uses: murzua7/blindtrial@v1` auditing a conserving multi-agent simulator and JAX (Google's array computing and automatic-differentiation library) smooth stand-ins on every push.

## Install and Run in Sixty Seconds

```bash
# Install pure Python 3.12+ standard-library package (zero runtime dependencies)
pip install "git+https://github.com/murzua7/blindtrial.git@v1"

# Auto-discover your target script, dataset, and baseline metrics
blindtrial init /path/to/your-paper

# Verify isolation backend, contract lint, and 2x baseline determinism
blindtrial doctor /path/to/your-paper

# Run zero-token deterministic probes (0 API cost, 0/69 clean false positives)
blindtrial audit /path/to/your-paper \
  --out blindtrial-certificate.json \
  --html-out blindtrial-report.html \
  --save-witness failing_witness.py

# Run 18 high-precision zero-token static Python bug detectors (no container or API key needed)
blindtrial scan /path/to/your-paper --tier gold --fail-on-findings

# Audit any JAX, PyTorch, or NumPy function directly without writing a wrapper
blindtrial audit-module /path/to/your-library my_pkg.losses:smooth_hinge --framework jax
```

## Works Across Linux, macOS, and Windows

| Platform | Default Backend | Extra Software Needed | Network Isolation |
|---|---|---|---|
| **Linux** | `bwrap` (`--unshare-net`) | `bubblewrap` | Kernel namespaces |
| **macOS** | `seatbelt` (`sandbox-exec`) | **None** (built into macOS) | Kernel `(deny network*)` |
| **Linux / macOS / Windows** | `docker` or `podman` | Docker Desktop or rootless Podman | Container `--network=none` |
| **Windows (zero container)** | `--isolation local` | **None** (pure Python 3.12) | Explicit `network_isolated: false` |
| **GitHub Actions** | `murzua7/blindtrial@v1` | **None** (runs on GitHub runners) | Linux `bwrap` in GitHub Actions |
