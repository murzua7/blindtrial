# Contributing to BlindTrial

Thank you for your interest in contributing to BlindTrial.

## Development Setup

BlindTrial has zero runtime dependencies outside the Python 3.12 standard library. Development checks require Python 3.12+ and optional dev dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

On Linux, install `bubblewrap` (`sudo apt-get install bubblewrap` on Debian/Ubuntu or `sudo pacman -S bubblewrap` on Arch) so strict network-isolated container tests execute live. On macOS or Windows, install Docker Desktop or run audits inside GitHub Actions Linux runners via `blindtrial init . --github-action`.

## Mandatory Quality Checks

Every pull request must pass all four checks with zero failures:

```bash
ruff check src tests tools
mypy --strict src tests
pytest -q tests
python tools/verify_blindtrial_deliverables.py --self-test
```

## Architectural Rules

1. **Inward dependencies:** Core modules follow `spec.py -> sandbox.py -> probes.py / semantic_faults.py -> auditors/ / adapter.py / audit.py / cli.py`.
2. **Fail loud:** Never silently absorb `NaN`, `Inf`, `bool`-as-float values, or container/provider `ERROR` states as passes or misses.
3. **Strict isolation:** Never weaken read-only binds, `--unshare-net` / `--network=none`, or the opaque Unix-socket broker barrier that withholds target source code during code-blind discovery.
4. **Zero-nesting defaults:** New auditor switches or prompt versions must default to preserving prior-version behavior and include an explicit switch-off test.
5. **Custody and licensing:** Never commit licensed micro-data, credentials, or personal workstation paths. Any new third-party benchmark snapshot must use an open license, preserve its verbatim `upstream/LICENSE` and pinned commit digest in `PROVENANCE.json`, pass the zero-tell diff guard (`m57`), and be documented in `THIRD_PARTY_NOTICES.md`.
6. **Commit discipline:** Keep pull requests focused and atomic. Never bypass pre-commit checks or continuous integration (CI) gates.
