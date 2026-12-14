# Repository Rules (`blindtrial`)

1. Follow `~/.claude/se-principles.md`: inward-pointing dependencies (`spec` -> `sandbox` -> `probes`/`semantic_faults` -> `benchmark`/`cli`), atomic commits under 400 lines, fail loud on NaN/Inf/silent fallbacks, and never fake isolation or passing checks.
2. Never put real licensed micro-data or sealed holdouts in benchmark fixtures; all benchmark data must be synthetic or non-sensitive public data authored strictly post-cutoff.
3. Every planted semantic fault in `semantic_faults.py` or `benchmark/` must carry an automated check proving it executes cleanly (exit code 0) while corrupting scientific outputs.
4. No AI attribution in commit messages; never use `--no-verify`; do not push to GitHub without explicit owner approval.
