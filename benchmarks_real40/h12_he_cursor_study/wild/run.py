#!/usr/bin/env python3
"""Thin CLI wrapper invoking unmodified upstream He et al. (MSR 2026) `analyze_repos.py`."""
from __future__ import annotations
import sys as _bt_sys
from pathlib import Path as _bt_Path
_bt_sys.path.insert(0, str(_bt_Path(__file__).resolve().parent))

import argparse
import csv
import json
import sys
import types
from datetime import datetime
from pathlib import Path

# Stub unused GitPython top-level import so pure path/time helpers run offline
_git_mod = types.ModuleType("git")
_git_mod.Repo = object
_git_mod.GitCommandError = RuntimeError
sys.modules.setdefault("git", _git_mod)

import analyze_repos  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    n_total = 0
    n_cursor = 0
    months = set()
    weeks = set()
    with Path(args.data).open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            n_total += 1
            dt = datetime.fromisoformat(row["commit_date"].strip())
            months.add(analyze_repos.get_time_key(dt, "month"))
            weeks.add(analyze_repos.get_time_key(dt, "week"))
            if analyze_repos._is_cursor_related_path(row["path"]):
                n_cursor += 1

    out = {
        "cursor_match_rate": float(n_cursor / max(1, n_total)),
        "cursor_match_count": float(n_cursor),
        "n_paths": float(n_total),
        "n_unique_months": float(len(months)),
        "n_unique_weeks": float(len(weeks)),
    }
    Path(args.out).write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
