#!/usr/bin/env python3
"""Thin CLI wrapper invoking unmodified upstream Kansoy (2026) `01_main_results.py`."""
from __future__ import annotations
import sys as _bt_sys
from pathlib import Path as _bt_Path
_bt_sys.path.insert(0, str(_bt_Path(__file__).resolve().parent))

import argparse
import csv
import importlib.util
import json
from pathlib import Path


def _load_upstream():
    spec = importlib.util.spec_from_file_location("kansoy_main", Path(__file__).parent / "01_main_results.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    mod = _load_upstream()
    metadata_map = {}
    verdicts = []
    with Path(args.data).open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            pid = row["id"]
            if pid not in metadata_map:
                metadata_map[pid] = {
                    "id": pid,
                    "paper": row["paper"],
                    "set": row["set"],
                    "in_pilot": bool(int(row["in_pilot"])),
                    "draft_words": int(row["draft_words"]),
                    "run1_words": {"0": int(row["w0"]), "50": int(row["w50"]), "72": int(row["w72"])},
                    "run1_numbers_kept": {
                        "0": bool(int(row["k0"])),
                        "50": bool(int(row["k50"])),
                        "72": bool(int(row["k72"])),
                    },
                }
            verdicts.append({
                "id": pid,
                "step": int(row["step"]),
                "judge": row["judge"],
                "pick": row["pick"],
            })

    res = mod.evaluate_run(
        metadata_map,
        verdicts,
        word_key="run1_words",
        kept_key="run1_numbers_kept",
        final_step=72,
    )
    all_both = res["cohorts"]["all"]["judges"]["both"]
    c26_both = res["cohorts"]["clean2026"]["judges"]["both"]
    pre_both = res["cohorts"]["pre2023"]["judges"]["both"]
    out = {
        "all_step0": float(all_both["step_0"]),
        "all_step50": float(all_both["step_50"]),
        "all_final": float(all_both["final"]),
        "all_change": float(all_both["change"]),
        "clean2026_step0": float(c26_both["step_0"]),
        "clean2026_final": float(c26_both["final"]),
        "clean2026_change": float(c26_both["change"]),
        "pre2023_change": float(pre_both["change"]),
        "n_verdicts": float(len(verdicts)),
    }
    Path(args.out).write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
