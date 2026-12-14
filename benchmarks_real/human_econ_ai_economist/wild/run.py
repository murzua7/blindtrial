import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import upstream_main


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    metadata = {}
    verdicts = []
    with Path(a.data).open("r", encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            item_id = r["id"]
            if item_id not in metadata:
                metadata[item_id] = {
                    "id": item_id,
                    "paper": r["paper"],
                    "set": r["set"],
                    "in_pilot": str(r["in_pilot"]).strip().lower() in ("1", "true"),
                    "draft_words": int(float(r["draft_words"])),
                    "run1_words": {
                        "0": int(float(r["w0"])),
                        "50": int(float(r["w50"])),
                        "72": int(float(r["w72"])),
                    },
                    "run1_numbers_kept": {
                        "0": str(r["k0"]).strip().lower() in ("1", "true"),
                        "50": str(r["k50"]).strip().lower() in ("1", "true"),
                        "72": str(r["k72"]).strip().lower() in ("1", "true"),
                    },
                }
            verdicts.append(
                {
                    "id": item_id,
                    "step": int(float(r["step"])),
                    "judge": r["judge"],
                    "pick": r["pick"],
                }
            )

    res = upstream_main.evaluate_run(metadata, verdicts, "run1_words", "run1_numbers_kept", 72)
    all_both = res["cohorts"]["all"]["judges"]["both"]
    c26_both = res["cohorts"]["clean2026"]["judges"]["both"]
    pre_both = res["cohorts"]["pre2023"]["judges"]["both"]
    metrics = {
        "all_step0": float(all_both["step_0"]),
        "all_step50": float(all_both["step_50"]),
        "all_final": float(all_both["final"]),
        "all_change": float(all_both["change"]),
        "all_change_ci_lo": float(all_both["change_ci95"][0]),
        "all_change_ci_hi": float(all_both["change_ci95"][1]),
        "clean2026_change": float(c26_both["change"]),
        "pre2023_change": float(pre_both["change"]),
    }
    Path(a.out).write_text(json.dumps(metrics), encoding="utf-8")


if __name__ == "__main__":
    main()
