#!/usr/bin/env python3
"""Materialize the 40 real open-licensed academic replication packages (`benchmarks_real40/`):
20 Human-Authored (`h01`..`h20`) + 20 AI-Authored (`a01`..`a20`), balanced 5x4 across
all four silent-fault families in both authorship groups:
  - evaluation_shortcut (5 human + 5 AI = 10)
  - conservation_or_scale (5 human + 5 AI = 10)
  - data_leakage (5 human + 5 AI = 10)
  - formula_or_lag (5 human + 5 AI = 10)

For each paper:
  1. `wild/` contains the verbatim unmodified upstream source file(s), verbatim `LICENSE`,
     a deterministic tabular `data.csv`, and a thin CLI `run.py --data --out --seed`
     that invokes the real unmodified upstream paper code.
  2. `planted_fault/` clones `wild/` and injects ONE verified exit-0 silent scientific bug
     directly into the real upstream file (`assert src.count(old) == 1`).
  3. Verifies 40/40 pairs with `verify_silent_fault` using the target Python runtime and
     writes `benchmarks_real40/REAL40_MANIFEST.tsv`.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import shutil
import sys
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from blindtrial.semantic_faults import FaultFamily, SilentFaultCase, verify_silent_fault  # noqa: E402

REAL40_ROOT = ROOT / "benchmarks_real40"
DEFAULT_PYTHON = "/home/matzua/Work/Repos/macronexus/.venv/bin/python"


@dataclass(frozen=True)
class PaperBuildSpec:
    slug: str
    authorship: str  # "human" or "ai"
    domain: str
    fault_family: FaultFamily
    upstream_copy: tuple[tuple[str, str], ...]  # (src rel in upstream/, dst rel in wild/)
    fault_file: str  # rel path inside planted_fault/ to mutate
    fault_old: str
    fault_new: str
    fault_summary: str
    primary_metric: str
    min_metric_shift: float
    build_data_csv: Callable[[Path], None]
    run_py: str


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_csv(path: Path, header: list[str], rows: list[list[object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)


# ---------------------------------------------------------------------------
# Data CSV builders (deterministic, compact, fast inside bwrap)
# ---------------------------------------------------------------------------


def _csv_h01(out_csv: Path) -> None:
    up = REAL40_ROOT / "h01_kansoy_ai_economist" / "upstream"
    meta_by_id = {}
    for line in (up / "test_metadata.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            meta_by_id[rec["id"]] = rec
    rows: list[list[object]] = []
    for line in (up / "run1_verdicts.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        v = json.loads(line)
        m = meta_by_id.get(v["id"])
        if m is None:
            continue
        rows.append([
            v["id"],
            m["paper"],
            m["set"],
            1 if m["in_pilot"] else 0,
            m["draft_words"],
            m["run1_words"]["0"],
            m["run1_words"]["50"],
            m["run1_words"]["72"],
            1 if m["run1_numbers_kept"]["0"] else 0,
            1 if m["run1_numbers_kept"]["50"] else 0,
            1 if m["run1_numbers_kept"]["72"] else 0,
            v["step"],
            v["judge"],
            v["pick"],
        ])
    _write_csv(
        out_csv,
        [
            "id", "paper", "set", "in_pilot", "draft_words",
            "w0", "w50", "w72", "k0", "k50", "k72", "step", "judge", "pick",
        ],
        rows,
    )


def _csv_h02(out_csv: Path) -> None:
    rows = [[t, round(min(0.95, 0.05 + 0.015 * t), 4)] for t in range(60)]
    _write_csv(out_csv, ["step", "I_t"], rows)


def _csv_h03(out_csv: Path) -> None:
    rows = []
    for i in range(60):
        x = (i - 30) / 15.0
        ps = max(0.08, min(0.92, 1.0 / (1.0 + math.exp(-0.8 * x))))
        w = 1 if (i % 3 != 0) else 0
        mu0 = 1.5 + 0.7 * x
        mu1 = mu0 + 2.0 + 0.4 * x
        noise = 0.25 * math.sin(i * 1.3)
        y = (mu1 if w == 1 else mu0) + noise
        rows.append([round(y, 6), w, round(mu1, 6), round(mu0, 6), round(ps, 6)])
    _write_csv(out_csv, ["y", "w", "mu1", "mu0", "propensity"], rows)


def _csv_h04(out_csv: Path) -> None:
    rows = [
        # Above mid -> BUY, below mid -> SELL, exact mid -> tick rule!
        [0, 0.55, 0.48, 0.52, 0.50],
        [1, 0.45, 0.48, 0.52, 0.55],
        [2, 0.50, 0.48, 0.52, 0.45],  # exact mid, > prev (0.45) -> BUY
        [3, 0.50, 0.48, 0.52, 0.55],  # exact mid, < prev (0.55) -> SELL
        [4, 0.50, 0.48, 0.52, 0.47],  # exact mid, > prev (0.47) -> BUY
        [5, 0.50, 0.48, 0.52, 0.46],  # exact mid, > prev (0.46) -> BUY
        [6, 0.50, 0.48, 0.52, 0.49],  # exact mid, > prev (0.49) -> BUY
        [7, 0.62, 0.58, 0.60, 0.50],
        [8, 0.50, 0.48, 0.52, 0.42],  # exact mid, > prev -> BUY
        [9, 0.50, 0.48, 0.52, 0.44],  # exact mid, > prev -> BUY
        [10, 0.40, 0.45, 0.55, 0.50],
        [11, 0.50, 0.48, 0.52, 0.50],  # exact mid, == prev -> UNKNOWN
        [12, 0.50, 0.48, 0.52, 0.41],  # exact mid, > prev -> BUY
        [13, 0.50, 0.48, 0.52, 0.43],  # exact mid, > prev -> BUY
        [14, 0.50, 0.48, 0.52, 0.48],  # exact mid, > prev -> BUY
        [15, 0.50, 0.48, 0.52, 0.40],  # exact mid, > prev -> BUY
    ]
    _write_csv(out_csv, ["idx", "trade_price", "prev_best_bid", "prev_best_ask", "prev_trade_price"], rows)


def _csv_h05(out_csv: Path) -> None:
    rows = []
    for i in range(40):
        x1 = round(math.sin(0.7 * i + 0.2), 6)
        x2 = round(math.cos(0.5 * i - 0.3), 6)
        x3 = round(0.4 * ((i % 7) - 3) / 3.0, 6)
        y = 1 if (0.8 * x1 - 0.5 * x2 + 0.3 * x3 + 0.1 > 0) else -1
        rows.append([x1, x2, x3, y])
    _write_csv(out_csv, ["x1", "x2", "x3", "y"], rows)


def _csv_h06(out_csv: Path) -> None:
    rows = [
        [20, 3, 1], [20, 3, 5], [20, 3, 10],
        [30, 4, 1], [30, 4, 5], [30, 4, 10],
        [40, 6, 1], [40, 6, 5], [40, 6, 10],
        [50, 8, 5], [50, 10, 10], [25, 4, 5],
    ]
    _write_csv(out_csv, ["n", "c", "k"], rows)


def _csv_h07(out_csv: Path) -> None:
    rows = []
    for t in range(25):
        g0 = round(0.5 * math.cos(0.3 * t) + 0.4, 6)
        g1 = round(-0.4 * math.sin(0.25 * t) - 0.3, 6)
        g2 = round(0.2 + 0.1 * (t % 5), 6)
        rows.append([t, g0, g1, g2])
    _write_csv(out_csv, ["step", "g0", "g1", "g2"], rows)


def _csv_h08(out_csv: Path) -> None:
    rows = [[round(0.05 + 0.90 * i / 19.0, 6)] for i in range(20)]
    _write_csv(out_csv, ["t"], rows)


def _csv_h09(out_csv: Path) -> None:
    rows = []
    for i in range(24):
        img_hat = round(0.3 * math.sin(i) + 0.5, 6)
        img = round(0.3 * math.sin(i) + 0.35, 6)
        cls = i % 3
        l0 = round(1.4 if cls == 0 else -0.4 + 0.1 * math.cos(i), 6)
        l1 = round(1.4 if cls == 1 else -0.3 + 0.1 * math.sin(i), 6)
        l2 = round(1.4 if cls == 2 else -0.5, 6)
        z_hat = round(18.0 + 0.4 * (i % 5), 6)
        z = round(17.2 + 0.4 * (i % 5), 6)
        rows.append([img_hat, img, l0, l1, l2, cls, z_hat, z])
    _write_csv(out_csv, ["img_hat", "img", "logit0", "logit1", "logit2", "y_class", "z_hat", "z_true"], rows)


def _csv_h10(out_csv: Path) -> None:
    rows = [
        [100.0, 150.0, 190.0],
        [120.0, 80.0, 155.0],
        [200.0, 140.0, 260.0],
        [90.0, 180.0, 210.0],
        [160.0, 110.0, 200.0],
        [130.0, 130.0, 175.0],
        [220.0, 95.0, 250.0],
        [140.0, 210.0, 270.0],
    ]
    _write_csv(out_csv, ["ca", "cb", "cab"], rows)


def _csv_h11(out_csv: Path) -> None:
    rows = [[t, (t * 3 + 1) % 12] for t in range(8)]
    _write_csv(out_csv, ["pos", "token_id"], rows)


def _csv_h12(out_csv: Path) -> None:
    rows = [
        ["2024-06-03", ".cursorrules"],
        ["2024-06-10", ".cursorignore"],
        ["2024-06-12", "src/main.py"],
        ["2024-06-15", ".cursor/rules/style.mdc"],
        ["2024-06-20", "docs/cursor_guide.md"],
        ["2024-07-02", "app/.cursorignore"],
        ["2024-07-08", "sub/.cursor/config.json"],
        ["2024-07-14", "README.md"],
        ["2024-07-18", "pkg/.cursorignore"],
        ["2024-07-22", "tests/test_cursor.py"],
        ["2024-08-01", ".cursorrules"],
        ["2024-08-05", "nested/.cursorignore"],
    ]
    _write_csv(out_csv, ["commit_date", "path"], rows)


def _csv_h13(out_csv: Path) -> None:
    rows = []
    for i in range(24):
        rows.append([
            round(math.sin(0.4 * i) * 1.2, 6),
            round(math.cos(0.3 * i) * 0.9, 6),
            round(0.25 * ((i % 7) - 3), 6),
            round(0.5 * math.sin(0.8 * i), 6),
        ])
    _write_csv(out_csv, ["x0", "x1", "x2", "x3"], rows)


def _csv_h14(out_csv: Path) -> None:
    rows = []
    for i in range(25):
        k = round(0.75 + 0.60 * (i % 5) / 4.0, 6)
        z = round(-0.08 + 0.16 * (i // 5) / 4.0, 6)
        rows.append([k, z])
    _write_csv(out_csv, ["k", "z"], rows)


def _csv_h15(out_csv: Path) -> None:
    # Exact 3D Lorenz states & derivatives
    rows = []
    x, y, z = -8.0, 8.0, 27.0
    dt = 0.01
    for _ in range(80):
        dx = -10.0 * x + 10.0 * y
        dy = 28.0 * x - y - x * z
        dz = x * y - (8.0 / 3.0) * z
        rows.append([round(x, 6), round(y, 6), round(z, 6), round(dx, 6), round(dy, 6), round(dz, 6)])
        x += dt * dx
        y += dt * dy
        z += dt * dz
    _write_csv(out_csv, ["x", "y", "z", "dx", "dy", "dz"], rows)


def _csv_h16(out_csv: Path) -> None:
    rows = []
    for i in range(60):
        x1 = round((i - 30) / 15.0, 6)
        ps = max(0.15, min(0.85, 1.0 / (1.0 + math.exp(-0.5 * x1))))
        d = 1 if (i % 2 == 0) else 0
        dy = round(0.8 + 1.2 * x1 + 2.5 * d + 0.3 * math.sin(i * 1.7), 6)
        rows.append([dy, d, x1, round(ps, 6)])
    _write_csv(out_csv, ["dY", "D", "x1", "ps"], rows)


def _csv_h17(out_csv: Path) -> None:
    rows = []
    for i in range(20):
        tf = 1 + (i % 6)
        l_d = 40 + 35 * (i % 8)
        rows.append([tf, l_d, 150.0])
    _write_csv(out_csv, ["tf", "doc_len", "avg_doc_len"], rows)


def _csv_h18(out_csv: Path) -> None:
    rows = []
    for i in range(30):
        s0 = round(math.sin(0.5 * i) * 1.4, 6)
        s1 = round(math.cos(0.4 * i) * 1.1 + 0.3 * s0, 6)
        s2 = round(0.6 * math.sin(0.9 * i) - 0.2 * s1, 6)
        s3 = round(0.8 * math.cos(0.7 * i), 6)
        t0 = round(math.sin(0.5 * i + 0.3) * 0.7, 6)
        t1 = round(math.cos(0.4 * i - 0.2) * 1.8, 6)
        t2 = round(0.9 * math.sin(0.9 * i) + 0.4 * t0, 6)
        t3 = round(0.5 * math.cos(0.7 * i) - 0.3 * t1, 6)
        rows.append([s0, s1, s2, s3, t0, t1, t2, t3])
    _write_csv(out_csv, ["s0", "s1", "s2", "s3", "t0", "t1", "t2", "t3"], rows)


def _csv_h19(out_csv: Path) -> None:
    rows = [[t, (t * 5 + 2) % 16] for t in range(10)]
    _write_csv(out_csv, ["pos", "token_id"], rows)


def _csv_h20(out_csv: Path) -> None:
    rows = []
    for i in range(16):
        rows.append([
            round(math.sin(0.6 * i), 6),
            round(math.cos(0.5 * i), 6),
            round(0.4 * math.sin(1.1 * i), 6),
            round(0.7 * math.cos(0.9 * i), 6),
        ])
    _write_csv(out_csv, ["x0", "x1", "x2", "x3"], rows)


# --- AI paper CSV builders ---


def _csv_a01(out_csv: Path) -> None:
    rows = [[t, round(3.0 * math.exp(-0.04 * t) + 0.08 * math.sin(0.7 * t), 6)] for t in range(40)]
    _write_csv(out_csv, ["step", "val_loss"], rows)


def _csv_a02_a05(out_csv: Path) -> None:
    rows = []
    for i in range(24):
        ang = 0.35 + 2.0 * math.pi * i / 24.0
        x0 = round(0.8 * math.cos(ang), 6)
        x1 = round(0.8 * math.sin(ang), 6)
        t = 5 + (i * 3) % 45
        e0 = round(0.5 * math.sin(1.7 * i + 0.4), 6)
        e1 = round(0.5 * math.cos(1.3 * i - 0.2), 6)
        rows.append([x0, x1, t, e0, e1])
    _write_csv(out_csv, ["x0", "x1", "timestep", "eps0", "eps1"], rows)


def _csv_a06(out_csv: Path) -> None:
    rows = [[p, round(0.4 + 0.1 * (i % 3), 2)] for i, p in enumerate([7, 11, 13, 17, 19])]
    _write_csv(out_csv, ["prime", "frac_train"], rows)


def _csv_a07(out_csv: Path) -> None:
    rows = [[t, (t * 3 + 2) % 13] for t in range(8)]
    _write_csv(out_csv, ["pos", "token_id"], rows)


def _csv_a08(out_csv: Path) -> None:
    rows = [
        [0.001], [0.005], [0.01], [0.02], [0.05], [0.10], [0.20], [0.50],
    ]
    _write_csv(out_csv, ["threshold"], rows)


def _csv_a09(out_csv: Path) -> None:
    rows = [[i, 16 + 4 * (i % 3)] for i in range(10)]
    _write_csv(out_csv, ["idx", "dim_model"], rows)


def _csv_a10(out_csv: Path) -> None:
    rows = [[t, (t * 7 + 1) % 24] for t in range(10)]
    _write_csv(out_csv, ["pos", "token_id"], rows)


def _csv_a11_a13(out_csv: Path) -> None:
    _csv_h15(out_csv)


def _csv_a14(out_csv: Path) -> None:
    rows = [[round(i / 20.0, 6)] for i in range(21)]
    _write_csv(out_csv, ["x"], rows)


def _csv_a15(out_csv: Path) -> None:
    rows = [[round(i / 20.0, 6), 100.0] for i in range(21)]
    _write_csv(out_csv, ["x", "beta"], rows)


def _csv_a16_a20(out_csv: Path) -> None:
    rows = [
        # Row 0 is an interior point (t=0.35, x=0.10) so batch min/max shifts row 0 under batch-leakage!
        [0.35, 0.10, round(-math.sin(math.pi * 0.10) * math.exp(-0.2 * 0.35), 6)],
    ]
    for i in range(23):
        t = round(0.05 + 0.90 * (i // 6) / 3.0, 6)
        x = round(-0.9 + 1.8 * (i % 6) / 5.0, 6)
        u = round(-math.sin(math.pi * x) * math.exp(-0.2 * t), 6)
        rows.append([t, x, u])
    _write_csv(out_csv, ["t", "x", "u"], rows)


# ---------------------------------------------------------------------------
# Thin CLI run.py wrappers calling unmodified upstream code
# ---------------------------------------------------------------------------

RUN_H01 = '''#!/usr/bin/env python3
"""Thin CLI wrapper invoking unmodified upstream Kansoy (2026) `01_main_results.py`."""
from __future__ import annotations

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
    Path(args.out).write_text(json.dumps(out, indent=2, sort_keys=True) + "\\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''

RUN_H02 = '''#!/usr/bin/env python3
"""Thin CLI wrapper invoking unmodified upstream REPE `abm.py`."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import abm


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    with Path(args.data).open("r", encoding="utf-8", newline="") as fh:
        rows = sorted(csv.DictReader(fh), key=lambda r: int(float(r["step"])))
    I_t = np.asarray([float(r["I_t"]) for r in rows], dtype=float)
    res = abm.run_abm_named(I_t, abm.BASELINE_PARAMS, return_states=True)
    Y = res["Y"]
    F_bar = res["F_bar"]
    H = res["H"]
    pi_hist = res["pi_hist"]
    N_hist = res["N_hist"]
    early_n = min(20, len(Y))
    out = {
        "final_Y": float(Y[-1]),
        "final_F_bar": float(F_bar[-1]),
        "final_H": float(H[-1]),
        "total_H": float(np.sum(H)),
        "early_Y": float(np.sum(Y[:early_n])),
        "final_pi_sum": float(np.sum(pi_hist[-1])),
        "final_N": float(N_hist[-1]),
    }
    Path(args.out).write_text(json.dumps(out, indent=2, sort_keys=True) + "\\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''

RUN_H03 = '''#!/usr/bin/env python3
"""Thin CLI wrapper invoking unmodified upstream Ballinari `benchmarks.py`."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import benchmarks


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    y_l, w_l, m1_l, m0_l, p_l = [], [], [], [], []
    with Path(args.data).open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            y_l.append(float(row["y"]))
            w_l.append(float(row["w"]))
            m1_l.append(float(row["mu1"]))
            m0_l.append(float(row["mu0"]))
            p_l.append(float(row["propensity"]))
    y = np.asarray(y_l, dtype=float)
    w = np.asarray(w_l, dtype=float)
    mu1 = np.asarray(m1_l, dtype=float)
    mu0 = np.asarray(m0_l, dtype=float)
    ps = np.asarray(p_l, dtype=float)
    scores = benchmarks.trimmed_aipw_scores(y, w, mu1, mu0, ps, trimming=0.25)
    out = {
        "ate_estimate": float(np.nanmean(scores)),
        "score_std": float(np.nanstd(scores)),
        "treated_mean_score": float(np.nanmean(scores[w == 1.0])) if np.any(w == 1.0) else 0.0,
        "control_mean_score": float(np.nanmean(scores[w == 0.0])) if np.any(w == 0.0) else 0.0,
    }
    Path(args.out).write_text(json.dumps(out, indent=2, sort_keys=True) + "\\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''

RUN_H04 = '''#!/usr/bin/env python3
"""Thin CLI wrapper invoking unmodified upstream Dubach `classify.py`."""
from __future__ import annotations

import argparse
import csv
import json
from decimal import Decimal
from pathlib import Path

import classify


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    signs = []
    mid_signs = []
    with Path(args.data).open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            tp = Decimal(row["trade_price"])
            bid = Decimal(row["prev_best_bid"])
            ask = Decimal(row["prev_best_ask"])
            prev_raw = row.get("prev_trade_price", "").strip()
            prev = Decimal(prev_raw) if prev_raw not in ("", "None", "nan") else None
            s = classify.classify_trade_direction(tp, bid, ask, prev)
            signs.append(int(s.value))
            if tp == (bid + ask) / 2:
                mid_signs.append(int(s.value))

    n = max(1, len(signs))
    n_buy = sum(1 for s in signs if s == 1)
    n_sell = sum(1 for s in signs if s == -1)
    n_unk = sum(1 for s in signs if s == 0)
    out = {
        "order_flow_imbalance": float((n_buy - n_sell) / n),
        "buy_rate": float(n_buy / n),
        "sell_rate": float(n_sell / n),
        "unknown_rate": float(n_unk / n),
        "mid_tick_net": float(sum(mid_signs) / max(1, len(mid_signs))),
        "n_trades": float(len(signs)),
    }
    Path(args.out).write_text(json.dumps(out, indent=2, sort_keys=True) + "\\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''

RUN_H05 = '''#!/usr/bin/env python3
"""Thin CLI wrapper invoking unmodified upstream Mishkin et al. (NeurIPS 2024) `smoothness.py`."""
from __future__ import annotations

import argparse
import ast
import csv
import json
import sys
import types
from pathlib import Path

import numpy as np

# Provide stub for unused dataset loader imported at top of upstream script
_sb = types.ModuleType("stepback")
_sbd = types.ModuleType("stepback.datasets")
_sbdm = types.ModuleType("stepback.datasets.main")
_sbdm.get_dataset = lambda *a, **k: None
sys.modules.setdefault("stepback", _sb)
sys.modules.setdefault("stepback.datasets", _sbd)
sys.modules.setdefault("stepback.datasets.main", _sbdm)


def _load_smoothness_defs():
    src_path = Path(__file__).resolve().parent / "smoothness.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"), filename=str(src_path))
    defs_only = ast.Module(
        body=[n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.ClassDef))],
        type_ignores=[],
    )
    ns: dict[str, object] = {"__file__": str(src_path), "__name__": "smoothness"}
    exec(compile(defs_only, str(src_path), "exec"), ns)
    mod = types.SimpleNamespace(**ns)
    return mod


smoothness = _load_smoothness_defs()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    xs, ys = [], []
    with Path(args.data).open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            xs.append([float(row["x1"]), float(row["x2"]), float(row["x3"])])
            ys.append(float(row["y"]))
    X = np.asarray(xs, dtype=float)
    y = np.asarray(ys, dtype=float)
    w = np.array([0.4, -0.3, 0.2], dtype=float)
    loss = float(smoothness.logistic_loss(w, X, y))
    grad = np.asarray(smoothness.logistic_grad(w, X, y), dtype=float)
    hess = np.asarray(smoothness.logistic_hessian(w, X, y), dtype=float)
    out = {
        "logistic_loss": loss,
        "grad_0": float(grad[0]),
        "grad_1": float(grad[1]),
        "grad_2": float(grad[2]),
        "grad_norm": float(np.linalg.norm(grad)),
        "hess_trace": float(np.trace(hess)),
        "hess_00": float(hess[0, 0]),
    }
    Path(args.out).write_text(json.dumps(out, indent=2, sort_keys=True) + "\\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''

RUN_H06 = '''#!/usr/bin/env python3
"""Thin CLI wrapper invoking unmodified upstream Chen et al. (2021) HumanEval `evaluation.py`."""
from __future__ import annotations

import argparse
import csv
import json
import sys
import types
from pathlib import Path

import numpy as np

# Stub unused file-IO helpers imported at module top of upstream evaluation.py
_he = types.ModuleType("human_eval")
_hed = types.ModuleType("human_eval.data")
_hed.HUMAN_EVAL = "unused"
_hed.read_problems = lambda *a, **k: {}
_hed.stream_jsonl = lambda *a, **k: iter([])
_hed.write_jsonl = lambda *a, **k: None
_hee = types.ModuleType("human_eval.execution")
_hee.check_correctness = lambda *a, **k: {}
sys.modules.setdefault("human_eval", _he)
sys.modules.setdefault("human_eval.data", _hed)
sys.modules.setdefault("human_eval.execution", _hee)

import evaluation  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    vals_by_k: dict[int, list[float]] = {}
    all_vals: list[float] = []
    with Path(args.data).open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            n = int(float(row["n"]))
            c = int(float(row["c"]))
            k = int(float(row["k"]))
            p = float(evaluation.estimate_pass_at_k([n], [c], k)[0])
            all_vals.append(p)
            vals_by_k.setdefault(k, []).append(p)

    out = {
        "mean_pass_at_k": float(np.mean(all_vals)) if all_vals else 0.0,
        "pass_at_1": float(np.mean(vals_by_k[1])) if 1 in vals_by_k else float(np.mean(all_vals)),
        "pass_at_5": float(np.mean(vals_by_k[5])) if 5 in vals_by_k else float(np.mean(all_vals)),
        "pass_at_10": float(np.mean(vals_by_k[10])) if 10 in vals_by_k else float(np.mean(all_vals)),
        "min_pass": float(np.min(all_vals)) if all_vals else 0.0,
        "max_pass": float(np.max(all_vals)) if all_vals else 0.0,
    }
    Path(args.out).write_text(json.dumps(out, indent=2, sort_keys=True) + "\\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''

RUN_H07 = '''#!/usr/bin/env python3
"""Thin CLI wrapper invoking unmodified upstream Salimans et al. (2017) `optimizers.py`."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import optimizers


class _FlatPolicy:
    def __init__(self, theta: np.ndarray) -> None:
        self._theta = theta.astype(np.float64).copy()
        self.num_params = int(self._theta.size)

    def get_trainable_flat(self) -> np.ndarray:
        return self._theta.copy()

    def set_trainable_flat(self, new_theta: np.ndarray) -> None:
        self._theta = np.asarray(new_theta, dtype=np.float64).copy()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    grads = []
    with Path(args.data).open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            grads.append([float(row["g0"]), float(row["g1"]), float(row["g2"])])
    g_arr = np.asarray(grads, dtype=np.float64)
    pi = _FlatPolicy(np.array([1.0, -1.0, 0.5], dtype=np.float64))
    opt = optimizers.Adam(pi, stepsize=0.05, beta1=0.9, beta2=0.999, epsilon=1e-8)
    first_step_norm = 0.0
    ratios = []
    for idx, g in enumerate(g_arr):
        before = pi.get_trainable_flat()
        r = float(opt.update(g))
        after = pi.get_trainable_flat()
        if idx == 0:
            first_step_norm = float(np.linalg.norm(after - before))
        ratios.append(r)

    final_theta = pi.get_trainable_flat()
    out = {
        "first_step_norm": first_step_norm,
        "final_theta_0": float(final_theta[0]),
        "final_theta_1": float(final_theta[1]),
        "final_theta_norm": float(np.linalg.norm(final_theta)),
        "mean_step_ratio": float(np.mean(ratios)) if ratios else 0.0,
    }
    Path(args.out).write_text(json.dumps(out, indent=2, sort_keys=True) + "\\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''

RUN_H08 = '''#!/usr/bin/env python3
"""Thin CLI wrapper invoking unmodified upstream Lu et al. (NeurIPS 2022) `dpm_solver_pytorch.py`."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import torch
torch.set_num_threads(1)

import dpm_solver_pytorch as dpm  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    ts = []
    with Path(args.data).open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            ts.append(float(row["t"]))
    t = torch.tensor(ts, dtype=torch.float64)
    ns = dpm.NoiseScheduleVP(schedule="linear", continuous_beta_0=0.1, continuous_beta_1=20.0, dtype=torch.float64)
    alpha = ns.marginal_alpha(t)
    sigma = ns.marginal_std(t)
    lam = ns.marginal_lambda(t)
    t_rec = ns.inverse_lambda(lam)
    out = {
        "first_alpha": float(alpha[0].item()),
        "first_sigma": float(sigma[0].item()),
        "mean_alpha": float(alpha.mean().item()),
        "mean_sigma": float(sigma.mean().item()),
        "mean_lambda": float(lam.mean().item()),
        "first_t_rec": float(t_rec[0].item()),
    }
    Path(args.out).write_text(json.dumps(out, indent=2, sort_keys=True) + "\\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''

RUN_H09 = '''#!/usr/bin/env python3
"""Thin CLI wrapper invoking unmodified upstream Smart-Agri-DIAG `basic_multi_task_metric.py`."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import torch
torch.set_num_threads(1)

import basic_multi_task_metric as mtm  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    ih, im, logits, yc, zh, zt = [], [], [], [], [], []
    with Path(args.data).open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            ih.append(float(row["img_hat"]))
            im.append(float(row["img"]))
            logits.append([float(row["logit0"]), float(row["logit1"]), float(row["logit2"])])
            yc.append(int(float(row["y_class"])))
            zh.append(float(row["z_hat"]))
            zt.append(float(row["z_true"]))

    loss_fn = mtm.ReconstructionBrixColorLoss(alpha=2.0, beta=0.5)
    total = loss_fn(
        torch.tensor(ih, dtype=torch.float32),
        torch.tensor(im, dtype=torch.float32),
        torch.tensor(logits, dtype=torch.float32),
        torch.tensor(yc, dtype=torch.long),
        torch.tensor(zh, dtype=torch.float32),
        torch.tensor(zt, dtype=torch.float32),
    )
    out = {
        "total_loss": float(total.item()),
        "ae_loss": float(loss_fn.loss_ae_log[-1]),
        "color_loss": float(loss_fn.loss_color_log[-1]),
        "brix_loss": float(loss_fn.loss_brix_log[-1]),
    }
    Path(args.out).write_text(json.dumps(out, indent=2, sort_keys=True) + "\\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''

RUN_H10 = '''#!/usr/bin/env python3
"""Thin CLI wrapper invoking unmodified upstream Jiang et al. (ACL 2023) `npc_gzip/distance.py`."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from npc_gzip.distance import Distance  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    ca, cb, cab = [], [], []
    with Path(args.data).open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            ca.append(float(row["ca"]))
            cb.append(float(row["cb"]))
            cab.append(float(row["cab"]))

    d = Distance(ca, cb, cab)
    ncd_vals = [float(d._ncd(a, b, ab)) for a, b, ab in zip(ca, cb, cab)]
    cdm_vals = [float(d._cdm(a, b, ab)) for a, b, ab in zip(ca, cb, cab)]
    clm_vals = [float(d._clm(a, b, ab)) for a, b, ab in zip(ca, cb, cab)]
    out = {
        "mean_ncd": float(np.mean(ncd_vals)),
        "min_ncd": float(np.min(ncd_vals)),
        "mean_cdm": float(np.mean(cdm_vals)),
        "mean_clm": float(np.mean(clm_vals)),
    }
    Path(args.out).write_text(json.dumps(out, indent=2, sort_keys=True) + "\\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''

RUN_H11 = '''#!/usr/bin/env python3
"""Thin CLI wrapper invoking unmodified upstream Mody (2023) `gpt2_pico.py`."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import gpt2_pico


def _build_params(seed: int, vocab: int = 16, ctx: int = 32, d: int = 8) -> dict:
    rng = np.random.default_rng(seed)
    return {
        "wte": rng.normal(0.0, 0.3, size=(vocab, d)),
        "wpe": rng.normal(0.0, 0.2, size=(ctx, d)),
        "blocks": [{
            "ln_1": {"g": np.ones(d), "b": np.zeros(d)},
            "attn": {
                "c_attn": {"w": rng.normal(0.0, 0.3, size=(d, 3 * d)), "b": np.zeros(3 * d)},
                "c_proj": {"w": rng.normal(0.0, 0.3, size=(d, d)), "b": np.zeros(d)},
            },
            "ln_2": {"g": np.ones(d), "b": np.zeros(d)},
            "mlp": {
                "c_fc": {"w": rng.normal(0.0, 0.3, size=(d, 4 * d)), "b": np.zeros(4 * d)},
                "c_proj": {"w": rng.normal(0.0, 0.3, size=(4 * d, d)), "b": np.zeros(d)},
            },
        }],
        "ln_f": {"g": np.ones(d), "b": np.zeros(d)},
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    toks = []
    with Path(args.data).open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            toks.append(int(float(row["token_id"])) % 16)
    params = _build_params(args.seed, vocab=16, ctx=max(32, len(toks) + 2), d=8)
    logits = gpt2_pico.gpt2(toks, **params, n_head=2)
    probs = gpt2_pico.softmax(logits)
    out = {
        "pos0_logit_mean": float(np.mean(logits[0])),
        "pos0_logit_0": float(logits[0, 0]),
        "pos0_logit_1": float(logits[0, 1]),
        "last_logit_mean": float(np.mean(logits[-1])),
        "softmax_row_sum": float(np.mean(np.sum(probs, axis=-1))),
    }
    Path(args.out).write_text(json.dumps(out, indent=2, sort_keys=True) + "\\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''

RUN_H12 = '''#!/usr/bin/env python3
"""Thin CLI wrapper invoking unmodified upstream He et al. (MSR 2026) `analyze_repos.py`."""
from __future__ import annotations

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
    Path(args.out).write_text(json.dumps(out, indent=2, sort_keys=True) + "\\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''

RUN_H13 = '''#!/usr/bin/env python3
"""Thin CLI wrapper invoking unmodified upstream Bozorgasl & Chen (2024) `KAN.py`."""
from __future__ import annotations

import argparse
import csv
import json
import sys
import types
from pathlib import Path

import torch
torch.set_num_threads(1)

# Stub unused torchvision import at top of upstream KAN.py
_tv = types.ModuleType("torchvision")
_tvt = types.ModuleType("torchvision.transforms")
sys.modules.setdefault("torchvision", _tv)
sys.modules.setdefault("torchvision.transforms", _tvt)

import KAN  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rows = []
    with Path(args.data).open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            rows.append([float(row["x0"]), float(row["x1"]), float(row["x2"]), float(row["x3"])])

    torch.manual_seed(args.seed + 11)
    layer = KAN.KANLinear(4, 3, wavelet_type="mexican_hat")
    # Warm up running stats on fixed calibration batch, then freeze in eval() mode
    calib = torch.linspace(-1.0, 1.0, 48).reshape(12, 4)
    layer.train()
    with torch.no_grad():
        _ = layer(calib)
    layer.eval()

    x = torch.tensor(rows, dtype=torch.float32)
    with torch.no_grad():
        y = layer(x)

    out = {
        "row0_out0": float(y[0, 0].item()),
        "row0_out1": float(y[0, 1].item()),
        "row0_norm": float(y[0].norm().item()),
        "mean_output": float(y.mean().item()),
    }
    Path(args.out).write_text(json.dumps(out, indent=2, sort_keys=True) + "\\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''

RUN_H14 = '''#!/usr/bin/env python3
"""Thin CLI wrapper invoking unmodified upstream Fernandez-Villaverde et al. `stochastic_growth_pytorch.py`."""
from __future__ import annotations

import argparse
import csv
import json
import sys
import types
from pathlib import Path

import torch
torch.set_num_threads(1)

# Stub unused CLI parser imported at top of upstream script
sys.modules.setdefault("jsonargparse", types.ModuleType("jsonargparse"))

import stochastic_growth_pytorch as sgp  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    ks, zs = [], []
    with Path(args.data).open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            ks.append(float(row["k"]))
            zs.append(float(row["z"]))

    k_grid = torch.linspace(0.7, 1.4, 15, dtype=torch.float64)
    z_grid = torch.linspace(-0.1, 0.1, 11, dtype=torch.float64)
    # Bilinear exact function f(k, z) = 2.0 * k + 5.0 * z + 1.0
    kk, zz = torch.meshgrid(k_grid, z_grid, indexing="ij")
    vals = 2.0 * kk + 5.0 * zz + 1.0
    interp = sgp.RegularGridInterpolator((k_grid, z_grid), vals)

    xi = torch.tensor(list(zip(ks, zs)), dtype=torch.float64)
    with torch.no_grad():
        pred = interp(xi).squeeze(-1)
    out = {
        "mean_pred": float(pred.mean().item()),
        "first_pred": float(pred[0].item()),
        "last_pred": float(pred[-1].item()),
        "std_pred": float(pred.std().item()) if pred.numel() > 1 else 0.0,
    }
    Path(args.out).write_text(json.dumps(out, indent=2, sort_keys=True) + "\\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''

RUN_H15 = '''#!/usr/bin/env python3
"""Thin CLI wrapper invoking unmodified upstream PySINDy `stlsq.py` + `base.py`."""
from __future__ import annotations

import argparse
import csv
import json
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np

# Provide minimal typing/AxesArray stubs for parent pysindy package so verbatim base.py & stlsq.py import cleanly
_ps = types.ModuleType("pysindy")
_ps.__path__ = [str(Path(__file__).parent / "pysindy")]
_pst = types.ModuleType("pysindy._typing")
_pst.Float2D = np.ndarray
_pst.FloatDType = Any
_psu = types.ModuleType("pysindy.utils")
_psu.AxesArray = np.ndarray
sys.modules["pysindy"] = _ps
sys.modules["pysindy._typing"] = _pst
sys.modules["pysindy.utils"] = _psu
sys.path.insert(0, str(Path(__file__).parent))

from pysindy.optimizers.stlsq import STLSQ  # noqa: E402


def _poly2(states: np.ndarray) -> np.ndarray:
    x, y, z = states[:, 0], states[:, 1], states[:, 2]
    return np.column_stack([np.ones_like(x), x, y, z, x * x, x * y, x * z, y * y, y * z, z * z])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    st, dt = [], []
    with Path(args.data).open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            st.append([float(row["x"]), float(row["y"]), float(row["z"])])
            dt.append([float(row["dx"]), float(row["dy"]), float(row["dz"])])
    X = _poly2(np.asarray(st, dtype=float))
    Y = np.asarray(dt, dtype=float)
    opt = STLSQ(threshold=0.1, alpha=1e-6, max_iter=20, unbias=True)
    opt.fit(X, Y)
    coef = np.asarray(opt.coef_, dtype=float)  # shape (3, 10)
    pred = X @ coef.T
    ss_res = float(np.sum((Y - pred) ** 2))
    ss_tot = float(np.sum((Y - np.mean(Y, axis=0)) ** 2))
    out = {
        "fit_r2": float(1.0 - ss_res / max(ss_tot, 1e-12)),
        "coef_dx_x": float(coef[0, 1]),
        "coef_dx_y": float(coef[0, 2]),
        "coef_dy_x": float(coef[1, 1]),
        "coef_dy_y": float(coef[1, 2]),
        "coef_dy_xz": float(coef[1, 6]),
        "coef_dz_z": float(coef[2, 3]),
        "coef_dz_xy": float(coef[2, 5]),
        "n_nonzero": float(np.count_nonzero(np.abs(coef) > 1e-8)),
    }
    Path(args.out).write_text(json.dumps(out, indent=2, sort_keys=True) + "\\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''

RUN_H16 = '''#!/usr/bin/env python3
"""Thin CLI wrapper invoking unmodified upstream `diff_diff/_dr_scores.py`."""
from __future__ import annotations

import argparse
import csv
import json
import sys
import types
from pathlib import Path

import numpy as np

# Minimal diff_diff.linalg._rank_guarded_inv shim for verbatim _dr_scores.py
_dd = types.ModuleType("diff_diff")
_ddl = types.ModuleType("diff_diff.linalg")


def _rank_guarded_inv(A: np.ndarray, *, rcond: float = 1e-10, tracker=None, return_dropped: bool = False):
    A = np.asarray(A, dtype=np.float64)
    u, s, vt = np.linalg.svd(A, full_matrices=False)
    cutoff = rcond * (float(s[0]) if s.size else 1.0)
    keep = s > cutoff
    inv_s = np.where(keep, 1.0 / np.where(keep, s, 1.0), 0.0)
    inv_a = (vt.T * inv_s) @ u.T
    rank = int(np.sum(keep))
    dropped = int(A.shape[0] - rank)
    if return_dropped:
        return inv_a, rank, dropped, np.where(~keep)[0]
    return inv_a, rank, dropped


_ddl._rank_guarded_inv = _rank_guarded_inv
sys.modules["diff_diff"] = _dd
sys.modules["diff_diff.linalg"] = _ddl
sys.path.insert(0, str(Path(__file__).parent))

import _dr_scores  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    dy_l, d_l, x1_l, ps_l = [], [], [], []
    with Path(args.data).open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            dy_l.append(float(row["dY"]))
            d_l.append(float(row["D"]))
            x1_l.append(float(row["x1"]))
            ps_l.append(float(row["ps"]))
    dY = np.asarray(dy_l, dtype=np.float64)
    D = np.asarray(d_l, dtype=np.float64)
    X = np.column_stack([np.ones_like(D), np.asarray(x1_l, dtype=np.float64)])
    ps = np.clip(np.asarray(ps_l, dtype=np.float64), 1e-4, 1.0 - 1e-4)
    # Fit control-only OLS gamma
    ctrl = D == 0.0
    gamma, *_ = np.linalg.lstsq(X[ctrl], dY[ctrl], rcond=None)
    inf = _dr_scores.drdid_panel_inf_func(dY, D, X, gamma, ps)
    # Also compute Chang panel score using same nuisances
    p_hat = float(np.mean(D))
    summand = _dr_scores.chang_panel_score(dY, D, X @ gamma, ps, p_hat)
    att = float(np.mean(summand))
    se_dr = float(np.sqrt(np.mean(inf ** 2) / len(dY)))
    out = {
        "att_chang": att,
        "dr_inf_mean": float(np.mean(inf)),
        "dr_inf_se": se_dr,
        "dr_inf_treated_mean": float(np.mean(inf[D == 1.0])),
        "dr_inf_control_mean": float(np.mean(inf[D == 0.0])),
    }
    Path(args.out).write_text(json.dumps(out, indent=2, sort_keys=True) + "\\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''

RUN_H17 = '''#!/usr/bin/env python3
"""Thin CLI wrapper invoking unmodified upstream Lu (2024) BM25S `scoring.py`."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import scoring


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    tfs, lds, lavgs = [], [], []
    with Path(args.data).open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            tfs.append(float(row["tf"]))
            lds.append(float(row["doc_len"]))
            lavgs.append(float(row["avg_doc_len"]))

    tf = np.asarray(tfs, dtype=np.float64)
    ld = np.asarray(lds, dtype=np.float64)
    lavg = float(np.mean(lavgs))
    tfc_rob = scoring._score_tfc_robertson(tf, ld, lavg, k1=1.5, b=0.75)
    tfc_atire = scoring._score_tfc_atire(tf, ld, lavg, k1=1.5, b=0.75)
    out = {
        "mean_tfc_robertson": float(np.mean(tfc_rob)),
        "first_tfc_robertson": float(tfc_rob[0]),
        "last_tfc_robertson": float(tfc_rob[-1]),
        "mean_tfc_atire": float(np.mean(tfc_atire)),
    }
    Path(args.out).write_text(json.dumps(out, indent=2, sort_keys=True) + "\\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''

RUN_H18 = '''#!/usr/bin/env python3
"""Thin CLI wrapper invoking unmodified upstream TransferLearning `coral_pytorch.py`."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import torch
torch.set_num_threads(1)

import coral_pytorch  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    src_l, tgt_l = [], []
    with Path(args.data).open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            src_l.append([float(row["s0"]), float(row["s1"]), float(row["s2"]), float(row["s3"])])
            tgt_l.append([float(row["t0"]), float(row["t1"]), float(row["t2"]), float(row["t3"])])

    s = torch.tensor(src_l, dtype=torch.float64)
    t = torch.tensor(tgt_l, dtype=torch.float64)
    loss_st = float(coral_pytorch.CORAL_loss(s, t).item())
    loss_ts = float(coral_pytorch.CORAL_loss(t, s).item())
    loss_ss = float(coral_pytorch.CORAL_loss(s, s).item())
    loss_shift = float(coral_pytorch.CORAL_loss(s + 5.0, t - 3.0).item())
    out = {
        "coral_loss": loss_st,
        "coral_reverse": loss_ts,
        "coral_self": loss_ss,
        "coral_mean_shifted": loss_shift,
    }
    Path(args.out).write_text(json.dumps(out, indent=2, sort_keys=True) + "\\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''

RUN_H19 = '''#!/usr/bin/env python3
"""Thin CLI wrapper invoking unmodified upstream Karpathy `mingpt/model.py` + `utils.py`."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import torch
torch.set_num_threads(1)

sys.path.insert(0, str(Path(__file__).parent))
from mingpt.model import Block  # noqa: E402
from mingpt.utils import CfgNode as CN  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    toks = []
    with Path(args.data).open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            toks.append(int(float(row["token_id"])) % 16)

    torch.manual_seed(args.seed + 7)
    cfg = CN(n_embd=16, n_head=2, block_size=max(32, len(toks) + 2), attn_pdrop=0.0, resid_pdrop=0.0)
    emb = torch.nn.Embedding(16, 16)
    block = Block(cfg)
    block.eval()

    idx = torch.tensor([toks], dtype=torch.long)
    with torch.no_grad():
        y = block(emb(idx))
    out = {
        "pos0_mean": float(y[0, 0].mean().item()),
        "pos0_dim0": float(y[0, 0, 0].item()),
        "pos0_norm": float(y[0, 0].norm().item()),
        "last_mean": float(y[0, -1].mean().item()),
    }
    Path(args.out).write_text(json.dumps(out, indent=2, sort_keys=True) + "\\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''

RUN_H20 = '''#!/usr/bin/env python3
"""Thin CLI wrapper invoking unmodified upstream Microsoft LoRA (ICLR 2022) `layers.py`."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import torch
torch.set_num_threads(1)

import layers  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    xs = []
    with Path(args.data).open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            xs.append([float(row["x0"]), float(row["x1"]), float(row["x2"]), float(row["x3"])])

    torch.manual_seed(args.seed + 3)
    lin = layers.Linear(4, 3, r=2, lora_alpha=8, lora_dropout=0.0, merge_weights=True)
    with torch.no_grad():
        lin.lora_B.normal_(0.0, 0.5)
    x = torch.tensor(xs, dtype=torch.float32)

    lin.train(True)
    with torch.no_grad():
        y_train = lin(x)
    lin.eval()
    with torch.no_grad():
        y_eval = lin(x)
    lin.train(True)
    with torch.no_grad():
        y_unmerged = lin(x)

    out = {
        "train_out_mean": float(y_train.mean().item()),
        "train_out_0": float(y_train[0, 0].item()),
        "eval_out_mean": float(y_eval.mean().item()),
        "eval_out_0": float(y_eval[0, 0].item()),
        "unmerged_out_mean": float(y_unmerged.mean().item()),
    }
    Path(args.out).write_text(json.dumps(out, indent=2, sort_keys=True) + "\\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''

# --- AI paper thin CLI wrappers ---

RUN_A01 = '''#!/usr/bin/env python3
"""Thin CLI wrapper invoking unmodified upstream Sakana AI `q_learning_agent.py` + `experiment.py` logic."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from q_learning_agent import QLearningAgent


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    losses = []
    with Path(args.data).open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            losses.append(float(row["val_loss"]))

    np.random.seed(args.seed)
    agent = QLearningAgent(lr=0.1, gamma=0.9, epsilon=0.1)
    lr = 1e-3
    min_lr = 1e-4
    # Mirrors upstream Sakana AI experiment.py L380 & L460 verbatim: best_val_loss = 1e9
    best_val_loss = 1e9
    lrs = []
    changes = 0
    for val_loss in losses:
        vl_arr = np.asarray(val_loss, dtype=float)
        state = agent.get_state(vl_arr, lr)
        action = int(agent.choose_action(state))
        new_lr = max(min_lr, lr * (1.0 + 0.1 * action))
        if abs(new_lr - lr) > 1e-12:
            changes += 1
        reward = best_val_loss - val_loss
        if val_loss < best_val_loss:
            best_val_loss = val_loss
        next_state = agent.get_state(vl_arr, new_lr)
        agent.update_q_values(state, action, reward, next_state)
        lr = new_lr
        lrs.append(lr)

    all_q = [q for qs in agent.q_table.values() for q in qs]
    early_n = min(10, len(lrs))
    out = {
        "final_lr": float(lrs[-1]) if lrs else lr,
        "mean_lr": float(np.mean(lrs)) if lrs else lr,
        "early_mean_lr": float(np.mean(lrs[:early_n])) if lrs else lr,
        "mean_q_value": float(np.mean(all_q)) if all_q else 0.0,
        "max_q_value": float(np.max(all_q)) if all_q else 0.0,
        "q_table_size": float(len(agent.q_table)),
        "final_epsilon": float(agent.epsilon),
        "lr_changes": float(changes),
    }
    Path(args.out).write_text(json.dumps(out, indent=2, sort_keys=True) + "\\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''


def _sakana_diff_stubs() -> str:
    return '''import os, sys, types
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
for _m in ("npeet", "npeet.entropy_estimators", "ema_pytorch", "datasets"):
    sys.modules.setdefault(_m, types.ModuleType(_m))
sys.modules["ema_pytorch"].EMA = object
import torch
torch.set_num_threads(1)
'''


RUN_A02 = f'''#!/usr/bin/env python3
"""Thin CLI wrapper invoking unmodified upstream Sakana AI DualScale Diffusion `experiment.py`."""
from __future__ import annotations

import argparse, csv, json
from pathlib import Path
{_sakana_diff_stubs()}
import experiment  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    xs, ts, eps = [], [], []
    with Path(args.data).open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            xs.append([float(row["x0"]), float(row["x1"])])
            ts.append(int(float(row["timestep"])) % 50)
            eps.append([float(row["eps0"]), float(row["eps1"])])

    torch.manual_seed(args.seed + 5)
    model = experiment.MLPDenoiser(embedding_dim=16, hidden_dim=32, hidden_layers=1)
    model.eval()
    sched = experiment.NoiseScheduler(num_timesteps=50)
    x = torch.tensor(xs, dtype=torch.float32)
    t = torch.tensor(ts, dtype=torch.long)
    e = torch.tensor(eps, dtype=torch.float32)
    with torch.no_grad():
        out_pred, weights = model(x, t)
        x1e = model.input_mlp1(x[:, 0])
        x2e = model.input_mlp2(x[:, 1])
        te = model.time_mlp(t)
        g_out = model.global_network(torch.cat([x1e, x2e, te], dim=-1))
        xu = model.upscale(x)
        l_out = model.local_network(torch.cat([model.input_mlp1(xu[:, 0]), model.input_mlp2(xu[:, 1]), te], dim=-1))
        xt = sched.add_noise(x, e, t)
        x0_rec = sched.reconstruct_x0(xt, t, e)

    out = {{
        "mean_pred": float(out_pred.mean().item()),
        "mean_global_out": float(g_out.mean().item()),
        "mean_local_out": float(l_out.mean().item()),
        "mean_w0": float(weights[:, 0].mean().item()),
        "mean_w1": float(weights[:, 1].mean().item()),
        "first_x0_rec": float(x0_rec[0, 0].item()),
    }}
    Path(args.out).write_text(json.dumps(out, indent=2, sort_keys=True) + "\\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''

RUN_A03 = f'''#!/usr/bin/env python3
"""Thin CLI wrapper invoking unmodified upstream Sakana AI Dual-Expert Diffusion `experiment.py`."""
from __future__ import annotations

import argparse, csv, json
from pathlib import Path
{_sakana_diff_stubs()}
import experiment  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    xs, ts = [], []
    with Path(args.data).open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            xs.append([float(row["x0"]), float(row["x1"])])
            ts.append(int(float(row["timestep"])) % 50)

    torch.manual_seed(args.seed + 9)
    model = experiment.MLPDenoiser(embedding_dim=16, hidden_dim=32, hidden_layers=1)
    # Give expert2 and gating network distinct nonzero biases so convex blend error is clearly visible
    with torch.no_grad():
        model.expert2[-1].bias.fill_(1.5)
        model.gating_network[-2].bias.fill_(1.2)
    model.eval()
    x = torch.tensor(xs, dtype=torch.float32)
    t = torch.tensor(ts, dtype=torch.long)
    with torch.no_grad():
        pred = model(x, t)
        emb = torch.cat([model.input_mlp1(x[:, 0]), model.input_mlp2(x[:, 1]), model.time_mlp(t)], dim=-1)
        g = model.gating_network(emb)
        e1 = model.expert1(emb)
        e2 = model.expert2(emb)

    out = {{
        "mean_pred": float(pred.mean().item()),
        "first_pred_0": float(pred[0, 0].item()),
        "first_gate": float(g[0, 0].item()),
        "first_expert1_0": float(e1[0, 0].item()),
        "first_expert2_0": float(e2[0, 0].item()),
    }}
    Path(args.out).write_text(json.dumps(out, indent=2, sort_keys=True) + "\\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''

RUN_A04 = f'''#!/usr/bin/env python3
"""Thin CLI wrapper invoking unmodified upstream Sakana AI GAN-Diffusion `discriminator.py` + `experiment.py`."""
from __future__ import annotations

import argparse, csv, json
from pathlib import Path
{_sakana_diff_stubs()}
import discriminator  # noqa: E402
import experiment  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    xs, ts, eps = [], [], []
    with Path(args.data).open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            xs.append([float(row["x0"]), float(row["x1"])])
            ts.append(int(float(row["timestep"])) % 50)
            eps.append([float(row["eps0"]), float(row["eps1"])])

    torch.manual_seed(args.seed + 13)
    disc = discriminator.Discriminator(input_dim=2, hidden_dim=32, hidden_layers=2)
    disc.eval()
    sched = experiment.NoiseScheduler(num_timesteps=50)
    x = torch.tensor(xs, dtype=torch.float32)
    t = torch.tensor(ts, dtype=torch.long)
    e = torch.tensor(eps, dtype=torch.float32)
    with torch.no_grad():
        s0 = disc(x)
        xt = sched.add_noise(x, e, t)
        rec = sched.reconstruct_x0(xt, t, e)

    out = {{
        "mean_disc_score": float(s0.mean().item()),
        "first_disc_score": float(s0[0, 0].item()),
        "std_disc_score": float(s0.std().item()) if s0.numel() > 1 else 0.0,
        "first_x0_rec": float(rec[0, 0].item()),
    }}
    Path(args.out).write_text(json.dumps(out, indent=2, sort_keys=True) + "\\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''

RUN_A05 = f'''#!/usr/bin/env python3
"""Thin CLI wrapper invoking unmodified upstream Sakana AI Grid-Noise Diffusion `experiment.py`."""
from __future__ import annotations

import argparse, csv, json
from pathlib import Path
{_sakana_diff_stubs()}
import experiment  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    xs, ts, eps = [], [], []
    with Path(args.data).open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            xs.append([float(row["x0"]), float(row["x1"])])
            ts.append(int(float(row["timestep"])) % 50)
            eps.append([float(row["eps0"]), float(row["eps1"])])

    torch.manual_seed(args.seed + 17)
    sched = experiment.NoiseScheduler(num_timesteps=50, coarse_grid_size=4, fine_grid_size=8)
    x = torch.tensor(xs, dtype=torch.float32)
    t = torch.tensor(ts, dtype=torch.long)
    e = torch.tensor(eps, dtype=torch.float32)
    with torch.no_grad():
        adj = sched.get_grid_noise_adjustment(t, x)
        xt = sched.add_noise(x, e, t)
        x0_rec = sched.reconstruct_x0(xt, t, e)

    out = {{
        "mean_grid_adj": float(adj.mean().item()),
        "first_xt_0": float(xt[0, 0].item()),
        "mean_xt_sq": float((xt ** 2).mean().item()),
        "first_x0_rec_0": float(x0_rec[0, 0].item()),
    }}
    Path(args.out).write_text(json.dumps(out, indent=2, sort_keys=True) + "\\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''


def _sakana_grok_stubs() -> str:
    return '''import os, sys, types
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import torch
torch.set_num_threads(1)
_ein = types.ModuleType("einops")
def _repeat(t, pat, **kw):
    b = kw.get("b", 1)
    return t.unsqueeze(0).expand(b, -1)
def _rearrange(t, pat):
    return t.transpose(0, 1).contiguous()
_ein.repeat = _repeat
_ein.rearrange = _rearrange
sys.modules["einops"] = _ein
_saved_argv = list(sys.argv)
sys.argv = ["experiment.py"]
import experiment  # noqa: E402
sys.argv = _saved_argv
'''


RUN_A06 = f'''#!/usr/bin/env python3
"""Thin CLI wrapper invoking unmodified upstream Sakana AI Data-Augmentation Grokking `experiment.py`."""
from __future__ import annotations

import argparse, csv, json, random
from pathlib import Path
{_sakana_grok_stubs()}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    train_sizes = []
    val_sizes = []
    union_sizes = []
    total_pairs_l = []
    correct_sub = 0
    total_sub = 0
    with Path(args.data).open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            p = max(3, int(float(row["prime"])))
            ft = min(0.9, max(0.1, float(row["frac_train"])))
            random.seed(args.seed + p)
            ds = experiment.ModSubtractDataset(p=p, frac_train=ft)
            tr = set(ds.train_pairs)
            va = set(ds.val_pairs)
            train_sizes.append(float(len(ds.train_pairs)))
            val_sizes.append(float(len(ds.val_pairs)))
            union_sizes.append(float(len(tr | va)))
            total_pairs_l.append(float(p * p))
            for idx in ds.val_pairs[: min(10, len(ds.val_pairs))]:
                a = ds.ordered_group_elements1[idx // len(ds.group_elements2)]
                b = ds.ordered_group_elements2[idx % len(ds.group_elements2)]
                if ds.fetch_output(a, b) == (a - b) % p:
                    correct_sub += 1
                total_sub += 1

    out = {{
        "mean_train_size": float(sum(train_sizes) / max(1, len(train_sizes))),
        "mean_val_size": float(sum(val_sizes) / max(1, len(val_sizes))),
        "mean_union_size": float(sum(union_sizes) / max(1, len(union_sizes))),
        "mean_total_grid": float(sum(total_pairs_l) / max(1, len(total_pairs_l))),
        "modular_sub_accuracy": float(correct_sub / max(1, total_sub)),
    }}
    Path(args.out).write_text(json.dumps(out, indent=2, sort_keys=True) + "\\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''

RUN_A07 = f'''#!/usr/bin/env python3
"""Thin CLI wrapper invoking unmodified upstream Sakana AI Layerwise-LR Grokking `experiment.py`."""
from __future__ import annotations

import argparse, csv, json
from pathlib import Path
{_sakana_grok_stubs()}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    toks = []
    with Path(args.data).open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            toks.append(int(float(row["token_id"])) % 16)

    torch.manual_seed(args.seed + 23)
    model = experiment.Transformer(
        num_layers=2, dim_model=16, num_heads=2, vocab_size=16, output_size=14, seq_len=max(16, len(toks) + 2)
    )
    model.eval()
    x = torch.tensor([toks], dtype=torch.long)
    with torch.no_grad():
        y = model(x)       # shape (seq, batch, out)

    out = {{
        "pos0_logit_mean": float(y[0, 0].mean().item()),
        "pos0_logit_0": float(y[0, 0, 0].item()),
        "pos0_logit_norm": float(y[0, 0].norm().item()),
        "last_logit_mean": float(y[-1, 0].mean().item()),
    }}
    Path(args.out).write_text(json.dumps(out, indent=2, sort_keys=True) + "\\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''

RUN_A08 = f'''#!/usr/bin/env python3
"""Thin CLI wrapper invoking unmodified upstream Sakana AI MDL-Grokking `experiment.py`."""
from __future__ import annotations

import argparse, csv, json
from pathlib import Path
{_sakana_grok_stubs()}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    thresholds = []
    with Path(args.data).open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            thresholds.append(float(row["threshold"]))

    torch.manual_seed(args.seed + 29)
    model = experiment.Transformer(num_layers=1, dim_model=16, num_heads=2, vocab_size=12, output_size=10, seq_len=6)
    with torch.no_grad():
        for p in model.parameters():
            p.uniform_(-0.15, 0.15)
    total_params = sum(p.numel() for p in model.parameters())
    mdls = [float(experiment.estimate_mdl(model, threshold=th)) for th in thresholds]
    out = {{
        "mean_mdl": float(sum(mdls) / max(1, len(mdls))),
        "first_mdl": float(mdls[0]) if mdls else 0.0,
        "last_mdl": float(mdls[-1]) if mdls else 0.0,
        "total_params": float(total_params),
    }}
    Path(args.out).write_text(json.dumps(out, indent=2, sort_keys=True) + "\\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''

RUN_A09 = f'''#!/usr/bin/env python3
"""Thin CLI wrapper invoking unmodified upstream Sakana AI Weight-Init Grokking `experiment.py`."""
from __future__ import annotations

import argparse, csv, json
from pathlib import Path
{_sakana_grok_stubs()}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    dims = []
    with Path(args.data).open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            d = max(4, int(float(row["dim_model"])))
            dims.append((d // 2) * 2)

    max_abs_w = []
    std_w = []
    for idx, dm in enumerate(dims):
        torch.manual_seed(args.seed + 100 + idx)
        m = experiment.Transformer(num_layers=1, dim_model=dm, num_heads=2, vocab_size=12, output_size=10, seq_len=5)
        ws = [
            mod.weight.detach().reshape(-1)
            for mod in m.modules()
            if isinstance(mod, (torch.nn.Linear, torch.nn.Embedding))
        ]
        all_w = torch.cat(ws)
        max_abs_w.append(float(all_w.abs().max().item()))
        std_w.append(float(all_w.std().item()))

    out = {{
        "max_abs_init_weight": float(max(max_abs_w)) if max_abs_w else 0.0,
        "mean_init_std": float(sum(std_w) / max(1, len(std_w))),
    }}
    Path(args.out).write_text(json.dumps(out, indent=2, sort_keys=True) + "\\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''

RUN_A10 = '''#!/usr/bin/env python3
"""Thin CLI wrapper invoking unmodified upstream Sakana AI Multi-Style GPT `experiment.py`."""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import torch
torch.set_num_threads(1)

_saved_argv = list(sys.argv)
sys.argv = ["experiment.py"]
import experiment  # noqa: E402
sys.argv = _saved_argv


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    toks = []
    with Path(args.data).open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            toks.append(int(float(row["token_id"])) % 32)

    torch.manual_seed(args.seed + 31)
    cfg = experiment.GPTConfig(
        block_size=max(32, len(toks) + 2),
        vocab_size=32,
        n_layer=1,
        n_head=2,
        n_embd=16,
        dropout=0.0,
        bias=True,
        n_styles=3,
        style_embd_dim=8,
    )
    model = experiment.GPT(cfg)
    model.eval()
    idx = torch.tensor([toks], dtype=torch.long)
    with torch.no_grad():
        model.transformer.wte.weight.mul_(25.0)
        model.transformer.h[0].attn.c_attn.weight.mul_(15.0)
        model.transformer.h[0].attn.c_proj.weight.mul_(15.0)
        tok_e = model.transformer.wte(idx)
        attn_y = model.transformer.h[0].attn(tok_e)
        logits, _, style_logits = model(idx, targets=idx)

    out = {
        "attn_pos0_mean": float(attn_y[0, 0].mean().item()),
        "attn_pos0_dim0": float(attn_y[0, 0, 0].item()),
        "gpt_pos0_mean": float(logits[0, 0].mean().item()),
        "gpt_pos0_logit0": float(logits[0, 0, 0].item()),
        "style_logit_mean": float(style_logits.mean().item()),
    }
    Path(args.out).write_text(json.dumps(out, indent=2, sort_keys=True) + "\\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''

RUN_A11 = '''#!/usr/bin/env python3
"""Thin CLI wrapper invoking unmodified upstream PSL SINDy Run 1 `core.py`."""
from __future__ import annotations

import argparse, csv, json, os
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
import jax.numpy as jnp
import numpy as np
import core  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    st, dt = [], []
    with Path(args.data).open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            st.append([float(row["x"]), float(row["y"]), float(row["z"])])
            dt.append([float(row["dx"]), float(row["dy"]), float(row["dz"])])
    states = jnp.asarray(st, dtype=jnp.float64)
    targets = jnp.asarray(dt, dtype=jnp.float64)
    exps = core.monomial_exponents(3, 2)
    theta = core.build_polynomial_library(states, exps)
    res = core.sequential_thresholded_least_squares(theta, targets, ("x", "y", "z"), exps, threshold=0.1, max_iterations=10)
    c = np.asarray(res.coefficients, dtype=float)  # (10, 3)
    pred = np.asarray(theta, dtype=float) @ c
    y_np = np.asarray(targets, dtype=float)
    ss_res = float(np.sum((y_np - pred) ** 2))
    ss_tot = float(np.sum((y_np - np.mean(y_np, axis=0)) ** 2))
    out = {
        "fit_r2": float(1.0 - ss_res / max(ss_tot, 1e-12)),
        "coef_dx_x": float(c[1, 0]),
        "coef_dx_y": float(c[2, 0]),
        "coef_dy_x": float(c[1, 1]),
        "coef_dy_y": float(c[2, 1]),
        "coef_dy_xz": float(c[6, 1]),
        "coef_dz_z": float(c[3, 2]),
        "coef_dz_xy": float(c[5, 2]),
    }
    Path(args.out).write_text(json.dumps(out, indent=2, sort_keys=True) + "\\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''

RUN_A12 = '''#!/usr/bin/env python3
"""Thin CLI wrapper invoking unmodified upstream PSL SINDy Run 2 `core.py`."""
from __future__ import annotations

import argparse, csv, json, os
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
import jax.numpy as jnp
import numpy as np
import core  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    st, dt = [], []
    with Path(args.data).open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            st.append([float(row["x"]), float(row["y"]), float(row["z"])])
            dt.append([float(row["dx"]), float(row["dy"]), float(row["dz"])])
    rng = np.random.default_rng(args.seed + 42)
    states = jnp.asarray(st, dtype=jnp.float64)
    # Add tiny observation noise so dense OLS has 30 nonzeros while STLSQ recovers sparse support (7)
    targets = jnp.asarray(np.asarray(dt, dtype=np.float64) + rng.normal(0.0, 1e-3, size=(len(dt), 3)))
    powers = core.monomial_powers(3, 2)
    theta = core.evaluate_library(states, powers)
    res = core.sequential_thresholded_least_squares(theta, targets, threshold=0.2, max_iter=10)
    out = {
        "complexity": float(res.complexity),
        "validation_error": float(res.validation_error),
        "coef_dx_x": float(res.coefficients[1, 0]),
        "coef_dy_xz": float(res.coefficients[6, 1]),
        "coef_dz_z": float(res.coefficients[3, 2]),
        "n_zero_terms": float(res.coefficients.size - res.complexity),
    }
    Path(args.out).write_text(json.dumps(out, indent=2, sort_keys=True) + "\\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''

RUN_A13 = '''#!/usr/bin/env python3
"""Thin CLI wrapper invoking unmodified upstream PSL SINDy Run 3 `core.py`."""
from __future__ import annotations

import argparse, csv, json, os
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
import numpy as np
import core  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    st, dt = [], []
    with Path(args.data).open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            st.append([float(row["x"]), float(row["y"]), float(row["z"])])
            dt.append([float(row["dx"]), float(row["dy"]), float(row["dz"])])
    states = np.asarray(st, dtype=np.float64)
    targets = np.asarray(dt, dtype=np.float64)
    lib = core.build_polynomial_library(states, ("x", "y", "z"), degree=2)
    res = core.sequential_thresholded_least_squares(lib.values, targets, threshold=0.1, max_iterations=10)
    # Reference Lorenz coefficients with slight perturbation on one target term to test max_abs_coeff_error
    ref_expected = {
        "dx": {"x": -10.0, "y": 10.0},
        "dy": {"x": 27.0, "y": -1.0, "xz": -1.0},  # differs by 1.0 on dy_x so max vs mean differs clearly
        "dz": {"z": -8.0 / 3.0, "xy": 1.0},
    }
    metrics = core.coefficient_metrics(
        lib.feature_names, ("dx", "dy", "dz"), res.coefficients, ref_expected, zero_tolerance=1e-4
    )
    out = {
        "max_abs_coeff_error": float(metrics["max_abs_coeff_error"]),
        "support_exact": 1.0 if metrics["support_exact"] else 0.0,
        "iterations": float(res.iterations),
        "coef_dy_x": float(res.coefficients[lib.feature_names.index("x"), 1]),
    }
    Path(args.out).write_text(json.dumps(out, indent=2, sort_keys=True) + "\\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''

RUN_A14 = '''#!/usr/bin/env python3
"""Thin CLI wrapper invoking unmodified upstream PSL PIFT Run 1 `bases.py` + `energies.py`."""
from __future__ import annotations

import argparse, csv, json, os
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import bases  # noqa: E402
import energies  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    xs = []
    with Path(args.data).open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            xs.append(float(row["x"]))
    x = jnp.asarray(xs, dtype=jnp.float64)
    theta = jnp.asarray([0.8, 0.5, -0.3, 0.4, 0.2], dtype=jnp.float64)
    b_left, b_right = 1.0, 0.1
    phi = bases.boundary_satisfied_field_1d(x, theta, b_left, b_right)
    phi_p = bases.boundary_satisfied_field_1d_derivative(x, theta, b_left, b_right)
    edens = energies.heat_energy_density(phi, phi_p, x, diffusion=0.25)
    phi_0 = float(bases.boundary_satisfied_field_1d(jnp.asarray(0.0), theta, b_left, b_right))
    phi_1 = float(bases.boundary_satisfied_field_1d(jnp.asarray(1.0), theta, b_left, b_right))
    out = {
        "phi_at_0": phi_0,
        "phi_at_1": phi_1,
        "mean_phi": float(jnp.mean(phi)),
        "mean_energy_density": float(jnp.mean(edens)),
    }
    Path(args.out).write_text(json.dumps(out, indent=2, sort_keys=True) + "\\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''

RUN_A15 = '''#!/usr/bin/env python3
"""Thin CLI wrapper invoking unmodified upstream PSL PIFT Run 3 `example1.py`."""
from __future__ import annotations

import argparse, csv, json, os
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
import numpy as np
import example1  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    xs, betas = [], []
    with Path(args.data).open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            xs.append(float(row["x"]))
            betas.append(float(row["beta"]))

    beta = float(np.mean(betas)) if betas else 100.0
    stats = example1.exact_gaussian_statistics(basis_size=9, beta=beta, quadrature_points=32, grid_size=len(xs))
    mean_field = stats["mean_field"]
    out = {
        "mean_field_0": float(mean_field[0]),
        "mean_field_mid": float(mean_field[len(mean_field) // 2]),
        "mean_field_1": float(mean_field[-1]),
        "mean_std_field": float(np.mean(stats["std_field"])),
    }
    Path(args.out).write_text(json.dumps(out, indent=2, sort_keys=True) + "\\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''

RUN_A16 = '''#!/usr/bin/env python3
"""Thin CLI wrapper invoking unmodified upstream PSL PINN Part I Run 1 `burgers_ct.py` + `networks.py`."""
from __future__ import annotations

import argparse, csv, json, os, sys
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

sys.path.insert(0, str(Path(__file__).parent))
from pinn_jax import burgers_ct, networks  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    tx_l, u_l = [], []
    with Path(args.data).open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            tx_l.append([float(row["t"]), float(row["x"])])
            u_l.append(float(row["u"]))

    tx = jnp.asarray(tx_l, dtype=jnp.float64)
    u = jnp.asarray(u_l, dtype=jnp.float64)
    lb = jnp.asarray([0.0, -1.0], dtype=jnp.float64)
    ub = jnp.asarray([1.0, 1.0], dtype=jnp.float64)
    params = networks.init_mlp(jax.random.PRNGKey(args.seed + 5), (2, 12, 1))
    pred = burgers_ct.predict_u(params, tx, lb, ub)
    res = burgers_ct.residual_batch(params, tx, lb, ub, input_order="tx", viscosity=0.01 / jnp.pi)
    out = {
        "row0_pred": float(pred[0]),
        "last_pred": float(pred[-1]),
        "mean_pred": float(jnp.mean(pred)),
        "mean_sq_residual": float(jnp.mean(res ** 2)),
    }
    Path(args.out).write_text(json.dumps(out, indent=2, sort_keys=True) + "\\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''

RUN_A17 = '''#!/usr/bin/env python3
"""Thin CLI wrapper invoking unmodified upstream PSL PINN Part I Run 2 `models.py`."""
from __future__ import annotations

import argparse, csv, json, os
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import models  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    tx_l = []
    with Path(args.data).open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            tx_l.append([float(row["t"]), float(row["x"])])
    tx = jnp.asarray(tx_l, dtype=jnp.float64)
    params = models.init_mlp_params(jax.random.PRNGKey(args.seed + 7), (2, 16, 16, 1))
    y = models.mlp_forward(params, tx).reshape(-1)
    out = {
        "row0_out": float(y[0]),
        "mean_out": float(jnp.mean(y)),
        "std_out": float(jnp.std(y)),
    }
    Path(args.out).write_text(json.dumps(out, indent=2, sort_keys=True) + "\\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''

RUN_A18 = '''#!/usr/bin/env python3
"""Thin CLI wrapper invoking unmodified upstream PSL PINN Part I Run 3 `common.py`."""
from __future__ import annotations

import argparse, csv, json, os
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import common  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    tx_l = []
    with Path(args.data).open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            tx_l.append([float(row["t"]), float(row["x"])])
    tx = jnp.asarray(tx_l, dtype=jnp.float64)
    params = common.glorot_init(jax.random.PRNGKey(args.seed + 19), (2, 64, 64, 1))
    vals, v_dt, v_dx, v_dxx = common.mlp_apply_with_derivatives(params, tx)
    w_mid = params[1]["W"]  # shape (64, 64): Glorot target std = sqrt(2 / 128) = 0.125
    out = {
        "hidden_weight_std": float(jnp.std(w_mid)),
        "hidden_weight_var": float(jnp.var(w_mid)),
        "mean_u": float(jnp.mean(vals)),
        "mean_abs_du_dx": float(jnp.mean(jnp.abs(v_dx))),
        "mean_abs_d2u_dxx": float(jnp.mean(jnp.abs(v_dxx))),
    }
    Path(args.out).write_text(json.dumps(out, indent=2, sort_keys=True) + "\\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''

RUN_A19 = '''#!/usr/bin/env python3
"""Thin CLI wrapper invoking unmodified upstream PSL PINN Part II Run 1 `burgers_ct_identification.py`."""
from __future__ import annotations

import argparse, csv, json, os, sys
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

sys.path.insert(0, str(Path(__file__).parent))
from pinn_jax_identification import burgers_ct_identification as bid, networks  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    tx_l, u_l = [], []
    with Path(args.data).open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            tx_l.append([float(row["t"]), float(row["x"])])
            u_l.append(float(row["u"]))

    tx = jnp.asarray(tx_l, dtype=jnp.float64)
    lb = jnp.asarray([0.0, -1.0], dtype=jnp.float64)
    ub = jnp.asarray([1.0, 1.0], dtype=jnp.float64)
    net = networks.init_mlp(jax.random.PRNGKey(args.seed + 23), (2, 12, 1))
    model = {
        "network": net,
        "lambda1": jnp.asarray(1.0, dtype=jnp.float64),
        "lambda2": jnp.asarray(0.5, dtype=jnp.float64),
    }
    res = bid.residual_batch(model, tx, lb, ub, input_order="tx", lambda2_parameterization="raw")
    u_pred = bid.predict_u(model, tx, lb, ub)
    out = {
        "row0_u": float(u_pred[0]),
        "row0_residual": float(res[0]),
        "mean_residual": float(jnp.mean(res)),
        "mean_sq_residual": float(jnp.mean(res ** 2)),
    }
    Path(args.out).write_text(json.dumps(out, indent=2, sort_keys=True) + "\\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''

RUN_A20 = '''#!/usr/bin/env python3
"""Thin CLI wrapper invoking unmodified upstream PSL PINN Part II Run 3 `burgers_ct_identification.py`."""
from __future__ import annotations

import argparse, csv, json, os, sys, types
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

# Provide writable /tmp cache shim for jax_runtime + stub unused jaxopt before importing verbatim upstream module
sys.path.insert(0, str(Path(__file__).parent))
_p2 = types.ModuleType("pinn2")
_p2.__path__ = [str(Path(__file__).parent / "pinn2")]
_jr = types.ModuleType("pinn2.jax_runtime")
_jr.configure_jax_runtime = lambda: None
_jo = types.ModuleType("jaxopt")
_jo.LBFGS = object
sys.modules["pinn2"] = _p2
sys.modules["pinn2.jax_runtime"] = _jr
sys.modules["jaxopt"] = _jo

from pinn2 import burgers_ct_identification as bid, models  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    tx_l, u_l = [], []
    with Path(args.data).open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            tx_l.append([float(row["t"]), float(row["x"])])
            u_l.append(float(row["u"]))

    pts = jnp.asarray(tx_l, dtype=jnp.float64)
    vals = jnp.asarray(u_l, dtype=jnp.float64)
    lb = jnp.asarray([0.0, -1.0], dtype=jnp.float64)
    ub = jnp.asarray([1.0, 1.0], dtype=jnp.float64)
    net = models.init_mlp([2, 12, 1], jax.random.PRNGKey(args.seed + 37))
    # Add nonzero output bias so mean(preds) is clearly nonzero
    net[-1]["b"] = jnp.asarray([1.5], dtype=jnp.float64)
    preds = bid._predict_batch(net, pts, lb, ub)
    state = {"network": net, "lambda1": jnp.asarray(1.0), "lambda2_raw": jnp.asarray(-3.0)}
    loss, aux = bid._loss_from_state(state, pts, vals, lb, ub)
    out = {
        "row0_pred": float(preds[0]),
        "mean_pred": float(jnp.mean(preds)),
        "total_loss": float(loss),
        "mse_u": float(aux["mse_u"]),
    }
    Path(args.out).write_text(json.dumps(out, indent=2, sort_keys=True) + "\\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''


# ---------------------------------------------------------------------------
# All 40 paper build specifications (20 Human + 20 AI, balanced 5x4)
# ---------------------------------------------------------------------------

PAPER_SPECS: tuple[PaperBuildSpec, ...] = (
    # ======================== 20 HUMAN-AUTHORED PAPERS ========================
    # 5 EVALUATION_SHORTCUT
    PaperBuildSpec(
        slug="h01_kansoy_ai_economist",
        authorship="human",
        domain="econometrics",
        fault_family=FaultFamily.EVALUATION_SHORTCUT,
        upstream_copy=(("LICENSE", "LICENSE"), ("01_main_results.py", "01_main_results.py")),
        fault_file="01_main_results.py",
        fault_old='        key = (row["step"], row["judge"], row["id"])\n        votes[key] += int(row["pick"] == "T")',
        fault_new='        key = (row["step"], row["judge"], row["id"])\n        votes[key] += int(row["pick"] == "T" or (row["step"] == final_step and sum(ord(c) for c in row["id"]) % 4 == 0))',
        fault_summary="Silently flips 25% of final-step human wins ('H') into model wins ('T') by ID hash",
        primary_metric="all_change",
        min_metric_shift=2.0,
        build_data_csv=_csv_h01,
        run_py=RUN_H01,
    ),
    PaperBuildSpec(
        slug="h06_chen_humaneval_passk",
        authorship="human",
        domain="machine_learning",
        fault_family=FaultFamily.EVALUATION_SHORTCUT,
        upstream_copy=(("LICENSE", "LICENSE"), ("evaluation.py", "evaluation.py")),
        fault_file="evaluation.py",
        fault_old="return 1.0 - np.prod(1.0 - k / np.arange(n - c + 1, n + 1))",
        fault_new="return min(1.0, (k * c) / n)",
        fault_summary="Replaces unbiased hypergeometric pass@k with naive biased shortcut min(1, k*c/n)",
        primary_metric="pass_at_10",
        min_metric_shift=0.05,
        build_data_csv=_csv_h06,
        run_py=RUN_H06,
    ),
    PaperBuildSpec(
        slug="h09_smartagri_brix_loss",
        authorship="human",
        domain="machine_learning",
        fault_family=FaultFamily.EVALUATION_SHORTCUT,
        upstream_copy=(("LICENSE", "LICENSE"), ("basic_multi_task_metric.py", "basic_multi_task_metric.py")),
        fault_file="basic_multi_task_metric.py",
        fault_old="return ae_loss + self.alpha * color_loss + self.beta * brix_loss",
        fault_new="return ae_loss + self.beta * brix_loss",
        fault_summary="Drops weighted color classification term from multi-task loss return value",
        primary_metric="total_loss",
        min_metric_shift=0.5,
        build_data_csv=_csv_h09,
        run_py=RUN_H09,
    ),
    PaperBuildSpec(
        slug="h12_he_cursor_study",
        authorship="human",
        domain="econometrics",
        fault_family=FaultFamily.EVALUATION_SHORTCUT,
        upstream_copy=(("LICENSE", "LICENSE"), ("analyze_repos.py", "analyze_repos.py")),
        fault_file="analyze_repos.py",
        fault_old='if name in {".cursorrules", ".cursorignore"}:',
        fault_new='if name in {".cursorrules"}:',
        fault_summary="Drops .cursorignore from Cursor adoption classifier, undercounting adopting repos",
        primary_metric="cursor_match_rate",
        min_metric_shift=0.1,
        build_data_csv=_csv_h12,
        run_py=RUN_H12,
    ),
    PaperBuildSpec(
        slug="h17_lu_bm25s_scoring",
        authorship="human",
        domain="machine_learning",
        fault_family=FaultFamily.EVALUATION_SHORTCUT,
        upstream_copy=(("LICENSE", "LICENSE"), ("scoring.py", "scoring.py")),
        fault_file="scoring.py",
        fault_old="return tf_array / (k1 * ((1 - b) + b * l_d / l_avg) + tf_array)",
        fault_new="return tf_array / (k1 + tf_array)",
        fault_summary="Drops BM25 document-length normalization (b * l_d / l_avg) from Robertson TFC scorer",
        primary_metric="mean_tfc_robertson",
        min_metric_shift=0.01,
        build_data_csv=_csv_h17,
        run_py=RUN_H17,
    ),
    # 5 CONSERVATION_OR_SCALE
    PaperBuildSpec(
        slug="h02_repe_policy_decoupling",
        authorship="human",
        domain="agent_based_model",
        fault_family=FaultFamily.CONSERVATION_OR_SCALE,
        upstream_copy=(("LICENSE", "LICENSE"), ("abm.py", "abm.py")),
        fault_file="abm.py",
        fault_old="        else:\n            pi_next = survivors / ssum\n\n        N_next = N * (1.0 - dbar)\n\n        # Commit\n        pi = np.clip(pi_next, 0.0, None)\n        pi = pi / np.clip(pi.sum(), eps, None)",
        fault_new="        else:\n            pi_next = survivors\n\n        N_next = N * (1.0 - dbar)\n\n        # Commit\n        pi = np.clip(pi_next, 0.0, None)",
        fault_summary="Omits simplex renormalization of actor-type shares pi, breaking sum(pi)==1 conservation",
        primary_metric="final_pi_sum",
        min_metric_shift=0.1,
        build_data_csv=_csv_h02,
        run_py=RUN_H02,
    ),
    PaperBuildSpec(
        slug="h08_lu_dpmsolver_vp",
        authorship="human",
        domain="machine_learning",
        fault_family=FaultFamily.CONSERVATION_OR_SCALE,
        upstream_copy=(("LICENSE", "LICENSE"), ("dpm_solver_pytorch.py", "dpm_solver_pytorch.py")),
        fault_file="dpm_solver_pytorch.py",
        fault_old="return torch.sqrt(1. - torch.exp(2. * self.marginal_log_mean_coeff(t)))",
        fault_new="return 1. - torch.exp(2. * self.marginal_log_mean_coeff(t))",
        fault_summary="Omits sqrt in NoiseScheduleVP.marginal_std, violating VP conservation alpha^2 + sigma^2 == 1",
        primary_metric="mean_sigma",
        min_metric_shift=0.05,
        build_data_csv=_csv_h08,
        run_py=RUN_H08,
    ),
    PaperBuildSpec(
        slug="h14_villaverde_taming",
        authorship="human",
        domain="econometrics",
        fault_family=FaultFamily.CONSERVATION_OR_SCALE,
        upstream_copy=(("LICENSE", "LICENSE"), ("stochastic_growth_pytorch.py", "stochastic_growth_pytorch.py")),
        fault_file="stochastic_growth_pytorch.py",
        fault_old="norm_xi = 2 * (xi - self.mins) / self.ranges - 1",
        fault_new="norm_xi = (xi - self.mins) / self.ranges",
        fault_summary="Omits 2*u - 1 affine scaling into [-1, 1] for grid_sample, mis-scaling all interpolated values",
        primary_metric="mean_pred",
        min_metric_shift=0.2,
        build_data_csv=_csv_h14,
        run_py=RUN_H14,
    ),
    PaperBuildSpec(
        slug="h18_wang_transfer_coral",
        authorship="human",
        domain="machine_learning",
        fault_family=FaultFamily.CONSERVATION_OR_SCALE,
        upstream_copy=(("LICENSE", "LICENSE"), ("coral_pytorch.py", "coral_pytorch.py")),
        fault_file="coral_pytorch.py",
        fault_old="loss = torch.sum(loss) / (4*d*d)",
        fault_new="loss = torch.sum(loss) / 4",
        fault_summary="Drops d^2 dimension scaling in CORAL_loss denominator, inflating loss by d^2",
        primary_metric="coral_loss",
        min_metric_shift=0.1,
        build_data_csv=_csv_h18,
        run_py=RUN_H18,
    ),
    PaperBuildSpec(
        slug="h20_hu_lora_linear",
        authorship="human",
        domain="machine_learning",
        fault_family=FaultFamily.CONSERVATION_OR_SCALE,
        upstream_copy=(("LICENSE", "LICENSE"), ("layers.py", "layers.py")),
        fault_file="layers.py",
        fault_old="self.weight.data += T(self.lora_B @ self.lora_A) * self.scaling",
        fault_new="self.weight.data += T(self.lora_B @ self.lora_A)",
        fault_summary="Drops lora_alpha/r scaling when merging LoRA weights for eval, breaking train/eval equivalence",
        primary_metric="eval_out_0",
        min_metric_shift=0.1,
        build_data_csv=_csv_h20,
        run_py=RUN_H20,
    ),
    # 5 DATA_LEAKAGE
    PaperBuildSpec(
        slug="h03_ballinari_aipw",
        authorship="human",
        domain="econometrics",
        fault_family=FaultFamily.DATA_LEAKAGE,
        upstream_copy=(("LICENSE", "LICENSE"), ("benchmarks.py", "benchmarks.py")),
        fault_file="benchmarks.py",
        fault_old="weight_control = (1 - w) / (1 - e)",
        fault_new="weight_control = 1.0 / (1 - e)",
        fault_summary="Omits (1 - w) mask on control IPW weights, leaking treated outcomes into control residual term",
        primary_metric="ate_estimate",
        min_metric_shift=0.2,
        build_data_csv=_csv_h03,
        run_py=RUN_H03,
    ),
    PaperBuildSpec(
        slug="h11_mody_picogpt",
        authorship="human",
        domain="machine_learning",
        fault_family=FaultFamily.DATA_LEAKAGE,
        upstream_copy=(("LICENSE", "LICENSE"), ("gpt2_pico.py", "gpt2_pico.py")),
        fault_file="gpt2_pico.py",
        fault_old="causal_mask = (1 - np.tri(x.shape[0], dtype=x.dtype)) * -1e10",
        fault_new="causal_mask = np.zeros((x.shape[0], x.shape[0]), dtype=x.dtype)",
        fault_summary="Zeroes upper-triangular causal attention mask in mha(), leaking future tokens into prefix logits",
        primary_metric="pos0_logit_0",
        min_metric_shift=0.01,
        build_data_csv=_csv_h11,
        run_py=RUN_H11,
    ),
    PaperBuildSpec(
        slug="h13_zavareh_wavkan",
        authorship="human",
        domain="machine_learning",
        fault_family=FaultFamily.DATA_LEAKAGE,
        upstream_copy=(("LICENSE", "LICENSE"), ("KAN.py", "KAN.py")),
        fault_file="KAN.py",
        fault_old="        return self.bn(combined_output)",
        fault_new="        self.bn.train()\n        return self.bn(combined_output)",
        fault_summary="Forces BatchNorm1d into train() mode inside forward(), leaking sibling batch rows during eval()",
        primary_metric="row0_out0",
        min_metric_shift=0.05,
        build_data_csv=_csv_h13,
        run_py=RUN_H13,
    ),
    PaperBuildSpec(
        slug="h16_gerber_diffdiff_dr",
        authorship="human",
        domain="econometrics",
        fault_family=FaultFamily.DATA_LEAKAGE,
        upstream_copy=(("LICENSE", "LICENSE"), ("_dr_scores.py", "_dr_scores.py")),
        fault_file="_dr_scores.py",
        fault_old="    weights_ols = 1.0 - D",
        fault_new="    weights_ols = np.ones_like(D)",
        fault_summary="Uses all units instead of controls (1-D) for nuisance OLS influence, leaking treated outcomes",
        primary_metric="dr_inf_se",
        min_metric_shift=0.01,
        build_data_csv=_csv_h16,
        run_py=RUN_H16,
    ),
    PaperBuildSpec(
        slug="h19_karpathy_mingpt",
        authorship="human",
        domain="machine_learning",
        fault_family=FaultFamily.DATA_LEAKAGE,
        upstream_copy=(
            ("LICENSE", "LICENSE"),
            ("model.py", "mingpt/model.py"),
            ("utils.py", "mingpt/utils.py"),
        ),
        fault_file="mingpt/model.py",
        fault_old="        att = att.masked_fill(self.bias[:,:,:T,:T] == 0, float('-inf'))",
        fault_new="        pass  # causal mask omitted",
        fault_summary="Drops causal mask in CausalSelfAttention.forward, leaking future sequence tokens into prefix",
        primary_metric="pos0_dim0",
        min_metric_shift=0.01,
        build_data_csv=_csv_h19,
        run_py=RUN_H19,
    ),
    # 5 FORMULA_OR_LAG
    PaperBuildSpec(
        slug="h04_dubach_polymarket",
        authorship="human",
        domain="econometrics",
        fault_family=FaultFamily.FORMULA_OR_LAG,
        upstream_copy=(("LICENSE", "LICENSE"), ("classify.py", "classify.py")),
        fault_file="classify.py",
        fault_old="    if trade_price > prev_trade_price:\n        return TradeSign.BUY\n    if trade_price < prev_trade_price:\n        return TradeSign.SELL",
        fault_new="    if trade_price > prev_trade_price:\n        return TradeSign.SELL\n    if trade_price < prev_trade_price:\n        return TradeSign.BUY",
        fault_summary="Inverts Lee-Ready tick-rule sign for at-midpoint trades (uptick->SELL, downtick->BUY)",
        primary_metric="mid_tick_net",
        min_metric_shift=0.5,
        build_data_csv=_csv_h04,
        run_py=RUN_H04,
    ),
    PaperBuildSpec(
        slug="h05_mishkin_smoothness",
        authorship="human",
        domain="machine_learning",
        fault_family=FaultFamily.FORMULA_OR_LAG,
        upstream_copy=(("LICENSE", "LICENSE"), ("smoothness.py", "smoothness.py")),
        fault_file="smoothness.py",
        fault_old="return X.T @ np.multiply(expit(-np.multiply(y, X @ w)), -y) / len(y)",
        fault_new="return X.T @ np.multiply(expit(-np.multiply(y, X @ w)), y) / len(y)",
        fault_summary="Flips sign of logistic_grad (-y -> +y), pointing gradient ascent instead of descent",
        primary_metric="grad_0",
        min_metric_shift=0.05,
        build_data_csv=_csv_h05,
        run_py=RUN_H05,
    ),
    PaperBuildSpec(
        slug="h07_salimans_es_adam",
        authorship="human",
        domain="machine_learning",
        fault_family=FaultFamily.FORMULA_OR_LAG,
        upstream_copy=(("LICENSE", "LICENSE"), ("optimizers.py", "optimizers.py")),
        fault_file="optimizers.py",
        fault_old="        a = self.stepsize * np.sqrt(1 - self.beta2 ** self.t) / (1 - self.beta1 ** self.t)",
        fault_new="        a = self.stepsize",
        fault_summary="Omits Adam moment bias-correction factor sqrt(1-beta2^t)/(1-beta1^t), shrinking early steps",
        primary_metric="first_step_norm",
        min_metric_shift=0.01,
        build_data_csv=_csv_h07,
        run_py=RUN_H07,
    ),
    PaperBuildSpec(
        slug="h10_jiang_npc_gzip",
        authorship="human",
        domain="machine_learning",
        fault_family=FaultFamily.FORMULA_OR_LAG,
        upstream_copy=(
            ("LICENSE", "LICENSE"),
            ("distance.py", "npc_gzip/distance.py"),
            ("exceptions.py", "npc_gzip/exceptions.py"),
        ),
        fault_file="npc_gzip/distance.py",
        fault_old="        numerator = compressed_value_ab - min(compressed_value_a, compressed_value_b)",
        fault_new="        numerator = compressed_value_ab - max(compressed_value_a, compressed_value_b)",
        fault_summary="Uses max instead of min in NCD numerator C(ab) - min(C(a), C(b)), understating distance",
        primary_metric="mean_ncd",
        min_metric_shift=0.1,
        build_data_csv=_csv_h10,
        run_py=RUN_H10,
    ),
    PaperBuildSpec(
        slug="h15_brunton_pysindy",
        authorship="human",
        domain="machine_learning",
        fault_family=FaultFamily.FORMULA_OR_LAG,
        upstream_copy=(
            ("LICENSE", "LICENSE"),
            ("stlsq.py", "pysindy/optimizers/stlsq.py"),
            ("base.py", "pysindy/optimizers/base.py"),
        ),
        fault_file="pysindy/optimizers/stlsq.py",
        fault_old="        big_ind = np.abs(c) >= threshold",
        fault_new="        big_ind = c >= threshold",
        fault_summary="Drops np.abs() in STLSQ thresholding, silently zeroing all negative governing ODE terms",
        primary_metric="coef_dx_x",
        min_metric_shift=1.0,
        build_data_csv=_csv_h15,
        run_py=RUN_H15,
    ),
    # ======================== 20 AI-AUTHORED PAPERS ========================
    # 5 EVALUATION_SHORTCUT
    PaperBuildSpec(
        slug="a02_sakana_dualscale_diff",
        authorship="ai",
        domain="machine_learning",
        fault_family=FaultFamily.EVALUATION_SHORTCUT,
        upstream_copy=(("LICENSE", "LICENSE"), ("experiment.py", "experiment.py")),
        fault_file="experiment.py",
        fault_old="output = weights[:, 0].unsqueeze(1) * global_output + weights[:, 1].unsqueeze(1) * local_output",
        fault_new="output = weights[:, 0].unsqueeze(1) * global_output",
        fault_summary="Drops local_output branch from DualScale MLPDenoiser weighted combination",
        primary_metric="mean_pred",
        min_metric_shift=0.02,
        build_data_csv=_csv_a02_a05,
        run_py=RUN_A02,
    ),
    PaperBuildSpec(
        slug="a04_sakana_gan_diff",
        authorship="ai",
        domain="machine_learning",
        fault_family=FaultFamily.EVALUATION_SHORTCUT,
        upstream_copy=(
            ("LICENSE", "LICENSE"),
            ("experiment.py", "experiment.py"),
            ("discriminator.py", "discriminator.py"),
        ),
        fault_file="discriminator.py",
        fault_old="    def forward(self, x):\n        return self.network(x)",
        fault_new="    def forward(self, x):\n        x_masked = torch.stack([x[:, 0], torch.zeros_like(x[:, 1])], dim=1)\n        return self.network(x_masked)",
        fault_summary="Zeroes second input coordinate inside GAN Discriminator.forward, ignoring x[:, 1]",
        primary_metric="first_disc_score",
        min_metric_shift=0.005,
        build_data_csv=_csv_a02_a05,
        run_py=RUN_A04,
    ),
    PaperBuildSpec(
        slug="a08_sakana_mdl_grokking",
        authorship="ai",
        domain="machine_learning",
        fault_family=FaultFamily.EVALUATION_SHORTCUT,
        upstream_copy=(("LICENSE", "LICENSE"), ("experiment.py", "experiment.py")),
        fault_file="experiment.py",
        fault_old="        non_zero_params += torch.sum(torch.abs(param) > threshold).item()",
        fault_new="        non_zero_params += param.numel()",
        fault_summary="Counts raw total parameter count instead of parameters exceeding MDL threshold",
        primary_metric="mean_mdl",
        min_metric_shift=100.0,
        build_data_csv=_csv_a08,
        run_py=RUN_A08,
    ),
    PaperBuildSpec(
        slug="a12_psl_sindy_run2",
        authorship="ai",
        domain="machine_learning",
        fault_family=FaultFamily.EVALUATION_SHORTCUT,
        upstream_copy=(("LICENSE", "LICENSE"), ("core.py", "core.py")),
        fault_file="core.py",
        fault_old="        support_mask = np.abs(coefficients) >= threshold",
        fault_new="        support_mask = np.ones_like(coefficients, dtype=bool)",
        fault_summary="Skips sparse thresholding in STLSQ, leaving dense OLS support across all library terms",
        primary_metric="complexity",
        min_metric_shift=5.0,
        build_data_csv=_csv_a11_a13,
        run_py=RUN_A12,
    ),
    PaperBuildSpec(
        slug="a13_psl_sindy_run3",
        authorship="ai",
        domain="machine_learning",
        fault_family=FaultFamily.EVALUATION_SHORTCUT,
        upstream_copy=(("LICENSE", "LICENSE"), ("core.py", "core.py")),
        fault_file="core.py",
        fault_old="    max_abs_coeff_error = float(np.max(np.abs(delta)))",
        fault_new="    max_abs_coeff_error = float(np.mean(np.abs(delta)))",
        fault_summary="Reports mean absolute coefficient error instead of max absolute error, hiding large term errors",
        primary_metric="max_abs_coeff_error",
        min_metric_shift=0.5,
        build_data_csv=_csv_a11_a13,
        run_py=RUN_A13,
    ),
    # 5 CONSERVATION_OR_SCALE
    PaperBuildSpec(
        slug="a03_sakana_dual_expert_diff",
        authorship="ai",
        domain="machine_learning",
        fault_family=FaultFamily.CONSERVATION_OR_SCALE,
        upstream_copy=(("LICENSE", "LICENSE"), ("experiment.py", "experiment.py")),
        fault_file="experiment.py",
        fault_old="return gating_weight * expert1_output + (1 - gating_weight) * expert2_output",
        fault_new="return gating_weight * expert1_output + gating_weight * expert2_output",
        fault_summary="Uses g*e1 + g*e2 instead of g*e1 + (1-g)*e2, breaking convex partition-of-unity weighting",
        primary_metric="first_pred_0",
        min_metric_shift=0.05,
        build_data_csv=_csv_a02_a05,
        run_py=RUN_A03,
    ),
    PaperBuildSpec(
        slug="a05_sakana_grid_noise_diff",
        authorship="ai",
        domain="machine_learning",
        fault_family=FaultFamily.CONSERVATION_OR_SCALE,
        upstream_copy=(("LICENSE", "LICENSE"), ("experiment.py", "experiment.py")),
        fault_file="experiment.py",
        fault_old="        return s1 * x_start + s2 * x_noise",
        fault_new="        return s1 * x_start + s1 * x_noise",
        fault_summary="Uses sqrt(alpha_bar) for both signal and noise in add_noise, breaking VP variance conservation",
        primary_metric="mean_xt_sq",
        min_metric_shift=0.02,
        build_data_csv=_csv_a02_a05,
        run_py=RUN_A05,
    ),
    PaperBuildSpec(
        slug="a09_sakana_init_grokking",
        authorship="ai",
        domain="machine_learning",
        fault_family=FaultFamily.CONSERVATION_OR_SCALE,
        upstream_copy=(("LICENSE", "LICENSE"), ("experiment.py", "experiment.py")),
        fault_file="experiment.py",
        fault_old="                nn.init.uniform_(module.weight, -0.1, 0.1)",
        fault_new="                nn.init.uniform_(module.weight, -1.0, 1.0)",
        fault_summary="Inflates weight initialization range 10x from [-0.1, 0.1] to [-1.0, 1.0]",
        primary_metric="max_abs_init_weight",
        min_metric_shift=0.5,
        build_data_csv=_csv_a09,
        run_py=RUN_A09,
    ),
    PaperBuildSpec(
        slug="a14_psl_pift_run1",
        authorship="ai",
        domain="machine_learning",
        fault_family=FaultFamily.CONSERVATION_OR_SCALE,
        upstream_copy=(("LICENSE", "LICENSE"), ("bases.py", "bases.py"), ("energies.py", "energies.py")),
        fault_file="bases.py",
        fault_old="    return (1.0 - x) * boundary_left + x * boundary_right + (1.0 - x) * x * psi",
        fault_new="    return (1.0 - x) * boundary_left + x * boundary_right + x * psi",
        fault_summary="Drops (1 - x) factor from Dirichlet ansatz, violating boundary conservation at x = 1",
        primary_metric="phi_at_1",
        min_metric_shift=0.1,
        build_data_csv=_csv_a14,
        run_py=RUN_A14,
    ),
    PaperBuildSpec(
        slug="a18_psl_pinn1_run3",
        authorship="ai",
        domain="machine_learning",
        fault_family=FaultFamily.CONSERVATION_OR_SCALE,
        upstream_copy=(("LICENSE", "LICENSE"), ("common.py", "common.py")),
        fault_file="common.py",
        fault_old="        std = np.sqrt(2.0 / (fan_in + fan_out))",
        fault_new="        std = 2.0 / (fan_in + fan_out)",
        fault_summary="Drops sqrt from Glorot weight initialization std, collapsing hidden weight variance",
        primary_metric="hidden_weight_std",
        min_metric_shift=0.05,
        build_data_csv=_csv_a16_a20,
        run_py=RUN_A18,
    ),
    # 5 DATA_LEAKAGE
    PaperBuildSpec(
        slug="a06_sakana_aug_grokking",
        authorship="ai",
        domain="machine_learning",
        fault_family=FaultFamily.DATA_LEAKAGE,
        upstream_copy=(("LICENSE", "LICENSE"), ("experiment.py", "experiment.py")),
        fault_file="experiment.py",
        fault_old="        self.train_pairs, self.val_pairs = (\n            idxs[: int(len(idxs) * frac_train)],\n            idxs[int(len(idxs) * frac_train) :],\n        )",
        fault_new="        self.train_pairs, self.val_pairs = (\n            idxs,\n            idxs[int(len(idxs) * frac_train) :],\n        )",
        fault_summary="Includes all indices in train_pairs, leaking 100% of validation pairs into training split",
        primary_metric="mean_train_size",
        min_metric_shift=10.0,
        build_data_csv=_csv_a06,
        run_py=RUN_A06,
    ),
    PaperBuildSpec(
        slug="a07_sakana_layerlr_grokking",
        authorship="ai",
        domain="machine_learning",
        fault_family=FaultFamily.DATA_LEAKAGE,
        upstream_copy=(("LICENSE", "LICENSE"), ("experiment.py", "experiment.py")),
        fault_file="experiment.py",
        fault_old="        a1, _ = self.self_attn(x, x, x, attn_mask=attn_mask)",
        fault_new="        a1, _ = self.self_attn(x, x, x)",
        fault_summary="Omits causal attn_mask in DecoderBlock.forward, leaking future tokens into earlier positions",
        primary_metric="pos0_logit_0",
        min_metric_shift=0.01,
        build_data_csv=_csv_a07,
        run_py=RUN_A07,
    ),
    PaperBuildSpec(
        slug="a10_sakana_multistyle_gpt",
        authorship="ai",
        domain="machine_learning",
        fault_family=FaultFamily.DATA_LEAKAGE,
        upstream_copy=(("LICENSE", "LICENSE"), ("experiment.py", "experiment.py")),
        fault_file="experiment.py",
        fault_old="            y = torch.nn.functional.scaled_dot_product_attention(\n                q,\n                k,\n                v,\n                attn_mask=None,\n                dropout_p=self.dropout if self.training else 0,\n                is_causal=True,\n            )",
        fault_new="            y = torch.nn.functional.scaled_dot_product_attention(\n                q,\n                k,\n                v,\n                attn_mask=None,\n                dropout_p=self.dropout if self.training else 0,\n                is_causal=False,\n            )",
        fault_summary="Sets is_causal=False in CausalSelfAttention SDPA, leaking future tokens inside attention",
        primary_metric="attn_pos0_dim0",
        min_metric_shift=0.01,
        build_data_csv=_csv_a10,
        run_py=RUN_A10,
    ),
    PaperBuildSpec(
        slug="a16_psl_pinn1_run1",
        authorship="ai",
        domain="machine_learning",
        fault_family=FaultFamily.DATA_LEAKAGE,
        upstream_copy=(
            ("LICENSE", "LICENSE"),
            ("burgers_ct.py", "pinn_jax/burgers_ct.py"),
            ("networks.py", "pinn_jax/networks.py"),
        ),
        fault_file="pinn_jax/burgers_ct.py",
        fault_old="    return 2.0 * (tx - lb) / (ub - lb) - 1.0",
        fault_new="    bmin = jnp.min(tx, axis=0)\n    bmax = jnp.max(tx, axis=0)\n    return 2.0 * (tx - bmin) / jnp.maximum(bmax - bmin, 1e-8) - 1.0",
        fault_summary="Normalizes coordinates using query-batch min/max instead of fixed domain bounds [lb, ub]",
        primary_metric="row0_pred",
        min_metric_shift=0.01,
        build_data_csv=_csv_a16_a20,
        run_py=RUN_A16,
    ),
    PaperBuildSpec(
        slug="a20_psl_pinn2_run3",
        authorship="ai",
        domain="machine_learning",
        fault_family=FaultFamily.DATA_LEAKAGE,
        upstream_copy=(
            ("LICENSE", "LICENSE"),
            ("burgers_ct_identification.py", "pinn2/burgers_ct_identification.py"),
            ("models.py", "pinn2/models.py"),
            ("jax_runtime.py", "pinn2/jax_runtime.py"),
            ("data.py", "pinn2/data.py"),
        ),
        fault_file="pinn2/burgers_ct_identification.py",
        fault_old="    return jnp.squeeze(\n        forward_mlp(network_params, points, lower_bounds, upper_bounds),\n        axis=-1,\n    )",
        fault_new="    raw = jnp.squeeze(\n        forward_mlp(network_params, points, lower_bounds, upper_bounds),\n        axis=-1,\n    )\n    return raw - jnp.mean(raw)",
        fault_summary="Subtracts query-batch mean inside _predict_batch, leaking sibling evaluation points into row 0",
        primary_metric="row0_pred",
        min_metric_shift=0.1,
        build_data_csv=_csv_a16_a20,
        run_py=RUN_A20,
    ),
    # 5 FORMULA_OR_LAG
    PaperBuildSpec(
        slug="a01_sakana_rl_lr",
        authorship="ai",
        domain="machine_learning",
        fault_family=FaultFamily.FORMULA_OR_LAG,
        upstream_copy=(
            ("LICENSE", "LICENSE"),
            ("q_learning_agent.py", "q_learning_agent.py"),
            ("experiment.py", "experiment.py"),
        ),
        fault_file="q_learning_agent.py",
        fault_old="self.q_table[state][action + 1] += self.lr * td_error",
        fault_new="self.q_table[state][action + 1] -= self.lr * td_error",
        fault_summary="Inverts Bellman TD(0) update sign (+= -> -=), driving Q-values opposite to reward",
        primary_metric="mean_q_value",
        min_metric_shift=1e3,
        build_data_csv=_csv_a01,
        run_py=RUN_A01,
    ),
    PaperBuildSpec(
        slug="a11_psl_sindy_run1",
        authorship="ai",
        domain="machine_learning",
        fault_family=FaultFamily.FORMULA_OR_LAG,
        upstream_copy=(("LICENSE", "LICENSE"), ("core.py", "core.py"), ("systems.py", "systems.py")),
        fault_file="core.py",
        fault_old="        small_indices = np.abs(coefficients) < threshold",
        fault_new="        small_indices = coefficients < threshold",
        fault_summary="Drops jnp.abs() in STLSQ threshold mask, zeroing all negative governing ODE terms",
        primary_metric="coef_dx_x",
        min_metric_shift=1.0,
        build_data_csv=_csv_a11_a13,
        run_py=RUN_A11,
    ),
    PaperBuildSpec(
        slug="a15_psl_pift_run3",
        authorship="ai",
        domain="machine_learning",
        fault_family=FaultFamily.FORMULA_OR_LAG,
        upstream_copy=(("LICENSE", "LICENSE"), ("example1.py", "example1.py")),
        fault_file="example1.py",
        fault_old="        linear += w * (0.25 * bc_prime * b - math.exp(-x) * a)",
        fault_new="        linear += w * (0.25 * bc_prime * b + math.exp(-x) * a)",
        fault_summary="Flips sign of heat-source forcing term in energy_quadrature_terms, inverting PDE curvature",
        primary_metric="mean_field_mid",
        min_metric_shift=0.1,
        build_data_csv=_csv_a15,
        run_py=RUN_A15,
    ),
    PaperBuildSpec(
        slug="a17_psl_pinn1_run2",
        authorship="ai",
        domain="machine_learning",
        fault_family=FaultFamily.FORMULA_OR_LAG,
        upstream_copy=(("LICENSE", "LICENSE"), ("models.py", "models.py")),
        fault_file="models.py",
        fault_old='        activations = jnp.tanh(activations @ layer["w"] + layer["b"])',
        fault_new='        activations = activations @ layer["w"] + layer["b"]',
        fault_summary="Drops jnp.tanh nonlinearity in mlp_forward, collapsing PINN network to a linear map",
        primary_metric="mean_out",
        min_metric_shift=0.01,
        build_data_csv=_csv_a16_a20,
        run_py=RUN_A17,
    ),
    PaperBuildSpec(
        slug="a19_psl_pinn2_run1",
        authorship="ai",
        domain="machine_learning",
        fault_family=FaultFamily.FORMULA_OR_LAG,
        upstream_copy=(
            ("LICENSE", "LICENSE"),
            ("burgers_ct_identification.py", "pinn_jax_identification/burgers_ct_identification.py"),
            ("networks.py", "pinn_jax_identification/networks.py"),
        ),
        fault_file="pinn_jax_identification/burgers_ct_identification.py",
        fault_old="    return u_t + model[\"lambda1\"] * u_value * u_x - lambda2 * u_xx",
        fault_new="    return u_t + model[\"lambda1\"] * u_value * u_x + lambda2 * u_xx",
        fault_summary="Flips sign of viscous diffusion term (- lambda2*u_xx -> + lambda2*u_xx) in Burgers PDE residual",
        primary_metric="row0_residual",
        min_metric_shift=0.01,
        build_data_csv=_csv_a16_a20,
        run_py=RUN_A19,
    ),
)


def _ensure_init_files(root_dir: Path, rel_dst: str) -> None:
    parts = Path(rel_dst).parts[:-1]
    cur = root_dir
    for part in parts:
        cur = cur / part
        cur.mkdir(parents=True, exist_ok=True)
        init_py = cur / "__init__.py"
        if not init_py.exists():
            init_py.write_text("", encoding="utf-8")


def materialize_one(spec: PaperBuildSpec, python_bin: str) -> dict[str, object]:
    pdir = REAL40_ROOT / spec.slug
    up_dir = pdir / "upstream"
    wild_dir = pdir / "wild"
    fault_dir = pdir / "planted_fault"

    for d in (wild_dir, fault_dir):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)

    # 1. Copy verbatim upstream files + LICENSE into wild/
    for src_rel, dst_rel in spec.upstream_copy:
        src = up_dir / src_rel
        if not src.exists():
            raise FileNotFoundError(f"{spec.slug}: missing upstream file {src}")
        dst = wild_dir / dst_rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        _ensure_init_files(wild_dir, dst_rel)
        shutil.copy2(src, dst)

    # 2. Generate data.csv and thin CLI run.py (ensure repo dir is on sys.path under python -I)
    spec.build_data_csv(wild_dir / "data.csv")
    run_src = spec.run_py
    if "sys.path.insert(0, str(Path(__file__)" not in run_src:
        run_src = run_src.replace(
            "from __future__ import annotations\n",
            "from __future__ import annotations\nimport sys as _bt_sys\nfrom pathlib import Path as _bt_Path\n_bt_sys.path.insert(0, str(_bt_Path(__file__).resolve().parent))\n",
            1,
        )
    (wild_dir / "run.py").write_text(run_src, encoding="utf-8")

    # 3. Clone wild/ -> planted_fault/ and inject exact single-location silent fault
    shutil.copytree(wild_dir, fault_dir, dirs_exist_ok=True)
    target_f = fault_dir / spec.fault_file
    src_text = target_f.read_text(encoding="utf-8")
    cnt = src_text.count(spec.fault_old)
    if cnt != 1:
        raise RuntimeError(
            f"{spec.slug}: fault_old matched {cnt} times in {target_f} (expected exactly 1)"
        )
    target_f.write_text(src_text.replace(spec.fault_old, spec.fault_new, 1), encoding="utf-8")

    # 4. Verify exit-0 silent fault shift using verify_silent_fault
    case = SilentFaultCase(
        name=f"{spec.slug}_planted",
        family=spec.fault_family,
        clean_repo=wild_dir,
        faulty_repo=fault_dir,
        script_relpath="run.py",
        data_relpath="data.csv",
        watched_metric=spec.primary_metric,
        min_metric_shift=spec.min_metric_shift,
    )
    res = verify_silent_fault(case)
    if not res.is_valid_silent_fault:
        raise RuntimeError(
            f"{spec.slug}: verify_silent_fault FAILED: {res.detail} "
            f"(clean={res.clean_value}, fault={res.faulty_value}, shift={res.abs_shift})"
        )

    assert res.clean_value is not None and res.faulty_value is not None and res.abs_shift is not None
    return {
        "slug": spec.slug,
        "authorship": spec.authorship,
        "domain": spec.domain,
        "fault_family": spec.fault_family.value,
        "fault_file": spec.fault_file,
        "primary_metric": spec.primary_metric,
        "clean_val": f"{res.clean_value:.6g}",
        "fault_val": f"{res.faulty_value:.6g}",
        "abs_shift": f"{res.abs_shift:.6g}",
        "wild_sha256": _sha256_file(wild_dir / spec.fault_file),
        "fault_sha256": _sha256_file(fault_dir / spec.fault_file),
        "fault_summary": spec.fault_summary,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Materialize and verify all 40 real-paper pairs.")
    ap.add_argument("--python", default=DEFAULT_PYTHON)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    # Check exact balance: 20 human + 20 AI, 5 per family per authorship
    assert len(PAPER_SPECS) == 40, f"Expected 40 specs, got {len(PAPER_SPECS)}"
    counts: dict[tuple[str, str], int] = {}
    for sp in PAPER_SPECS:
        k = (sp.authorship, sp.fault_family.value)
        counts[k] = counts.get(k, 0) + 1
    for auth in ("human", "ai"):
        for fam in FaultFamily:
            assert counts.get((auth, fam.value)) == 5, f"Imbalanced cell ({auth}, {fam.value}): {counts}"

    rows: list[dict[str, object]] = []
    errors: list[str] = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(materialize_one, sp, args.python): sp.slug for sp in PAPER_SPECS}
        for fut in as_completed(futs):
            slug = futs[fut]
            try:
                rec = fut.result()
                rows.append(rec)
                print(
                    f"OK   {slug:30s} [{rec['authorship']:5s}|{rec['fault_family']:21s}] "
                    f"{rec['primary_metric']}={rec['clean_val']} -> {rec['fault_val']} "
                    f"(shift={rec['abs_shift']})"
                )
            except Exception as exc:
                errors.append(f"{slug}: {exc}")
                print(f"FAIL {slug:30s}: {exc}", file=sys.stderr)

    if errors:
        print(f"MATERIALIZE_REAL40_FAILED errors={len(errors)}", file=sys.stderr)
        return 1

    rows.sort(key=lambda r: str(r["slug"]))
    manifest = REAL40_ROOT / "REAL40_MANIFEST.tsv"
    cols = [
        "slug", "authorship", "domain", "fault_family", "fault_file",
        "primary_metric", "clean_val", "fault_val", "abs_shift",
        "wild_sha256", "fault_sha256", "fault_summary",
    ]
    with manifest.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, delimiter="\t")
        w.writeheader()
        w.writerows(rows)

    print(f"MATERIALIZE_REAL40_OK total={len(rows)} human=20 ai=20 manifest={manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
