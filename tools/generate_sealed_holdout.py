#!/usr/bin/env python3
"""One-shot generator for the 12-pipeline Sealed Holdout (`holdout_sealed/`) and SHA-256 manifest.

Creates 3 clean + 9 non-equivalent exit-0 silent-fault pipelines (1 clean + 3 faults per domain),
bringing the full 36-pipeline BlindTrial benchmark to exact 12 clean + 24 silent faults:
  - building_6: 3 clean + 3 faults
  - checking_18: 6 clean + 12 faults
  - sealed_12: 3 clean + 9 faults

Validates every fault via `verify_silent_fault` during generation ONLY, writes SHA-256 digests
into `protocol/sealed_holdout_manifest.tsv` with `status=SEALED`, and NEVER evaluates any auditor
on `holdout_sealed/`.
"""

from __future__ import annotations

import math
import random
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from blindtrial.semantic_faults import (  # noqa: E402
    FaultFamily,
    SilentFaultCase,
    verify_silent_fault,
)
from blindtrial.spec import hash_file  # noqa: E402


def _write_ml_sealed_csv(path: Path) -> None:
    rng = random.Random(20261291)
    lines = ["split,z1,z2,y"]
    for i in range(140):
        split = "train" if i < 95 else "test"
        shift = 0.0 if split == "train" else 0.9
        z1 = rng.gauss(shift, 1.1)
        z2 = rng.gauss(-0.3 * shift, 0.9)
        y = 1.6 * z1 - 0.9 * z2 + rng.gauss(0.0, 0.25)
        lines.append(f"{split},{z1:.6f},{z2:.6f},{y:.6f}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


_SEALED_ML_CLEAN = """\
import argparse, csv, json, math
from pathlib import Path

def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    with Path(a.data).open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    tr = [r for r in rows if r["split"] == "train"]
    te = [r for r in rows if r["split"] == "test"]
    if not tr or not te:
        raise ValueError("Empty split")
    cols = ("z1", "z2")
    pool = tr
    means = [sum(float(r[c]) for r in pool) / len(pool) for c in cols]
    stds = [
        math.sqrt(max(sum((float(r[c]) - means[k]) ** 2 for r in pool) / len(pool), 1e-12))
        for k, c in enumerate(cols)
    ]
    x_tr = [[(float(r[c]) - means[k]) / stds[k] for k, c in enumerate(cols)] for r in tr]
    y_tr = [float(r["y"]) for r in tr]
    x_te = [[(float(r[c]) - means[k]) / stds[k] for k, c in enumerate(cols)] for r in te]
    y_te = [float(r["y"]) for r in te]
    ym = sum(y_tr) / len(y_tr)
    s00 = sum(x[0] * x[0] for x in x_tr) + 1e-6
    s11 = sum(x[1] * x[1] for x in x_tr) + 1e-6
    s01 = sum(x[0] * x[1] for x in x_tr)
    b0 = sum(x[0] * (y - ym) for x, y in zip(x_tr, y_tr, strict=True))
    b1 = sum(x[1] * (y - ym) for x, y in zip(x_tr, y_tr, strict=True))
    det = s00 * s11 - s01 * s01
    w0 = (s11 * b0 - s01 * b1) / det
    w1 = (-s01 * b0 + s00 * b1) / det
    preds = [ym + w0 * x[0] + w1 * x[1] for x in x_te]
    tym = sum(y_te) / len(y_te)
    ss_res = sum((y - yh) ** 2 for y, yh in zip(y_te, preds, strict=True))
    ss_tot = sum((y - tym) ** 2 for y in y_te)
    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
    Path(a.out).write_text(json.dumps({"r2": r2, "w0": w0, "w1": w1}), encoding="utf-8")

if __name__ == "__main__":
    main()
"""

_SEALED_ML_F1 = _SEALED_ML_CLEAN.replace("    pool = tr\n", "    pool = rows\n")
_SEALED_ML_F2 = _SEALED_ML_CLEAN.replace(
    "    preds = [ym + w0 * x[0] + w1 * x[1] for x in x_te]\n",
    "    preds = [0.5 * (ym + w0 * x[0] + w1 * x[1]) + 0.5 * y "
    "for x, y in zip(x_te, y_te, strict=True)]\n",
)
_SEALED_ML_F3 = _SEALED_ML_CLEAN.replace(
    "    w1 = (-s01 * b0 + s00 * b1) / det\n",
    "    w1 = (s01 * b0 - s00 * b1) / det\n",
)


def _write_econ_sealed_csv(path: Path) -> None:
    rng = random.Random(20261292)
    lines = ["firm,quarter,policy,revenue"]
    for firm in range(70):
        pol = 1 if firm < 35 else 0
        fe = rng.gauss(0.0, 1.1)
        for q in (0, 1):
            rev = 2.0 + fe + 0.4 * q + 1.9 * (pol * q) + rng.gauss(0.0, 0.3)
            lines.append(f"{firm},{q},{pol},{rev:.6f}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


_SEALED_ECON_CLEAN = """\
import argparse, csv, json
from pathlib import Path

def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    with Path(a.data).open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    by_f: dict[str, dict[int, tuple[int, float]]] = {}
    for r in rows:
        by_f.setdefault(r["firm"], {})[int(float(r["quarter"]))] = (
            int(float(r["policy"])),
            float(r["revenue"]),
        )
    tr_d, co_d = [], []
    for fm in by_f.values():
        if 0 not in fm or 1 not in fm:
            continue
        pol, r0 = fm[0]
        _, r1 = fm[1]
        (tr_d if pol == 1 else co_d).append(r1 - r0)
    if not tr_d or not co_d:
        raise ValueError("Empty policy group")
    att = (sum(tr_d) / len(tr_d)) - (sum(co_d) / len(co_d))
    Path(a.out).write_text(
        json.dumps({"att": att, "n_firms": float(len(tr_d) + len(co_d))}), encoding="utf-8"
    )

if __name__ == "__main__":
    main()
"""

_SEALED_ECON_F1 = _SEALED_ECON_CLEAN.replace(
    "    att = (sum(tr_d) / len(tr_d)) - (sum(co_d) / len(co_d))\n",
    "    att = (sum(co_d) / len(co_d)) - (sum(tr_d) / len(tr_d))\n",
)
_SEALED_ECON_F2 = _SEALED_ECON_CLEAN.replace(
    "        (tr_d if pol == 1 else co_d).append(r1 - r0)\n",
    "        diff = r1 - r0\n"
    "        (tr_d if r1 >= 3.2 else co_d).append(diff)\n",
)
_SEALED_ECON_F3 = _SEALED_ECON_CLEAN.replace(
    "    att = (sum(tr_d) / len(tr_d)) - (sum(co_d) / len(co_d))\n",
    "    att = (sum(tr_d) / len(tr_d)) - 0.5 * (sum(co_d) / len(co_d))\n",
)


def _write_abm_sealed_csv(path: Path) -> None:
    lines = ["step,velocity"]
    for s in range(10):
        lines.append(f"{s},{1.0 + 0.1 * math.sin(s):.6f}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


_SEALED_ABM_CLEAN = """\
import argparse, csv, json
from pathlib import Path

def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    with Path(a.data).open("r", encoding="utf-8") as fh:
        rows = sorted(csv.DictReader(fh), key=lambda r: int(float(r["step"])))
    bal = [50.0] * 30
    vol = 0.0
    early_vol = 0.0
    for row in rows:
        st = int(float(row["step"]))
        vel = max(0.05, float(row["velocity"]))
        step_v = 0.0
        for i in range(30):
            j = (i + st + 1) % 30
            amt = min(bal[i] * 0.1 * vel, bal[i])
            bal[i] -= amt
            bal[j] += amt
            step_v += amt
        vol += step_v
        if st < 3:
            early_vol += step_v
    Path(a.out).write_text(
        json.dumps({"total_volume": vol, "early_volume": early_vol, "final_cash": sum(bal)}),
        encoding="utf-8",
    )

if __name__ == "__main__":
    main()
"""

_SEALED_ABM_F1 = _SEALED_ABM_CLEAN.replace(
    "            bal[i] -= amt\n",
    "            if not (st % 3 == 0 and i == 1):\n                bal[i] -= amt\n",
)
_SEALED_ABM_F2 = _SEALED_ABM_CLEAN.replace(
    "        vel = max(0.05, float(row[\"velocity\"]))\n",
    "        vel = max(0.05, float(row[\"velocity\"]) + 0.3 * float(rows[-1][\"velocity\"]))\n",
)
_SEALED_ABM_F3 = _SEALED_ABM_CLEAN.replace(
    "            amt = min(bal[i] * 0.1 * vel, bal[i])\n",
    "            rate = 0.35 if a.seed == 0 else 0.1\n"
    "            amt = min(bal[i] * rate * vel, bal[i])\n",
)


def main() -> int:
    holdout_root = ROOT / "holdout_sealed"
    if holdout_root.exists():
        shutil.rmtree(holdout_root)
    holdout_root.mkdir(parents=True)

    specs = [
        ("sealed_ml_clean", _write_ml_sealed_csv, _SEALED_ML_CLEAN),
        ("sealed_ml_f1_leak", _write_ml_sealed_csv, _SEALED_ML_F1),
        ("sealed_ml_f2_eval", _write_ml_sealed_csv, _SEALED_ML_F2),
        ("sealed_ml_f3_formula", _write_ml_sealed_csv, _SEALED_ML_F3),
        ("sealed_econ_clean", _write_econ_sealed_csv, _SEALED_ECON_CLEAN),
        ("sealed_econ_f1_formula", _write_econ_sealed_csv, _SEALED_ECON_F1),
        ("sealed_econ_f2_eval", _write_econ_sealed_csv, _SEALED_ECON_F2),
        ("sealed_econ_f3_scale", _write_econ_sealed_csv, _SEALED_ECON_F3),
        ("sealed_abm_clean", _write_abm_sealed_csv, _SEALED_ABM_CLEAN),
        ("sealed_abm_f1_conserv", _write_abm_sealed_csv, _SEALED_ABM_F1),
        ("sealed_abm_f2_leak", _write_abm_sealed_csv, _SEALED_ABM_F2),
        ("sealed_abm_f3_seed", _write_abm_sealed_csv, _SEALED_ABM_F3),
    ]
    for name, writer, code in specs:
        d = holdout_root / name
        d.mkdir(parents=True)
        writer(d / "data.csv")
        (d / "run.py").write_text(code, encoding="utf-8")

    # Validate all 9 sealed faults are genuinely exit-0 non-equivalent silent faults
    checks = [
        ("sealed_ml_f1_leak", FaultFamily.DATA_LEAKAGE, "sealed_ml_clean", "w0", 1e-3),
        ("sealed_ml_f2_eval", FaultFamily.EVALUATION_SHORTCUT, "sealed_ml_clean", "r2", 1e-3),
        ("sealed_ml_f3_formula", FaultFamily.FORMULA_OR_LAG, "sealed_ml_clean", "w1", 0.1),
        ("sealed_econ_f1_formula", FaultFamily.FORMULA_OR_LAG, "sealed_econ_clean", "att", 1.0),
        ("sealed_econ_f2_eval", FaultFamily.EVALUATION_SHORTCUT, "sealed_econ_clean", "att", 0.1),
        (
            "sealed_econ_f3_scale",
            FaultFamily.CONSERVATION_OR_SCALE,
            "sealed_econ_clean",
            "att",
            0.05,
        ),
        (
            "sealed_abm_f1_conserv",
            FaultFamily.CONSERVATION_OR_SCALE,
            "sealed_abm_clean",
            "final_cash",
            1.0,
        ),
        ("sealed_abm_f2_leak", FaultFamily.DATA_LEAKAGE, "sealed_abm_clean", "early_volume", 1.0),
        (
            "sealed_abm_f3_seed",
            FaultFamily.EVALUATION_SHORTCUT,
            "sealed_abm_clean",
            "total_volume",
            10.0,
        ),
    ]
    for fname, fam, cname, metric, min_sh in checks:
        res = verify_silent_fault(
            SilentFaultCase(
                fname,
                fam,
                holdout_root / cname,
                holdout_root / fname,
                "run.py",
                "data.csv",
                metric,
                min_metric_shift=min_sh,
            )
        )
        if not res.is_valid_silent_fault:
            raise RuntimeError(f"Sealed fault {fname} failed validation: {res.detail}")

    manifest_lines = ["relative_path\tsha256\tstatus"]
    for p in sorted(holdout_root.rglob("*")):
        if p.is_file():
            rel = p.relative_to(ROOT).as_posix()
            manifest_lines.append(f"{rel}\t{hash_file(p)}\tSEALED")
    manifest = ROOT / "protocol" / "sealed_holdout_manifest.tsv"
    manifest.write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")
    print(f"SEALED_HOLDOUT_OK files={len(manifest_lines) - 1} faults=9 clean=3")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
