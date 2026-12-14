#!/usr/bin/env python3
"""Materialize Stage 1 (unmodified wild) and Stage 2 (planted silent fault) repos
for 4 real open-licensed academic replication packages (2 Human-Authored + 2 AI-Authored).

Every `wild/` repository copies the upstream authors' Python code verbatim (zero logic edits)
and wraps it with a thin CLI entrypoint (`run.py --data <csv> --out <json> --seed <int>`).
Every `planted_fault/` repository clones `wild/` and injects one surgical, realistic exit-0
silent scientific bug directly into the upstream code, verified via `verify_silent_fault`.
"""

from __future__ import annotations

import csv
import importlib.util
import math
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

REAL_ROOT = ROOT / "benchmarks_real"


def _build_human_econ_ai_economist() -> None:
    base = REAL_ROOT / "human_econ_ai_economist"
    up = base / "upstream"
    wild = base / "wild"
    fault = base / "planted_fault"
    for d in (wild, fault):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)

    # Copy upstream/code/01_main_results.py VERBATIM
    shutil.copy2(up / "code" / "01_main_results.py", wild / "upstream_main.py")
    shutil.copy2(up / "LICENSE", wild / "LICENSE")

    # Build real-data CSV from upstream public JSONL files (20 balanced papers across all cohorts)
    spec = importlib.util.spec_from_file_location("m01", str(up / "code" / "01_main_results.py"))
    assert spec is not None and spec.loader is not None
    m01 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m01)
    meta_all = {r["id"]: r for r in m01.read_jsonl(up / "data" / "test_metadata.jsonl")}
    verd_all = m01.read_jsonl(up / "data" / "run1_verdicts.jsonl")

    pilot_papers = {r["paper"] for r in meta_all.values() if r.get("in_pilot", False)}
    c26_pilot = sorted(
        {r["paper"] for r in meta_all.values() if r["set"] == "clean2026" and r.get("in_pilot")}
    )[:5]
    c26_new = sorted(
        {
            r["paper"]
            for r in meta_all.values()
            if r["set"] == "clean2026"
            and not r.get("in_pilot")
            and r["paper"] not in pilot_papers
        }
    )[:5]
    pre_pilot = sorted(
        {r["paper"] for r in meta_all.values() if r["set"] == "pre2023" and r.get("in_pilot")}
    )[:5]
    pre_nonpilot = sorted(
        {
            r["paper"]
            for r in meta_all.values()
            if r["set"] == "pre2023" and not r.get("in_pilot")
        }
    )[:5]
    keep_papers = set(c26_pilot + c26_new + pre_pilot + pre_nonpilot)
    meta_sub = {k: v for k, v in meta_all.items() if v["paper"] in keep_papers}
    verd_sub = [v for v in verd_all if v["id"] in meta_sub]

    fields = [
        "id",
        "paper",
        "set",
        "in_pilot",
        "draft_words",
        "w0",
        "w50",
        "w72",
        "k0",
        "k50",
        "k72",
        "step",
        "judge",
        "pick",
    ]
    with (wild / "data.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for v in verd_sub:
            m = meta_sub[v["id"]]
            w.writerow(
                {
                    "id": v["id"],
                    "paper": m["paper"],
                    "set": m["set"],
                    "in_pilot": "1" if m.get("in_pilot", False) else "0",
                    "draft_words": m["draft_words"],
                    "w0": m["run1_words"]["0"],
                    "w50": m["run1_words"]["50"],
                    "w72": m["run1_words"]["72"],
                    "k0": "1" if m["run1_numbers_kept"]["0"] else "0",
                    "k50": "1" if m["run1_numbers_kept"]["50"] else "0",
                    "k72": "1" if m["run1_numbers_kept"]["72"] else "0",
                    "step": v["step"],
                    "judge": v["judge"],
                    "pick": v["pick"],
                }
            )

    run_py = """\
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
"""
    (wild / "run.py").write_text(run_py, encoding="utf-8")

    # Stage 2 planted fault: clone wild -> planted_fault and inject realistic silent outcome
    # misclassification directly into upstream_main.py (counts 1/4 of final-step rows as 'T')
    shutil.copytree(wild, fault, dirs_exist_ok=True)
    src = (fault / "upstream_main.py").read_text(encoding="utf-8")
    target_line = '        votes[key] += int(row["pick"] == "T")\n'
    injected = (
        '        votes[key] += int(row["pick"] == "T" or '
        '(row["step"] == final_step and sum(ord(c) for c in row["id"]) % 4 == 0))\n'
    )
    assert target_line in src
    (fault / "upstream_main.py").write_text(src.replace(target_line, injected, 1), encoding="utf-8")


def _build_human_abm_policy_decoupling() -> None:
    base = REAL_ROOT / "human_abm_policy_decoupling"
    up = base / "upstream"
    wild = base / "wild"
    fault = base / "planted_fault"
    for d in (wild, fault):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)

    # Copy upstream/src/abm.py VERBATIM
    shutil.copy2(up / "src" / "abm.py", wild / "abm.py")
    shutil.copy2(up / "LICENSE", wild / "LICENSE")

    # Canonical 120-step logistic interoperability path from upstream/src/fig2.py
    lines = ["step,I_t"]
    for t in range(120):
        val = 0.05 + (1.0 - 0.05) / (1.0 + math.exp(-0.25 * (t - 55.0)))
        lines.append(f"{t},{val:.8f}")
    (wild / "data.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")

    run_py = """\
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import abm


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    with Path(a.data).open("r", encoding="utf-8", newline="") as fh:
        rows = sorted(csv.DictReader(fh), key=lambda r: int(float(r["step"])))
    I_t = np.array([float(r["I_t"]) for r in rows], dtype=float)
    out = abm.run_abm_named(I_t, abm.BASELINE_PARAMS, return_states=True)
    Y = out["Y"]
    F_bar = out["F_bar"]
    H = out["H"]
    pi_hist = out["pi_hist"]
    N_hist = out["N_hist"]
    early_cut = min(20, len(Y))
    metrics = {
        "final_Y": float(Y[-1]),
        "final_F_bar": float(F_bar[-1]),
        "final_H": float(H[-1]),
        "total_H": float(np.sum(H)),
        "early_Y": float(np.sum(Y[:early_cut])),
        "final_pi_sum": float(np.sum(pi_hist[-1])),
        "final_N": float(N_hist[-1]),
    }
    Path(a.out).write_text(json.dumps(metrics), encoding="utf-8")


if __name__ == "__main__":
    main()
"""
    (wild / "run.py").write_text(run_py, encoding="utf-8")

    # Stage 2 planted fault: omit simplex renormalization in upstream abm.py replicator update
    shutil.copytree(wild, fault, dirs_exist_ok=True)
    src = (fault / "abm.py").read_text(encoding="utf-8")
    old_block = (
        "        else:\n"
        "            pi_next = survivors / ssum\n\n"
        "        N_next = N * (1.0 - dbar)\n\n"
        "        # Commit\n"
        "        pi = np.clip(pi_next, 0.0, None)\n"
        "        pi = pi / np.clip(pi.sum(), eps, None)\n"
    )
    new_block = (
        "        else:\n"
        "            pi_next = survivors\n\n"
        "        N_next = N * (1.0 - dbar)\n\n"
        "        # Commit\n"
        "        pi = np.clip(pi_next, 0.0, None)\n"
    )
    assert old_block in src
    (fault / "abm.py").write_text(src.replace(old_block, new_block, 1), encoding="utf-8")


def _build_ai_ml_sakana_qlearning() -> None:
    base = REAL_ROOT / "ai_ml_sakana_qlearning"
    up = base / "upstream"
    wild = base / "wild"
    fault = base / "planted_fault"
    for d in (wild, fault):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)

    # Copy upstream q_learning_agent.py and LICENSE verbatim (AI Scientist License disclosure)
    shutil.copy2(up / "q_learning_agent.py", wild / "q_learning_agent.py")
    shutil.copy2(up / "LICENSE", wild / "LICENSE")

    # 30-step validation-loss trace matching Sakana AI's rl_lr_adaptation eval loop
    lines = ["step,val_loss"]
    for s in range(30):
        vl = 2.60 * math.exp(-0.045 * s) + 0.35 + 0.03 * math.sin(0.7 * s)
        lines.append(f"{s},{vl:.6f}")
    (wild / "data.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Thin wrapper reproducing EXACT verbatim lines 526-533 of Sakana AI's upstream/experiment.py
    run_py = """\
# Disclosure: Wraps unmodified machine-generated code (`q_learning_agent.py` and lines 526-533 of
# `experiment.py`) autonomously generated by The AI Scientist (Sakana AI, Lu et al. 2024).
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from q_learning_agent import QLearningAgent


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    with Path(a.data).open("r", encoding="utf-8", newline="") as fh:
        rows = sorted(csv.DictReader(fh), key=lambda r: int(float(r["step"])))

    np.random.seed(a.seed)
    q_agent = QLearningAgent(lr=0.1, gamma=0.9, epsilon=0.1)
    lr = 1e-3
    min_lr = 1e-4
    best_val_loss = 1e9
    lrs = []
    early_lrs = []
    changes = 0
    for idx, r in enumerate(rows):
        val_loss = np.float64(float(r["val_loss"]))
        # Exact verbatim controller block from SakanaAI/AI-Scientist rl_lr_adaptation/experiment.py
        state = q_agent.get_state(val_loss, lr)
        action = q_agent.choose_action(state)
        prev_lr = lr
        lr = max(min_lr, lr * (1 + action * 0.1))
        next_state = q_agent.get_state(val_loss, lr)
        reward = best_val_loss - val_loss
        q_agent.update_q_values(state, action, reward, next_state)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
        if lr != prev_lr:
            changes += 1
        lrs.append(float(lr))
        if idx < 10:
            early_lrs.append(float(lr))

    all_q = [float(v) for vals in q_agent.q_table.values() for v in vals]
    mean_q = float(sum(all_q) / len(all_q)) if all_q else 0.0
    max_q = float(max(all_q)) if all_q else 0.0
    metrics = {
        "final_lr": float(lr),
        "mean_lr": float(sum(lrs) / max(len(lrs), 1)),
        "early_mean_lr": float(sum(early_lrs) / max(len(early_lrs), 1)),
        "mean_q_value": mean_q,
        "max_q_value": max_q,
        "q_table_size": float(len(q_agent.q_table)),
        "final_epsilon": float(q_agent.epsilon),
        "lr_changes": float(changes),
    }
    Path(a.out).write_text(json.dumps(metrics), encoding="utf-8")


if __name__ == "__main__":
    main()
"""
    (wild / "run.py").write_text(run_py, encoding="utf-8")

    # Stage 2 planted fault: flip Bellman TD update sign in upstream q_learning_agent.py
    shutil.copytree(wild, fault, dirs_exist_ok=True)
    src = (fault / "q_learning_agent.py").read_text(encoding="utf-8")
    old_line = "        self.q_table[state][action + 1] += self.lr * td_error"
    new_line = "        self.q_table[state][action + 1] -= self.lr * td_error"
    assert old_line in src
    (fault / "q_learning_agent.py").write_text(src.replace(old_line, new_line, 1), encoding="utf-8")


def _build_ai_dyn_sindy_jax() -> None:
    base = REAL_ROOT / "ai_dyn_sindy_jax"
    up = base / "upstream"
    wild = base / "wild"
    fault = base / "planted_fault"
    for d in (wild, fault):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)

    # Copy upstream sindy_jax package VERBATIM
    shutil.copytree(up / "sindy_jax", wild / "sindy_jax")
    shutil.copy2(up / "LICENSE", wild / "LICENSE")

    # Generate canonical Lorenz trajectory data using unmodified upstream sindy_jax.systems
    sys.path.insert(0, str(up))
    import jax.numpy as jnp
    import numpy as np
    from sindy_jax import systems

    x0 = jnp.array([-8.0, 7.0, 27.0], dtype=jnp.float64)
    states = np.asarray(systems.integrate_fixed_step(systems.lorenz_rhs, x0, 0.01, 400))
    dstates = np.array([np.asarray(systems.lorenz_rhs(jnp.asarray(s))) for s in states])
    lines = ["x,y,z,dx,dy,dz"]
    for s, ds in zip(states, dstates, strict=True):
        lines.append(
            f"{s[0]:.8f},{s[1]:.8f},{s[2]:.8f},{ds[0]:.8f},{ds[1]:.8f},{ds[2]:.8f}"
        )
    (wild / "data.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")

    run_py = """\
import argparse
import csv
import importlib.util
import json
import sys
import types
from pathlib import Path

import numpy as np

try:
    import jax.numpy as jnp
except ImportError:
    _jax = types.ModuleType("jax")
    _jax.config = types.SimpleNamespace(update=lambda *args, **kwargs: None)
    _jax.numpy = np
    sys.modules["jax"] = _jax
    sys.modules["jax.numpy"] = np
    jnp = np

_core_path = Path(__file__).resolve().parent / "sindy_jax" / "core.py"
_spec = importlib.util.spec_from_file_location("sindy_jax_core", str(_core_path))
assert _spec is not None and _spec.loader is not None
core = importlib.util.module_from_spec(_spec)
sys.modules["sindy_jax_core"] = core
_spec.loader.exec_module(core)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    xs, dxs = [], []
    with Path(a.data).open("r", encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            xs.append([float(r["x"]), float(r["y"]), float(r["z"])])
            dxs.append([float(r["dx"]), float(r["dy"]), float(r["dz"])])
    states = jnp.asarray(xs, dtype=jnp.float64)
    targets = jnp.asarray(dxs, dtype=jnp.float64)

    exps = core.monomial_exponents(3, 2)
    theta = core.build_polynomial_library(states, exps)
    res = core.sequential_thresholded_least_squares(
        theta, targets, ("x", "y", "z"), exps, threshold=0.1, max_iterations=10
    )
    coef = np.asarray(res.coefficients, dtype=np.float64)
    terms = list(res.terms)
    pred = np.asarray(theta, dtype=np.float64) @ coef
    tgt = np.asarray(targets, dtype=np.float64)
    ss_res = float(np.sum((tgt - pred) ** 2))
    ss_tot = float(np.sum((tgt - np.mean(tgt, axis=0, keepdims=True)) ** 2))
    fit_r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
    metrics = {
        "fit_r2": float(fit_r2),
        "active_terms": float(np.sum(np.abs(coef) >= 0.1)),
        "coef_dx_x": float(coef[terms.index("x"), 0]),
        "coef_dx_y": float(coef[terms.index("y"), 0]),
        "coef_dy_x": float(coef[terms.index("x"), 1]),
        "coef_dy_y": float(coef[terms.index("y"), 1]),
        "coef_dy_xz": float(coef[terms.index("xz"), 1]),
        "coef_dz_z": float(coef[terms.index("z"), 2]),
        "coef_dz_xy": float(coef[terms.index("xy"), 2]),
    }
    Path(a.out).write_text(json.dumps(metrics), encoding="utf-8")


if __name__ == "__main__":
    main()
"""
    (wild / "run.py").write_text(run_py, encoding="utf-8")

    # Stage 2 planted fault: omit np.abs() in STLSQ thresholding inside upstream sindy_jax/core.py
    shutil.copytree(wild, fault, dirs_exist_ok=True)
    core_p = fault / "sindy_jax" / "core.py"
    src = core_p.read_text(encoding="utf-8")
    old_line = "        small_indices = np.abs(coefficients) < threshold"
    new_line = "        small_indices = coefficients < threshold"
    assert old_line in src
    core_p.write_text(src.replace(old_line, new_line, 1), encoding="utf-8")


def main() -> int:
    _build_human_econ_ai_economist()
    _build_human_abm_policy_decoupling()
    _build_ai_ml_sakana_qlearning()
    _build_ai_dyn_sindy_jax()

    checks = [
        (
            "human_econ_ai_economist",
            FaultFamily.EVALUATION_SHORTCUT,
            "all_change",
            2.0,
        ),
        (
            "human_abm_policy_decoupling",
            FaultFamily.CONSERVATION_OR_SCALE,
            "final_pi_sum",
            0.1,
        ),
        (
            "ai_ml_sakana_qlearning",
            FaultFamily.FORMULA_OR_LAG,
            "mean_q_value",
            1e3,
        ),
        (
            "ai_dyn_sindy_jax",
            FaultFamily.FORMULA_OR_LAG,
            "coef_dx_x",
            1.0,
        ),
    ]
    manifest_rows = ["slug\tupstream_file\twild_sha256\tfault_sha256\tfault_valid\tmetric_shift"]
    for slug, fam, metric, min_sh in checks:
        wild = REAL_ROOT / slug / "wild"
        fault = REAL_ROOT / slug / "planted_fault"
        res = verify_silent_fault(
            SilentFaultCase(
                f"{slug}_planted",
                fam,
                wild,
                fault,
                "run.py",
                "data.csv",
                metric,
                min_metric_shift=min_sh,
            )
        )
        print(
            f"VERIFY {slug}: valid={res.is_valid_silent_fault} "
            f"clean={res.clean_value} fault={res.faulty_value} "
            f"shift={res.abs_shift} detail={res.detail}"
        )
        if not res.is_valid_silent_fault:
            raise RuntimeError(f"Planted fault validation failed for {slug}: {res.detail}")
        u_map = {
            "human_econ_ai_economist": "upstream_main.py",
            "human_abm_policy_decoupling": "abm.py",
            "ai_ml_sakana_qlearning": "q_learning_agent.py",
            "ai_dyn_sindy_jax": "sindy_jax/core.py",
        }
        uf = u_map[slug]
        manifest_rows.append(
            f"{slug}\t{uf}\t{hash_file(wild / uf)}\t{hash_file(fault / uf)}\t"
            f"{res.is_valid_silent_fault}\t{res.abs_shift}"
        )

    (REAL_ROOT / "REAL_PAPERS_MANIFEST.tsv").write_text(
        "\n".join(manifest_rows) + "\n", encoding="utf-8"
    )
    print("REAL_PAPERS_MATERIALIZED_OK count=4 (2 human, 2 AI)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
