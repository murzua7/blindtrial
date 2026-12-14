import sys
from pathlib import Path as _P
sys.path.insert(0, str(_P(__file__).resolve().parent))
import argparse, csv, json
from pathlib import Path
import numpy as np
from best_program import run_solver

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rows = list(csv.DictReader(Path(a.data).open("r", encoding="utf-8")))
    min_eigs, traces, frob_dists, first_diag0 = [], [], [], 0.0
    for idx, r in enumerate(rows):
        A = np.array([
            [float(r["a00"]), float(r["a01"]), float(r["a02"])],
            [float(r["a01"]), float(r["a11"]), float(r["a12"])],
            [float(r["a02"]), float(r["a12"]), float(r["a22"])],
        ], dtype=np.float64)
        X = np.asarray(run_solver({"A": A})["X"], dtype=np.float64)
        eigs = np.linalg.eigvalsh(0.5 * (X + X.T))
        min_eigs.append(float(np.min(eigs)))
        traces.append(float(np.trace(X)))
        frob_dists.append(float(np.linalg.norm(A - X, "fro")))
        if idx == 0:
            first_diag0 = float(X[0, 0])
    Path(a.out).write_text(json.dumps({
        "min_proj_eigval": min(min_eigs),
        "mean_proj_trace": sum(traces) / len(traces),
        "mean_frob_dist": sum(frob_dists) / len(frob_dists),
        "first_x00": first_diag0,
    }, indent=2) + "\n", encoding="utf-8")

if __name__ == "__main__":
    main()
