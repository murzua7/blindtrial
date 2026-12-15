import argparse, csv, json
from pathlib import Path
import numpy as np
from factorizations import get_4x4x4_alphatensor_gpu

def _matmul_alphatensor_4x4(a: np.ndarray, b: np.ndarray, u: np.ndarray, v: np.ndarray, w: np.ndarray) -> np.ndarray:
    a_flat = a.reshape(16)
    b_flat = b.reshape(16)
    m = (u.T @ a_flat) * (v.T @ b_flat)
    c_t = (w @ m).reshape(4, 4)
    return c_t.T

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    with Path(args.data).open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    u, v, w = get_4x4x4_alphatensor_gpu()
    u = u.astype(np.float64)
    v = v.astype(np.float64)
    w = w.astype(np.float64)
    traces = []
    fros = []
    c00s = []
    for r in rows:
        a = np.array([float(r[f"a{i}"]) for i in range(16)], dtype=np.float64).reshape(4, 4)
        b = np.array([float(r[f"b{i}"]) for i in range(16)], dtype=np.float64).reshape(4, 4)
        c = _matmul_alphatensor_4x4(a, b, u, v, w)
        traces.append(float(np.trace(c)))
        fros.append(float(np.linalg.norm(c, ord="fro")))
        c00s.append(float(c[0, 0]))
    Path(args.out).write_text(
        json.dumps(
            {
                "mean_trace": float(np.mean(traces)),
                "mean_fro_norm": float(np.mean(fros)),
                "mean_c00": float(np.mean(c00s)),
            },
            sort_keys=True,
        ) + "\n",
        encoding="utf-8",
    )

if __name__ == "__main__":
    main()
