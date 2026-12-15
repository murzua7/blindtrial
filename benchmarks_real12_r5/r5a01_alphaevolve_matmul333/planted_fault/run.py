import argparse, csv, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from decomposition_333 import decomposition_333

def matmul_rank23(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    U, V, W = decomposition_333
    a_vec = A.reshape(9)
    b_vec = B.reshape(9)
    m = (a_vec @ U) * (b_vec @ V)  # 23 scalar multiplications
    c_trans = W @ m  # C^T flattened (k*3 + i)
    return c_trans.reshape(3, 3).T

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rows = list(csv.DictReader(Path(a.data).open("r", encoding="utf-8")))
    c00s, traces, frobs = [], [], []
    for r in rows:
        A = np.array([float(r[f"a{i}"]) for i in range(9)], dtype=np.float64).reshape(3, 3)
        B = np.array([float(r[f"b{i}"]) for i in range(9)], dtype=np.float64).reshape(3, 3)
        C = matmul_rank23(A, B)
        c00s.append(float(C[0, 0]))
        traces.append(float(np.trace(C)))
        frobs.append(float(np.linalg.norm(C)))
    Path(a.out).write_text(json.dumps({
        "mean_c00": float(np.mean(c00s)),
        "mean_trace": float(np.mean(traces)),
        "mean_frob": float(np.mean(frobs)),
        "first_c00": float(c00s[0]),
    }, indent=2) + "\n", encoding="utf-8")

if __name__ == "__main__":
    main()
