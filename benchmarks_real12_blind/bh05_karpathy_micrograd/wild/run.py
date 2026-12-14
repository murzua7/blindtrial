import sys
from pathlib import Path as _P
sys.path.insert(0, str(_P(__file__).resolve().parent))
import argparse, csv, json
from pathlib import Path
from engine import Value

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rows = list(csv.DictReader(Path(a.data).open("r", encoding="utf-8")))
    vals, dxs, dws = [], [], []
    for r in rows:
        x = Value(float(r["x"]))
        w = Value(float(r["w"]))
        # f(x, w) = (x**3) + 2.0 * x * w
        out = (x ** 3) + (Value(2.0) * x * w)
        out.backward()
        vals.append(float(out.data))
        dxs.append(float(x.grad))
        dws.append(float(w.grad))
    Path(a.out).write_text(json.dumps({
        "mean_val": sum(vals) / len(vals),
        "first_val": vals[0],
        "mean_dx": sum(dxs) / len(dxs),
        "first_dx": dxs[0],
        "mean_dw": sum(dws) / len(dws),
    }, indent=2) + "\n", encoding="utf-8")

if __name__ == "__main__":
    main()
