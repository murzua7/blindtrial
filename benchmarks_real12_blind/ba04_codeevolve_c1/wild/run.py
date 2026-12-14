import sys
from pathlib import Path as _P
sys.path.insert(0, str(_P(__file__).resolve().parent))
import argparse, csv, json
from pathlib import Path
from evaluate import evaluate_sequence

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rows = list(csv.DictReader(Path(a.data).open("r", encoding="utf-8")))
    seq = [float(r["a"]) for r in rows]
    res = evaluate_sequence(seq)
    Path(a.out).write_text(json.dumps({
        "c1": float(res["c1"]),
        "seq_length": float(res["seq_length"]),
        "density": float(res["density"]),
        "conv_concentration": float(res["conv_concentration"]),
    }, indent=2) + "\n", encoding="utf-8")

if __name__ == "__main__":
    main()
