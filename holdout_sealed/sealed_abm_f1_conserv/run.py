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
            if not (st % 3 == 0 and i == 1):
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
