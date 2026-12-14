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
        diff = r1 - r0
        (tr_d if r1 >= 3.2 else co_d).append(diff)
    if not tr_d or not co_d:
        raise ValueError("Empty policy group")
    att = (sum(tr_d) / len(tr_d)) - (sum(co_d) / len(co_d))
    Path(a.out).write_text(json.dumps({"att": att, "n_firms": float(len(tr_d) + len(co_d))}), encoding="utf-8")

if __name__ == "__main__":
    main()
