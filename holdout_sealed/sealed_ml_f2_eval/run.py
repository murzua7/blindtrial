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
    preds = [0.5 * (ym + w0 * x[0] + w1 * x[1]) + 0.5 * y for x, y in zip(x_te, y_te, strict=True)]
    tym = sum(y_te) / len(y_te)
    ss_res = sum((y - yh) ** 2 for y, yh in zip(y_te, preds, strict=True))
    ss_tot = sum((y - tym) ** 2 for y in y_te)
    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
    Path(a.out).write_text(json.dumps({"r2": r2, "w0": w0, "w1": w1}), encoding="utf-8")

if __name__ == "__main__":
    main()
