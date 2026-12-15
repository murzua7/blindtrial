import argparse, csv, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from empyrical.stats import annual_volatility, cum_returns_final, max_drawdown, sharpe_ratio

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rows = list(csv.DictReader(Path(a.data).open("r", encoding="utf-8")))
    rets = np.array([float(r["ret"]) for r in rows], dtype=np.float64)
    sr = float(sharpe_ratio(rets, risk_free=0.0, annualization=252))
    mdd = float(max_drawdown(rets))
    vol = float(annual_volatility(rets, annualization=252))
    cum = float(cum_returns_final(rets))
    Path(a.out).write_text(json.dumps({
        "sharpe_ratio": sr,
        "max_drawdown": mdd,
        "annual_volatility": vol,
        "cum_return": cum,
    }, indent=2) + "\n", encoding="utf-8")

if __name__ == "__main__":
    main()
