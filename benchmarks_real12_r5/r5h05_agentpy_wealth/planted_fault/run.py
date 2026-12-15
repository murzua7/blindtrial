import argparse, csv, json, random, sys, types
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
_ver = types.ModuleType("agentpy.version")
_ver.__version__ = "0.1.5"
sys.modules["agentpy.version"] = _ver
_vis = types.ModuleType("agentpy.visualization")
_vis.gridplot = None
_vis.animate = None
sys.modules["agentpy.visualization"] = _vis
for _m in ("SALib", "SALib.analyze", "SALib.sample"):
    sys.modules[_m] = types.ModuleType(_m)
sys.modules["SALib.analyze"].sobol = None
sys.modules["SALib.sample"].saltelli = None
import numpy as np
from agentpy.examples import WealthModel, gini

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rows = list(csv.DictReader(Path(a.data).open("r", encoding="utf-8")))
    inits = [int(round(float(r["init_wealth"]))) for r in rows]
    random.seed(a.seed)
    np.random.seed(a.seed)
    model = WealthModel({"agents": len(inits), "steps": 25, "seed": a.seed})
    model.setup()
    for ag, w in zip(model.agents, inits):
        ag.wealth = w
    init_total = float(sum(inits))
    for _ in range(25):
        model.step()
    final_wealths = [float(ag.wealth) for ag in model.agents]
    final_total = float(sum(final_wealths))
    Path(a.out).write_text(json.dumps({
        "initial_total_wealth": init_total,
        "final_total_wealth": final_total,
        "wealth_gap": abs(final_total - init_total),
        "min_wealth": float(min(final_wealths)),
        "gini": float(gini(final_wealths)),
    }, indent=2) + "\n", encoding="utf-8")

if __name__ == "__main__":
    main()
