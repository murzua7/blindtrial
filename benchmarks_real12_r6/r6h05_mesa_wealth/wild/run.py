import argparse, csv, json, random
from pathlib import Path
from mesa_money_agent import MoneyAgent

class _Cell:
    def __init__(self, coords):
        self.coords = coords
        self.agents = []
        self.neighborhood = None

class _Neighborhood:
    def __init__(self, cells, rng):
        self._cells = cells
        self._rng = rng
    def select_random_cell(self):
        return self._rng.choice(self._cells)

class _Model:
    def __init__(self, seed):
        self.random = random.Random(seed)

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    with Path(args.data).open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    model = _Model(args.seed)
    cells = {(x, y): _Cell((x, y)) for x in range(3) for y in range(3)}
    for (x, y), c in cells.items():
        nbrs = [cells[(nx, ny)] for nx in range(3) for ny in range(3) if abs(nx - x) + abs(ny - y) <= 1]
        c.neighborhood = _Neighborhood(nbrs, model.random)
    agents = []
    init_total = 0.0
    for r in rows:
        gx = int(float(r["gx"])) % 3
        gy = int(float(r["gy"])) % 3
        w0 = float(r["init_wealth"])
        init_total += w0
        a = MoneyAgent(model, cells[(gx, gy)])
        a.wealth = w0
        cells[(gx, gy)].agents.append(a)
        agents.append(a)
    for _ in range(15):
        for a in agents:
            old_cell = a.cell
            a.move()
            if a.cell is not old_cell:
                old_cell.agents.remove(a)
                a.cell.agents.append(a)
            if a.wealth >= 1.0:
                a.give_money()
    final_total = float(sum(a.wealth for a in agents))
    wealth_drift = abs(final_total - init_total)
    max_w = float(max(a.wealth for a in agents))
    Path(args.out).write_text(
        json.dumps(
            {
                "final_total_wealth": final_total,
                "init_total_wealth": float(init_total),
                "wealth_drift": float(wealth_drift),
                "max_wealth": max_w,
            },
            sort_keys=True,
        ) + "\n",
        encoding="utf-8",
    )

if __name__ == "__main__":
    main()
