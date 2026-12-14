#!/usr/bin/env python3
"""Thin CLI wrapper invoking unmodified upstream Sakana AI `q_learning_agent.py` + `experiment.py` logic."""
from __future__ import annotations
import sys as _bt_sys
from pathlib import Path as _bt_Path
_bt_sys.path.insert(0, str(_bt_Path(__file__).resolve().parent))

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from q_learning_agent import QLearningAgent


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    losses = []
    with Path(args.data).open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            losses.append(float(row["val_loss"]))

    np.random.seed(args.seed)
    agent = QLearningAgent(lr=0.1, gamma=0.9, epsilon=0.1)
    lr = 1e-3
    min_lr = 1e-4
    # Mirrors upstream Sakana AI experiment.py L380 & L460 verbatim: best_val_loss = 1e9
    best_val_loss = 1e9
    lrs = []
    changes = 0
    for val_loss in losses:
        vl_arr = np.asarray(val_loss, dtype=float)
        state = agent.get_state(vl_arr, lr)
        action = int(agent.choose_action(state))
        new_lr = max(min_lr, lr * (1.0 + 0.1 * action))
        if abs(new_lr - lr) > 1e-12:
            changes += 1
        reward = best_val_loss - val_loss
        if val_loss < best_val_loss:
            best_val_loss = val_loss
        next_state = agent.get_state(vl_arr, new_lr)
        agent.update_q_values(state, action, reward, next_state)
        lr = new_lr
        lrs.append(lr)

    all_q = [q for qs in agent.q_table.values() for q in qs]
    early_n = min(10, len(lrs))
    out = {
        "final_lr": float(lrs[-1]) if lrs else lr,
        "mean_lr": float(np.mean(lrs)) if lrs else lr,
        "early_mean_lr": float(np.mean(lrs[:early_n])) if lrs else lr,
        "mean_q_value": float(np.mean(all_q)) if all_q else 0.0,
        "max_q_value": float(np.max(all_q)) if all_q else 0.0,
        "q_table_size": float(len(agent.q_table)),
        "final_epsilon": float(agent.epsilon),
        "lr_changes": float(changes),
    }
    Path(args.out).write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
