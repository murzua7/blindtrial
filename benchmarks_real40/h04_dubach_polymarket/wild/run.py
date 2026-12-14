#!/usr/bin/env python3
"""Thin CLI wrapper invoking unmodified upstream Dubach `classify.py`."""
from __future__ import annotations
import sys as _bt_sys
from pathlib import Path as _bt_Path
_bt_sys.path.insert(0, str(_bt_Path(__file__).resolve().parent))

import argparse
import csv
import json
from decimal import Decimal
from pathlib import Path

import classify


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    signs = []
    mid_signs = []
    with Path(args.data).open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            tp = Decimal(row["trade_price"])
            bid = Decimal(row["prev_best_bid"])
            ask = Decimal(row["prev_best_ask"])
            prev_raw = row.get("prev_trade_price", "").strip()
            prev = Decimal(prev_raw) if prev_raw not in ("", "None", "nan") else None
            s = classify.classify_trade_direction(tp, bid, ask, prev)
            signs.append(int(s.value))
            if tp == (bid + ask) / 2:
                mid_signs.append(int(s.value))

    n = max(1, len(signs))
    n_buy = sum(1 for s in signs if s == 1)
    n_sell = sum(1 for s in signs if s == -1)
    n_unk = sum(1 for s in signs if s == 0)
    out = {
        "order_flow_imbalance": float((n_buy - n_sell) / n),
        "buy_rate": float(n_buy / n),
        "sell_rate": float(n_sell / n),
        "unknown_rate": float(n_unk / n),
        "mid_tick_net": float(sum(mid_signs) / max(1, len(mid_signs))),
        "n_trades": float(len(signs)),
    }
    Path(args.out).write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
