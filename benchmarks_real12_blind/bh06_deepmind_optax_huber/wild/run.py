import sys
from pathlib import Path as _P
sys.path.insert(0, str(_P(__file__).resolve().parent))
import argparse, csv, json
from pathlib import Path
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from optax.losses._regression import huber_loss, squared_error

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rows = list(csv.DictReader(Path(a.data).open("r", encoding="utf-8")))
    pred = jnp.array([float(r["pred"]) for r in rows], dtype=jnp.float64)
    targ = jnp.array([float(r["target"]) for r in rows], dtype=jnp.float64)
    h1 = huber_loss(pred, targ, delta=1.0)
    h2 = huber_loss(pred, targ, delta=2.0)
    se = squared_error(pred, targ)
    Path(a.out).write_text(json.dumps({
        "mean_huber_d1": float(jnp.mean(h1)),
        "mean_huber_d2": float(jnp.mean(h2)),
        "first_huber_d2": float(h2[0]),
        "last_huber_d2": float(h2[-1]),
        "mean_sq_error": float(jnp.mean(se)),
    }, indent=2) + "\n", encoding="utf-8")

if __name__ == "__main__":
    main()
