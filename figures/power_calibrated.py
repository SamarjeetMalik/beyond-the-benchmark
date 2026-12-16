#!/usr/bin/env python3
"""Size-calibrated power for the Section 5 simulation.

Same data-generating process and percentile bootstrap as the original Figure 6:
    h_i ~ LogNormal(0, 0.8),  q_i = h_i (1 - delta) exp(s z_i - s^2/2),  saving = 1 - sum(q) / sum(h).

Let U be the bootstrap 97.5th percentile of sum(q)/sum(h) under delta = 0. Multiplying q by (1 - delta)
multiplies every bootstrap ratio by (1 - delta), so one null simulation gives U for every delta.

  nominal rule:    declare a saving if (1 - delta) U < 1
  calibrated rule: declare a saving if (1 - delta) U < c_n,
                   where c_n is the 2.5% quantile of U in an independent null calibration sample.

The calibration knows the simulated process, so the sample sizes are optimistic for this bootstrap
test. Other test statistics may need fewer tasks.

Run from the project root:  .venv/bin/python -I figures/power_calibrated.py
"""
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / "power_calibrated.json"
SEED = 20261122
SIGMA, B, REPS, CHUNK = 0.8, 400, 5000, 25      # REPS each for calibration and evaluation
SIZES = [10, 20, 30, 50, 80, 120, 150, 200, 300, 400]
HET = [0.5, 1.0]
DELTAS = [0.1, 0.2, 0.3]


def draw_u(rng, n, s, reps):
    out = []
    for start in range(0, reps, CHUNK):
        m = min(CHUNK, reps - start)
        h = np.exp(rng.normal(0, SIGMA, (m, n)))
        q = h * np.exp(s * rng.normal(size=(m, n)) - s ** 2 / 2)
        idx = rng.integers(0, n, (m, B, n))
        rows = np.arange(m)[:, None, None]
        ratio = q[rows, idx].sum(2) / h[rows, idx].sum(2)
        out.append(np.percentile(ratio, 97.5, axis=1))
    return np.concatenate(out)


def job(arg):
    s, n, seed = arg
    rng = np.random.default_rng(seed)
    c = float(np.quantile(draw_u(rng, n, s, REPS), 0.025))
    u = draw_u(rng, n, s, REPS)
    row = dict(s=s, n=n, c=c, fp_nominal=float((u < 1).mean()), fp_calibrated=float((u < c).mean()))
    for d in DELTAS:
        row[f"power_nominal_{int(d * 100)}"] = float(((1 - d) * u < 1).mean())
        row[f"power_calibrated_{int(d * 100)}"] = float(((1 - d) * u < c).mean())
    return row


if __name__ == "__main__":
    grid = [(s, n) for s in HET for n in SIZES]
    seeds = np.random.SeedSequence(SEED).generate_state(len(grid), dtype=np.uint64)
    with Pool(6) as pool:
        rows = []
        for r in pool.imap_unordered(job, [(s, n, int(x)) for (s, n), x in zip(grid, seeds)]):
            rows.append(r)
            print(r["s"], r["n"], round(r["fp_nominal"], 3), round(r["fp_calibrated"], 3),
                  round(r["power_nominal_20"], 3), round(r["power_calibrated_20"], 3), flush=True)
    rows.sort(key=lambda r: (r["s"], r["n"]))
    json.dump(dict(sigma=SIGMA, B=B, reps_calibration=REPS, reps_evaluation=REPS, seed=SEED, rows=rows),
              OUT.open("w"), indent=1)
    print("wrote", OUT)
