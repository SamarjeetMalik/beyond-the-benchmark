#!/usr/bin/env python3
"""Developer-trial missing post-review audit and Table S2 (long/estimated-baseline sensitivity).
Run from the project root: .venv/bin/python -I pilot/audit_rev4.py"""
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import public_analysis as pa  # noqa: E402

rows = list(csv.DictReader((ROOT / "public_data/metr_dev_rct/data_complete.csv").open()))
ai = np.array([r["ai_treatment"] == "1.0" for r in rows])
e = np.array([float(r["predicted_time_no_ai"]) for r in rows])
init = np.array([float(r["initial_implementation_time"]) for r in rows])
has = np.array([r["post_review_implementation_time"] != "" for r in rows])
post = np.array([float(r["post_review_implementation_time"] or 0) for r in rows])
R = lambda P, e, a: 1 - (P[a].sum() / e[a].sum()) / (P[~a].sum() / e[~a].sum())
imp = post.copy()
for arm in (True, False):
    m = has & (ai == arm)
    imp[~has & (ai == arm)] = post[m].sum() / init[m].sum() * init[~has & (ai == arm)]
print(f"missing post-review: {(~has).sum()} ({(~has & ai).sum()} AI, {(~has & ~ai).sum()} no-AI)")
print(f"zero-fill {R(init + post, e, ai):+.3f}  complete-case {R((init + post)[has], e[has], ai[has]):+.3f}  "
      f"ratio-imputed {R(init + imp, e, ai):+.3f}")

tasks, succ = pa.load_th()
def st(ids, m):
    h = np.array([tasks[t][0] for t in ids]); p = np.array([np.mean(succ[m][t]) for t in ids])
    rb = p.mean(); phi = ((1 - p) * h).sum() / h.sum()
    return 1 - 0.2 / rb, 1 - 0.2 - phi, phi / (1 - rb)
for m in sorted(succ, key=lambda m: -np.mean([np.mean(v) for v in succ[m].values()])):
    ids = list(succ[m]); fams = {}
    for t in ids:
        fams.setdefault(tasks[t][3], []).append(t)
    lofo = [st([t for t in ids if tasks[t][3] != f], m)[2] for f in fams]
    print(f"{m:32} naive {st(ids, m)[0]:+.2f} port {st(ids, m)[1]:+.2f} "
          f"measured {st([t for t in ids if tasks[t][1] == 'baseline'], m)[1]:+.2f} "
          f"<8h {st([t for t in ids if tasks[t][0] < 480], m)[1]:+.2f} LOFO hF/h {min(lofo):.1f}-{max(lofo):.1f}")
