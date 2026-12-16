#!/usr/bin/env python3
"""Descriptive numbers for the Time Horizon 1.1 reanalysis that no other script prints
(added in release v1.1 after the final audit; deterministic, no random numbers):

  * task, family, suite and baseline-source counts; tasks >= 1 h, >= 8 h (and how many measured), < 8 h;
    duration ranges; SWAA share of total human hours            (main text, Sections 4.2 and 4.3)
  * human baseline runs and failures; Spearman(h, human failure rate) on non-SWAA tasks
    with at least one human run                                  (main text, Section 4.2)
  * Table S2: naive / portfolio NRTD (kappa = 0.2, alpha = 1) on all tasks, measured-baseline tasks,
    tasks under 8 h, and with family weights; tasks < 8 h for Opus 4.6 and o3 (main text, Section 4.3)
  * leave-one-task-family-out change in hF/h for the Table S2 models (Table S2 caption)

Run from the project root after downloading the data (see README):
    python -I pilot/descriptive_counts.py
"""
import collections
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
import robustness_analysis as ra  # noqa: E402  (load(), stats(); KAPPA = 0.2, ALPHA = 1)

runs = [json.loads(line) for line in ra.TH.open()]
meta = {}
for r in runs:
    meta[r["task_id"]] = dict(h=r["human_minutes"], src=r["human_source"], suite=r["task_source"], fam=r["task_family"])
h = np.array([m["h"] for m in meta.values()])
print("tasks", len(meta), "| families", len({m["fam"] for m in meta.values()}))
print("suites", dict(collections.Counter(m["suite"] for m in meta.values())))
print("baseline source", dict(collections.Counter(m["src"] for m in meta.values())),
      "| estimated by suite", dict(collections.Counter(m["suite"] for m in meta.values() if m["src"] == "estimate")))
ge8 = [m for m in meta.values() if m["h"] >= 480]
print("tasks >= 1 h", int((h >= 60).sum()), "| >= 8 h", len(ge8), "of which measured",
      sum(m["src"] == "baseline" for m in ge8), "| < 8 h", int((h < 480).sum()))
non_swaa = [m["h"] for m in meta.values() if m["suite"] != "SWAA"]
print("duration range: all %.1f s to %.1f h; HCAST+RE-Bench %.0f s to %.1f h"
      % (h.min() * 60, h.max() / 60, min(non_swaa) * 60, max(non_swaa) / 60))
swaa = sum(m["h"] for m in meta.values() if m["suite"] == "SWAA")
print("SWAA share of human hours %.4f%%" % (100 * swaa / h.sum()))

hum = [r for r in runs if r["alias"] == "human"]
hum_ns = [r for r in hum if r["task_source"] != "SWAA"]
print("human runs", len(hum), "failed", sum(r["score_binarized"] == 0 for r in hum),
      "| outside SWAA", len(hum_ns), "failed", sum(r["score_binarized"] == 0 for r in hum_ns))
per_task = collections.defaultdict(list)
for r in hum_ns:
    per_task[r["task_id"]].append(r["score_binarized"])
ids = list(per_task)
rho = spearmanr([meta[t]["h"] for t in ids], [1 - np.mean(per_task[t]) for t in ids]).statistic
print("Spearman(h, human failure), non-SWAA tasks with human runs: %+.3f over %d tasks" % (rho, len(ids)))

rmeta, succ = ra.load()
models = ["Claude Opus 4.6 (Inspect)", "GPT-5.2", "GPT-5.3-Codex", "Claude Opus 4.5 (Inspect)",
          "o3 (Inspect)", "Claude 3.7 Sonnet (Inspect)", "GPT-4o (Inspect)"]
subsets = [("all", lambda m: True, False), ("measured", lambda m: m["src"] == "baseline", False),
           ("<8h", lambda m: m["h"] < 480, False), ("family-wt", lambda m: True, True)]
print("\nTable S2: naive / portfolio NRTD")
for mdl in models:
    cells = []
    for _, keep, fam in subsets:
        t = [k for k in succ[mdl] if keep(rmeta[k])]
        s = ra.stats(np.array([rmeta[k]["h"] for k in t]), np.array([np.mean(succ[mdl][k]) for k in t]),
                     np.array([rmeta[k]["w_fam"] if fam else 1.0 for k in t]))
        cells.append("%3.0f / %+4.0f%%" % (100 * s["naive"], 100 * s["port"]))
    print("  %-28s" % mdl, " | ".join(cells))

print("\nLeave-one-task-family-out: largest change in hF/h")
worst = (0, None, None)
for mdl in models:
    t = list(succ[mdl])
    H = np.array([rmeta[k]["h"] for k in t]); P = np.array([np.mean(succ[mdl][k]) for k in t])
    F = np.array([rmeta[k]["fam"] for k in t]); w = np.ones(len(t))
    base = ra.stats(H, P, w)["hf"]
    d = max(abs(ra.stats(H[F != f], P[F != f], w[F != f])["hf"] - base) for f in np.unique(F))
    print("  %-28s %.3f" % (mdl, d))
    if d > worst[0]:
        worst = (d, mdl, base)
print("  maximum %.3f (%s)" % worst[:2])
