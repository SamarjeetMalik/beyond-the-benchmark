#!/usr/bin/env python3
"""Camera-ready additions to the Time Horizon 1.1 reanalysis (10 Dec 2026).

1. Task-suite subsets: the 66 SWAA tasks take a human seconds to under a minute; HCAST and RE-Bench
   tasks (162) are the ones a research group would plausibly delegate. Per model: Spearman(h, 1-p),
   hF/h and assumption-implied portfolio NRTD on HCAST + RE-Bench only, with the same two-level
   bootstrap as robustness_analysis.py.
2. Cross-model trend (a cross-sectional look at model churn, L3): across the 20 models, does the
   relative cost of the failed tasks (hF/h) rise with mean success? Spearman across models, with a
   joint bootstrap that resamples task families once per draw for all models (models share tasks).
3. Shares for the failure-share figure: share of tasks failed (1 - r_bar) vs share of human hours
   in failed tasks (phi), per model, with intervals.

Run from the project root:  .venv/bin/python -I pilot/camera_ready_analysis.py
Writes pilot/public_data/camera_ready.json and camera_ready.md.
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent
TH = ROOT / "public_data" / "metr_th11" / "runs.jsonl"
OUT = ROOT / "public_data"
RNG = np.random.default_rng(20261210)
B = 2000
KAPPA, ALPHA = 0.2, 1.0


def load():
    meta, succ = {}, defaultdict(lambda: defaultdict(list))
    for line in TH.open():
        r = json.loads(line)
        meta[r["task_id"]] = dict(h=r["human_minutes"], fam=r["task_family"], suite=r["task_source"])
        if r["alias"] != "human":
            succ[r["alias"]][r["task_id"]].append(r["score_binarized"])
    return meta, succ


def stats(h, p):
    ok = ~np.isnan(p)
    h, p = h[ok], p[ok]
    r_bar = p.mean()
    phi = ((1 - p) * h).sum() / h.sum()
    rho = spearmanr(h, 1 - p).statistic if np.ptp(p) > 0 else np.nan
    return dict(rho=rho, r_bar=r_bar, fail_share=1 - r_bar, phi=phi,
                hf=phi / (1 - r_bar) if r_bar < 1 else np.nan, port=1 - KAPPA - ALPHA * phi,
                naive=1 - KAPPA / r_bar if r_bar > 0 else np.nan)


def main():
    meta, succ = load()
    models = sorted(succ, key=lambda m: -np.mean([np.mean(v) for v in succ[m].values()]))
    tasks = sorted(meta)
    # tasks x models success-rate and run-count matrices; NaN where a model has no runs on a task
    # (GPT-4 0314, o1-preview and the two Claude 3.5 Sonnets miss 2-15 tasks), as in robustness_analysis.py
    P = np.array([[np.mean(succ[m][t]) if t in succ[m] else np.nan for m in models] for t in tasks])
    N = np.array([[len(succ[m][t]) if t in succ[m] else 0 for m in models] for t in tasks])
    h = np.array([meta[t]["h"] for t in tasks])
    suite = np.array([meta[t]["suite"] for t in tasks])
    fams = defaultdict(list)
    for k, t in enumerate(tasks):
        fams[meta[t]["fam"]].append(k)
    fam_idx = list(fams.values())

    subsets = {"all": np.ones(len(tasks), bool), "hcast_rebench": suite != "SWAA"}
    point = {s: [stats(h[m_], P[m_, j]) for j in range(len(models))] for s, m_ in subsets.items()}
    trend_pt = spearmanr([d["r_bar"] for d in point["all"]], [d["hf"] for d in point["all"]]).statistic

    boots = {s: defaultdict(lambda: defaultdict(list)) for s in subsets}
    trend_b = []
    for _ in range(B):
        pick = RNG.integers(0, len(fam_idx), len(fam_idx))
        ix = np.concatenate([fam_idx[j] for j in pick])
        Nb = N[ix]
        Pb = np.where(Nb > 0, RNG.binomial(Nb, np.nan_to_num(P[ix])) / np.maximum(Nb, 1), np.nan)
        for s, mask in subsets.items():
            keep = mask[ix]
            for j in range(len(models)):
                d = stats(h[ix][keep], Pb[keep, j])
                for k, v in d.items():
                    boots[s][j][k].append(v)
        rb = [np.nanmean(Pb[:, j]) for j in range(len(models))]
        hf = [stats(h[ix], Pb[:, j])["hf"] for j in range(len(models))]
        trend_b.append(spearmanr(rb, hf).statistic)
    ci = {s: [{k: tuple(np.nanquantile(v, [0.025, 0.975])) for k, v in boots[s][j].items()}
              for j in range(len(models))] for s in subsets}
    trend_ci = tuple(np.nanquantile(trend_b, [0.025, 0.975]))

    res = dict(models=models, n_tasks={s: int(m_.sum()) for s, m_ in subsets.items()},
               point=point, ci=ci, trend=dict(spearman_rbar_hf=trend_pt, ci=trend_ci, B=B))
    json.dump(res, (OUT / "camera_ready.json").open("w"), indent=1, default=float)

    L = ["# Camera-ready additions (TH1.1)", "",
         f"Subsets: all = {res['n_tasks']['all']} tasks; HCAST+RE-Bench = {res['n_tasks']['hcast_rebench']} tasks "
         "(SWAA excluded). Two-level bootstrap, B = 2000, seed 20261210.", "",
         "| Model | rho all | rho HCAST+RE | hF/h all | hF/h HCAST+RE | port all | port HCAST+RE | fail share | phi |",
         "|---|---|---|---|---|---|---|---|---|"]
    f = lambda s, j, k, fmt: (fmt.format(point[s][j][k]) + " [" + fmt.format(ci[s][j][k][0]) + ", "
                              + fmt.format(ci[s][j][k][1]) + "]")
    for j, m in enumerate(models):
        L.append(f"| {m.replace(' (Inspect)', '')} | {f('all', j, 'rho', '{:+.2f}')} | {f('hcast_rebench', j, 'rho', '{:+.2f}')} | "
                 f"{f('all', j, 'hf', '{:.2f}')} | {f('hcast_rebench', j, 'hf', '{:.2f}')} | "
                 f"{f('all', j, 'port', '{:+.2f}')} | {f('hcast_rebench', j, 'port', '{:+.2f}')} | "
                 f"{point['all'][j]['fail_share']:.2f} | {point['all'][j]['phi']:.2f} |")
    sub = "hcast_rebench"
    rr = [point[sub][j]["rho"] for j in range(len(models))]
    lo = [ci[sub][j]["rho"][0] for j in range(len(models))]
    hh = [point[sub][j]["hf"] for j in range(len(models))]
    L += ["", f"HCAST+RE-Bench: rho {np.nanmin(rr):+.2f} to {np.nanmax(rr):+.2f}, lowest lower bound {np.nanmin(lo):+.2f}; "
          f"hF/h {np.nanmin(hh):.2f} to {np.nanmax(hh):.2f}",
          f"Cross-model trend: Spearman(r_bar, hF/h) across {len(models)} models = {trend_pt:+.2f} "
          f"[{trend_ci[0]:+.2f}, {trend_ci[1]:+.2f}] (joint family bootstrap)"]
    (OUT / "camera_ready.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
