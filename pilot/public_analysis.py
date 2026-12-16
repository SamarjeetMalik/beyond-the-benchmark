#!/usr/bin/env python3
"""Secondary analysis of two public METR datasets with the paper's estimands.

A. Developer RCT (Becker et al. 2025): 246 issues, 16 developers, randomized within developer,
   with pre-randomization no-AI time estimates. Every issue was finished, so there is no
   selection on acceptance; this tests the size-adjusted portfolio estimator and its inference.
B. Time Horizon 1.1 runs (Kwa et al. lineage): 228 tasks with human baseline minutes and
   per-run AI success for 20 models. This measures how AI failures fall on human effort (P7) and
   what that does to naive vs portfolio NRTD, under an explicit assumption about the human
   effort of an AI-led attempt.

Run from the project root (data are read, never executed):
    .venv/bin/python -I pilot/public_analysis.py
"""
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import norm, spearmanr

ROOT = Path(__file__).resolve().parent
RCT = ROOT / "public_data" / "metr_dev_rct" / "data_complete.csv"
TH = ROOT / "public_data" / "metr_th11" / "runs.jsonl"
OUT = ROOT / "public_data" / "report.md"
RNG = np.random.default_rng(20261022)


# ------------------------------------------------------------------ A. developer RCT
def ratio(P, e, ai):
    return (P[ai].sum() / e[ai].sum()) / (P[~ai].sum() / e[~ai].sum())


def rct():
    rows = list(csv.DictReader(RCT.open()))
    dev = np.array([r["dev_id"] for r in rows])
    ai = np.array([r["ai_treatment"] == "1.0" for r in rows])
    e = np.array([float(r["predicted_time_no_ai"]) for r in rows])
    e_ai_pred = np.array([float(r["predicted_time_ai_allowed"]) for r in rows])
    init = np.array([float(r["initial_implementation_time"]) for r in rows])
    has_post = np.array([r["post_review_implementation_time"] != "" for r in rows])
    post = np.array([float(r["post_review_implementation_time"] or 0) for r in rows])
    P = init + post

    nrtd = 1 - ratio(P, e, ai)
    nrtd_init = 1 - ratio(init, e, ai)
    nrtd_sub = 1 - ratio(P[has_post], e[has_post], ai[has_post])

    # randomization test: permute labels within developer, keeping each developer's AI count
    devs = np.unique(dev)
    members = [np.flatnonzero(dev == d) for d in devs]
    obs = np.log(ratio(P, e, ai))
    perm = np.empty(20000)
    for k in range(len(perm)):
        lab = np.zeros_like(ai)
        for ix in members:
            lab[RNG.permutation(ix)[: ai[ix].sum()]] = True
        perm[k] = np.log(ratio(P, e, lab))
    p_two = (np.abs(perm) >= abs(obs) - 1e-12).mean()
    p_slow = (perm >= obs - 1e-12).mean()

    # developer-cluster BCa interval
    def stat(ds):
        ix = np.concatenate([members[j] for j in ds])
        return 1 - ratio(P[ix], e[ix], ai[ix])
    boot = np.array([stat(RNG.integers(0, len(devs), len(devs))) for _ in range(4000)])
    jack = np.array([stat(np.delete(np.arange(len(devs)), j)) for j in range(len(devs))])
    z0 = norm.ppf((boot < nrtd).mean())
    d = jack.mean() - jack
    a = (d ** 3).sum() / (6 * ((d ** 2).sum()) ** 1.5)
    q = [norm.cdf(z0 + (z0 + z) / (1 - a * (z0 + z))) for z in (norm.ppf(0.025), norm.ppf(0.975))]
    lo, hi = np.quantile(boot, q)

    share = lambda m: post[m & has_post].sum() / P[m & has_post].sum()
    calib = lambda m: P[m].sum() / e[m].sum()
    predicted = 1 - e_ai_pred.sum() / e.sum()
    return {
        "n": len(rows), "devs": len(devs), "n_ai": int(ai.sum()),
        "nrtd": nrtd, "ci": (lo, hi), "p_two": p_two, "p_slow": p_slow,
        "nrtd_init": nrtd_init, "nrtd_sub": nrtd_sub, "n_sub": int(has_post.sum()),
        "post_share_ai": share(ai), "post_share_h": share(~ai),
        "calib_ai": calib(ai), "calib_h": calib(~ai), "predicted": predicted,
    }


# ------------------------------------------------------------------ B. time-horizon runs
MODELS = ["Claude Opus 4.6 (Inspect)", "GPT-5.3-Codex", "Gemini 3 Pro", "GPT-5.2",
          "o3 (Inspect)", "Claude 3.7 Sonnet (Inspect)", "GPT-4o (Inspect)", "GPT-4 0314"]


def load_th():
    runs = [json.loads(line) for line in TH.open()]
    tasks, succ = {}, defaultdict(lambda: defaultdict(list))
    for r in runs:
        tasks[r["task_id"]] = (r["human_minutes"], r["human_source"], r["task_source"], r["task_family"])
        if r["alias"] != "human":
            succ[r["alias"]][r["task_id"]].append(r["score_binarized"])
    return tasks, succ


def th_model(tasks, succ, model, subset):
    ids = [t for t in succ[model] if subset(tasks[t])]
    h = np.array([tasks[t][0] for t in ids])
    p = np.array([np.mean(succ[model][t]) for t in ids])
    r_bar = p.mean()                                    # expected acceptance rate
    phi = ((1 - p) * h).sum() / h.sum()                 # share of human effort on failed tasks
    rho = spearmanr(h, 1 - p).statistic if np.ptp(p) > 0 else np.nan
    hf_ratio = phi / (1 - r_bar) if r_bar < 1 else np.nan   # E[h | fail] / mean h
    return {"model": model, "n": len(ids), "r_bar": r_bar, "phi": phi, "rho": rho,
            "hf_ratio": hf_ratio, "hours": h.sum() / 60,
            # with AI-attempt human effort kappa * h_i, naive = 1 - kappa / r_bar,
            # portfolio = 1 - kappa - phi; naive > 0 > portfolio for kappa in (1 - phi, r_bar)
            "kappa_port0": 1 - phi, "kappa_naive0": r_bar,
            "naive_02": 1 - KAPPA / r_bar if r_bar > 0 else np.nan, "port_02": 1 - KAPPA - phi,
            "h": h, "p": p}


KAPPA = 0.2   # illustrative human effort of an AI-led attempt, as a fraction of by-hand time


SUBSETS = {
    "all 228 tasks": lambda t: True,
    "HCAST + RE-Bench, human-timed": lambda t: t[2] in ("HCAST", "RE-Bench") and t[1] == "baseline",
    "tasks >= 1 hour": lambda t: t[0] >= 60,
}


def main():
    A = rct()
    tasks, succ = load_th()
    L = ["# Secondary analysis of public METR data with the paper's estimands", "",
         "Generated by `pilot/public_analysis.py`. Data: METR, unlicensed public repositories; "
         "analysed and cited, not redistributed.", "",
         "## A. Developer RCT (Becker et al. 2025; 246 issues, 16 developers)", "",
         f"- Size-adjusted portfolio NRTD (time incl. post-review fixes, scaled by each issue's "
         f"pre-randomization no-AI estimate): **{A['nrtd']:+.1%}**, developer-cluster BCa 95% "
         f"[{A['ci'][0]:+.1%}, {A['ci'][1]:+.1%}]",
         f"- Within-developer randomization test (20,000 permutations): two-sided p = {A['p_two']:.3f}; "
         f"one-sided p for a slowdown = {A['p_slow']:.3f}",
         f"- Initial implementation only: {A['nrtd_init']:+.1%}; issues with post-review data only "
         f"(n = {A['n_sub']}): {A['nrtd_sub']:+.1%}",
         f"- Post-review fix-up share of total time: AI {A['post_share_ai']:.1%} vs no-AI "
         f"{A['post_share_h']:.1%}",
         f"- Actual / estimated time: AI arm {A['calib_ai']:.2f}, no-AI arm {A['calib_h']:.2f}; "
         f"developers' own pre-randomization forecast of the AI effect: {A['predicted']:+.1%} saving",
         "- Every issue was completed, so naive and portfolio NRTD coincide here; this dataset "
         "tests the estimator and its inference, not selection.", ""]
    L += ["## B. Time Horizon 1.1 runs (228 tasks, human baseline minutes, per-run AI success)", "",
          "Per task: p = mean binarized success over a model's runs; h = METR's human minutes. "
          "phi = share of human effort on tasks the model fails; h_F/h = mean human cost of a "
          "failed task relative to the average task (Proposition 1's selection ratio).", ""]
    rows_b = {}
    for name, sub in SUBSETS.items():
        L += [f"### {name}", "",
              "| Model | tasks | success rate | failures carry (phi) | h_F / h | Spearman(h, fail) | "
              "naive NRTD at kappa 0.2 | portfolio NRTD at kappa 0.2 | saving hides a loss when kappa in |",
              "|---|---|---|---|---|---|---|---|---|"]
        for m in MODELS:
            if m not in succ:
                continue
            r = th_model(tasks, succ, m, sub)
            rows_b[(name, m)] = r
            lo, hi = r["kappa_port0"], r["kappa_naive0"]
            band = f"({lo:.2f}, {hi:.2f})" if lo < hi else "never"
            L.append(f"| {m.replace(' (Inspect)', '')} | {r['n']} | {r['r_bar']:.0%} | {r['phi']:.0%} | "
                     f"{r['hf_ratio']:.1f} | {r['rho']:+.2f} | {r['naive_02']:+.0%} | {r['port_02']:+.0%} | {band} |")
        L.append("")
    L += ["kappa is the human effort an AI-led attempt costs (specification, monitoring, "
          "verification) as a fraction of doing the task by hand, assumed constant across tasks; "
          "fallback for a failed task is assumed to cost its human time. Within the band, naive "
          "NRTD is positive while portfolio NRTD is negative.", ""]
    OUT.write_text("\n".join(L) + "\n")
    print("\n".join(L))
    json.dump({"rct": {k: (list(v) if isinstance(v, tuple) else v) for k, v in A.items()},
               "th": {f"{k[0]}|{k[1]}": v for k, v in rows_b.items()}},
              (OUT.parent / "summary.json").open("w"), indent=1,
              default=lambda x: x.tolist() if hasattr(x, "tolist") else float(x))
    figure(tasks, succ)


def figure(tasks, succ):
    import matplotlib
    matplotlib.use("pdf")
    import matplotlib.pyplot as plt
    import sys
    sys.path.insert(0, str(ROOT.parent / "figures"))
    import make_figures as mf                          # shared palette, rcParams, dodge()
    show = [("Claude Opus 4.6 (Inspect)", mf.VIOLET, "Claude Opus 4.6"),
            ("o3 (Inspect)", mf.MAGENTA, "o3"), ("GPT-4o (Inspect)", mf.GREEN, "GPT-4o")]
    edges = np.array([0, 1, 4, 15, 60, 240, 960, 2000])
    rng = np.random.default_rng(5)
    fig, (a, b) = plt.subplots(1, 2, figsize=(mf.FULL_W, 2.45), gridspec_kw=dict(wspace=0.36))
    kap = np.linspace(0.0, 1.0, 200)
    ends = []
    for model, col, lab in show:
        r = th_model(tasks, succ, model, SUBSETS["all 228 tasks"])
        h, p = r["h"], r["p"]
        mids, rates, lo_b, hi_b, ns = [], [], [], [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (h >= lo) & (h < hi)
            if m.sum() >= 5:
                pm = p[m]
                boot = rng.choice(pm, (2000, len(pm))).mean(1)      # resample tasks within bin
                mids.append(np.sqrt(max(lo, 0.5) * hi)); rates.append(pm.mean())
                lo_b.append(np.quantile(boot, 0.05)); hi_b.append(np.quantile(boot, 0.95))
                ns.append(int(m.sum()))
        a.fill_between(mids, lo_b, hi_b, color=col, alpha=0.13, lw=0)
        a.plot(mids, rates, color=col, label=lab)
        a.scatter(mids, rates, s=[4 + 1.2 * n for n in ns], color=col, zorder=4, linewidths=0)  # area ~ tasks in bin
        b.plot(kap, (1 - kap) / r["phi"], color=col)
        ends.append(((1 - 0.98) / r["phi"], lab, col))
    print("[fig8] tasks per bin:", ns)
    a.set_xscale("log"); a.set_ylim(0, 1.02)
    a.set_xticks([1, 10, 60, 240, 960]); a.set_xticklabels(["1 min", "10 min", "1 h", "4 h", "16 h"])
    a.minorticks_off()
    a.set_xlabel("Human baseline time for the task"); a.set_ylabel("AI success rate (benchmark)")
    a.set_title("(a) Measured: success by task length", loc="left")
    a.legend(loc="lower left", fontsize=6.5); mf.grid(a)
    b.plot(KAPPA, 1.0, "o", ms=6, mfc="white", mec=mf.INK, mew=1.3, zorder=5)
    b.annotate("assumption used in the text\n(κ = 0.2, α = 1)", (KAPPA, 1.0), xytext=(0.30, 2.25), fontsize=6.3,
               color=mf.INK, arrowprops=dict(arrowstyle="-", color=mf.INK2, lw=0.7))
    b.text(0.03, 0.12, "below a model's line: net saving", fontsize=6.3, color=mf.INK2)
    b.text(0.70, 2.0, "above: net loss", fontsize=6.3, color=mf.INK2)
    b.set_xlim(0, 1); b.set_ylim(0, 2.5)
    b.set_xlabel(r"Oversight cost per AI-led attempt, $\kappa$ (fraction of by-hand time)")
    b.set_ylabel(r"Fallback cost $\alpha$ (fraction of by-hand time)")
    b.set_title("(b) Assumed: break-even oversight and fallback costs", loc="left"); mf.grid(b, "both")
    fig.savefig(ROOT.parent / "figures" / "fig8_metr_th11.pdf")
    plt.close(fig)

if __name__ == "__main__":
    main()
