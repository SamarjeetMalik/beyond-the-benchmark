#!/usr/bin/env python3
"""Uncertainty and robustness for the Time Horizon 1.1 reanalysis (reviewer revision, Oct 2026).

For every model: Spearman(h, 1-p), relative cost of failed tasks hF/h, failed share of effort phi,
and assumption-implied portfolio NRTD, each with a 95% interval from a two-level bootstrap
(task families resampled with replacement, then runs resampled within each task).
Robustness: equal vs family weighting, measured-baseline tasks only, tasks >= 1 hour.
Sensitivity: NRTD(kappa, alpha) = 1 - kappa - alpha * phi, where fallback F_i1 = alpha * h_i.

Run from the project root:  .venv/bin/python -I pilot/robustness_analysis.py
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parent
TH = ROOT / "public_data" / "metr_th11" / "runs.jsonl"
OUT = ROOT / "public_data"
RNG = np.random.default_rng(20261023)
B = 2000
KAPPA, ALPHA = 0.2, 1.0


def load():
    runs = [json.loads(line) for line in TH.open()]
    meta, succ = {}, defaultdict(lambda: defaultdict(list))
    for r in runs:
        meta[r["task_id"]] = dict(h=r["human_minutes"], src=r["human_source"], fam=r["task_family"])
        if r["alias"] != "human":
            succ[r["alias"]][r["task_id"]].append(r["score_binarized"])
    fam_size = defaultdict(int)
    for m in meta.values():
        fam_size[m["fam"]] += 1
    for m in meta.values():
        m["w_fam"] = 1 / np.sqrt(fam_size[m["fam"]])        # METR-style 1/sqrt(family size)
    return meta, succ


def wspearman(x, y, w):
    if np.ptp(x) == 0 or np.ptp(y) == 0:      # constant input: correlation undefined (not rounding residue)
        return np.nan
    rx, ry = rankdata(x), rankdata(y)
    w = w / w.sum()
    mx, my = (w * rx).sum(), (w * ry).sum()
    cov = (w * (rx - mx) * (ry - my)).sum()
    vx, vy = (w * (rx - mx) ** 2).sum(), (w * (ry - my) ** 2).sum()
    return cov / np.sqrt(vx * vy) if vx > 0 and vy > 0 else np.nan


def stats(h, p, w):
    r_bar = (w * p).sum() / w.sum()
    phi = (w * (1 - p) * h).sum() / (w * h).sum()
    return dict(rho=wspearman(h, 1 - p, w), r_bar=r_bar, phi=phi,
                hf=phi / (1 - r_bar) if r_bar < 1 else np.nan,
                naive=1 - KAPPA / r_bar, port=1 - KAPPA - ALPHA * phi)


def analyse(meta, succ, model, keep, weight):
    ids = [t for t in succ[model] if keep(meta[t])]
    h = np.array([meta[t]["h"] for t in ids])
    w = np.array([meta[t]["w_fam"] if weight == "family" else 1.0 for t in ids])
    runs = [np.array(succ[model][t], float) for t in ids]
    p = np.array([r.mean() for r in runs])
    nrun = np.array([len(r) for r in runs])
    point = stats(h, p, w)
    fams = defaultdict(list)
    for k, t in enumerate(ids):
        fams[meta[t]["fam"]].append(k)
    fam_idx = list(fams.values())
    boots = defaultdict(list)
    for _ in range(B):
        pick = RNG.integers(0, len(fam_idx), len(fam_idx))
        ix = np.concatenate([fam_idx[j] for j in pick])
        pb = RNG.binomial(nrun[ix], p[ix]) / nrun[ix]      # resampling runs within a task
        s = stats(h[ix], pb, w[ix])
        for key, v in s.items():
            boots[key].append(v)
    ci = {k: tuple(np.nanquantile(v, [0.025, 0.975])) for k, v in boots.items()}
    return point, ci, len(ids)


SUBSETS = {
    "all": lambda m: True,
    "measured": lambda m: m["src"] == "baseline",
    "ge1h": lambda m: m["h"] >= 60,
}


def main():
    meta, succ = load()
    models = sorted(succ, key=lambda m: -np.mean([np.mean(v) for v in succ[m].values()]))
    res = {}
    for m in models:
        for sub in SUBSETS:
            for wt in ("equal", "family"):
                if sub != "all" and wt == "family":
                    continue
                res[(m, sub, wt)] = analyse(meta, succ, m, SUBSETS[sub], wt)
        print(f"done {m}")
    # report
    L = ["# Robustness of the Time Horizon 1.1 reanalysis", "",
         f"Two-level bootstrap ({B} draws): task families resampled, then runs within tasks. "
         "Family weight = 1/sqrt(tasks in family).", "",
         "| Model | rho (equal) | rho (family wt) | rho (measured only) | rho (>=1 h) | hF/h (equal) | phi | implied NRTD k=.2 a=1 |",
         "|---|---|---|---|---|---|---|---|"]
    fmt = lambda pt, ci, k, f="{:+.2f}": (f.format(pt[k]) + " [" + f.format(ci[k][0]) + ", " + f.format(ci[k][1]) + "]")
    for m in models:
        a = res[(m, "all", "equal")]; fw = res[(m, "all", "family")]
        me = res[(m, "measured", "equal")]; lo = res[(m, "ge1h", "equal")]
        L.append(f"| {m.replace(' (Inspect)', '')} | {fmt(a[0], a[1], 'rho')} | {fmt(fw[0], fw[1], 'rho')} | "
                 f"{fmt(me[0], me[1], 'rho')} | {fmt(lo[0], lo[1], 'rho')} | {fmt(a[0], a[1], 'hf', '{:.1f}')} | "
                 f"{a[0]['phi']:.2f} | {fmt(a[0], a[1], 'port', '{:+.2f}')} |")
    # summary ranges
    def rng_(sub, wt, key):
        v = [res[(m, sub, wt)][0][key] for m in models]
        lo = [res[(m, sub, wt)][1][key][0] for m in models]
        return np.nanmin(v), np.nanmax(v), np.nanmin(lo)
    L += ["", "## Summary ranges across all 20 models", ""]
    for sub, wt in [("all", "equal"), ("all", "family"), ("measured", "equal"), ("ge1h", "equal")]:
        a, b, lo = rng_(sub, wt, "rho"); c, d, lo2 = rng_(sub, wt, "hf")
        n = res[(models[0], sub, wt)][2]
        L.append(f"- {sub}/{wt} (n = {n} tasks): rho {a:+.2f} to {b:+.2f} (lowest lower bound {lo:+.2f}); "
                 f"hF/h {c:.1f} to {d:.1f} (lowest lower bound {lo2:.2f})")
    # (kappa, alpha) sensitivity for two models
    L += ["", "## Implied portfolio NRTD under (kappa, alpha); naive NRTD depends on kappa only", ""]
    for m in ["Claude Opus 4.6 (Inspect)", "o3 (Inspect)"]:
        pt = res[(m, "all", "equal")][0]
        L.append(f"**{m.replace(' (Inspect)', '')}** (phi = {pt['phi']:.2f}, success = {pt['r_bar']:.2f})")
        L.append("| kappa \\ alpha | 0.5 | 0.75 | 1.0 | 1.5 | 2.0 | naive |")
        L.append("|---|---|---|---|---|---|---|")
        for k in (0.1, 0.2, 0.3, 0.5):
            row = " | ".join(f"{1 - k - a * pt['phi']:+.0%}" for a in (0.5, 0.75, 1.0, 1.5, 2.0))
            L.append(f"| {k} | {row} | {1 - k / pt['r_bar']:+.0%} |")
        L.append("")
    (OUT / "robustness.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    json.dump({f"{k[0]}|{k[1]}|{k[2]}": {"point": v[0], "ci": v[1], "n": v[2]} for k, v in res.items()},
              (OUT / "robustness.json").open("w"), indent=1, default=float)
    figures(res, models)


def figures(res, models):
    import matplotlib
    matplotlib.use("pdf")
    import matplotlib.pyplot as plt
    import sys
    sys.path.insert(0, str(ROOT.parent / "figures"))
    import make_figures as mf
    names = [m.replace(" (Inspect)", "") for m in models]
    y = np.arange(len(models))[::-1]
    fig, (a, b) = plt.subplots(1, 2, figsize=(mf.FULL_W, 2.75), sharey=True, gridspec_kw=dict(wspace=0.08))
    for ax, key, ref, lab in [(a, "rho", 0, r"Spearman $\rho(h_i,\,1-p_i)$"),
                              (b, "hf", 1, r"Relative cost of failed tasks $\bar h_F/\bar h$")]:
        for off, sub, wt, col, mk, name in [(0.18, "all", "equal", mf.BLUE, "o", "all tasks"),
                                            (0.0, "all", "family", mf.ORANGE, "s", "family-weighted"),
                                            (-0.18, "measured", "equal", mf.AQUA, "D", "measured baselines only")]:
            pts = [res[(m, sub, wt)] for m in models]
            v = np.array([p[0][key] for p in pts]); lo = np.array([p[1][key][0] for p in pts]); hi = np.array([p[1][key][1] for p in pts])
            ax.errorbar(v, y + off, xerr=[v - lo, hi - v], fmt=mk, ms=3.2, color=col, ecolor=col,
                        elinewidth=0.9, capsize=0, label=name)
        ax.axvline(ref, color=mf.INK2, linestyle="--", linewidth=0.9)
        ax.set_xlabel(lab)
        mf.grid(ax, "x")
    a.set_yticks(y); a.set_yticklabels(names, fontsize=6.0, color=mf.INK)
    a.tick_params(axis="y", length=0)
    a.set_xlim(-0.2, 1.0)
    b.set_xscale("log"); b.set_xlim(0.8, 12); b.set_xticks([1, 2, 4, 8]); b.set_xticklabels(["1", "2", "4", "8"]); b.minorticks_off()
    a.set_title("(a) Failure–cost association", loc="left")
    b.set_title("(b) How expensive the failed tasks are", loc="left")
    h_, l_ = a.get_legend_handles_labels()
    fig.legend(h_, l_, loc="lower center", ncol=3, fontsize=6.5, bbox_to_anchor=(0.55, -0.11))
    fig.savefig(ROOT.parent / "figures" / "fig9_forest.pdf")
    plt.close(fig)

    # break-even lines in the (kappa, alpha) plane
    fig, ax = plt.subplots(figsize=(mf.COL_W, 2.3))
    kap = np.linspace(0, 1, 200)
    show = [("Claude Opus 4.6 (Inspect)", mf.VIOLET, "Claude Opus 4.6"), ("o3 (Inspect)", mf.MAGENTA, "o3"),
            ("GPT-4o (Inspect)", mf.GREEN, "GPT-4o")]
    for m, col, lab in show:
        phi = res[(m, "all", "equal")][0]["phi"]
        ax.plot(kap, (1 - kap) / phi, color=col, label=lab)
    ax.plot(KAPPA, ALPHA, "o", ms=6, mfc="white", mec=mf.INK, mew=1.3, zorder=5)
    ax.annotate("assumption used in the paper\n(κ = 0.2, α = 1)", (KAPPA, ALPHA), xytext=(0.30, 2.25), fontsize=6.3,
                color=mf.INK, arrowprops=dict(arrowstyle="-", color=mf.INK2, lw=0.7))
    ax.set_xlim(0, 1); ax.set_ylim(0, 2.5)
    ax.set_xlabel(r"Oversight cost per AI-led attempt, $\kappa$ (fraction of by-hand time)")
    ax.set_ylabel(r"Fallback cost, $\alpha$" + "\n(fraction of by-hand time)")
    ax.text(0.04, 0.12, "below a line: net saving", fontsize=6.3, color=mf.INK2)
    ax.text(0.80, 1.85, "above a line:\nnet loss", fontsize=6.3, color=mf.INK2)
    ax.legend(loc="center right", bbox_to_anchor=(1.0, 0.45), fontsize=6.3)
    mf.grid(ax, "both")
    fig.savefig(ROOT.parent / "figures" / "fig10_breakeven.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()


def dumbbell(keys=None, fname="fig11_naive_vs_portfolio.pdf", height=2.3):
    """Naive vs assumption-implied portfolio NRTD per model (kappa = 0.2, alpha = 1)."""
    import matplotlib
    matplotlib.use("pdf")
    import matplotlib.pyplot as plt
    import sys
    sys.path.insert(0, str(ROOT.parent / "figures"))
    import make_figures as mf
    R = json.load((OUT / "robustness.json").open())
    models = [k.split("|")[0] for k in R if k.endswith("|all|equal")]
    models.sort(key=lambda m: -R[f"{m}|all|equal"]["point"]["r_bar"])
    if keys:
        models = [m for m in models if m in keys]
    y = np.arange(len(models))[::-1]
    fig, ax = plt.subplots(figsize=(mf.COL_W, height))
    ax.axvspan(-0.4, 0, color="#f2a3a2", alpha=0.25, lw=0)
    ax.text(-0.33, y[-1] - 0.5, "net loss", fontsize=6.3, color="#a52a2a", ha="center")
    for yi, m in zip(y, models):
        d = R[f"{m}|all|equal"]
        nv, pt, (lo, hi) = d["point"]["naive"], d["point"]["port"], d["ci"]["port"]
        ax.plot([pt, nv], [yi, yi], color=mf.AXIS, lw=2, zorder=1)
        ax.errorbar(pt, yi, xerr=[[pt - lo], [hi - pt]], fmt="none", ecolor=mf.BLUE, elinewidth=1, zorder=2)
        ax.plot(nv, yi, "o", color=mf.MUTED, ms=5.5, zorder=3)
        ax.plot(pt, yi, "o", color=mf.BLUE, ms=5.5, zorder=3)
    ax.axvline(0, color=mf.INK2, lw=0.8, linestyle="--")
    ax.set_ylim(y[-1] - 0.8, y[0] + 0.5)
    ax.set_yticks(y); ax.set_yticklabels([m.replace(" (Inspect)", "") for m in models], fontsize=6.5, color=mf.INK)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(-0.4, 0.95)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_xlabel("Implied researcher-time displacement (κ = 0.2, α = 1)")
    ax.plot([], [], "o", color=mf.MUTED, label="naive (hours per accepted output)")
    ax.plot([], [], "o", color=mf.BLUE, label="portfolio NRTD, 95% interval")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=6, frameon=False, handletextpad=0.3)
    mf.grid(ax, "x")
    fig.savefig(ROOT.parent / "figures" / fname)
    plt.close(fig)
