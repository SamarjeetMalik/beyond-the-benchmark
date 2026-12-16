#!/usr/bin/env python3
"""Final versions of main-text Figures 1-6 (Figure 7 is TikZ in the LaTeX source).

Draws only from saved results, so no estimate changes here:
  pilot/public_data/robustness.json, pilot/public_data/metr_th11/runs.jsonl, figures/power_calibrated.json
Run from the project root, after robustness_analysis.py and power_calibrated.py:
  .venv/bin/python -I figures/revise_figures.py
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("pdf")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import make_figures as mf  # noqa: E402

DATA = HERE.parent / "pilot" / "public_data"
R = json.load((DATA / "robustness.json").open())


def port_under_8h(model, kappa=0.2, alpha=1.0):
    """Assumption-implied portfolio NRTD on tasks with human time under 8 hours."""
    h, succ = {}, {}
    for r in RUNS:
        h[r["task_id"]] = r["human_minutes"]
        if r["alias"] == model:
            succ.setdefault(r["task_id"], []).append(r["score_binarized"])
    ids = [t for t in succ if h[t] < 480]
    H = np.array([h[t] for t in ids])
    p = np.array([np.mean(succ[t]) for t in ids])
    return 1 - kappa - alpha * ((1 - p) * H).sum() / H.sum()


def successful_long_tasks(model):
    """Number of tasks of at least one hour with any successful run."""
    return len({r["task_id"] for r in RUNS if r["alias"] == model and r["human_minutes"] >= 60 and r["score_binarized"] > 0})


RUNS = [json.loads(line) for line in (DATA / "metr_th11" / "runs.jsonl").open()]
P = json.load((HERE / "power_calibrated.json").open())
MODELS = sorted({k.split("|")[0] for k in R}, key=lambda m: -R[f"{m}|all|equal"]["point"]["r_bar"])
short = lambda m: m.replace(" (Inspect)", "")
LABEL = dict(fontsize=6.5, ha="center", va="center", bbox=dict(fc="white", ec="none", alpha=0.88, pad=0.8))


def fig1():
    naive, c1 = 0.20, 0.80
    r, y = np.linspace(0.30, 1.0, 500), np.linspace(0.5, 3.0, 500)
    X, Y = np.meshgrid(r, y)
    Z = np.ma.array(naive - (1 - X) * (Y - c1), mask=(1 - X) * Y > 1)
    levels = np.arange(-0.6, 0.45, 0.1)
    # Colour midpoint at NRTD = 0, so every loss band is red and every saving band blue.
    cmap = ListedColormap(plt.get_cmap("RdBu")(0.5 + (levels[:-1] + 0.05) / 1.2))
    fig, ax = plt.subplots(figsize=(mf.COL_W, 2.25))
    cf = ax.contourf(X, Y, Z, levels=levels, cmap=cmap, norm=BoundaryNorm(levels, cmap.N))
    ax.contour(X, Y, Z, levels=[l for l in levels if l < -1e-9], colors="k", linewidths=0.6, linestyles="--")
    ax.contour(X, Y, Z, levels=[l for l in levels if l > 1e-9], colors="k", linewidths=0.6, linestyles="-")
    ax.contour(X, Y, Z, levels=[0.0], colors="k", linewidths=1.8)
    ax.contourf(X, Y, ((1 - X) * Y > 1).astype(float), levels=[0.5, 1.5], colors="none", hatches=["//"])
    ax.text(0.45, 2.72, "infeasible", color=mf.INK2, **{k: v for k, v in LABEL.items()})
    ax.text(0.62, 2.28, "net loss", fontweight="bold", color="k", **LABEL)
    ax.text(0.88, 0.62, "net saving", fontweight="bold", color="k", **LABEL)
    ax.text(0.47, 0.80, "naive exact: $\\bar h_F = C_1$", color="k", **LABEL)
    for lab, (px, py), val in [("A", (0.75, 1.0), "+15%"), ("B", (0.75, 1.9), "−7.5%")]:
        ax.plot(px, py, "o", ms=7, mfc="white", mec="k", mew=1.5, zorder=5)
        ax.annotate(f"{lab} {val}", (px, py), xytext=(-7, 0), textcoords="offset points", ha="right", va="center",
                    fontsize=7, fontweight="bold", bbox=dict(fc="white", ec="none", alpha=0.88, pad=0.8))
    ax.set_xlabel("AI acceptance rate $S/n$")
    ax.set_ylabel(r"Failed-task cost / average, $\bar h_F/\bar h$")
    ax.set_title("Naive saving fixed at 20%; bold line = break-even", loc="left", fontsize=7.5)
    cb = fig.colorbar(cf, ax=ax, pad=0.02, ticks=[-0.6, -0.4, -0.2, 0, 0.2, 0.4])
    cb.ax.set_yticklabels(["−60%", "−40%", "−20%", "0", "+20%", "+40%"])
    cb.set_label("Portfolio NRTD", color=mf.INK2)
    cb.outline.set_visible(False)
    cb.ax.tick_params(colors=mf.MUTED, labelcolor=mf.INK2, labelsize=6.5)
    fig.savefig(HERE / "fig1_bias_map.pdf")
    plt.close(fig)


def fig2():
    rows = [("AI, scenario B", 38, "86 h", "+6 h"), ("AI, scenario A", 20, "68 h", "−12 h")]
    fig, ax = plt.subplots(figsize=(mf.COL_W, 1.55))
    ax.barh(2, 80, height=0.58, color=mf.MUTED, edgecolor="white", linewidth=1.5)
    ax.text(40, 2, "80", ha="center", va="center", fontsize=6.8, color="white")
    ax.text(81.5, 2, "80 h", va="center", fontsize=7, color=mf.INK, fontweight="bold")
    for i, (_, fb, total, diff) in enumerate(rows):
        left = 0
        for w, col, lab in [(36, mf.BLUE, "AI: accepted tasks"), (12, mf.ORANGE, "AI: failed attempts"),
                            (fb, mf.AQUA, "Human fallback")]:
            ax.barh(i, w, left=left, height=0.58, color=col, edgecolor="white", linewidth=1.5,
                    label=lab if i == 0 else None)
            ax.text(left + w / 2, i, str(w), ha="center", va="center", fontsize=6.8,
                    color="white" if col == mf.BLUE else mf.INK)
            left += w
        ax.text(left + 1.5, i, f"{total} ({diff})", va="center", fontsize=7, color=mf.INK, fontweight="bold",
                bbox=dict(fc="white", ec="none", pad=0.6), zorder=6)
    ax.axvline(80, color=mf.INK2, linestyle="--", linewidth=0.9)
    ax.text(80, 2.48, "human-only total", ha="center", va="bottom", fontsize=6.5, color=mf.INK2)
    ax.set_yticks([0, 1, 2])
    ax.set_yticklabels(["AI, scenario B", "AI, scenario A", "Human-only"], color=mf.INK)
    ax.set_xlim(0, 112)
    ax.set_xticks(range(0, 101, 20))
    ax.set_xlabel("Human person-hours to complete all 8 tasks")
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    mf.grid(ax, "x")
    ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.42, 1.06), fontsize=6.5, handlelength=1.0, columnspacing=0.9)
    fig.savefig(HERE / "fig2_ledger.pdf")
    plt.close(fig)


def fig3():
    y = np.arange(len(MODELS))[::-1].astype(float)
    fig, (a, b) = plt.subplots(1, 2, figsize=(mf.FULL_W, 2.85), sharey=True, gridspec_kw=dict(wspace=0.08))
    series = [(0.20, "all", "equal", mf.BLUE, "o", "all 228 tasks (95% interval)", True),
              (-0.20, "ge1h", "equal", mf.INK, "^", "tasks ≥ 1 h (95% interval)", True),
              (0.0, "all", "family", mf.ORANGE, "s", "family-weighted", False),
              (0.0, "measured", "equal", mf.AQUA, "D", "measured baselines", False)]
    for ax, key, ref, lab in [(a, "rho", 0, r"Spearman $\rho(h_i,\,1-p_i)$"),
                              (b, "hf", 1, r"Relative cost of failed tasks $\bar h_F/\bar h$")]:
        for off, sub, wt, col, mk, name, bars in series:
            rows = [(yi, R[f"{m}|{sub}|{wt}"]) for yi, m in zip(y, MODELS)
                    if R[f"{m}|{sub}|{wt}"]["point"]["r_bar"] > 0]
            yy = np.array([r[0] for r in rows]) + off
            v = np.array([r[1]["point"][key] for r in rows])
            if bars:
                lo = np.array([r[1]["ci"][key][0] for r in rows])
                hi = np.array([r[1]["ci"][key][1] for r in rows])
                if sub == "ge1h" and key == "rho":     # interval not meaningful with <= 2 successful tasks
                    few = np.array([successful_long_tasks(m) <= 2 for m in MODELS
                                    if R[f"{m}|{sub}|{wt}"]["point"]["r_bar"] > 0])
                    lo, hi = np.where(few, v, lo), np.where(few, v, hi)
                ax.errorbar(v, yy, xerr=[v - lo, hi - v], fmt=mk, ms=3.0, color=col, ecolor=col,
                            elinewidth=0.8, capsize=0, label=name, zorder=3)
            else:
                ax.plot(v, yy, mk, ms=2.8, mfc="white", mec=col, mew=0.8, label=name, zorder=4)
        ax.axvline(ref, color=mf.INK2, linestyle="--", linewidth=0.9)
        ax.set_xlabel(lab)
        mf.grid(ax, "x")
    a.set_yticks(y)
    a.set_yticklabels([short(m) for m in MODELS], fontsize=6.0, color=mf.INK)
    a.tick_params(axis="y", length=0)
    a.set_ylim(-0.6, len(MODELS) - 0.4)
    a.set_xlim(-0.4, 1.0)
    a.set_xticks([-0.2, 0, 0.2, 0.4, 0.6, 0.8, 1.0])
    b.set_xscale("log")
    b.set_xlim(0.8, 12)
    b.set_xticks([1, 2, 4, 8])
    b.set_xticklabels(["1", "2", "4", "8"])
    b.minorticks_off()
    a.set_title("(a) Failure–cost association", loc="left")
    b.set_title("(b) How expensive the failed tasks are", loc="left")
    h, l = a.get_legend_handles_labels()
    order = [l.index(x[5]) for x in series]
    h, l = [h[i] for i in order], [l[i] for i in order]
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=6.5, bbox_to_anchor=(0.55, -0.10))
    fig.savefig(HERE / "fig9_forest.pdf", bbox_inches="tight")
    plt.close(fig)


def fig4():
    keep = ["Claude Opus 4.6 (Inspect)", "GPT-5.2", "GPT-5.3-Codex", "Gemini 3 Pro", "o3 (Inspect)",
            "Claude 3.7 Sonnet (Inspect)", "GPT-4o (Inspect)"]
    y = np.arange(len(keep))[::-1]
    fig, ax = plt.subplots(figsize=(mf.COL_W, 2.08))
    ax.axvspan(-0.4, 0, color="#f2a3a2", alpha=0.22, lw=0)
    ax.text(-0.2, y[0] + 0.28, "net loss", fontsize=6.3, color="#a52a2a", ha="center", va="center")
    for yi, m in zip(y, keep):
        d = R[f"{m}|all|equal"]
        nv, pt, (lo, hi) = d["point"]["naive"], d["point"]["port"], d["ci"]["port"]
        ax.plot([pt, nv], [yi, yi], color=mf.GRID, lw=1.6, zorder=1)
        ax.plot([lo, hi], [yi, yi], color=mf.BLUE, lw=1.5, zorder=2, solid_capstyle="butt")
        ax.plot(nv, yi, "o", color=mf.MUTED, ms=5, zorder=3)
        ax.plot(port_under_8h(m), yi, "D", mfc="white", mec=mf.BLUE, mew=1.0, ms=3.8, zorder=4)
        ax.plot(pt, yi, "o", color=mf.BLUE, ms=5, mec="white", mew=0.5, zorder=5)
    ax.axvline(0, color=mf.INK2, lw=0.8, linestyle="--")
    ax.set_ylim(y[-1] - 0.55, y[0] + 0.55)
    ax.set_yticks(y)
    ax.set_yticklabels([short(m) for m in keep], fontsize=6.5, color=mf.INK)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(-0.4, 0.9)
    ax.xaxis.set_major_formatter(mticker.PercentFormatter(1.0, decimals=0))
    ax.set_xlabel("Implied researcher-time displacement (κ = 0.2, α = 1)")
    ax.plot([], [], "o", color=mf.MUTED, ms=4, label="naive")
    ax.plot([], [], "o-", color=mf.BLUE, ms=4, lw=1.3, label="portfolio, 95% interval")
    ax.plot([], [], "D", mfc="white", mec=mf.BLUE, ms=3.5, label="portfolio, tasks < 8 h")
    ax.legend(loc="lower center", bbox_to_anchor=(0.42, 1.0), ncol=3, fontsize=6, frameon=False,
              handletextpad=0.3, columnspacing=0.8)
    mf.grid(ax, "x")
    fig.savefig(HERE / "fig11_naive_vs_portfolio.pdf")
    plt.close(fig)


def fig5():
    show = [("Claude Opus 4.6 (Inspect)", mf.BLUE, "Claude Opus 4.6", 0.02, 2.34),
            ("o3 (Inspect)", mf.ORANGE, "o3", 0.02, 1.41),
            ("GPT-4o (Inspect)", mf.INK, "GPT-4o", 0.02, 0.74)]
    fig, ax = plt.subplots(figsize=(mf.COL_W, 2.08))
    kap = np.linspace(0, 1, 300)
    op = R["Claude Opus 4.6 (Inspect)|all|equal"]["point"]
    mask = kap < op["r_bar"]
    ax.fill_between(kap[mask], (1 - kap[mask]) / op["phi"], 2.5, color="#f2a3a2", alpha=0.25, lw=0)
    for m, col, lab, xl, yl in show:
        pt = R[f"{m}|all|equal"]["point"]
        ax.plot(kap, (1 - kap) / pt["phi"], color=col, lw=1.5)
        ax.plot([pt["r_bar"]] * 2, [0, 2.5], color=col, lw=0.9, ls="--")
        ax.text(xl, yl, lab, color=col, fontsize=6.5, fontweight="bold", ha="left", va="center")
    ax.text(0.60, 2.03, "Opus 4.6:\nnaive saving,\nportfolio loss", fontsize=6.1, color="#7f1d1d", ha="center", va="center")
    ax.plot(0.2, 1.0, "o", ms=5.5, mfc="white", mec=mf.INK, mew=1.2, zorder=6)
    ax.annotate("paper's assumption\n(κ = 0.2, α = 1)", (0.2, 1.0), xytext=(0.06, 0.33), fontsize=6.1, color=mf.INK,
                ha="left", va="center", arrowprops=dict(arrowstyle="-", color=mf.INK2, lw=0.7, shrinkB=3))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 2.5)
    ax.set_xlabel(r"Oversight cost per AI-led attempt, $\kappa$ (fraction of by-hand time)")
    ax.set_ylabel(r"Fallback cost, $\alpha$" + "\n(fraction of by-hand time)")
    mf.grid(ax, "both")
    fig.savefig(HERE / "fig10_breakeven.pdf")
    plt.close(fig)


def fig6():
    rows = [r for r in P["rows"] if r["s"] == 0.5]
    n = np.array([r["n"] for r in rows])
    reps = P["reps_evaluation"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(mf.COL_W, 1.72), gridspec_kw=dict(wspace=0.6, width_ratios=[1.35, 1]))
    for d, col in [(30, mf.AQUA), (20, mf.ORANGE), (10, mf.BLUE)]:
        a.plot(n, [r[f"power_nominal_{d}"] for r in rows], color=col, lw=0.8, ls="--")
        a.plot(n, [r[f"power_calibrated_{d}"] for r in rows], color=col, marker="o", ms=2.6, lw=1.3, label=f"{d}%")
    a.axhline(0.8, color=mf.INK2, linestyle=":", linewidth=1)
    a.set_ylim(0, 1.02)
    a.set_ylabel("Power")
    a.set_title("(a) True saving", loc="left")
    a.legend(fontsize=6, loc="lower right", handlelength=1.2)
    for key, col, mk, lab in [("fp_nominal", mf.MUTED, "o", "uncalibrated"), ("fp_calibrated", mf.BLUE, "s", "calibrated")]:
        v = np.array([r[key] for r in rows])
        b.errorbar(n, v, yerr=1.96 * np.sqrt(v * (1 - v) / reps), color=col, marker=mk, ms=2.6, lw=1.1,
                   elinewidth=0.8, capsize=0, label=lab)
    b.axhline(0.025, color="k", linestyle="--", linewidth=0.8)
    b.text(400, 0.012, "nominal 2.5%", fontsize=5.8, color="k", ha="right", va="center")
    b.set_ylim(0, 0.15)
    b.set_ylabel("False-positive rate")
    b.set_title("(b) No true effect", loc="left")
    b.legend(fontsize=5.8, loc="upper right", handlelength=1.2)
    for ax in (a, b):
        ax.set_xscale("log")
        ax.set_xticks([10, 40, 100, 400])
        ax.set_xticklabels([10, 40, 100, 400])
        ax.minorticks_off()
        ax.set_xlabel("Matched tasks")
        mf.grid(ax)
    fig.savefig(HERE / "fig5_power_col.pdf")
    plt.close(fig)


if __name__ == "__main__":
    for f in (fig1, fig2, fig3, fig4, fig5, fig6):
        f()
    print("figures written")
