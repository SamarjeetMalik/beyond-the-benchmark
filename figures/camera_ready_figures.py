#!/usr/bin/env python3
"""Camera-ready matplotlib figures, main text and supplement (revised 11 Dec 2026). Supersedes revise_figures.py.

Draws from saved results, so no estimate changes here, except Figure S2, which is a fixed-seed simulation:
  pilot/public_data/robustness.json, pilot/public_data/camera_ready.json,
  pilot/public_data/metr_th11/runs.jsonl, figures/power_calibrated.json
Run from the project root, after robustness_analysis.py, camera_ready_analysis.py and power_calibrated.py:
  .venv/bin/python -I figures/camera_ready_figures.py
Writes figures/cr_*.pdf (main text) and figures/cr_S*.pdf (supplement). Figures 1 and 9 are TikZ in the LaTeX.

Colour rule used in every figure:
  blue        = portfolio NRTD / true value       grey   = naive metric
  orange      = the fallback work the naive metric never sees;  pink shading = a loss
  light-to-dark blues = increasing magnitude (effect size, acceptance rate)
  violet / dark magenta / green = Claude Opus 4.6 / o3 / GPT-4o wherever single models are named
  near-black = the human-only baseline;  hatching (not a lighter blue) = failed AI attempts
Every figure is saved at its exact print width (no tight cropping), so 7 pt in the script prints at 7 pt.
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
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import make_figures as mf  # noqa: E402  (palette, rcParams, grid)

plt.rcParams.update({"font.size": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.labelsize": 7.5,
                     "savefig.bbox": None, "mathtext.fontset": "custom", "mathtext.rm": "Helvetica",
                     "mathtext.it": "Helvetica:italic", "mathtext.bf": "Helvetica:bold"})

DATA = HERE.parent / "pilot" / "public_data"
R = json.load((DATA / "robustness.json").open())
CR = json.load((DATA / "camera_ready.json").open())
RUNS = [json.loads(line) for line in (DATA / "metr_th11" / "runs.jsonl").open()]
P = json.load((HERE / "power_calibrated.json").open())
MODELS = sorted({k.split("|")[0] for k in R}, key=lambda m: -R[f"{m}|all|equal"]["point"]["r_bar"])
short = lambda m: m.replace(" (Inspect)", "")
minus = lambda s: s.replace("-", "−")
BOX = dict(fc="white", ec="none", alpha=0.9, pad=0.8)
LOSS_FILL, LOSS_TEXT = "#f2a3a2", "#8f1d1d"
LIGHT_BLUE = "#9ec5f4"
SEQ = ["#9ec5f4", "#3987e5", "#1c5cab"]                      # light -> dark: small -> large
O3_COL = "#b8336a"                                             # darker than mf.MAGENTA: o3 sits on pink loss shading
MODEL_COL = {"Claude Opus 4.6 (Inspect)": mf.VIOLET, "o3 (Inspect)": O3_COL, "GPT-4o (Inspect)": mf.GREEN}
HUMAN = "#3a3936"                                              # human-only baseline (not the naive-metric grey)
COL_W = 3.3                                                    # AAAI \columnwidth in inches
SUPP_W = 6.5                                                   # supplement \linewidth


def new(w, h, **kw):
    fig, ax = plt.subplots(figsize=(w, h), layout="constrained", **kw)
    fig.get_layout_engine().set(w_pad=0.015, h_pad=0.015, wspace=0.02, hspace=0.02)
    return fig, ax


def save(fig, name):
    fig.savefig(HERE / name)
    plt.close(fig)


def pct(v, sign=True):
    return minus(f"{v:+.0%}" if sign else f"{v:.0%}")


def tasks_and_success(model):
    h, src, succ = {}, {}, {}
    for r in RUNS:
        h[r["task_id"]] = r["human_minutes"]
        src[r["task_id"]] = r["task_source"]
        if r["alias"] == model:
            succ.setdefault(r["task_id"], []).append(r["score_binarized"])
    ids = sorted(succ)
    return np.array([h[t] for t in ids]), np.array([np.mean(succ[t]) for t in ids])


def port_under_8h(model, kappa=0.2, alpha=1.0):
    """Assumption-implied portfolio NRTD on tasks with human time under 8 hours."""
    H, p = tasks_and_success(model)
    keep = H < 480
    H, p = H[keep], p[keep]
    return 1 - kappa - alpha * ((1 - p) * H).sum() / H.sum()


def successful_long_tasks(model):
    return len({r["task_id"] for r in RUNS if r["alias"] == model and r["human_minutes"] >= 60 and r["score_binarized"] > 0})


# ------------------------------------------------------------------ Figure 2
def ledger():
    """Worked example: same hours per accepted output, different total effort."""
    fig, ax = new(COL_W, 1.95)
    ax.barh(2, 80, height=0.58, color=HUMAN, edgecolor="white", linewidth=1.5)
    ax.text(40, 2, "80", ha="center", va="center", fontsize=7, color="white")
    ax.text(82, 2, "80 h", va="center", fontsize=7, color=mf.INK, fontweight="bold")
    rows = [(38, "86 h", "NRTD −7.5%"), (20, "68 h", "NRTD +15%")]   # i = 0: B, i = 1: A
    segs = [(36, mf.BLUE, "white", "AI attempts, accepted", None), (12, mf.BLUE, "white", "AI attempts, failed", "////"),
            (None, mf.ORANGE, "white", "human fallback (unseen by the naive metric)", None)]
    for i, (fb, total, nrtd) in enumerate(rows):
        left = 0
        for w, c, tc, lab, hatch in segs:
            w = fb if w is None else w
            ax.barh(i, w, left=left, height=0.58, color=c, edgecolor="white", linewidth=1.5, hatch=hatch,
                    label=lab if i == 0 else None)
            ax.text(left + w / 2, i, str(w), ha="center", va="center", fontsize=7, color=tc,
                    bbox=dict(fc=c, ec="none", pad=0.6) if hatch else None)
            left += w
        ax.text(left + 1.5, i, f"{total}\n{nrtd}", va="center", fontsize=6.8, color=mf.INK, fontweight="bold",
                linespacing=1.1, bbox=dict(fc="white", ec="none", pad=0.8), zorder=6)
    ax.axvline(80, color=mf.INK2, linestyle="--", linewidth=0.9)
    ax.text(79, 2.42, "human-only total", fontsize=6.3, color=mf.INK2, ha="right", va="bottom")
    ax.set_yticks([0, 1, 2])
    ax.set_yticklabels(["AI, scenario B\n(hard tasks fail)", "AI, scenario A\n(uniform costs)", "Human-only"],
                       color=mf.INK, fontsize=7)
    ax.set_ylim(-0.45, 2.75)
    ax.set_xlim(0, 100)
    ax.set_xticks(range(0, 101, 20))
    ax.set_xlabel("Human person-hours to complete all 8 tasks")
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    mf.grid(ax, "x")
    fig.legend(ncol=2, loc="outside upper left", fontsize=6.3, handlelength=1.0, columnspacing=0.8,
               handletextpad=0.4)
    ax.annotate("Naive metric, both AI rows: 48 h / 6 accepted = 8 h per output\nagainst 10 h by hand, a “20% saving”",
                xy=(0.012, 1.03), xycoords=("figure fraction", "axes fraction"), ha="left", va="bottom",
                fontsize=6.3, color=mf.INK, linespacing=1.15)
    save(fig, "cr_ledger.pdf")


# ------------------------------------------------------------------ Figure 3
def bias_map():
    naive, c1 = 0.20, 0.80
    r, y = np.linspace(0.30, 1.0, 600), np.linspace(0.5, 3.0, 600)
    X, Y = np.meshgrid(r, y)
    Z = np.ma.array(naive - (1 - X) * (Y - c1), mask=(1 - X) * Y > 1)
    levels = np.round(np.arange(-0.6, 0.45, 0.1), 2)
    cmap = ListedColormap(plt.get_cmap("RdBu")(0.5 + (levels[:-1] + 0.05) / 1.2))
    fig, ax = new(COL_W, 2.45)
    cf = ax.contourf(X, Y, Z, levels=levels, cmap=cmap, norm=BoundaryNorm(levels, cmap.N))
    ax.contour(X, Y, Z, levels=[l for l in levels if l < -1e-9], colors="k", linewidths=0.5, linestyles="--")
    ax.contour(X, Y, Z, levels=[l for l in levels if l > 1e-9 and abs(l - naive) > 1e-9], colors="k",
               linewidths=0.5, linestyles="-")
    ax.contour(X, Y, Z, levels=[0.0], colors="k", linewidths=1.8)
    # Direct contour labels: level L crosses x at y = c1 + (naive - L) / (1 - x).
    for L, x0 in [(-0.3, 0.6), (-0.2, 0.6), (-0.1, 0.6), (0.1, 0.45), (0.3, 0.45)]:
        ax.text(x0, c1 + (naive - L) / (1 - x0), pct(L), fontsize=6.3, ha="center", va="center",
                bbox=dict(fc="white", ec="none", alpha=0.8, pad=0.3))
    ax.contourf(X, Y, ((1 - X) * Y > 1).astype(float), levels=[0.5, 1.5], colors="none", hatches=["//"])
    ax.text(0.40, 2.86, "infeasible", color=mf.INK2, fontsize=6.5, ha="center", va="center", bbox=BOX)
    ax.annotate("break-even", (0.45, c1 + naive / 0.55), xytext=(0.40, 1.47), fontsize=6.5, ha="center",
                va="center", fontweight="bold", bbox=dict(fc="white", ec="none", alpha=0.85, pad=0.4),
                arrowprops=dict(arrowstyle="-", color="k", lw=0.6))
    ax.axhline(c1, color="k", lw=1.0)
    ax.text(0.99, c1 - 0.035, "naive metric exact on this line", fontsize=6.2, ha="right", va="top", color="k")
    ax.text(0.92, 1.35, "saving", fontsize=7, ha="center", va="center", fontweight="bold", color="#1c5cab")
    ax.text(0.645, 2.45, "loss", fontsize=7, ha="center", va="center", fontweight="bold", color=LOSS_TEXT, bbox=BOX)
    for lab, (px, py), val in [("A", (0.75, 1.0), "+15%"), ("B", (0.75, 1.9), "−7.5%")]:
        ax.plot(px, py, "o", ms=6.5, mfc="white", mec="k", mew=1.4, zorder=5)
        ax.annotate(f"{lab}: {val}", (px, py), xytext=(7, 0), textcoords="offset points", ha="left", va="center",
                    fontsize=7, fontweight="bold", bbox=BOX)
    ax.set_xlabel(r"AI acceptance rate $S/n$")
    ax.set_ylabel(r"Cost of failed tasks / average, $\bar h_F/\bar h$")
    ax.set_title("Every point has a naive saving of +20%", loc="left", fontsize=7.5)
    cb = fig.colorbar(cf, ax=ax, pad=0.02, ticks=levels)
    cb.ax.set_yticklabels([pct(l) if abs(l) > 1e-9 else "0" for l in levels])
    cb.set_label("Portfolio NRTD (true saving)", color=mf.INK2)
    cb.outline.set_visible(False)
    cb.ax.tick_params(colors=mf.MUTED, labelcolor=mf.INK2, labelsize=6.3)
    save(fig, "cr_bias_map.pdf")


# ------------------------------------------------------------------ Figure 4 and S4
def _forest(series, name, title_a, height, xmax=5.5):
    y = np.arange(len(MODELS))[::-1].astype(float)
    fig, (a, b) = plt.subplots(1, 2, figsize=(mf.FULL_W, height), sharey=True, layout="constrained")
    fig.get_layout_engine().set(w_pad=0.015, h_pad=0.015, wspace=0.03)
    for ax, key, ref, lab in [(a, "rho", 0, r"Spearman $\rho(h_i,\ 1-p_i)$"),
                              (b, "hf", 1, r"$\bar h_F/\bar h$ (log scale)")]:
        for k in range(len(MODELS)):
            if k % 2 == 0:
                ax.axhspan(k - 0.5, k + 0.5, color="#f4f3ee", lw=0, zorder=0)
        for off, get, col, mk, mfc, lab_s in series:
            for yi, m in zip(y, MODELS):
                d = get(m)
                if d is None:
                    continue
                v, lo, hi = d["point"][key], d["ci"][key][0], d["ci"][key][1]
                if d.get("no_ci_rho") and key == "rho":
                    lo = hi = v
                if d["point"]["r_bar"] <= 0 or v is None or np.isnan(v):
                    ax.text(0.012 if key == "rho" else 0.012, yi + off, "n/a", transform=ax.get_yaxis_transform(),
                            fontsize=6.2, color=mf.INK2, ha="left", va="center")
                    continue
                ax.errorbar(v, yi + off, xerr=[[v - lo], [hi - v]], fmt=mk, ms=3.0, color=col, ecolor=col,
                            elinewidth=0.85, capsize=0, mfc=mfc, mew=0.9, zorder=3)
        ax.axvline(ref, color=mf.INK2, linestyle="--", linewidth=0.9)
        ax.set_xlabel(lab)
        mf.grid(ax, "x")
    succ = {m: R[f"{m}|all|equal"]["point"]["r_bar"] for m in MODELS}
    a.set_yticks(y)
    a.set_yticklabels([f"{short(m)} ({succ[m]:.0%})" for m in MODELS], fontsize=6.5, color=mf.INK)
    a.tick_params(axis="y", length=0)
    a.set_ylim(-0.6, len(MODELS) - 0.4)
    a.set_xlim(-0.45, 1.0)
    a.set_xticks([-0.2, 0, 0.2, 0.4, 0.6, 0.8, 1.0])
    a.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: minus(f"{v:g}")))
    b.set_xscale("log")
    b.set_xlim(0.8, xmax)
    ticks = [t for t in (1, 1.5, 2, 3, 4, 5, 6, 8, 10) if t <= xmax]
    b.set_xticks(ticks)
    b.set_xticklabels([f"{t:g}" for t in ticks])
    b.minorticks_off()
    a.set_title(title_a, loc="left")
    b.set_title("(b) Relative cost of the failed tasks", loc="left")
    b.tick_params(axis="y", length=0)
    handles = [Line2D([], [], marker=mk, color=col, mfc=mfc, ls="-", lw=0.85, ms=3.2, label=lab_s)
               for _, _, col, mk, mfc, lab_s in series]
    fig.legend(handles=handles, loc="outside lower center", ncol=min(4, len(series)), fontsize=6.6,
               handletextpad=0.4, columnspacing=1.2)
    save(fig, name)


def _r(sub, w="equal"):
    def get(m):
        d = dict(R[f"{m}|{sub}|{w}"])
        if sub == "ge1h" and successful_long_tasks(m) <= 2:
            d["no_ci_rho"] = True
        return d
    return get


def _cr_hcast(m):
    j = CR["models"].index(m)
    return {"point": CR["point"]["hcast_rebench"][j], "ci": CR["ci"]["hcast_rebench"][j]}


def forest():
    _forest([(0.17, _r("all"), mf.BLUE, "o", mf.BLUE, "all 228 tasks (95% interval)"),
             (-0.17, _r("ge1h"), mf.INK, "^", mf.INK, "73 tasks of at least 1 hour (95% interval)")],
            "cr_forest.pdf", "(a) Failure–cost rank correlation", 3.15)


def forest_supp():
    _forest([(0.3, _r("all"), mf.BLUE, "o", mf.BLUE, "all 228 tasks, equal weights"),
             (0.1, _r("all", "family"), mf.INK, "s", "white", "all 228 tasks, family weights"),
             (-0.1, _r("measured"), mf.INK, "D", "white", "162 tasks with measured baselines"),
             (-0.3, _cr_hcast, mf.INK, "P", mf.INK, "162 HCAST + RE-Bench tasks")],
            "cr_S4_forest_all.pdf", "(a) Failure–cost rank correlation", 5.4, xmax=11.5)


# ------------------------------------------------------------------ Figure 5
def failure_share():
    """Share of tasks failed vs share of human hours in failed tasks, per model."""
    models = CR["models"]
    pt, ci = CR["point"]["all"], CR["ci"]["all"]
    fig, ax = new(COL_W, 2.65)
    x = np.array([d["fail_share"] for d in pt])
    yv = np.array([d["phi"] for d in pt])
    yl = np.array([c["phi"][0] for c in ci]); yh = np.array([c["phi"][1] for c in ci])
    g = np.linspace(0, 1, 50)
    ax.plot(g, g, color=mf.INK2, lw=0.9, ls="--", zorder=1)
    for k in (2, 3):
        ax.plot(g, k * g, color=mf.MUTED, lw=0.7, ls=":", zorder=1)
    ax.axhline(1.0, color=mf.INK2, lw=0.8, zorder=1)
    ax.text(0.79, 1.012, r"ceiling: $\phi$ = 100%", fontsize=6.2, color=mf.INK2, ha="right", va="bottom")
    ax.text(0.64, 0.655, "failures of average cost", rotation=45, transform_rotates_text=True,
            rotation_mode="anchor", fontsize=6.2, color=mf.INK2, ha="center", va="bottom")
    for k in (2, 3):
        ax.text(1.05 / k - 0.008, 1.05, f"{k}× average", fontsize=6.3, color=mf.INK2, ha="right", va="center")
    ax.errorbar(x, yv, yerr=[yv - yl, yh - yv], fmt="none", ecolor=mf.BLUE, alpha=0.55, elinewidth=0.8, zorder=2)
    named = [models.index(m) for m in MODEL_COL]
    rest = [j for j in range(len(models)) if j not in named]
    ax.scatter(x[rest], yv[rest], s=12, color=mf.BLUE, edgecolor="white", linewidth=0.5, alpha=0.85, zorder=3)
    for m, col in MODEL_COL.items():
        j = models.index(m)
        ax.scatter(x[j], yv[j], s=20, color=col, edgecolor="white", linewidth=0.6, zorder=4)
    arrow = dict(arrowstyle="-", color=mf.INK2, lw=0.6, shrinkB=2.5)
    for m, xy in [("o3 (Inspect)", (0.15, 0.88)), ("GPT-4o (Inspect)", (0.68, 0.86))]:
        j = models.index(m)
        ax.annotate(short(m), (x[j], yv[j]), xytext=xy, fontsize=6.5, color=MODEL_COL[m], fontweight="bold",
                    ha="center", va="center", arrowprops=arrow)
    j = models.index("Claude Opus 4.6 (Inspect)")
    ax.annotate(f"Claude Opus 4.6 fails {x[j]:.0%} of tasks\nthat hold {yv[j]:.0%} of human hours", (x[j], yv[j]),
                xytext=(0.36, 0.17), fontsize=6.4, color=mf.VIOLET, ha="left", va="center", arrowprops=arrow)
    ax.set_xlim(0, 0.8)
    ax.set_ylim(0, 1.1)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.xaxis.set_major_formatter(mticker.PercentFormatter(1.0, decimals=0))
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0, decimals=0))
    ax.set_xlabel(r"Share of tasks the model fails, $1-\bar r$")
    ax.set_ylabel(r"Share of human hours in those tasks, $\phi$")
    mf.grid(ax, "both")
    save(fig, "cr_failure_share.pdf")


# ------------------------------------------------------------------ Figure 6 and S1
def _dumbbell(keep, name, w, h, label_diamonds=(), port_label="above", ddy=0.27):
    y = np.arange(len(keep))[::-1].astype(float)
    fig, ax = new(w, h)
    ax.axvspan(-0.45, 0, color=LOSS_FILL, alpha=0.22, lw=0)
    ax.text(-0.225, y[0] + 0.62, "net loss", fontsize=6.5, color=LOSS_TEXT, ha="center", va="center")
    for yi, m in zip(y, keep):
        d = R[f"{m}|all|equal"]
        nv, pt, (lo, hi) = d["point"]["naive"], d["point"]["port"], d["ci"]["port"]
        d8 = port_under_8h(m)
        ax.plot([pt, nv], [yi, yi], color=mf.GRID, lw=1.6, zorder=1)
        ax.plot([lo, hi], [yi, yi], color=mf.BLUE, lw=1.5, zorder=2, solid_capstyle="butt")
        ax.plot(nv, yi, "o", color=mf.MUTED, ms=4.6, zorder=3)
        ax.plot(d8, yi - ddy, "D", mfc="white", mec=mf.BLUE, mew=0.9, ms=3.2, zorder=4)
        ax.plot(pt, yi, "o", color=mf.BLUE, ms=4.6, mec="white", mew=0.5, zorder=5)
        ax.text(nv + 0.03, yi, pct(nv), fontsize=6.1, color=mf.INK2, va="center")
        if port_label == "above":
            ax.text(pt + (0.06 if abs(pt) < 0.05 else 0), yi + 0.3, pct(pt), fontsize=6.1, color=mf.BLUE,
                    ha="center", va="center")
        else:
            ax.text(lo - 0.02, yi, pct(pt), fontsize=6.0, color=mf.BLUE, ha="right", va="center")
        if m in label_diamonds:
            ax.text(d8 + 0.03, yi - ddy - 0.02, pct(d8), fontsize=6.3, color=mf.BLUE, ha="left", va="center")
    ax.axvline(0, color=mf.INK2, lw=0.8, linestyle="--")
    ax.set_ylim(y[-1] - 0.6, y[0] + 0.8)
    ax.set_yticks(y)
    ax.set_yticklabels([short(m) for m in keep], fontsize=6.8, color=mf.INK)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(-0.45, 0.97)
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: minus(f"{v:+.0%}") if v else "0%"))
    ax.set_xlabel(r"Implied researcher-time displacement ($\kappa$ = 0.2, $\alpha$ = 1)")
    handles = [Line2D([], [], marker="o", color=mf.MUTED, ls="", ms=4, label="naive"),
               Line2D([], [], marker="o", color=mf.BLUE, lw=1.3, ms=4, label="portfolio, 95% interval"),
               Line2D([], [], marker="D", mfc="white", mec=mf.BLUE, ls="", ms=3.4, label="portfolio, tasks < 8 h")]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.42, 1.0), ncol=3, fontsize=6.3,
              handletextpad=0.3, columnspacing=0.8)
    mf.grid(ax, "x")
    save(fig, name)


def dumbbell():
    keep = ["Claude Opus 4.6 (Inspect)", "GPT-5.2", "GPT-5.3-Codex", "Claude Opus 4.5 (Inspect)", "o3 (Inspect)",
            "Claude 3.7 Sonnet (Inspect)", "GPT-4o (Inspect)"]
    _dumbbell(keep, "cr_naive_vs_portfolio.pdf", COL_W, 2.45, label_diamonds=("Claude Opus 4.6 (Inspect)", "o3 (Inspect)"))


def dumbbell_all():
    _dumbbell(MODELS, "cr_S1_naive_vs_portfolio_all.pdf", 4.3, 6.4, ddy=0.34)


# ------------------------------------------------------------------ Figure 7
def breakeven():
    show = [("Claude Opus 4.6 (Inspect)", "Claude Opus 4.6"), ("o3 (Inspect)", "o3"), ("GPT-4o (Inspect)", "GPT-4o")]
    fig, ax = new(COL_W, 2.75)
    kap = np.linspace(0, 1, 400)
    op = R["Claude Opus 4.6 (Inspect)|all|equal"]["point"]
    mask = kap < op["r_bar"]
    ax.fill_between(kap[mask], (1 - kap[mask]) / op["phi"], 2.5, color=LOSS_FILL, alpha=0.25, lw=0)
    ax.plot([op["r_bar"]] * 2, [0, 2.5], color=mf.MUTED, lw=1.0, ls="--")
    ax.text(op["r_bar"] - 0.015, 2.42, f"Opus 4.6 naive\nbreak-even,\n$\\kappa$ = {op['r_bar']:.2f}", fontsize=6.2,
            color=mf.INK2, ha="right", va="top")
    ax.axhline(1.0, color=mf.MUTED, lw=0.7, ls=":")
    handles = []
    for m, lab in show:
        col = MODEL_COL[m]
        pt = R[f"{m}|all|equal"]["point"]
        ax.plot(kap, (1 - kap) / pt["phi"], color=col, lw=1.5)
        handles.append(Line2D([], [], color=col, lw=1.5, label=lab))
        kstar = 1 - pt["phi"]
        ax.plot(kstar, 1.0, "s", ms=3.6, color=col, zorder=6)
        ax.annotate(f"{kstar:.2f}", (kstar, 1.0), xytext=(2, 4), textcoords="offset points", fontsize=6.2,
                    color=col, ha="left", va="bottom", fontweight="bold")
    ax.plot(0.2, 1.0, "o", ms=8, mfc="none", mec=mf.INK, mew=1.1, zorder=5)
    handles += [Line2D([], [], marker="o", ls="", ms=6, mfc="none", mec=mf.INK, mew=1.1,
                       label=r"paper's assumption ($\kappa$ = 0.2, $\alpha$ = 1)"),
                Line2D([], [], marker="s", ls="", ms=3.6, color=mf.INK2, label=r"break-even $\kappa$ at $\alpha$ = 1"),
                Patch(fc=LOSS_FILL, alpha=0.5, label="Opus 4.6: naive saving, but a loss")]
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 2.5)
    ax.set_xlabel(r"Oversight cost per AI-led attempt, $\kappa$ (fraction of by-hand time)")
    ax.set_ylabel("Fallback cost, $\\alpha$\n(fraction of by-hand time)")
    ax.text(0.02, 0.04, "below a model's line: saving", fontsize=6.2, color=mf.INK2, ha="left", va="bottom",
            transform=ax.transAxes)
    fig.legend(handles=handles, loc="outside lower center", ncol=2, fontsize=6.3, handlelength=1.4,
               columnspacing=1.0, handletextpad=0.4)
    mf.grid(ax, "both")
    save(fig, "cr_breakeven.pdf")


# ------------------------------------------------------------------ Figure 8
def power():
    rows = [r for r in P["rows"] if r["s"] == 0.5]
    n = np.array([r["n"] for r in rows])
    reps = P["reps_evaluation"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(COL_W, 2.3), layout="constrained",
                               gridspec_kw=dict(width_ratios=[1.3, 1]))
    fig.get_layout_engine().set(w_pad=0.015, h_pad=0.015, wspace=0.06)
    for d, col in [(10, SEQ[0]), (20, SEQ[1]), (30, SEQ[2])]:
        a.plot(n, [r[f"power_nominal_{d}"] for r in rows], color=col, lw=0.8, ls="--", marker="o", ms=1.8)
        a.plot(n, [r[f"power_calibrated_{d}"] for r in rows], color=col, marker="s", ms=2.6, mfc="white", mew=0.8, lw=1.3)
    a.axhline(0.8, color=mf.INK2, linestyle=":", linewidth=1)
    p20 = np.array([r["power_calibrated_20"] for r in rows])
    k = int(np.argmax(p20 >= 0.8))
    n80 = np.exp(np.interp(0.8, [p20[k - 1], p20[k]], np.log([n[k - 1], n[k]])))
    a.plot(n80, 0.8, "o", ms=4.5, mfc="white", mec=SEQ[1], mew=1.2, zorder=6)
    a.set_ylim(0, 1.03)
    a.set_xlim(8, 480)
    a.yaxis.set_major_formatter(mticker.PercentFormatter(1.0, decimals=0))
    a.set_ylabel("Power")
    a.set_title("(a) True saving", loc="left")
    for key, col, mk, mfc in [("fp_nominal", mf.MUTED, "o", mf.MUTED), ("fp_calibrated", mf.INK2, "s", "white")]:
        v = np.array([r[key] for r in rows])
        b.errorbar(n, v, yerr=1.96 * np.sqrt(v * (1 - v) / reps), color=col, marker=mk, ms=2.4, lw=1.1,
                   elinewidth=0.8, capsize=0, mfc=mfc, ls="--" if key == "fp_nominal" else "-")
    b.axhline(0.025, color="k", linestyle=":", linewidth=0.8)
    b.text(10.5, 0.004, "nominal 2.5% (dotted)", fontsize=6.3, color="k", ha="left", va="bottom")
    b.set_ylim(0, 0.15)
    b.set_yticks([0, 0.05, 0.10, 0.15])
    b.yaxis.set_major_formatter(mticker.PercentFormatter(1.0, decimals=0))
    b.set_ylabel("False-positive rate")
    b.set_title("(b) No true effect", loc="left")
    for ax in (a, b):
        ax.set_xscale("log")
        ax.set_xticks([10, 30, 100, 300])
        ax.set_xticklabels([10, 30, 100, 300])
        ax.minorticks_off()
        ax.set_xlabel("Matched tasks")
        mf.grid(ax)
    handles = [Line2D([], [], color=SEQ[0], lw=1.5, label="10%"), Line2D([], [], color=SEQ[1], lw=1.5, label="20%"),
               Line2D([], [], color=SEQ[2], lw=1.5, label="30% true saving"),
               Line2D([], [], color=mf.INK2, lw=1.2, marker="s", ms=2.8, mfc="white", mew=0.8, label="calibrated"),
               Line2D([], [], color=mf.MUTED, lw=0.8, ls="--", marker="o", ms=2.2, label="uncalibrated")]
    fig.legend(handles=handles, loc="outside upper center", ncol=3, fontsize=6.3, handlelength=1.6,
               columnspacing=0.7, handletextpad=0.3)
    save(fig, "cr_power.pdf")


# ------------------------------------------------------------------ Figure S2 (simulation)
def correlation_sim(reps=10000, seed=20261211):
    """True effect behind a reported 20% naive saving as failure concentrates on expensive tasks."""
    rng = np.random.default_rng(seed)
    n, sigma, naive = 40, 0.8, 0.20
    rhos = np.linspace(-0.6, 0.9, 31)
    fig, ax = new(COL_W * 1.25, 2.5)
    out = {}
    for r, col in [(0.5, SEQ[0]), (0.75, SEQ[1]), (0.9, SEQ[2])]:
        S = int(round(r * n))
        mean, lo, hi = [], [], []
        for rho in rhos:
            logh = rng.normal(0, sigma, (reps, n))
            h = np.exp(logh)
            z = rho * logh / sigma + np.sqrt(1 - rho ** 2) * rng.normal(size=(reps, n))
            fail = np.argsort(z, axis=1)[:, S:]             # the n - S highest latent scores fail
            H = h.sum(1)
            HF = np.take_along_axis(h, fail, 1).sum(1)
            A = (1 - naive) * S * H / n                    # AI effort set so naive NRTD = 20% exactly
            port = 1 - (A + HF) / H
            mean.append(port.mean()); lo.append(np.percentile(port, 5)); hi.append(np.percentile(port, 95))
        if r == 0.75:
            ax.fill_between(rhos, lo, hi, color=col, alpha=0.18, lw=0)
        ax.plot(rhos, mean, color=col, label=f"{r}" + (" (5–95% band)" if r == 0.75 else ""))
        out[r] = mean[int(np.argmin(np.abs(rhos)))]
    ax.legend(title=r"AI acceptance $S/n$", loc="lower left", fontsize=6.3, title_fontsize=6.3)
    ax.axhline(naive, color=mf.MUTED, linestyle=":", linewidth=1.1)
    ax.text(0.92, naive + 0.012, "reported (naive) NRTD, fixed at +20%", fontsize=6.3, color=mf.INK2, ha="right")
    ax.axhline(0, color=mf.INK2, linewidth=0.8)
    ax.axvline(0, color=mf.GRID, linewidth=0.8)
    ax.set_xlim(-0.6, 0.95)
    ax.set_xlabel(r"Latent failure–cost association $\rho_{\mathrm{latent}}$ (simulation parameter)")
    ax.set_ylabel("Portfolio NRTD (true saving)")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: minus(f"{v:+.0%}") if abs(v) > 1e-9 else "0%"))
    mf.grid(ax)
    save(fig, "cr_S2_simulation.pdf")
    print("[S2] mean at rho=0:", {k: round(v, 4) for k, v in out.items()})


# ------------------------------------------------------------------ Figure S3
def success_by_length(boot=2000, seed=5):
    edges = np.array([0, 1, 4, 15, 60, 240, 960, 2000])
    names = ["<1 min", "1–4 min", "4–15 min", "15–60 min", "1–4 h", "4–16 h", "16–33 h"]
    rng = np.random.default_rng(seed)
    fig, ax = new(COL_W * 1.3, 2.5)
    counts = None
    for m in ("Claude Opus 4.6 (Inspect)", "o3 (Inspect)", "GPT-4o (Inspect)"):
        h, p = tasks_and_success(m)
        col = MODEL_COL[m]
        mids, rates, lo_b, hi_b, ns = [], [], [], [], []
        for k, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
            sel = (h >= lo) & (h < hi)
            pm = p[sel]
            bs = rng.choice(pm, (boot, len(pm))).mean(1)
            mids.append(k); rates.append(pm.mean())
            lo_b.append(np.quantile(bs, 0.025)); hi_b.append(np.quantile(bs, 0.975)); ns.append(int(sel.sum()))
        ax.fill_between(mids, lo_b, hi_b, color=col, alpha=0.13, lw=0)
        ax.plot(mids, rates, color=col, label=short(m), marker="o", ms=3, clip_on=False, zorder=4)
        counts = ns
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels([f"{nm}\n({c})" for nm, c in zip(names, counts)], fontsize=6.3)
    ax.set_xlim(-0.2, len(names) - 0.8)
    ax.set_ylim(-0.02, 1.02)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0, decimals=0))
    ax.set_xlabel("Human baseline time for the task (tasks per bin)")
    ax.set_ylabel("Autonomous success rate (benchmark)")
    ax.legend(loc="lower left", fontsize=6.5)
    mf.grid(ax)
    save(fig, "cr_S3_success_by_length.pdf")
    print("[S3] tasks per bin:", counts)


if __name__ == "__main__":
    for f in (ledger, bias_map, forest, failure_share, dumbbell, breakeven, power,
              dumbbell_all, correlation_sim, success_by_length, forest_supp):
        f()
    print("figures written")
