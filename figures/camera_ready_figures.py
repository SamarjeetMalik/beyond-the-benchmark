#!/usr/bin/env python3
"""Camera-ready matplotlib figures, main text and supplement (revised 11 Dec 2026; restyled 16 Dec 2026). Supersedes revise_figures.py.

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
  dark violet / dark magenta / green, with diamond / square / triangle markers = Claude Opus 4.6 / o3 / GPT-4o
  (colour plus shape, so the three stay distinct under colour-vision deficiency); dashed grey = reference lines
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
from matplotlib.legend_handler import HandlerBase, HandlerTuple
from matplotlib.patches import Patch, Rectangle

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import make_figures as mf  # noqa: E402  (palette, rcParams, grid)

plt.rcParams.update({"font.size": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.labelsize": 8,
                     "legend.fontsize": 7, "axes.titlesize": 8, "lines.linewidth": 1.5, "errorbar.capsize": 0,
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
BOX = dict(fc="white", ec="none", pad=0.8)
LOSS_FILL, LOSS_TEXT = "#f2a3a2", "#8f1d1d"
LIGHT_BLUE = "#9ec5f4"
SEQ = ["#9ec5f4", "#3987e5", "#1c5cab"]                      # light -> dark: small -> large
O3_COL = "#b8336a"                                             # darker than mf.MAGENTA: o3 sits on pink loss shading
OCHRE = "#9a5b00"                                              # robustness figure only: measured-baseline subset
TEAL = "#16706b"                                               # S4 only: HCAST + RE-Bench subset
OPUS_COL = "#3d1f7a"                                           # dark violet: separable from portfolio blue under CVD
MODEL_COL = {"Claude Opus 4.6 (Inspect)": OPUS_COL, "o3 (Inspect)": O3_COL, "GPT-4o (Inspect)": mf.GREEN}
MODEL_MK = {"Claude Opus 4.6 (Inspect)": "D", "o3 (Inspect)": "s", "GPT-4o (Inspect)": "^"}   # redundant shape code
ANN = 7.0                                                      # smallest annotation size, in points
REF = dict(color=mf.INK2, lw=0.8, ls="--")                     # reference lines, all figures
HUMAN = "#3a3936"                                              # human-only baseline (not the naive-metric grey)
COL_W = 3.3                                                    # AAAI \columnwidth in inches
SUPP_W = 6.5                                                   # appendix figures
TEXT_W = 7.0                                                   # AAAI \textwidth in inches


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
    fig, ax = new(COL_W, 1.85)
    ax.barh(2, 80, height=0.56, color=HUMAN, edgecolor="white", linewidth=1.2)
    ax.text(40, 2, "80", ha="center", va="center", fontsize=ANN, color="white")
    ax.text(82.5, 2, "80 h", va="center", fontsize=ANN, color=mf.INK, fontweight="bold")
    rows = [(38, "86 h", "NRTD −7.5%", LOSS_TEXT), (20, "68 h", "NRTD +15%", "#1c5cab")]   # i = 0: B, i = 1: A
    segs = [(36, mf.BLUE, "AI, accepted", None), (12, mf.BLUE, "AI, failed", "////"),
            (None, mf.ORANGE, "human fallback (unseen by naive metric)", None)]
    for i, (fb, total, nrtd, ncol) in enumerate(rows):
        left = 0
        for w, c, lab, hatch in segs:
            w = fb if w is None else w
            ax.barh(i, w, left=left, height=0.56, color=c, edgecolor="white", linewidth=1.2,
                    label=None if (hatch or i) else lab)
            if hatch:                                            # dark hatch on the failed AI hours
                box = Rectangle((left + 0.35, i - 0.262), w - 0.7, 0.524, transform=ax.transData)
                for q in np.arange(left - 6, left + w + 1, 2.1):  # drawn lines, clipped exactly to the bar
                    ln, = ax.plot([q, q + 6], [i - 0.28, i + 0.28], color="#0d3b73", lw=0.6, alpha=0.75, zorder=4)
                    ln.set_clip_path(box)
            ax.text(left + w / 2, i, str(w), ha="center", va="center", fontsize=ANN, color="white",
                    fontweight="bold" if hatch else "normal", zorder=6)
            left += w
        lx = max(left, 80) + 2.5                                   # clear of the 80 h reference line
        for dy, txt, tc, fw in [(0.30, total, mf.INK, "bold"), (0.0, "naive +20%", mf.INK2, "normal"),
                                (-0.30, nrtd, ncol, "bold")]:
            ax.text(lx, i + dy, txt, va="center", fontsize=ANN, color=tc, fontweight=fw, zorder=6,
                    bbox=dict(fc="white", ec="none", pad=0.3))
    # the 48 h of AI attempts are identical in both scenarios: bracket them
    ax.plot([0.4, 0.4, 47.6, 47.6], [1.31, 1.36, 1.36, 1.31], color=mf.INK2, lw=0.7, clip_on=False)
    ax.text(24, 1.385, "same 48 h of AI attempts", ha="center", va="bottom", fontsize=ANN,
            color=mf.INK2, bbox=dict(fc="white", ec="none", pad=0.4))
    ax.axvline(80, color=mf.INK2, linestyle="--", linewidth=0.8)
    ax.text(78, 2.4, "human-only total", fontsize=ANN, color=mf.INK2, ha="right", va="bottom")
    ax.set_yticks([0, 1, 2])
    ax.set_yticklabels(["AI, scenario B\n(hard tasks fail)", "AI, scenario A\n(uniform costs)", "Human-only"],
                       color=mf.INK, fontsize=7.5)
    ax.set_ylim(-0.45, 2.75)
    ax.set_xlim(0, 100)
    ax.set_xticks(range(0, 101, 20))
    ax.set_xlabel("Human person-hours to complete all 8 tasks")
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    mf.grid(ax, "x")
    with plt.rc_context({"hatch.linewidth": 0.6}):
        hand = [Patch(fc=mf.BLUE, ec="white", label="AI, accepted"),
                (Patch(fc=mf.BLUE, ec="none"), Line2D([], [])),
                Patch(fc=mf.ORANGE, ec="white", label="fallback (unseen by naive metric)")]
    class Hatched(HandlerBase):                                  # same line colour and angle as the bars
        def create_artists(self, legend, orig, x0, y0, w, h, fs, trans):
            box = Rectangle((x0, y0), w, h, fc=mf.BLUE, ec="none", transform=trans)
            lines = [Line2D([x0 + q, x0 + q + 0.55 * h], [y0, y0 + h], color="#0d3b73", lw=0.6, solid_capstyle="butt", transform=trans)
                     for q in np.linspace(0.06 * w, 0.94 * w - 0.55 * h, 3)]
            return [box, *lines]
    fig.legend(handles=hand, labels=["accepted attempts", "failed attempts", "fallback (not in naive metric)"], ncol=3,
               loc="outside upper left", fontsize=ANN, handlelength=1.2, columnspacing=0.5, handletextpad=0.4,
               handler_map={tuple: Hatched()})
    save(fig, "cr_ledger.pdf")


# ------------------------------------------------------------------ Figure 3
def bias_map():
    naive, c1 = 0.20, 0.80
    r, y = np.linspace(0.30, 1.0, 900), np.linspace(0.55, 3.0, 900)
    X, Y = np.meshgrid(r, y)
    Z = np.ma.array(naive - (1 - X) * (Y - c1), mask=(1 - X) * Y > 1.02)
    levels = np.round(np.arange(-0.6, 0.45, 0.1), 2)
    cmap = ListedColormap(plt.get_cmap("RdBu")(0.5 + (levels[:-1] + 0.05) / 1.2))
    fig, ax = new(COL_W, 2.45)
    cf = ax.contourf(X, Y, Z, levels=levels, cmap=cmap, norm=BoundaryNorm(levels, cmap.N))
    ax.contour(X, Y, Z, levels=[l for l in levels if l < -1e-9], colors="k", linewidths=0.45, linestyles="--")
    ax.contour(X, Y, Z, levels=[l for l in levels if l > 1e-9 and abs(l - naive) > 1e-9], colors="k",
               linewidths=0.45, linestyles="-")
    ax.contour(X, Y, Z, levels=[0.0], colors="k", linewidths=2.0)
    # Direct contour labels: level L crosses x at y = c1 + (naive - L) / (1 - x).
    for L, x0 in [(-0.4, 0.55), (-0.3, 0.55), (-0.2, 0.55), (-0.1, 0.55), (0.1, 0.36), (0.3, 0.37)]:
        ax.text(x0, c1 + (naive - L) / (1 - x0), pct(L), fontsize=ANN, ha="center", va="center",
                bbox=dict(fc="white", ec="none", pad=0.2, alpha=0.85))
    edge = np.linspace(0.30, 2 / 3, 200)                            # exact boundary: (1 - x) y = 1
    ax.fill_between(edge, 1 / (1 - edge), 3.0, facecolor="white", edgecolor="none", lw=0, zorder=2)
    ax.fill_between(edge, 1 / (1 - edge), 3.0, facecolor="none", edgecolor="#c9c7bf", hatch="//", lw=0, zorder=2.1)
    ax.text(0.308, 2.75, "infeasible:\nfailed tasks would\nexceed total hours", color=mf.INK2, fontsize=ANN, ha="left", va="center",
            linespacing=1.0, bbox=dict(fc="white", ec="none", pad=0.5))
    xb = 0.43                                                     # label the bold curve along its own slope
    ax.text(xb, c1 + naive / (1 - xb) + 0.035, "break-even", fontsize=ANN, fontweight="bold", ha="center", va="bottom",
            rotation=np.degrees(np.arctan(naive / (1 - xb) ** 2)), transform_rotates_text=True, rotation_mode="anchor")
    ax.axhline(c1, color="k", lw=1.0)
    ax.text(0.99, c1 - 0.035, "naive metric exact here (+20% contour)", fontsize=ANN, ha="right", va="top", color="k")
    ax.text(0.92, 1.35, "net\nsaving", fontsize=7.5, ha="center", va="center", fontweight="bold", color="#1c5cab",
            linespacing=1.0)
    ax.text(0.79, 2.52, "net loss", fontsize=7.5, ha="center", va="center", fontweight="bold", color=LOSS_TEXT,
            bbox=dict(fc="white", ec="none", pad=0.6, alpha=0.85))
    for lab, (px, py), val, off, ha, va in [("A", (0.75, 1.0), "+15%", (7, 0), "left", "center"),
                                            ("B", (0.75, 1.9), "−7.5%", (0, 6.5), "center", "bottom")]:
        ax.plot(px, py, "o", ms=6.5, mfc="white", mec="k", mew=1.4, zorder=5)
        ax.annotate(f"{lab}: {val}", (px, py), xytext=off, textcoords="offset points", ha=ha, va=va,
                    fontsize=7.5, fontweight="bold", bbox=dict(fc="white", ec="none", pad=0.6), zorder=7)
    ax.set_xlabel(r"AI acceptance rate $S/n$")
    ax.set_ylabel(r"Cost of failed vs average task, $\bar h_F/\bar h$")
    cb = fig.colorbar(cf, ax=ax, pad=0.02, ticks=levels)
    cb.ax.set_yticklabels([pct(l) if abs(l) > 1e-9 else "0%" for l in levels])
    cb.set_label("Portfolio NRTD (true saving)", color=mf.INK2)
    cb.outline.set_visible(False)
    cb.ax.tick_params(colors=mf.MUTED, labelcolor=mf.INK2, labelsize=6.8)
    save(fig, "cr_bias_map.pdf")


# ------------------------------------------------------------------ Figure 4 and S4
def _forest(series, name, title_a, height, xmax=5.5, stacked=False, ms=3.6, elw=1.0, xmin_a=-0.45, only=None):
    y = np.arange(len(MODELS))[::-1].astype(float)
    if only:                                                        # one panel per figure (appendix version)
        fig, ax1 = plt.subplots(1, 1, figsize=(SUPP_W, height), layout="constrained")
        a, b = (ax1, None) if only == "a" else (None, ax1)
    elif stacked:
        fig, (a, b) = plt.subplots(2, 1, figsize=(SUPP_W, height), layout="constrained")
    else:
        fig, (a, b) = plt.subplots(1, 2, figsize=(TEXT_W, height), sharey=True, layout="constrained")
    fig.get_layout_engine().set(w_pad=0.015, h_pad=0.01 if stacked else 0.03, wspace=0.03, hspace=0.015 if stacked else 0.04)
    succ = {m: R[f"{m}|all|equal"]["point"]["r_bar"] for m in MODELS}
    for ax, key, ref, lab, reflab in [(a, "rho", 0, r"Spearman $\rho(h_i,\ 1-p_i)$", "no association"),
                                      (b, "hf", 1, r"$\bar h_F/\bar h$, log scale (1 = failed tasks of average cost)",
                                       "average cost")]:
        if ax is None:
            continue
        for k in range(len(MODELS)):
            if k % 2 == 0:
                ax.axhspan(k - 0.5, k + 0.5, color="#f4f3ee", lw=0, zorder=0)
        ref = 0 if key == "rho" else 1
        for off, get, col, mk, mfc, lab_s, *ls in series:
            for yi, m in zip(y, MODELS):
                d = get(m)
                if d is None:
                    continue
                v, lo, hi = d["point"][key], d["ci"][key][0], d["ci"][key][1]
                if d.get("no_ci_rho") and key == "rho":
                    lo = hi = v
                if d["point"]["r_bar"] <= 0 and key == "hf":            # every task failed: ratio is trivially 1
                    ax.plot(1.0, yi + off, mk, ms=ms, mfc="white", mec=col, mew=0.9, zorder=3)
                    continue
                if d["point"]["r_bar"] <= 0 or v is None or np.isnan(v):
                    ax.text(ref, yi + off, "n/a ", fontsize=ANN, color=mf.INK2, ha="right", va="center",
                            style="italic")
                    continue
                eb = ax.errorbar(v, yi + off, xerr=[[v - lo], [hi - v]], fmt=mk, ms=ms + (1.0 if mk == "P" else 0), color=col, ecolor=col,
                                 elinewidth=elw, capsize=0, mfc=mfc, mew=0.9, zorder=3)
                if ls:
                    eb[2][0].set_linestyle(ls[0])
                    eb[2][0].set_linewidth(elw * 1.35)                  # dashed/dotted lines read lighter
        ax.axvline(ref, zorder=1, **REF)
        ax.annotate(reflab, (ref, -0.98), xytext=(4, 0), textcoords="offset points", fontsize=ANN, color=mf.INK2, ha="left",
                    va="center", zorder=2, bbox=dict(fc="white", ec="none", pad=0.2))
        ax.set_xlabel(lab, va="baseline", labelpad=10)              # same baseline in both panels
        ax.set_yticks(y)
        ax.set_ylim(-1.45, len(MODELS) - 0.4)
        ax.tick_params(axis="y", length=0)
        mf.grid(ax, "x")
    for ax in ([x for x in (a, b) if x is not None] if (stacked or only) else (a,)):
        ax.set_yticklabels([short(m) for m in MODELS], fontsize=7, color=mf.INK)
        ax.tick_params(axis="y", pad=25)
        for yi, m in zip(y, MODELS):                               # aligned success-rate column
            ax.annotate(f"{succ[m]:.0%}", (0, yi), xycoords=ax.get_yaxis_transform(), xytext=(-4.5, 0),
                        textcoords="offset points", fontsize=ANN, color=mf.INK2, ha="right",
                        va="center_baseline")
        ax.annotate("success", (0, len(MODELS) - 0.45), xycoords=ax.get_yaxis_transform(), xytext=(-4.5, 0),
                    textcoords="offset points", fontsize=ANN, color=mf.INK2, ha="right", va="bottom", style="italic")
    if a is not None:
        a.set_xlim(xmin_a, 1.0)
        a.set_xticks([v for v in (-0.2, 0, 0.2, 0.4, 0.6, 0.8, 1.0) if v >= xmin_a])
        a.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: minus(f"{v:g}")))
        a.set_title(title_a, loc="left")
    if b is not None:
        b.set_xscale("log")
        b.set_xlim(0.8, xmax)
        ticks = [t for t in (1, 1.5, 2, 3, 4, 5, 6, 8, 10) if t <= xmax]
        b.set_xticks(ticks)
        b.set_xticklabels([f"{t:g}×" for t in ticks])
        b.minorticks_off()
        b.set_title("Relative cost of the failed tasks" if only else "(b) Relative cost of the failed tasks", loc="left")
    handles = [Line2D([], [], marker=mk, color=col, mfc=mfc, ls=(ls[0] if ls else "-"), lw=elw, ms=ms + 0.3,
                      label=lab_s) for _, _, col, mk, mfc, lab_s, *ls in series]
    if stacked and not only and len(handles) == 4:
        handles = [handles[0], handles[2], handles[1], handles[3]]   # reads row-wise in stacking order
    if a is not None and b is not None:
        fig.align_xlabels([a, b])
    fig.legend(handles=handles, loc="outside upper center",
               ncol=2, fontsize=7, handletextpad=0.4, columnspacing=1.4)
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
    _forest([(0.19, _r("all"), mf.BLUE, "o", mf.BLUE, "all 228 tasks (95% interval)"),
             (-0.19, _r("ge1h"), mf.INK, "^", "white", "73 tasks of at least 1 hour (95% interval)")],
            "cr_forest.pdf", "(a) Failure–cost rank correlation", 3.28, elw=1.25)


def forest_supp():
    """Both panels of Figure 4 under four analyses; marker shape and colour separate the series."""
    series = [(0.33, _r("all"), mf.BLUE, "o", mf.BLUE, "all 228 tasks, equal weights"),
              (0.11, _r("all", "family"), mf.MUTED, "s", "white", "all 228 tasks, family weights"),
              (-0.11, _r("measured"), OCHRE, "D", "white", "162 tasks with measured baselines (all 66 SWAA tasks included)"),
              (-0.33, _cr_hcast, TEAL, "P", TEAL, "162 HCAST and RE-Bench tasks (no SWAA tasks)")]
    _forest(series, "cr_S4_forest_all.pdf", "(a) Failure–cost rank correlation", 7.7, xmax=11.5, ms=3.6, elw=1.1, xmin_a=-0.04)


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
    ax.plot(g, g, **REF, zorder=1)
    for k in (2, 3):
        ax.plot(g, k * g, color=mf.MUTED, lw=0.7, ls=":", zorder=1)
    ax.axhline(1.0, color=mf.INK2, lw=0.8, zorder=1)
    ax.text(0.008, 1.012, r"$\phi$ = 100% (ceiling)", fontsize=ANN, color=mf.INK2, ha="left", va="bottom")
    for k, xc, lab, va, d in [(1, 0.50, "failures of average cost", "bottom", 0.015), (2, 0.285, "2× average cost", "top", -0.02),
                              (3, 0.066, "3× average cost", "bottom", 0.025)]:          # each line labelled along its slope
        ax.text(xc, k * xc + d, lab, rotation=np.degrees(np.arctan(k)), transform_rotates_text=True,
                rotation_mode="anchor", fontsize=ANN, color=mf.INK2, ha="center", va=va)
    named = [models.index(m) for m in MODEL_COL]
    rest = [j for j in range(len(models)) if j not in named]
    ax.errorbar(x[rest], yv[rest], yerr=[(yv - yl)[rest], (yh - yv)[rest]], fmt="none", ecolor=mf.BLUE, alpha=0.65,
                elinewidth=0.8, zorder=2)
    for m, col in MODEL_COL.items():
        j = models.index(m)
        ax.errorbar(x[j], yv[j], yerr=[[yv[j] - yl[j]], [yh[j] - yv[j]]], fmt="none", ecolor=col, alpha=0.7,
                    elinewidth=1.0, zorder=2)
    ax.scatter(x[rest], yv[rest], s=9, color=mf.BLUE, edgecolor="white", linewidth=0.4, alpha=0.95, zorder=3)
    for m, col in MODEL_COL.items():
        j = models.index(m)
        ax.scatter(x[j], yv[j], s=26, color=col, marker=MODEL_MK[m], edgecolor="white", linewidth=0.6, zorder=4)
    arrow = dict(arrowstyle="-", color=mf.INK2, lw=0.6, shrinkB=3)
    for m, xy in [("o3 (Inspect)", (0.15, 0.88)), ("GPT-4o (Inspect)", (0.59, 0.80))]:
        j = models.index(m)
        ax.annotate(short(m), (x[j], yv[j]), xytext=xy, fontsize=7.2, color=MODEL_COL[m], fontweight="bold",
                    ha="center", va="center", arrowprops=arrow, bbox=dict(fc="white", ec="none", pad=0.4))
    j = models.index("Claude Opus 4.6 (Inspect)")
    ax.annotate("Claude Opus 4.6", (x[j], yv[j]), xytext=(0.10, 0.73), fontsize=7.2, color=OPUS_COL,
                fontweight="bold", ha="center", va="center", arrowprops=arrow, bbox=dict(fc="white", ec="none", pad=0.4))
    ax.text(0.645, 0.13, f"Opus 4.6 fails {x[j]:.0%} of tasks\nthat hold {yv[j]:.0%} of human hours", fontsize=7,
            color=OPUS_COL, ha="right", va="bottom", bbox=dict(fc="white", ec="none", pad=0.5))
    ax.legend(handles=[ax.errorbar([], [], yerr=[], fmt="o", ms=3, color=mf.BLUE, alpha=0.9, elinewidth=0.8,
                                   label="other 17 models, 95% interval")],
              loc="lower right", bbox_to_anchor=(1.01, -0.01), fontsize=ANN, handletextpad=0.2, borderaxespad=0.1)
    ax.set_xlim(0, 0.65)
    ax.set_ylim(0, 1.1)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.xaxis.set_major_formatter(mticker.PercentFormatter(1.0, decimals=0))
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0, decimals=0))
    ax.set_xlabel(r"Share of tasks the model fails, $1-\bar r$")
    ax.set_ylabel(r"Share of human hours in those tasks, $\phi$")
    mf.grid(ax, "both")
    save(fig, "cr_failure_share.pdf")


# ------------------------------------------------------------------ Figure 6 and S1
def _dumbbell(keep, name, w, h, label_diamonds=(), port_label="above", ddy=0.27, lab_dy=0.3, tri_ms=3.8, near=0.055, xmin=-0.25, col8=False):
    y = np.arange(len(keep))[::-1].astype(float)
    fig, ax = new(w, h)
    ax.axvspan(xmin, 0, color=LOSS_FILL, alpha=0.22, lw=0)
    ax.text(xmin / 2, y[0] + 0.5, "net loss", fontsize=ANN, color=LOSS_TEXT, ha="center", va="center")
    for yi, m in zip(y, keep):
        d = R[f"{m}|all|equal"]
        nv, pt, (lo, hi) = d["point"]["naive"], d["point"]["port"], d["ci"]["port"]
        d8 = port_under_8h(m)
        ax.plot([pt, nv], [yi, yi], color="#cfcdc4", lw=1.0, zorder=1)          # thin connector
        if max(pt - lo, hi - pt) > 0.012:                          # otherwise narrower than the marker
            ax.plot([lo, hi], [yi, yi], color=mf.BLUE, lw=1.8, zorder=2, solid_capstyle="butt")
        ax.plot(nv, yi, "o", mfc="white", mec=mf.MUTED, mew=1.3, ms=4.8, zorder=3)
        ax.plot(d8, yi - ddy, "v", mfc="white", mec=mf.BLUE, mew=1.0, ms=tri_ms if port_label == "above" else 4.5, zorder=4)
        ax.plot(pt, yi, "o", color=mf.BLUE, ms=5.0, mec="white", mew=0.5, zorder=5)
        ax.annotate(pct(nv), (nv, yi), xytext=(5, 0), textcoords="offset points", fontsize=ANN, color=mf.INK2,
                    va="center", bbox=dict(fc="white", ec="none", pad=0.3))
        if port_label == "above":
            x, ha = (pt, "center") if abs(pt) > near else (np.copysign(0.012, pt), "left" if pt > 0 else "right")
            ax.text(x, yi + lab_dy, pct(pt), fontsize=ANN, color=mf.BLUE, ha=ha, va="center", fontweight="bold",
                    zorder=6)                                      # centred, unless the zero line would cross it
        else:
            ax.text(lo - 0.03, yi, pct(pt), fontsize=ANN, color=mf.BLUE, ha="right", va="center", fontweight="bold",
                    zorder=6, bbox=dict(fc="white", ec="none", pad=0.6))
        if m in label_diamonds:
            side = -1 if d8 < 0 else 1                             # keep the label off the zero line
            ax.text(d8 + 0.03 * side, yi - ddy - 0.02, pct(d8), fontsize=ANN, color=mf.BLUE,
                    ha="left" if side > 0 else "right", va="center")
        if col8:                                                   # triangle values as a column, clear of the plot
            ax.annotate(pct(d8), (1, yi), xycoords=ax.get_yaxis_transform(), xytext=(26, 0), textcoords="offset points",
                        fontsize=ANN, color=mf.BLUE, ha="right", va="center")
    if col8:
        ax.annotate("< 8 h", (1, y[0] + 0.62), xycoords=ax.get_yaxis_transform(), xytext=(26, 0),
                    textcoords="offset points", fontsize=ANN, color=mf.INK2, ha="right", va="center", style="italic")
    ax.axvline(0, **REF)
    ax.set_ylim(y[-1] - 0.6, y[0] + 0.8)
    ax.set_yticks(y)
    ax.set_yticklabels([short(m) for m in keep], fontsize=7.5, color=mf.INK)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(xmin, 0.9)
    ax.set_xticks([-0.2, 0, 0.2, 0.4, 0.6, 0.8])
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: minus(f"{v:+.0%}") if v else "0%"))
    ax.set_xlabel(r"Saving, naive or implied ($\kappa$ = 0.2, $\alpha$ = 1)")
    handles = [Line2D([], [], marker="o", mfc="white", mec=mf.MUTED, mew=1.3, ls="", ms=4.5, label="naive"),
               Line2D([], [], marker="o", color=mf.BLUE, lw=1.8, ms=4.5, label="portfolio, 95% interval"),
               Line2D([], [], marker="v", mfc="white", mec=mf.BLUE, ls="", ms=4.0, label="portfolio, tasks < 8 h")]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.42, 1.0), ncol=3, fontsize=ANN, handlelength=1.5,
              handletextpad=0.35, columnspacing=1.2)
    mf.grid(ax, "x")
    save(fig, name)


def dumbbell():
    keep = ["Claude Opus 4.6 (Inspect)", "GPT-5.2", "GPT-5.3-Codex", "Claude Opus 4.5 (Inspect)", "o3 (Inspect)",
            "Claude 3.7 Sonnet (Inspect)", "GPT-4o (Inspect)"]
    _dumbbell(keep, "cr_naive_vs_portfolio.pdf", COL_W, 2.45, label_diamonds=keep, ddy=0.31, xmin=-0.31)


def dumbbell_all():
    _dumbbell(MODELS, "cr_S1_naive_vs_portfolio_all.pdf", SUPP_W, 5.5, ddy=0.28, lab_dy=0.33, tri_ms=3.4, near=0.03, col8=True)


# ------------------------------------------------------------------ Figure 7
def breakeven():
    show = [("Claude Opus 4.6 (Inspect)", "Claude Opus 4.6"), ("o3 (Inspect)", "o3"), ("GPT-4o (Inspect)", "GPT-4o")]
    fig, ax = new(COL_W, 2.75)
    kap = np.linspace(0, 1, 400)
    op = R["Claude Opus 4.6 (Inspect)|all|equal"]["point"]
    mask = kap < op["r_bar"]
    ax.fill_between(kap[mask], (1 - kap[mask]) / op["phi"], 2.5, color=LOSS_FILL, alpha=0.25, lw=0)
    ax.text(0.45, 2.3, "Opus 4.6: naive says saving,\nportfolio says loss", fontsize=ANN, color=LOSS_TEXT, ha="center",
            va="center", linespacing=1.05)
    ax.plot([op["r_bar"]] * 2, [0, 2.5], color=OPUS_COL, lw=1.0, ls=(0, (4, 2)))
    ax.text(op["r_bar"] + 0.018, 1.78, f"Opus 4.6 naive, $\\kappa$ = {op['r_bar']:.2f}", fontsize=ANN, color=OPUS_COL,
            rotation=90, ha="left", va="center")
    ax.axhline(1.0, color=mf.MUTED, lw=0.7, ls=":")
    for (m, lab), (kx, dy) in zip(show, [(0.33, 0.06), (0.10, 0.06), (0.30, -0.09)]):
        col = MODEL_COL[m]
        pt = R[f"{m}|all|equal"]["point"]
        ax.plot(kap, (1 - kap) / pt["phi"], color=col, lw=1.6)
        yl = (1 - kx) / pt["phi"]
        ax.text(kx, yl + dy, lab, fontsize=7, color=col, fontweight="bold", ha="center",
                va="bottom" if dy > 0 else "top", rotation=np.degrees(np.arctan(-1 / pt["phi"])),
                transform_rotates_text=True, rotation_mode="anchor")
        kstar = 1 - pt["phi"]
        ax.plot(kstar, 1.0, MODEL_MK[m], ms=4.2, color=col, mec="white", mew=0.5, zorder=6)
        off, ha, va = {"o3": ((2.5, 2.5), "left", "bottom"), "GPT-4o": ((0, -5), "center", "top")}.get(
            lab, ((-3, -4), "right", "top"))                         # each label sits clear of every line
        ax.annotate(f"{kstar:.2f}", (kstar, 1.0), xytext=off, textcoords="offset points",
                    fontsize=ANN, color=col, ha=ha, va=va, fontweight="bold", zorder=8)
    ax.plot(0.2, 1.0, "o", ms=3.4, color=mf.INK, mec="white", mew=0.4, ls="", zorder=7)
    ax.annotate("$\\kappa$ = 0.2,\n$\\alpha$ = 1", (0.2, 1.0), xytext=(0.018, 1.56), fontsize=ANN, color=mf.INK, ha="left",
                va="center", linespacing=1.05, arrowprops=dict(arrowstyle="-", color=mf.INK, lw=0.5, shrinkA=0, shrinkB=2,
                                                               relpos=(0.9, 0)))
    handles = [tuple(Line2D([], [], marker=MODEL_MK[m], ls="", ms=4.2, color=MODEL_COL[m]) for m, _ in show)]
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 2.5)
    ax.set_xlabel(r"Oversight cost per AI attempt, $\kappa$ (share of by-hand time)")
    ax.set_ylabel("Fallback cost, $\\alpha$\n(share of by-hand time)")
    ax.text(0.02, 0.04, "below a model's line: net saving", fontsize=ANN, color=mf.INK2, ha="left", va="bottom",
            transform=ax.transAxes)
    fig.legend(handles=handles, labels=[r"portfolio break-even at $\alpha$ = 1"], loc="outside lower center", fontsize=ANN,
               handlelength=2.6, handletextpad=0.5, handler_map={tuple: HandlerTuple(ndivide=None, pad=0.3)})
    mf.grid(ax, "both")
    save(fig, "cr_breakeven.pdf")


# ------------------------------------------------------------------ Figure 8
def power():
    rows = [r for r in P["rows"] if r["s"] == 0.5]
    n = np.array([r["n"] for r in rows])
    reps = P["reps_evaluation"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(COL_W, 2.4), layout="constrained",
                               gridspec_kw=dict(width_ratios=[1.3, 1]))
    fig.get_layout_engine().set(w_pad=0.015, h_pad=0.025, wspace=0.06)
    EFF = [(10, "#6fa8ec", "v"), (20, SEQ[1], "o"), (30, SEQ[2], "^")]       # marker shape = effect size
    for d, col, mk in EFF:
        pn = np.array([r[f"power_nominal_{d}"] for r in rows]); pc = np.array([r[f"power_calibrated_{d}"] for r in rows])
        a.plot(n, pn, color=col, lw=0.9, ls=(0, (3, 1.6)), marker=mk, ms=2.6, mfc="white", mew=0.7)
        a.plot(n, pc, color=col, marker=mk, ms=3.0, lw=1.4)
    a.axhline(0.8, color=mf.INK2, linestyle=":", linewidth=0.9)
    p20 = np.array([r["power_calibrated_20"] for r in rows])
    k = int(np.argmax(p20 >= 0.8))
    n80 = np.exp(np.interp(0.8, [p20[k - 1], p20[k]], np.log([n[k - 1], n[k]])))
    a.plot(n80, 0.8, "*", ms=8, color=mf.INK, mec="white", mew=0.4, zorder=6)     # interpolated, not a data point
    a.set_ylim(0, 1.03)
    a.set_xlim(8, 480)
    a.yaxis.set_major_formatter(mticker.PercentFormatter(1.0, decimals=0))
    a.set_ylabel("Power")
    a.set_title("(a) A saving exists", loc="left")
    for key, col, ls, mfc in [("fp_nominal", mf.INK2, (0, (3, 1.6)), "white"), ("fp_calibrated", mf.INK2, "-", mf.INK2)]:
        v = np.array([r[key] for r in rows])
        b.errorbar(n, v, yerr=1.96 * np.sqrt(v * (1 - v) / reps), color=col, marker="o", ms=2.6, lw=1.1,
                   elinewidth=0.8, capsize=0, mfc=mfc, mew=0.7, ls="none", zorder=3)
        b.plot(n, v, color=col, lw=1.1, ls="-" if ls == "-" else (0, (2, 1)), zorder=2)
    b.axhline(0.025, color="k", linestyle=":", linewidth=0.9)
    b.text(480, 0.004, "nominal 2.5%", fontsize=ANN, color="k", ha="right", va="bottom")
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
        mf.grid(ax)
    fig.supxlabel("Matched tasks (log scale)", fontsize=8, color=mf.INK2)
    eff = [Line2D([], [], color=c, lw=1.4, marker=mk, ms=3.2, label=f"{d}%") for d, c, mk in EFF]
    cal = [Line2D([], [], color=mf.INK2, lw=1.4, marker="o", ms=3.0, label="calibrated"),
           Line2D([], [], color=mf.INK2, lw=1.1, ls=(0, (2, 1)), marker="o", ms=3.0, mfc="white", mew=0.7,
                  label="uncalibrated")]   # line style only: holds in (a) and (b)
    blank = lambda s: Line2D([], [], lw=0, label=s)
    handles = [blank("true saving:"), blank("test:"), eff[0], cal[0], eff[1], cal[1], eff[2],
               Line2D([], [], marker="*", color=mf.INK, ls="", ms=6, label="≈100 tasks")]
    leg = fig.legend(handles=handles, loc="outside upper center", ncol=4, fontsize=ANN, handlelength=2.1,
                     columnspacing=0.5, handletextpad=0.3)
    for txt in leg.get_texts()[:2]:                                   # row titles: no handle, bold
        txt.set_fontweight("bold"); txt.set_color(mf.INK2)
    for hnd in leg.legend_handles[:2]:
        hnd.set_visible(False)
    save(fig, "cr_power.pdf")


# ------------------------------------------------------------------ Figure S2 (simulation)
def correlation_sim(reps=10000, seed=20261211):
    """True effect behind a reported 20% naive saving as failure concentrates on expensive tasks."""
    rng = np.random.default_rng(seed)
    n, sigma, naive = 40, 0.8, 0.20
    rhos = np.linspace(-0.6, 0.9, 31)
    fig, ax = new(SUPP_W, 2.75)
    out, cross = {}, {}
    for r, col, lsty in [(0.5, "#5b9be6", (0, (6, 1.5))), (0.75, SEQ[1], "-"), (0.9, SEQ[2], "-")]:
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
            ax.fill_between(rhos, lo, hi, color="#d6d4cc", alpha=0.55, lw=0, zorder=1)
            ax.plot(rhos, lo, color=mf.MUTED, lw=0.4); ax.plot(rhos, hi, color=mf.MUTED, lw=0.4)
        ax.plot(rhos, mean, color=col, lw=1.7, ls=lsty, zorder=3)
        ax.text(rhos[-1] + 0.012, mean[-1] + (0.014 if r == 0.9 else 0), f"$S/n$ = {r}", fontsize=ANN, color=col, ha="left", va="center", fontweight="bold",
                bbox=dict(fc="white", ec="none", pad=0.6))
        cross[r] = float(np.interp(0, -np.array(mean), rhos)) if min(mean) < 0 else None
        out[r] = mean[int(np.argmin(np.abs(rhos)))]
    ax.text(-0.58, -0.05, "lines: mean true saving at each\nAI acceptance rate $S/n$\nband: 5–95% of draws at $S/n$ = 0.75",
            fontsize=ANN, color=mf.INK2, ha="left", va="top", linespacing=1.25)
    ax.axhline(naive, color=mf.MUTED, linestyle=":", linewidth=1.1)
    ax.text(0.92, naive + 0.012, "reported (naive) NRTD, fixed at +20%", fontsize=ANN, color=mf.INK2, ha="right")
    ax.axhline(0, color=mf.INK2, linewidth=0.8, zorder=2)
    ax.axvline(0, color=mf.MUTED, linewidth=0.6, zorder=0.5)
    ax.text(0.012, ax.get_ylim()[1] - 0.008, r"no association: true saving = $S/n$ × 20% (Corollary 2)", fontsize=ANN, color=mf.INK2, ha="left", va="top")
    ax.set_xlim(-0.6, 1.06)
    ax.set_xticks([-0.6, -0.4, -0.2, 0, 0.2, 0.4, 0.6, 0.8])
    ax.set_xlabel("Latent failure–cost association $\\rho_{\\mathrm{latent}}$ (simulation parameter)")
    ax.set_ylabel("Portfolio NRTD (true saving)")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: minus(f"{v:+.0%}") if abs(v) > 1e-9 else "0%"))
    mf.grid(ax)
    save(fig, "cr_S2_simulation.pdf")
    print("[S2] mean crosses zero at rho =", cross)
    print("[S2] mean at rho=0:", {k: round(v, 4) for k, v in out.items()})


# ------------------------------------------------------------------ Figure S3
def success_by_length(boot=2000, seed=5):
    edges = np.array([0, 1, 4, 15, 60, 240, 960, 2000])
    names = ["<1 min", "1–4 min", "4–15 min", "15–60 min", "1–4 h", "4–16 h", "16–30 h"]
    rng = np.random.default_rng(seed)
    fig, ax = new(SUPP_W, 2.75)
    counts = None
    last = len(names) - 1
    ax.axvspan(last - 0.5, last + 0.6, color="#ecebe5", lw=0, zorder=0)
    for m, dx in (("Claude Opus 4.6 (Inspect)", -0.18), ("o3 (Inspect)", 0.0), ("GPT-4o (Inspect)", 0.18)):
        h, p = tasks_and_success(m)
        col, mk = MODEL_COL[m], MODEL_MK[m]
        mids, rates, lo_b, hi_b, ns, degen = [], [], [], [], [], []
        for k, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
            sel = (h >= lo) & (h < hi)
            pm = p[sel]
            bs = rng.choice(pm, (boot, len(pm))).mean(1)     # drawn for every bin, so the RNG stream is unchanged
            mids.append(k); rates.append(pm.mean())
            lo_b.append(np.quantile(bs, 0.025)); hi_b.append(np.quantile(bs, 0.975)); ns.append(int(sel.sum()))
            degen.append(bool(np.all(pm == pm[0])))           # every task identical: bootstrap band has zero width
        lo_b = np.where(degen, np.nan, lo_b); hi_b = np.where(degen, np.nan, hi_b)
        xs = np.array(mids) + dx
        ax.vlines(xs, lo_b, hi_b, color=col, lw=1.1, alpha=0.85, zorder=3)          # per-bin 95% interval
        ax.plot(xs, rates, color=col, lw=0.9, alpha=0.6, zorder=2)                 # thin guide only: bins are ordered
        for k in mids:
            ax.plot(xs[k], rates[k], mk, ms=3.8, color=col, mfc="white" if degen[k] else col, mew=1.0, clip_on=False,
                    zorder=5)
        counts = ns
    ax.text(last + 0.05, 0.99, "only\n5 tasks", fontsize=ANN, color=mf.INK2, ha="center", va="top", linespacing=1.05)
    ax.annotate("o3: 0/5", (last, 0.0), xytext=(last - 0.06, 0.19), fontsize=ANN, color=MODEL_COL["o3 (Inspect)"],
                ha="left", va="center", fontweight="bold", zorder=7,
                arrowprops=dict(arrowstyle="-", color=mf.INK2, lw=0.6, ls=":", shrinkA=0, shrinkB=3, relpos=(0.17, 0)))
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels([f"{nm}\n({c})" for nm, c in zip(names, counts)], fontsize=ANN)
    ax.set_xlim(-0.35, len(names) - 0.4)
    ax.set_ylim(-0.02, 1.02)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0, decimals=0))
    ax.set_xlabel("Human time for the task, measured or estimated by METR (tasks per bin)")
    ax.set_ylabel("Autonomous success rate (benchmark)")
    ax.legend(handles=[Line2D([], [], color=MODEL_COL[m], marker=MODEL_MK[m], ms=3.6, lw=1.1, label=short(m))
                       for m in MODEL_COL],
              loc="lower left", fontsize=7)
    mf.grid(ax)
    save(fig, "cr_S3_success_by_length.pdf")
    print("[S3] tasks per bin:", counts)


if __name__ == "__main__":
    for f in (ledger, bias_map, forest, failure_share, dumbbell, breakeven, power,
              dumbbell_all, correlation_sim, success_by_length, forest_supp):
        f()
    print("figures written")
