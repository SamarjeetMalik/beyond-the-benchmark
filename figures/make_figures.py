"""Figures for "Beyond the Benchmark". All figures are analytic, simulated or schematic.

Run:  ../.venv/bin/python make_figures.py      (writes fig*.pdf next to this file)
"""
from pathlib import Path

import matplotlib
matplotlib.use("pdf")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

OUT = Path(__file__).resolve().parent
RNG = np.random.default_rng(20261021)

# Reference palette (dataviz skill, light mode). Slots 1-3 validated all-pairs.
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"
DIVERGING = LinearSegmentedColormap.from_list(
    "loss_saving", ["#a52a2a", "#e34948", "#f2a3a2", "#f0efec", "#9ec5f4", "#3987e5", "#1c5cab"])

COL_W = 3.3     # AAAI-style column width, inches
FULL_W = 6.5

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 7.5,
    "axes.edgecolor": AXIS,
    "axes.labelcolor": INK2,
    "axes.titlesize": 8,
    "axes.titleweight": "bold",
    "axes.titlecolor": INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "xtick.labelcolor": INK2,
    "ytick.labelcolor": INK2,
    "legend.frameon": False,
    "lines.linewidth": 1.6,
    "pdf.fonttype": 42,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
    "hatch.color": AXIS,
    "hatch.linewidth": 0.6,
})

# Models get their own hues (slots 7, 5, 6) so blue/orange/aqua keep one meaning per figure.
VIOLET, MAGENTA, GREEN = "#6250d6", "#e87ba4", "#008300"


def dodge(values, gap):
    """Nudge label y-positions apart by at least `gap`, preserving order."""
    order = np.argsort(values)
    out = np.array(values, float)
    for k in range(1, len(order)):
        a, b = order[k - 1], order[k]
        if out[b] - out[a] < gap:
            out[b] = out[a] + gap
    return out


def grid(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


# ---------------------------------------------------------------- Fig 1
def fig_bias_map():
    """Portfolio NRTD behind a reported naive NRTD of 20% (Proposition 1)."""
    naive = 0.20
    c1 = 1 - naive                                   # C_AI / mean human cost
    r = np.linspace(0.30, 1.0, 400)
    y = np.linspace(0.5, 3.0, 400)                   # mean cost of failed tasks / mean cost
    R, Y = np.meshgrid(r, y)
    Z = naive - (1 - R) * (Y - c1)
    infeasible = (1 - R) * Y > 1                     # failed tasks would cost more than the portfolio
    Zm = np.ma.array(Z, mask=infeasible)

    fig, ax = plt.subplots(figsize=(COL_W, 2.45))
    norm = TwoSlopeNorm(vmin=-0.6, vcenter=0.0, vmax=0.45)
    cf = ax.contourf(R, Y, Zm, levels=np.arange(-0.6, 0.46, 0.05), cmap=DIVERGING, norm=norm)
    ax.contourf(R, Y, infeasible.astype(float), levels=[0.5, 1.5], colors="none",
                hatches=["//"], zorder=2)
    ax.contour(R, Y, Zm, levels=[0.0], colors=INK, linewidths=1.6)
    ax.contour(R, Y, Zm, levels=[-0.4, -0.2, 0.2], colors=INK2, linewidths=0.6,
               linestyles=["--", "--", ":"])
    tag = dict(fontsize=6.3, color=INK2, ha="center", va="center",
               bbox=dict(fc="white", ec="none", alpha=0.85, pad=0.6))
    ax.text(0.62, 0.8 + 0.6 / 0.38, "−40%", **tag)       # on the -40% contour
    ax.text(0.50, 0.8 + 0.4 / 0.50, "−20%", **tag)       # on the -20% contour
    ax.text(0.62, 0.8, "+20% (naive correct)", **tag)
    ax.text(0.47, 2.75, "infeasible", color=INK2, fontsize=6.5, ha="center",
            bbox=dict(fc="white", ec="none", pad=1))
    ax.text(0.86, 2.78, "bold line: break-even\nabove it: net loss", color=INK, fontsize=6.3,
            ha="center", va="center", bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.2))

    ax.set_title("Reported (naive) saving fixed at 20%", loc="left", fontsize=7.5)
    for lab, (px, py), val in [("A", (0.75, 1.0), "+15%"), ("B", (0.75, 1.9), "−7.5%")]:
        ax.plot(px, py, "o", ms=7.5, mfc="white", mec=INK, mew=1.6, zorder=5)
        ax.annotate(f"{lab}: {val}", (px, py), xytext=(-6, 0), textcoords="offset points",
                    ha="right", va="center", fontsize=7, color=INK, fontweight="bold")

    ax.set_xlabel("AI acceptance rate  $S/n$")
    ax.set_ylabel(r"Human cost of failed tasks / average  $\bar h_F/\bar h$")
    cb = fig.colorbar(cf, ax=ax, pad=0.02, ticks=[-0.6, -0.4, -0.2, 0, 0.2, 0.4])
    cb.ax.set_yticklabels(["−60%", "−40%", "−20%", "0", "+20%", "+40%"])
    cb.set_label("Portfolio NRTD (+ saving, − extra effort)", color=INK2)
    cb.outline.set_visible(False)
    cb.ax.tick_params(colors=MUTED, labelcolor=INK2, labelsize=6.5)
    fig.savefig(OUT / "fig1_bias_map.pdf")
    plt.close(fig)


# ---------------------------------------------------------------- Fig 2
def fig_ledger():
    """Stacked effort ledger for the worked example. AI-condition split 36 h / 12 h assumed in both scenarios."""
    rows = [
        ("Human-only", [("Human-only", 80, MUTED)]),
        ("AI, scenario A", [("AI: accepted tasks", 36, BLUE), ("AI: failed attempts", 12, ORANGE),
                            ("Human fallback", 20, AQUA)]),
        ("AI, scenario B", [("AI: accepted tasks", 36, BLUE), ("AI: failed attempts", 12, ORANGE),
                            ("Human fallback", 38, AQUA)]),
    ]
    fig, ax = plt.subplots(figsize=(COL_W, 1.55))
    seen = set()
    for i, (name, segs) in enumerate(rows[::-1]):
        left = 0
        for lab, w, col in segs:
            ax.barh(i, w, left=left, height=0.58, color=col, edgecolor="white", linewidth=1.5,
                    label=lab if lab not in seen and lab != "Human-only" else None)
            seen.add(lab)
            ax.text(left + w / 2, i, f"{w}", ha="center", va="center", fontsize=6.8,
                    color="white" if col in (BLUE, MUTED) else INK)
            left += w
        ax.text(left + 1.5, i, f"{left} h", va="center", fontsize=7, color=INK, fontweight="bold")
    ax.axvline(80, color=INK2, linestyle="--", linewidth=0.9)
    ax.text(80, 2.48, "human-only total", ha="center", va="bottom", fontsize=6.5, color=INK2)
    ax.set_yticks(range(3))
    ax.set_yticklabels([r[0] for r in rows[::-1]], color=INK)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Human person-hours to complete all 8 tasks")
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    grid(ax, "x")
    ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.45, 1.06), fontsize=6.5,
              handlelength=1.0, columnspacing=0.9)
    fig.savefig(OUT / "fig2_ledger.pdf")
    plt.close(fig)


# ---------------------------------------------------------------- Fig 3
H50_KWA, H80_KWA = 59.0, 15.0                        # minutes; Claude 3.7 Sonnet, Kwa et al. arXiv v1
BETA = np.log(4) / np.log(H50_KWA / H80_KWA)          # logistic slope in natural-log time


def p_success(t, h50):
    return 1 / (1 + np.exp(-BETA * (np.log(h50) - np.log(t))))


def fig_kwa():
    t = np.exp(np.linspace(np.log(1), np.log(16 * 60), 400))
    lo, hi = 15, 8 * 60                               # assumed research-task range, minutes
    fig, (a, b) = plt.subplots(1, 2, figsize=(FULL_W, 2.3), gridspec_kw=dict(wspace=0.32))

    a.axvspan(lo, hi, color=GRID, alpha=0.7, lw=0)
    a.text(np.sqrt(lo * hi), 0.96, "assumed research-task range", ha="center", va="top",
           fontsize=6.5, color=INK2)
    a.plot(t, p_success(t, H50_KWA), color=INK, label="fitted: 50% horizon 59 min")
    a.plot(t, p_success(t, 480), color=INK2, linestyle="--", label="hypothetical: 8 h, same slope")
    a.set_xscale("log")
    a.set_xticks([1, 10, 60, 240, 960])
    a.set_xticklabels(["1 min", "10 min", "1 h", "4 h", "16 h"])
    a.set_ylim(0, 1)
    a.set_xlabel("Human time to complete the task")
    a.set_ylabel("P(AI success)")
    a.set_title("(a) Success falls with task length", loc="left")
    a.legend(loc="lower left", fontsize=6.5)
    grid(a)

    # portfolio: log-uniform task lengths on [lo, hi]
    tasks = np.exp(np.linspace(np.log(lo), np.log(hi), 2000))
    kappa = np.linspace(0.05, 1.0, 200)              # AI-condition human effort per attempt / human-only time
    for h50, ls in [(H50_KWA, "-"), (480, "--")]:
        p = p_success(tasks, h50)
        r_bar = p.mean()
        fail_share = ((1 - p) * tasks).sum() / tasks.sum()
        naive = 1 - kappa / r_bar
        port = 1 - kappa - fail_share
        tag = "59 min" if h50 == H50_KWA else "8 h"
        b.plot(kappa, naive, color=ORANGE, linestyle=ls)
        b.plot(kappa, port, color=BLUE, linestyle=ls)
        print(f"[fig3] horizon {tag}: mean success {r_bar:.2f}, failed-effort share {fail_share:.2f}")
    b.axhline(0, color=INK2, linewidth=0.8)
    b.set_ylim(-1.0, 1.15)
    b.set_xlim(0.05, 1.0)
    b.set_xlabel(r"AI-condition human effort per attempt, as a fraction of human-only time ($\kappa$)")
    b.set_ylabel("NRTD")
    b.set_title("(b) Naive vs portfolio NRTD", loc="left")
    b.plot([], [], color=ORANGE, label="naive NRTD")
    b.plot([], [], color=BLUE, label="portfolio NRTD")
    b.plot([], [], color=INK2, linestyle="-", label="horizon 59 min")
    b.plot([], [], color=INK2, linestyle="--", label="horizon 8 h")
    b.legend(loc="upper right", fontsize=6.3, ncol=2, columnspacing=0.8, handlelength=1.8)
    grid(b)
    fig.savefig(OUT / "fig3_kwa_curve.pdf")
    plt.close(fig)


# ---------------------------------------------------------------- Fig 4
def fig_correlation():
    """What a reported 20% naive saving really is, as failure becomes correlated with human cost."""
    n, sigma, reps, naive = 40, 0.8, 3000, 0.20
    rhos = np.linspace(-0.6, 0.9, 31)
    fig, ax = plt.subplots(figsize=(COL_W, 2.2))
    ends = []
    for r, col in [(0.5, BLUE), (0.75, ORANGE), (0.9, AQUA)]:
        S = int(round(r * n))
        med, lo, hi = [], [], []
        for rho in rhos:
            logh = RNG.normal(0, sigma, (reps, n))
            h = np.exp(logh)
            z = rho * logh / sigma + np.sqrt(1 - rho ** 2) * RNG.normal(size=(reps, n))
            fail = np.argsort(z, axis=1)[:, S:]        # the n-S highest latent scores fail
            H = h.sum(1)
            HF = np.take_along_axis(h, fail, 1).sum(1)
            A = (1 - naive) * S * H / n                # AI effort set so naive NRTD = 20% exactly
            port = 1 - (A + HF) / H
            med.append(np.mean(port))
            lo.append(np.percentile(port, 5))
            hi.append(np.percentile(port, 95))
        if r == 0.75:
            ax.fill_between(rhos, lo, hi, color=col, alpha=0.15, lw=0)
        ax.plot(rhos, med, color=col)
        ends.append((med[-1], f"$S/n$ = {r}"))
    ax.legend([plt.Line2D([], [], color=c) for c in (BLUE, ORANGE, AQUA)],
              ["AI acceptance $S/n$ = 0.5", "$S/n$ = 0.75 (with 5–95% band)", "$S/n$ = 0.9"],
              loc="lower left", fontsize=6.3)
    ax.axhline(naive, color=INK2, linestyle=":", linewidth=1)
    ax.text(0.15, naive + 0.012, "reported (naive) NRTD fixed at 20%", fontsize=6.5, color=INK2)
    ax.axhline(0, color=INK2, linewidth=0.8)
    ax.axvline(0, color=GRID, linewidth=0.8)
    ax.set_xlim(-0.6, 0.95)
    ax.set_xlabel(r"Latent failure–cost association ($\rho$)")
    ax.set_ylabel("Portfolio NRTD (true effect)")
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    grid(ax)
    fig.savefig(OUT / "fig4_correlation.pdf")
    plt.close(fig)


# ---------------------------------------------------------------- Fig 5
def fig_power():
    """Power of a paired design (task-resampling percentile bootstrap) to detect portfolio NRTD > 0."""
    sizes = np.array([10, 20, 30, 50, 80, 120, 200])
    reps, B, sigma, chunk = 2000, 400, 0.8, 200
    fig, axes = plt.subplots(1, 2, figsize=(FULL_W, 2.1), sharey=True, gridspec_kw=dict(wspace=0.08))
    for ax, s in zip(axes, [0.5, 1.0]):
        ends = []
        for delta, col in [(0.0, MUTED), (0.1, BLUE), (0.2, ORANGE), (0.3, AQUA)]:
            power = []
            for n in sizes:
                rej = 0
                for _ in range(reps // chunk):
                    h = np.exp(RNG.normal(0, sigma, (chunk, n)))
                    q = h * (1 - delta) * np.exp(s * RNG.normal(size=(chunk, n)) - s ** 2 / 2)
                    idx = RNG.integers(0, n, (chunk, B, n))
                    rows = np.arange(chunk)[:, None, None]
                    lower = np.percentile(1 - q[rows, idx].sum(2) / h[rows, idx].sum(2), 2.5, axis=1)
                    rej += (lower > 0).sum()
                power.append(rej / reps)
            ax.plot(sizes, power, color=col, marker="o", ms=3.5, linestyle="--" if delta == 0 else "-")
            ends.append((power[-1], "0% (false +)" if delta == 0 else f"{int(delta * 100)}%"))
            print(f"[fig5] sd {s} delta {delta}: " + " ".join(f"{p:.3f}" for p in power))
        for y, (_, lab) in zip(dodge([e[0] for e in ends], 0.06), ends):
            ax.text(sizes[-1] * 1.08, y, lab, color=INK, fontsize=6.5, va="center")
        ax.axhline(0.8, color=INK2, linestyle=":", linewidth=1)
        ax.axhline(0.025, color=GRID, linestyle="-", linewidth=0.8)
        ax.set_xscale("log")
        ax.set_xticks(sizes)
        ax.set_xticklabels(sizes)
        ax.minorticks_off()
        ax.set_xlim(9, 330)
        ax.set_ylim(0, 1.02)
        ax.set_xlabel("Matched tasks in the portfolio")
        ax.set_title(f"({'a' if s == 0.5 else 'b'}) AI's help varies {'moderately' if s == 0.5 else 'a lot'} "
                     "across tasks", loc="left")
        grid(ax)
    axes[0].set_ylabel("Power (95% CI excludes 0)")
    axes[0].text(11, 0.83, "80% power", fontsize=6.5, color=INK2)
    fig.savefig(OUT / "fig5_power.pdf")
    plt.close(fig)


# ---------------------------------------------------------------- Fig 7
def fig_drift():
    """Schematic only: no data, no tick values."""
    t = np.linspace(0, 1, 300)
    base = 0.15
    l1 = 0.22 * (1 - np.exp(-6 * t))                  # verification learning raises displacement
    l2 = -0.30 * t ** 1.5                             # fallback-skill erosion lowers it
    fig, ax = plt.subplots(figsize=(COL_W, 2.0))
    ax.plot(t, base + l1, color=BLUE, linestyle="--")
    ax.plot(t, base + l2, color=ORANGE, linestyle="--")
    ax.plot(t, base + l1 + l2, color=INK, linewidth=2)
    t0 = 0.08
    m = base + 0.22 * (1 - np.exp(-6 * t0)) - 0.30 * t0 ** 1.5
    ax.plot(t0, m, "o", ms=6, mfc="white", mec=INK, mew=1.4, zorder=5)
    ax.annotate("one-off\nmeasurement", (t0, m), xytext=(0.17, 0.02), fontsize=6.5, color=INK,
                arrowprops=dict(arrowstyle="-", color=INK2, lw=0.7))
    ax.text(1.01, base + l1[-1], "L1 only:\nverification\ncalibration", color=INK, fontsize=6.3, va="center")
    ax.text(1.01, base + l2[-1], "L2 only:\nfallback\nskill erosion", color=INK, fontsize=6.3, va="center")
    ax.text(1.01, base + l1[-1] + l2[-1], "net", color=INK, fontsize=6.8, fontweight="bold", va="center")
    ax.axhline(0, color=INK2, linewidth=0.8)
    ax.set_xticks([])
    ax.set_yticks([0])
    ax.set_yticklabels(["0"])
    ax.set_xlabel("Time since adoption")
    ax.set_ylabel("Portfolio NRTD")
    ax.set_xlim(0, 1)
    ax.text(0.02, 0.03, "SCHEMATIC — illustrative shapes, not data", transform=ax.transAxes,
            ha="left", va="bottom", fontsize=6.3, color=MUTED)
    fig.savefig(OUT / "fig7_drift_schematic.pdf")
    plt.close(fig)


if __name__ == "__main__":
    fig_bias_map()
    fig_ledger()
    fig_correlation()
    fig_power()
    fig_drift()
    print("beta =", round(BETA, 3))


def fig_power_column():
    """Single-panel version of Fig 5 (moderate heterogeneity) for the 8-page paper."""
    sizes = np.array([10, 20, 30, 50, 80, 120, 200])
    reps, B, sigma, chunk, s = 2000, 400, 0.8, 200, 0.5
    fig, ax = plt.subplots(figsize=(COL_W, 2.0))
    ends = []
    for delta, col in [(0.0, MUTED), (0.1, BLUE), (0.2, ORANGE), (0.3, AQUA)]:
        power = []
        for n in sizes:
            rej = 0
            for _ in range(reps // chunk):
                h = np.exp(RNG.normal(0, sigma, (chunk, n)))
                q = h * (1 - delta) * np.exp(s * RNG.normal(size=(chunk, n)) - s ** 2 / 2)
                idx = RNG.integers(0, n, (chunk, B, n))
                rows = np.arange(chunk)[:, None, None]
                lower = np.percentile(1 - q[rows, idx].sum(2) / h[rows, idx].sum(2), 2.5, axis=1)
                rej += (lower > 0).sum()
            power.append(rej / reps)
        ax.plot(sizes, power, color=col, marker="o", ms=3.2, linestyle="--" if delta == 0 else "-")
        ends.append((power[-1], "no effect\n(false +)" if delta == 0 else f"{int(delta * 100)}% saving"))
    for y, (_, lab) in zip(dodge([e[0] for e in ends], 0.09), ends):
        ax.text(sizes[-1] * 1.08, y, lab, color=INK, fontsize=6.2, va="center")
    ax.axhline(0.8, color=INK2, linestyle=":", linewidth=1)
    ax.text(11, 0.83, "80% power", fontsize=6.3, color=INK2)
    ax.set_xscale("log"); ax.set_xticks(sizes); ax.set_xticklabels(sizes); ax.minorticks_off()
    ax.set_xlim(9, 420); ax.set_ylim(0, 1.02)
    ax.set_xlabel("Matched tasks in the portfolio")
    ax.set_ylabel("Share of evaluations\nfinding a saving")
    grid(ax)
    fig.savefig(OUT / "fig5_power_col.pdf")
    plt.close(fig)


def fig_bias_map_contour():
    """Fig 1 restyled after matplotlib's contour reference: discrete diverging fills, black contour
    lines (solid = saving, dashed = loss), bold break-even line, direct labels only for A and B."""
    from matplotlib.colors import BoundaryNorm, ListedColormap
    naive, c1 = 0.20, 0.80
    r = np.linspace(0.30, 1.0, 500)
    y = np.linspace(0.5, 3.0, 500)
    R, Y = np.meshgrid(r, y)
    Z = np.ma.array(naive - (1 - R) * (Y - c1), mask=(1 - R) * Y > 1)
    levels = np.arange(-0.6, 0.45, 0.1)
    base = plt.get_cmap("RdBu", len(levels) - 1)            # red = loss, blue = saving
    cmap = ListedColormap(base(np.arange(len(levels) - 1)))
    norm = BoundaryNorm(levels, cmap.N)
    fig, ax = plt.subplots(figsize=(COL_W, 2.45))
    ax.set_facecolor("white")
    cf = ax.contourf(R, Y, Z, levels=levels, cmap=cmap, norm=norm)
    ax.contour(R, Y, Z, levels=[l for l in levels if l < -1e-9], colors="k", linewidths=0.6, linestyles="--")
    ax.contour(R, Y, Z, levels=[l for l in levels if l > 1e-9], colors="k", linewidths=0.6, linestyles="-")
    ax.contour(R, Y, Z, levels=[0.0], colors="k", linewidths=1.8)
    ax.text(0.45, 2.72, "infeasible", color=INK2, fontsize=6.5, ha="center",
            bbox=dict(fc="white", ec="none", pad=0.8))
    ax.contourf(R, Y, ((1 - R) * Y > 1).astype(float), levels=[0.5, 1.5], colors="none", hatches=["//"])
    ax.text(0.47, 1.50, "net loss", color="k", fontsize=7, ha="center", fontweight="bold")
    ax.text(0.90, 0.62, "net saving", color="k", fontsize=7, ha="center", fontweight="bold")
    for lab, (px, py), val in [("A", (0.75, 1.0), "+15%"), ("B", (0.75, 1.9), "−7.5%")]:
        ax.plot(px, py, "o", ms=7, mfc="white", mec="k", mew=1.5, zorder=5)
        ax.annotate(f"{lab} {val}", (px, py), xytext=(-7, 0), textcoords="offset points", ha="right",
                    va="center", fontsize=7, fontweight="bold",
                    bbox=dict(fc="white", ec="none", alpha=0.8, pad=0.8))
    ax.set_xlabel("AI acceptance rate $S/n$")
    ax.set_ylabel(r"Failed-task cost / average, $\bar h_F/\bar h$")
    ax.set_title("Naive saving fixed at 20%; bold line = break-even", loc="left", fontsize=7.5)
    cb = fig.colorbar(cf, ax=ax, pad=0.02, ticks=[-0.6, -0.4, -0.2, 0, 0.2, 0.4])
    cb.ax.set_yticklabels(["−60%", "−40%", "−20%", "0", "+20%", "+40%"])
    cb.set_label("Portfolio NRTD", color=INK2)
    cb.outline.set_visible(False)
    cb.ax.tick_params(colors=MUTED, labelcolor=INK2, labelsize=6.5)
    fig.savefig(OUT / "fig1_bias_map.pdf")
    plt.close(fig)


def fig_power_split():
    """Fig 6 split: power (left) and false-positive rate on its own scale (right)."""
    sizes = np.array([10, 20, 30, 50, 80, 120, 200])
    reps, B, sigma, chunk, s = 2000, 400, 0.8, 200, 0.5
    res = {}
    for delta in (0.0, 0.1, 0.2, 0.3):
        out = []
        for n in sizes:
            rej = 0
            for _ in range(reps // chunk):
                h = np.exp(RNG.normal(0, sigma, (chunk, n)))
                q = h * (1 - delta) * np.exp(s * RNG.normal(size=(chunk, n)) - s ** 2 / 2)
                idx = RNG.integers(0, n, (chunk, B, n)); rows = np.arange(chunk)[:, None, None]
                lower = np.percentile(1 - q[rows, idx].sum(2) / h[rows, idx].sum(2), 2.5, axis=1)
                rej += (lower > 0).sum()
            out.append(rej / reps)
        res[delta] = np.array(out)
    fig, (a, b) = plt.subplots(1, 2, figsize=(COL_W, 1.9), gridspec_kw=dict(wspace=0.6, width_ratios=[1.35, 1]))
    for delta, col in [(0.1, BLUE), (0.2, ORANGE), (0.3, AQUA)]:
        a.plot(sizes, res[delta], color=col, marker="o", ms=2.8, label=f"{int(delta*100)}%")
    a.axhline(0.8, color=INK2, linestyle=":", linewidth=1)
    a.set_ylim(0, 1.02); a.set_ylabel("Power"); a.set_title("(a) True saving", loc="left")
    a.legend(fontsize=6, loc="lower right", handlelength=1.2)
    se = np.sqrt(res[0.0] * (1 - res[0.0]) / reps)
    b.errorbar(sizes, res[0.0], yerr=1.96 * se, color=MUTED, marker="o", ms=2.8, capsize=0)
    b.axhline(0.025, color="k", linestyle="--", linewidth=0.9)
    b.text(11, 0.032, "nominal 2.5%", fontsize=6, color="k")
    b.set_ylim(0, 0.15); b.set_ylabel("False-positive rate"); b.set_title("(b) No true effect", loc="left")
    for ax in (a, b):
        ax.set_xscale("log"); ax.set_xticks([10, 30, 80, 200]); ax.set_xticklabels([10, 30, 80, 200])
        ax.minorticks_off(); ax.set_xlabel("Matched tasks"); grid(ax)
    fig.savefig(OUT / "fig5_power_col.pdf")
    plt.close(fig)
    print("[power] null:", np.round(res[0.0], 3))
