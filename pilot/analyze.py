#!/usr/bin/env python3
"""Preregistered analysis for the single-researcher pilot (see PROTOCOL.md, section 6).

    ../.venv/bin/python analyze.py                 # analyse data/records.json (run `pilot.py export` first)
    ../.venv/bin/python analyze.py --selftest      # check the test's false-positive rate on simulated nulls

Primary estimand: size-adjusted portfolio NRTD = 1 - (sum P_ai / sum e_ai) / (sum P_h / sum e_h),
where P = attempt + fallback minutes and e = the ex-ante human-hours estimate made before randomization.
Primary test: exact within-block permutation test of log R (one-sided, saving). Interval: block BCa bootstrap.
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent / "data"


# ------------------------------------------------------------------ core statistics
def ratio(P, e, ai):
    """Size-adjusted portfolio ratio R; NRTD = 1 - R."""
    return (P[ai].sum() / e[ai].sum()) / (P[~ai].sum() / e[~ai].sum())


def block_flips(blocks):
    """Within-block label flips: exact enumeration if <= 18 blocks, else 20,000 random draws.
    Returns a (n_perm, n_tasks) boolean flip matrix."""
    ub, inv = np.unique(blocks, return_inverse=True)
    if len(ub) <= 18:
        signs = np.array(list(itertools.product([False, True], repeat=len(ub))))
    else:
        signs = np.random.default_rng(0).random((20000, len(ub))) < 0.5
    return signs[:, inv]


def permutation_p(P, e, ai, blocks):
    flips = block_flips(blocks)
    lab = ai[None, :] ^ flips
    with np.errstate(divide="ignore", invalid="ignore"):
        r = ((lab * P).sum(1) / (lab * e).sum(1)) / ((~lab * P).sum(1) / (~lab * e).sum(1))
        stats = np.log(r)
    stats = stats[np.isfinite(stats)]
    obs = np.log(ratio(P, e, ai))
    return (stats <= obs + 1e-12).mean(), (np.abs(stats) >= abs(obs) - 1e-12).mean()


def bca_interval(P, e, ai, blocks, B=4000, alpha=0.05, seed=1):
    """BCa interval for NRTD, resampling whole blocks."""
    rng = np.random.default_rng(seed)
    ub = np.array(sorted(set(blocks)))
    members = {b: np.flatnonzero(blocks == b) for b in ub}
    theta = 1 - ratio(P, e, ai)

    def stat(bs):
        ix = np.concatenate([members[b] for b in bs])
        a = ai[ix]
        if a.all() or (~a).all():
            return np.nan
        return 1 - ratio(P[ix], e[ix], a)

    boot = np.array([stat(rng.choice(ub, len(ub))) for _ in range(B)])
    boot = boot[~np.isnan(boot)]
    jack = np.array([stat(np.delete(ub, j)) for j in range(len(ub))])
    jack = jack[~np.isnan(jack)]
    from scipy.stats import norm
    z0 = norm.ppf(np.clip((boot < theta).mean(), 1e-6, 1 - 1e-6))
    d = jack.mean() - jack
    acc = (d ** 3).sum() / (6 * ((d ** 2).sum()) ** 1.5) if (d ** 2).sum() > 0 else 0.0
    q = []
    for z in (norm.ppf(alpha / 2), norm.ppf(1 - alpha / 2)):
        q.append(norm.cdf(z0 + (z0 + z) / (1 - acc * (z0 + z))))
    return np.quantile(boot, q[0]), np.quantile(boot, q[1])


# ------------------------------------------------------------------ analysis of real data
def analyse(path):
    recs = json.loads(Path(path).read_text())
    recs = [r for r in recs if r["condition"] in ("ai", "human")]
    open_ = [r["task_id"] for r in recs
             if not (r["accepted"] is True or r["fallback_outcome"] == "pass")]
    if open_:
        print(f"WARNING: {len(open_)} task(s) not yet accepted ({', '.join(open_)}); "
              "the portfolio estimand needs every task finished.\n")
    done = [r for r in recs if r["task_id"] not in open_]
    if len({r["condition"] for r in done}) < 2:
        sys.exit("need finished tasks in both arms")

    H = np.array([sum(r["human_minutes_by_activity"].values()) for r in done]) / 60
    F = np.array([sum(r["fallback_minutes_by_role"].values()) for r in done]) / 60
    P = H + F
    e = np.array([r["estimate_h"] for r in done], float)
    A = np.array([bool(r["accepted"]) for r in done])
    ai = np.array([r["condition"] == "ai" for r in done])
    blocks = np.array([r["block"] for r in done])
    retro = sum(r["retro_minutes"] for r in done) / 60

    R = ratio(P, e, ai)
    nrtd = 1 - R
    raw = 1 - P[ai].sum() / P[~ai].sum()
    c_ai = H[ai].sum() / max(A[ai].sum(), 1e-9)
    c_h = H[~ai].sum() / max(A[~ai].sum(), 1e-9)
    naive = 1 - c_ai / c_h if A[ai].any() else float("nan")
    p_one, p_two = permutation_p(P, e, ai, blocks)
    lo, hi = bca_interval(P, e, ai, blocks)
    k = P[~ai].sum() / e[~ai].sum()                       # human hours per estimated hour

    acc, fail = ai & A, ai & ~A
    lines = [
        "# Pilot analysis (preregistered, PROTOCOL.md section 6)",
        "",
        f"Finished tasks: {len(done)} ({ai.sum()} AI-assisted, {(~ai).sum()} human-only) in "
        f"{len(set(blocks))} blocks. Retrospective (non-timer) entries: {retro:.1f} h of "
        f"{P.sum():.1f} h logged.",
        "",
        "## Primary",
        f"- Size-adjusted portfolio NRTD: **{nrtd:+.1%}**, 95% block-BCa interval "
        f"[{lo:+.1%}, {hi:+.1%}]",
        f"- Exact within-block permutation test: one-sided p = {p_one:.3f} (saving), "
        f"two-sided p = {p_two:.3f}",
        "",
        "## Secondary",
        f"- Unadjusted portfolio NRTD: {raw:+.1%}",
        f"- Naive NRTD (hours per accepted attempt): {naive:+.1%}  "
        f"[AI {c_ai:.2f} h/accept, human {c_h:.2f} h/accept]",
        f"- Attempt acceptance: AI {A[ai].mean():.0%} ({A[ai].sum()}/{ai.sum()}), "
        f"human {A[~ai].mean():.0%} ({A[~ai].sum()}/{(~ai).sum()})",
        f"- Estimate calibration (human arm): {k:.2f} actual hours per estimated hour",
        "",
        "## Where the AI arm's effort went (split report)",
        f"- AI-accepted tasks: {P[acc].sum():.1f} h vs {k * e[acc].sum():.1f} h expected by hand",
        f"- AI-failed tasks: {H[fail].sum():.1f} h attempt + {F[fail].sum():.1f} h fallback "
        f"= {P[fail].sum():.1f} h vs {k * e[fail].sum():.1f} h expected by hand",
    ]
    if fail.any() and acc.any():
        hbar_f = k * e[fail].mean()
        fbar = F[fail].mean()
        n_ai, s_ai = ai.sum(), A[ai].sum()
        t0 = k * e[ai].sum()
        lines += [
            "",
            "## Proposition 1 decomposition (approximate: AI-arm human costs proxied by calibrated estimates)",
            f"- Selection term (h_F - C_AI): {(n_ai - s_ai) / t0 * (hbar_f - c_ai):+.1%}",
            f"- Handover term (F_AI - h_F): {(n_ai - s_ai) / t0 * (fbar - hbar_f):+.1%}",
            "",
            "## P7: are AI failures the expensive tasks?",
            f"- Mean ex-ante estimate: failed {e[fail].mean():.2f} h vs accepted {e[acc].mean():.2f} h",
            f"- Spearman(estimate, failure) in AI arm: {_spearman(e[ai], (~A[ai]).astype(float)):+.2f}",
        ]
    lines += ["", "This is a single-researcher pilot. It estimates feasibility and effect direction; "
              "it does not support a confirmatory displacement claim (PROTOCOL.md section 8)."]
    report = "\n".join(lines)
    (DATA / "report.md").write_text(report + "\n")
    print(report)


def _spearman(x, y):
    from scipy.stats import spearmanr
    return float(spearmanr(x, y).statistic) if len(x) > 2 and np.ptp(y) > 0 else float("nan")


# ------------------------------------------------------------------ self-test
def selftest(sims=1000, n_blocks=12, effect=0.0, sd=0.6, seed=7):
    """Simulated pilots: false-positive rate (effect=0) or power, for the permutation test
    and for a naive task-resampling percentile bootstrap, at one-sided alpha = 0.025."""
    rng = np.random.default_rng(seed)
    blocks = np.repeat(np.arange(n_blocks), 2)
    rej_perm = rej_pct = 0
    for _ in range(sims):
        base = np.exp(rng.normal(0.5, 0.7, n_blocks))
        e = np.repeat(base, 2) * np.exp(rng.normal(0, 0.15, 2 * n_blocks))   # matched pairs
        ai = np.zeros(2 * n_blocks, bool)
        ai[np.arange(n_blocks) * 2 + rng.integers(0, 2, n_blocks)] = True
        P = e * np.exp(rng.normal(-sd ** 2 / 2, sd, 2 * n_blocks))
        P[ai] *= 1 - effect
        p_one, _ = permutation_p(P, e, ai, blocks.astype(str))
        rej_perm += p_one <= 0.025
        bs = []
        for _ in range(300):
            ix = rng.integers(0, 2 * n_blocks, 2 * n_blocks)
            if ai[ix].all() or (~ai[ix]).all():
                continue
            bs.append(1 - ratio(P[ix], e[ix], ai[ix]))
        rej_pct += np.quantile(bs, 0.025) > 0
    label = "false-positive rate" if effect == 0 else f"power at true NRTD {effect:.0%}"
    print(f"{label} over {sims} simulated {2 * n_blocks}-task pilots (per-task noise sd {sd}):")
    print(f"  exact within-block permutation test: {rej_perm / sims:.3f}")
    print(f"  naive percentile bootstrap:          {rej_pct / sims:.3f}   (nominal 0.025)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", default=str(DATA / "records.json"))
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--effect", type=float, default=0.0)
    ap.add_argument("--blocks", type=int, default=12)
    a = ap.parse_args()
    if a.selftest:
        selftest(effect=a.effect, n_blocks=a.blocks)
    else:
        analyse(a.records)
