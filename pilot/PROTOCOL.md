# Pilot protocol: portfolio NRTD in one researcher's own work

Status: **draft, not yet frozen.** Fill in every `[ ]`, then post this file publicly (OSF or a
public commit) *before* running `pilot.py randomize`. After that, change nothing in sections 3–6;
deviations go in section 9 with a date.

## 1. Purpose

A feasibility pilot for the protocol in "Beyond the Benchmark", run by one researcher on their own
research backlog. It is **not** powered to establish displacement. Simulation with the analysis in
`analyze.py` (24 tasks, 12 matched pairs, per-task noise sd 0.6) gives:

| Truth | Exact permutation test rejects (one-sided α = 0.025) |
|---|---|
| no effect | 2.2% (calibrated; a naive percentile bootstrap gives 4.7%) |
| 20% saving | 11% |
| 30% saving, 30 tasks | 27% |

So the pilot is for the five things below, not for a significance claim.

## 2. Questions (all descriptive)

- **Q1 Feasibility.** Can every attempt be logged by activity with live timers? Target: at least
  90% of logged minutes from timers rather than retrospective entries; self-reported logging overhead under 5% of task time.
- **Q2 Acceptance.** Attempt acceptance rates in each arm under preregistered gates.
- **Q3 Selection (P7).** Among AI-arm tasks, are failures concentrated on tasks with high ex-ante
  human-hours estimates? (Sign of Spearman correlation; mean estimate failed vs accepted.)
- **Q4 Naive vs portfolio.** Sign and size of naive NRTD minus portfolio NRTD, and the split of the
  gap into selection and handover terms.
- **Q5 Variance.** Per-task variability of actual vs estimated effort, to size a confirmatory study.

The primary estimate (section 6) is reported with its interval and exact p-value whatever it shows.

## 3. Participant and conditions

- Participant: one researcher (the author), working on their own backlog.
- **Human-only**: no generative AI for any part of the task (search engines, documentation, IDE
  autocomplete without LLM features are allowed). `[ ]` list of tools allowed.
- **AI-assisted**: any use of `[ ]` model(s), with the model id recorded per task
  (`pilot.py start ... --model <id>`). The researcher remains responsible for the result.
- Budget per attempt: **2 × the ex-ante estimate**. Exceeding it is a failed attempt (the logger
  warns); the task then continues as fallback.
- **Fallback** (both arms): the same researcher finishes the task without AI, starting from the
  failed attempt's artifacts. This is the only feasible executor in a single-person pilot; its
  carry-over (familiarity with the task) is a known limitation that favours the AI arm's fallback.
  Human-arm escalation rule if a human-only attempt fails: continue without AI past budget.

## 4. Tasks

- Pool: **24 tasks** `[ ]` (minimum 20) from the real research backlog, 30 minutes to 6 hours each
  by ex-ante estimate, spread across four strata: `literature`, `analysis`, `implementation`,
  `writing`. Aim for at least 4 per stratum and an even count per stratum.
- Each task is entered with `pilot.py add-task` **before randomization**, with:
  - `--estimate-h`: an honest estimate of hours to do it **without AI**, made at entry;
  - `--gate`: the acceptance criterion, concrete enough for someone else to apply
    (e.g. "script reproduces Table 2 to 3 s.f. from a clean clone; reviewer can run it").
- Excluded: tasks whose deadline would force abandoning the assigned condition; tasks that are
  trivially AI-shaped (pure boilerplate) or impossible for AI (needs lab access).
- Task list frozen at randomization. New work goes to a later wave, not this one.

## 5. Randomization and gate

- `pilot.py randomize --seed <seed>` pairs tasks with adjacent estimates **within each stratum**
  and assigns one of each pair to each arm by coin flip (odd task out: own coin flip). Seed:
  `[ ]` (choose it by writing down today's date as YYYYMMDD before seeing the pairing).
- Work order: `[ ]` (suggested: alternate arms within each pair; finish a pair before starting
  the next one, so that skill and tooling drift affect both arms equally).
- **Acceptance gate**: applied by `[ ]` (a colleague) against the preregistered criterion. For
  writing and literature tasks, strip AI traces (chat logs, tool metadata) before review so the
  gate is blind to condition. If no colleague is available for a task, the author applies the
  gate after a 48-hour delay using the written criterion only, and the task is flagged
  `gate_by=self`; results are reported with and without self-gated tasks.

## 6. Analysis (implemented in `analyze.py`; do not change after freezing)

- Per task: attempt hours H, fallback hours F, portfolio hours P = H + F, estimate e.
- **Primary estimate**: size-adjusted portfolio NRTD
  `1 − (ΣP_ai / Σe_ai) / (ΣP_h / Σe_h)`, which corrects for the two arms receiving tasks of
  different size.
- **Primary test**: exact within-pair permutation test of log R, one-sided for a saving,
  α = 0.025; two-sided p also reported. Interval: 95% BCa bootstrap resampling whole pairs.
- Secondary: unadjusted portfolio NRTD; naive NRTD (hours per accepted attempt); acceptance
  rates; split report (AI-accepted vs AI-failed tasks against calibrated by-hand cost);
  Proposition 1 decomposition using calibrated estimates as the human-cost proxy; Q3 statistics;
  share of retrospective entries.
- Every task is analysed in the arm it was randomized to, including abandoned or late ones.
  Unfinished tasks at the end date are reported and excluded from P with a sensitivity analysis
  assigning them their logged time plus 1 × estimate.
- Sensitivity: results excluding self-gated tasks.

## 7. Schedule

- Freeze and post this protocol: `[ ]`. Randomize: same day.
- Logging window: about four weeks (24 tasks × ~2 h ≈ 50 h of work plus fallback).
- Analysis and write-up: `[ ]` (set when the protocol is frozen).

## 8. Limitations stated in advance

One participant, who designed the protocol and has a stake in its success; no participant
clustering is estimable; the same person performs fallback; estimates are made by the person
doing the work; power is low (section 1). The pilot can show that the protocol is runnable and
which direction the quantities point. It cannot support a general displacement claim.

## 9. Deviations

(Date, what changed, why.)
