# Reproduction code: "Beyond the Benchmark: How to Measure Whether AI Saves Researcher Time Once Its Failures Are Counted"

Regenerates the computed numbers, tables and figures in the CALE-AI 2027 camera-ready paper, its extended (arXiv) version and the supplement. Release v1.1 adds three scripts for results that v1.0 did not cover: two exploratory checks recovered verbatim from the original runs (`figures/bca_check.py`, the developer-stratified part of `pilot/rct_robustness.py`) and the descriptive counts (`pilot/descriptive_counts.py`). Release v1.2 restyles the camera-ready figures (`figures/camera_ready_figures.py`: larger type, colour-blind-safe model colours with marker shapes, stacked Fig. S4, an open marker instead of a zero-width band for the 0/5 bin of Fig. S3); no data, calculation or plotted value changed. Release v1.3 refines Figs. 4, 8, S2 and S4 (row spacing, interval weight, an explicit 93-task annotation in Fig. 8, label placement in Fig. S2); again no value changed. Release v1.4 labels the 80%-power point of Fig. 8 as about 100 tasks (as in the text and Table S1), adds dashed and dotted intervals to Fig. S4 and fits it to its page; no value changed. Release v1.5 polishes labels, legends, colours and one axis range across the figures after independent review, and updates the paper title; no value changed. Release v1.6 matches the single-PDF paper, whose supplement became appendices: one axis label in Fig. S2 (now Fig. 11) no longer says "main-text"; no value changed. Release v1.7 applies layout and labelling fixes from independent figure reviews and splits Fig. S4 into two full-page figures (`cr_S4a_forest_rho.pdf`, `cr_S4b_forest_hf.pdf`; Figs. 13 and 14 of the paper); its "no sub-minute tasks" series is relabelled "without SWAA", since one HCAST task (`password_check/1`, 0.95 min) is also under a minute; no data, calculation or plotted value changed. Release v1.8 separates two overlapping notes in Fig. 5, removes the redundant panel title of Fig. 3, draws reference lines beneath markers in Fig. 4, rings rather than covers the illustrative point in Fig. 7, shortens the Fig. 8 legend, uses plain lines for the band edges of Fig. 11 and widens Fig. 10; no value changed. Release v1.9 sets every figure annotation to at least 7 pt, replaces the ring around the illustrative point of Fig. 7 with a small dot clear of o3's marker, and separates the triangles of Fig. 10 from the interval bars (taller figure, smaller triangles); no value changed. Release v1.10 rewords the shaded-region label of Fig. 7, makes the calibrated/uncalibrated key of Fig. 8 a line-style key that holds in both panels, and adds space between the success-rate column and the axis in Figs. 4, 13 and 14; no value changed. Release v1.11 moves the Claude Opus 4.6 label of Fig. 5, which hid the lower end of that model's 95% interval, moves the break-even labels of Fig. 7 off the lines, and draws every marker in Fig. 8; no value changed. Release v1.12 merges Figs. 13 and 14 into one two-panel figure (`cr_S4_forest_all.pdf`), prints the under-eight-hour values of Fig. 10 as a column, labels contours and reference lines along their slope in Figs. 3 and 5, and revises legends, label positions and line styles in the other plots; no estimate changed.

## Data (not redistributed; no license declared by METR)
Download into `pilot/public_data/` (exact commits; verify with `shasum -a 256 -c SHA256SUMS`):
- `metr_dev_rct/data_complete.csv` — github.com/METR/Measuring-Early-2025-AI-on-Exp-OSS-Devs @ 7ff2d76
- `metr_th11/runs.jsonl` — github.com/METR/eval-analysis-public, reports/time-horizon-1-1/data/raw @ 52cb829

## Environment
Python 3.12; `pip install -r requirements.txt` (numpy, scipy, matplotlib; versions pinned).

## Commands (run from the project root)
| Output in paper | Command | Seed |
|---|---|---|
| Earlier figure drafts (superseded by the camera-ready script below); its `[fig5] … delta 0.0` lines give Table S1's 400-resample percentile rates at n = 10 (11.6%, 20.2%) | `python figures/make_figures.py` and `python -c "import sys; sys.path.insert(0,'figures'); import make_figures as m; m.fig_power_column()"` | 20261021 |
| Section 4.1 and supplement "Developer-trial robustness" (−22.1%, BCa interval, p = 0.026) | `python -I pilot/public_analysis.py` → `pilot/public_data/report.md` | 20261022 |
| Section 4.2, Table 3, Table S2, (κ, α) values; inputs to Figs. 4, 6, 7, S1 | `python -I pilot/robustness_analysis.py` → `pilot/public_data/robustness.md` | 20261023 |
| Supplement "Developer-trial robustness": missing post-review time (16; 9 AI, 7 no-AI), complete-case −25.8%, imputed −21.9%, developer-stratified −23% | `python -I pilot/rct_robustness.py` (stdout) | none (deterministic) |
| Section 4.2–4.3 descriptive counts (228 tasks, 79 families, 66 SWAA, 162/66 baselines, 31 tasks ≥ 8 h, 773 human runs, ρ = +0.63, SWAA 0.02% of hours), Table S2, leave-one-family-out bound | `python -I pilot/descriptive_counts.py` (stdout) | none (deterministic) |
| Table S1, n = 10: percentile (2,000 resamples) 11.5% / 19.5%, BCa 11.7% / 18.4% | `python -I figures/bca_check.py` (stdout; no data needed) | 31 |
| Calibrated power (Section 5, Fig. 8, Table S1) | `python -I figures/power_calibrated.py` → `figures/power_calibrated.json` | 20261122 |
| Camera-ready additions: tasks without SWAA, cross-model trend, failure shares (Section 4.2, Table 3, Fig. 5, Table S3) | `python -I pilot/camera_ready_analysis.py` → `pilot/public_data/camera_ready.json` | 20261210 |
| Main-text Figs. 2–8 and appendix Figs. 10–14 (formerly S1–S4; run last; draws from the saved results above; Fig. S2 is a fixed-seed simulation) | `python -I figures/camera_ready_figures.py` → `figures/cr_*.pdf` | 20261211 (Fig. S2), 5 (Fig. S3 bands) |
| Fig. 1 (policy diagram), Fig. 9 (longitudinal design) | TikZ in the LaTeX source | — |

Model-to-run mapping: model aliases are METR's `alias` field; per-task success p_i = mean of
`score_binarized` over that model's runs; human cost h_i = `human_minutes`; tasks weighted equally
unless stated; family weight = 1/sqrt(tasks in family).

## Paper
M. R. Ashiya, S. Malik, A. Yadav, V. Sharma. "Beyond the Benchmark: How to Measure Whether AI Saves Researcher Time Once Its Failures Are Counted." CALE-AI Workshop at AAAI 2027 (non-archival).

## License
Code: MIT (see `LICENSE`). The METR data are not covered and are not included.
