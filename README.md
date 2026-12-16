# Reproduction code: "Beyond the Benchmark: Measuring Researcher-Time Displacement When AI Tasks Fail"

Regenerates the numbers, tables and figures in the CALE-AI 2027 camera-ready paper and its supplement, except two exploratory checks listed at the top of the supplement (BCa and 2,000-resample rows of Table S1; the developer-stratified estimate).

## Data (not redistributed; no license declared by METR)
Download into `pilot/public_data/` (exact commits; verify with `shasum -a 256 -c SHA256SUMS`):
- `metr_dev_rct/data_complete.csv` — github.com/METR/Measuring-Early-2025-AI-on-Exp-OSS-Devs @ 7ff2d76
- `metr_th11/runs.jsonl` — github.com/METR/eval-analysis-public, reports/time-horizon-1-1/data/raw @ 52cb829

## Environment
Python 3.12; `pip install -r requirements.txt` (numpy, scipy, matplotlib; versions pinned).

## Commands (run from the project root)
| Output in paper | Command | Seed |
|---|---|---|
| Earlier figure drafts (superseded by the camera-ready script below) | `python figures/make_figures.py` and `python -c "import sys; sys.path.insert(0,'figures'); import make_figures as m; m.fig_power_column()"` | 20261021 |
| Section 4.1 and supplement "Developer-trial robustness" (−22.1%, BCa interval, p = 0.026) | `python -I pilot/public_analysis.py` → `pilot/public_data/report.md` | 20261022 |
| Section 4.2, Table 3, Table S2, (κ, α) values; inputs to Figs. 4, 6, 7, S1 | `python -I pilot/robustness_analysis.py` → `pilot/public_data/robustness.md` | 20261023 |
| Calibrated power (Section 5, Fig. 8, Table S1) | `python -I figures/power_calibrated.py` → `figures/power_calibrated.json` | 20261122 |
| Camera-ready additions: tasks without SWAA, cross-model trend, failure shares (Section 4.2, Table 3, Fig. 5, Table S3) | `python -I pilot/camera_ready_analysis.py` → `pilot/public_data/camera_ready.json` | 20261210 |
| Main-text Figs. 2–8 and supplementary Figs. S1–S4 (run last; draws from the saved results above; Fig. S2 is a fixed-seed simulation) | `python -I figures/camera_ready_figures.py` → `figures/cr_*.pdf` | 20261211 (Fig. S2), 5 (Fig. S3 bands) |
| Fig. 1 (policy diagram), Fig. 9 (longitudinal design) | TikZ in the LaTeX source | — |

Model-to-run mapping: model aliases are METR's `alias` field; per-task success p_i = mean of
`score_binarized` over that model's runs; human cost h_i = `human_minutes`; tasks weighted equally
unless stated; family weight = 1/sqrt(tasks in family).

## Paper
M. R. Ashiya, S. Malik, A. Yadav, V. Sharma. "Beyond the Benchmark: Measuring Researcher-Time Displacement When AI Tasks Fail." CALE-AI Workshop at AAAI 2027 (non-archival).

## License
Code: MIT (see `LICENSE`). The METR data are not covered and are not included.
