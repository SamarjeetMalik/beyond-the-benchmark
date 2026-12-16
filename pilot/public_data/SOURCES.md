# Public data used for the pilot's secondary analysis

Downloaded 22 Oct 2026. Neither repository declares a license: analyse and cite, do not redistribute.

| Folder | Source | Commit | File |
|---|---|---|---|
| metr_dev_rct/ | https://github.com/METR/Measuring-Early-2025-AI-on-Exp-OSS-Devs | 7ff2d7670235f531dff77eff58355bd77392f396 | data_complete.csv (246 issues, 16 developers) |
| metr_th11/ | https://github.com/METR/eval-analysis-public (reports/time-horizon-1-1/data/raw) | 52cb829c7a2efb2d659285c4b1768d191d97f8d2 | runs.jsonl (24,008 runs, 228 tasks, 20 models + human baselines) |

Checksums in SHA256SUMS. Analysis: `.venv/bin/python -I pilot/public_analysis.py` from the project root;
output in report.md, summary.json and figures/fig8_metr_th11.pdf.

Cite: Becker, Rush, Barnes & Rein (2025), arXiv:2507.09089; Kwa et al. (2025), NeurIPS; METR,
"Time Horizon 1.1" (29 Jan 2026), https://metr.org/blog/2026-01-29-time-horizon-1-1/.
