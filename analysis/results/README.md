# Results

Final tables, failure labels and charts used in the report. The raw logs are in `../../rollouts/`. The code that makes these files is in `../` (see `../README.md`).

| File | What it is |
| --- | --- |
| `results_summary_xlam_all_models.csv` | xLAM success rate, 95% interval, change vs no fix, first-step, strict and pass^3 for every model and setting |
| `fig_success_all_models_xlam.png` | Chart of the table above |
| `taxonomy_counts_xlam_<model>.csv` | Failed xLAM runs per failure label and setting (one file per model) |
| `fig_failure_types_xlam_<model>.png` | Chart of those counts |
| `failures_xlam_<model>.csv` | Every failed xLAM run with its label (one file per model) |
| `fig_success_rate_xlam_<model>.png` | xLAM success rates per setting for one model |
| `failures_tau2.csv` | Failed tau2 runs with labels, Qwen3-4B (no fix and built-in retry) |
| `failures_tau2_phi4mini.csv`, `failures_tau2_granite4micro.csv` | Same for Phi-4-mini and Granite 4.0 Micro |
| `taxonomy_counts_tau2.csv`, `taxonomy_counts_tau2_all_models.csv` | tau2 failure label counts (Qwen only, all three models) |
| `fig_success_rate_tau2.png`, `fig_success_rate_tau2_all_models.png` | tau2 success rates |
| `fig_failure_types_tau2.png`, `fig_failure_types_tau2_all_models.png` | tau2 failure types |
| `handcheck_xlam_filled.csv` | Hand check of the 30 failed Qwen3-4B xLAM runs (all 30 labels correct) |
| `handcheck_tau2_filled.csv` | Check of the 25 failed Qwen3-4B tau2 baseline runs (AI-assisted, reviewed by a team member; not fully independent) |
| `distractors_summary.csv` | Stretch goal: xLAM with 10 distractor tools (success and pass^3, distractor calls) |

Notes: xLAM labels come from the own harness runs. tau2 labels for Phi-4-mini and Granite 4.0 Micro are automatic only and were not hand-checked.
