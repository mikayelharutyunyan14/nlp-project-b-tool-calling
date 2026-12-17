# Analysis

This folder turns the logged runs into the numbers, charts and failure labels used in the report.
The raw logs of every run are in `rollouts/` (also in the shared Google Drive, `project-b/results`). The final tables, charts and failure lists are in `analysis/results/` (see its README).

## What is here

| File or folder | What it is |
| --- | --- |
| `failure_taxonomy_xlam.py` | Labels every failed xLAM run, counts the labels, and draws the success-rate and failure-type charts. Works for any of the three models. |
| `summarize_xlam.py` | Builds the all-models summary table (success rate, intervals, change vs no fix, first-step and strict scores, pass^3) and the all-models chart. |
| `failure_taxonomy_tau2.py` | Same idea for tau2 (multi-turn airline and retail tasks, all three models). |
| `results/` | Final charts, summary tables and the filled hand-check sheets. |
| `LOG_FORMAT.md` | What each field in the run logs means. |

## What you need

- The task file `xlam_30.jsonl` (30 xLAM tasks, in the Drive root of `project-b`).
- The run logs: one `rollouts.jsonl` per setting, in `results/<model>/xlam_<setting>/` in Drive.
- Python 3 with `matplotlib` and `numpy` (both are already in Colab).

## How to run

xLAM, one model at a time (here Phi-4-mini). Each `--run` is `"Label=path"`:

```
python failure_taxonomy_xlam.py --tasks xlam_30.jsonl --out out_phi --title "Phi-4-mini" --tag phi4mini \
  --run "No fix=results/phi4-mini/xlam_own/rollouts.jsonl" \
  --run "Text parse (fallback)=results/phi4-mini/xlam_textparse/rollouts.jsonl" \
  --run "Few-shot=results/phi4-mini/xlam_fewshot/rollouts.jsonl" \
  --run "Validation + retry=results/phi4-mini/xlam_retry/rollouts.jsonl" \
  --run "Coercion=results/phi4-mini/xlam_coerce/rollouts.jsonl"
```

The setting folders are: `own` (no fix), `fewshot`, `retry`, `coerce`, `coerce_lists`, `textparse`, `code`, `json_smol`, `code_coerce_lists`.
Use `--tag` so each model gets its own file names. An optional `--reference "Label=path"` draws a grey comparison run (we used it for the Qwen Gym baseline).

All models together (summary table and chart):

```
python summarize_xlam.py --results results --out out_all
```

It expects `results/<model>/xlam_<setting>/rollouts.jsonl` for `qwen3-4b`, `phi4-mini` and `granite-4-micro`.

tau2:

```
python failure_taxonomy_tau2.py --out out_tau2 --title "Qwen3-4B" \
  --run "No fix=results/qwen3-4b/tau2_baseline/rollouts.jsonl" \
  --run "Validation + retry (built-in)=results/qwen3-4b/tau2_retry/rollouts.jsonl"
```
The script writes fixed file names, so use a different `--out` folder for each model (we ran Phi-4-mini and Granite 4.0 Micro the same way, with `--run "No fix=results/phi4-mini/tau2_baseline/rollouts.jsonl"` and `--title "Phi-4-mini"`, and likewise for Granite). We renamed their files with `_phi4mini` and `_granite4micro`.

The all-models tau2 chart and counts (`*_tau2_all_models.*`) come from one run with four `--run` entries: Qwen3-4B, Qwen3-4B + built-in retry, Phi-4-mini and Granite 4.0 Micro.
The tau2 retry run uses tau2's own built-in retry for malformed tool calls (up to 2 retries). It is not the same as the Pydantic retry used on xLAM.

## What comes out

- `failures_xlam_<tag>.csv`: every failed run with its expected calls, predicted calls and labels.
- `handcheck_xlam_<tag>.csv`: a random sample of failures to label by hand.
- `taxonomy_counts_xlam_<tag>.csv`: how many failed runs have each label, per setting.
- `fig_success_rate_xlam_<tag>.png` and `fig_failure_types_xlam_<tag>.png`: the charts.
- The tau2 script writes the same kinds of files with `_tau2` in the name.

## How the numbers are defined

- **Success rate:** share of runs with reward 1. xLAM has 90 runs per setting (30 tasks x 3 runs). tau2 has 36.
- **Confidence interval:** 95% bootstrap over tasks (we resample tasks, not single runs). The change versus "no fix" uses the same tasks in both settings.
- **pass^3:** share of tasks where all 3 runs succeed.
- **Main (lenient) score:** every expected call must appear with the right name and exact arguments. Extra calls are not punished. **Strict score:** the de-duplicated calls must equal the expected calls exactly.
- **Failure labels (xLAM):** the first one that applies, in this order: `no_tool_call`, `wrong_tool`, `missing_call`, `extra_call`, `over_coercion`, `wrong_value`, `missing_argument`, `extra_argument`, `type_mismatch`, `unexplained`. The tau2 labels are listed at the top of `failure_taxonomy_tau2.py`.

## Hand-checks

- xLAM: 30 failed Qwen3-4B runs, labelled by hand; all 30 matched the rules (`results/handcheck_xlam_filled.csv`).
- tau2: all 25 failed baseline runs, labelled with an AI assistant and checked row by row by a team member, so this check is not independent (`results/handcheck_tau2_filled.csv`).

## Known limits

- tau2 uses only 12 tasks (3 runs each), and only the Qwen3-4B no-fix failures were checked by hand. The Phi-4-mini and Granite 4.0 Micro tau2 labels are automatic and unchecked. Only Qwen3-4B has an intervention run (the built-in retry) on tau2.
- The xLAM hand-check never covered the labels `no_tool_call`, `wrong_tool`, `missing_call` and `missing_argument`.
