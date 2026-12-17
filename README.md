# Project B: Tool-Calling Reliability of Open Models

NLP final project, Group 5 (American University of Armenia).
Team: Arno Barzegarnazari, Mikayel Harutyunyan, Razmik Avagyan.
Code: https://github.com/mikayelharutyunyan14/nlp-project-b-tool-calling

## What this project does

We test how reliably three small open models call tools: Qwen3-4B-Instruct-2507, Phi-4-mini and IBM Granite 4.0 Micro. They run on a free Colab T4 GPU through vLLM. We use two environments in NeMo Gym: **xLAM** (single-turn function calling, 30 tasks) and **tau2** (multi-turn customer service, 12 airline and retail tasks). Every task runs 3 times. We report success rate, pass^3 and 95% bootstrap intervals, label every failed run (failure taxonomy), and test eight fixes on xLAM. As a stretch goal we also tested 10 distractor tools per xLAM task.

## Key results

| | Qwen3-4B | Phi-4-mini | Granite 4.0 Micro |
| --- | --- | --- | --- |
| xLAM, no fix (NeMo Gym) | 76.7% | 40.0% | 74.4% |
| tau2, no fix | 30.6% | 16.7% | 30.6% |
| Main xLAM failure | right value, wrong type | no parsable tool call | right value, wrong type |

- Models fail in different ways, so the best fix depends on the model: text parsing helps Phi (+17 points), converting list arguments helps Qwen and Granite (exploratory), few-shot examples and retry help no model.
- 10 distractor tools did not make any model call a wrong tool (0 distractor calls in 270 runs).

## What is where

| Folder | Contents |
| --- | --- |
| `report/` | Technical report (PDF, ACL format) |
| `presentation/` | Final presentation (PowerPoint) |
| `notebooks/` | Colab notebooks: `01_vllm_server.ipynb` (serving and all baselines), `interventions_xlam.ipynb` (xLAM interventions) |
| `interventions/` | Intervention code and tests: retry, few-shot, text parse, code agent, distractors, xLAM runner |
| `analysis/` | Failure taxonomy and summary scripts; final tables and charts in `analysis/results/` |
| `data/` | Fixed task files (seed 42): `xlam_30.jsonl`, `tau2_12.jsonl`, `xlam_30_distractors.jsonl` |
| `rollouts/` | Raw logs of every run: `rollouts/<model>/<environment>_<setting>/` |
| `requirements-colab.txt` | Package versions for the xLAM intervention runs |

## Setup

Everything runs on a free Google Colab T4 GPU. Model weights are not in the repo. The task files are in `data/` and the rollouts are in `rollouts/` (copies also live in our shared Drive folder `project-b`).

**Before you start**
- Colab: Runtime > Change runtime type > T4 GPU.
- Colab Secrets (key icon on the left): `HF_TOKEN` (Hugging Face, needed for the xLAM dataset) and `GEMINI_API_KEY` (free Gemini API, used for the tau2 customer). Keys are never written in the code.
- A folder `project-b` in your My Drive. Copy the files from `data/` into it, so that `xlam_30.jsonl` and `tau2_12.jsonl` (seed 42) are there. The notebooks write results to `project-b/results/<model>/<env>_<setting>/`; the same files are in `rollouts/` in this repo.

**Versions:** vLLM 0.35.0, NeMo Gym 0.7.0 (in its own Python 3.13 environment, made by the notebook), Gemma 4 31B (`gemma-4-31b-it`) as the tau2 customer. Package versions for the xLAM interventions are in `requirements-colab.txt`.

**Baselines (`notebooks/01_vllm_server.ipynb`)**, cell numbers counted from the top:

| What | Cells |
| --- | --- |
| Install vLLM, start Qwen3-4B, test a tool call | 2–6 |
| Install NeMo Gym, start the xLAM servers | 7–9 (10–12 are a 5-task test) |
| Build the xLAM data and the 30-task subset | 13–17 |
| Qwen3-4B xLAM baseline and its scores | 18–21 |
| Prepare tau2 and the 12-task subset | 22–25 (26–28 test the Gemini models) |
| Start the Gemma customer proxy and the tau2 servers | 29–36 |
| Qwen3-4B tau2 baseline, and with built-in retry | 37–40 |
| Phi-4-mini and Granite 4.0 Micro tau2 baselines and scores | 41–44 |
| Check that every tau2 run has 36 rollouts and no duplicates | 45 |
| Phi-4-mini and Granite 4.0 Micro xLAM baselines and scores | 46–47 |

Run cells 2, 3, 7 and 16 again after a restart. Every run cell skips itself if its results are already in Drive and resumes a run that was cut off. tau2 is slow (about 1.5 hours per model) because the free Gemini tier allows only about 3 customer replies a minute.

**Interventions:** `notebooks/interventions_xlam.ipynb` and `interventions/README.md`.

**Analysis (failure taxonomy, charts, summary tables):** `analysis/README.md`.

## Results

- Report: `report/Project_B_Report_Group5.pdf`
- Presentation: `presentation/Project_B_Presentation_Group5.pptx`
- Raw logs of every run: `rollouts/` (see `analysis/LOG_FORMAT.md` for the file format)
- Summary tables, failure labels and charts: `analysis/results/` (see its README)
- Stretch goal (distractor tools): code in `interventions/make_distractors.py`, logs in `rollouts/<model>/xlam_distractors/`, summary in `analysis/results/distractors_summary.csv`
