# Project B: Tool-Calling Reliability of Open Models

NLP Final Project.

## Repository layout
notebooks/               Colab notebooks: 01_vllm_server.ipynb (model serving and all baselines), interventions_xlam.ipynb (xLAM interventions)
interventions/           intervention code and tests: retry, few-shot, text-parse, code agent, xLAM runner
analysis/                failure taxonomy and summary scripts; final charts and tables in analysis/results/
requirements-colab.txt   package versions for the xLAM intervention runs

## Setup

Everything runs on a free Google Colab T4 GPU. Model weights, logs and rollouts are not in the repo; the rollouts are in our shared Drive folder `project-b`.

**Before you start**
- Colab: Runtime > Change runtime type > T4 GPU.
- Colab Secrets (key icon on the left): `HF_TOKEN` (Hugging Face, needed for the xLAM dataset) and `GEMINI_API_KEY` (free Gemini API, used for the tau2 customer). Keys are never written in the code.
- A shortcut to the `project-b` folder in your My Drive. It holds the fixed task files `xlam_30.jsonl` and `tau2_12.jsonl` (seed 42) and all results under `results/<model>/<env>_<setting>/`.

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
Raw logs are kept in the shared Google Drive; summary tables and plots are in the submission zip.
