# Log format

Every run of every setting is saved as one line of JSON in a `rollouts.jsonl` file.
Folder layout in Drive: `results/<model>/<environment>_<setting>/rollouts.jsonl`
(for example `results/phi4-mini/xlam_textparse/rollouts.jsonl`).
Most xLAM folders also hold a `rollouts_meta.jsonl` with one line per run.

Models: `qwen3-4b`, `phi4-mini`, `granite-4-micro`.
Environments: `xlam` (30 tool-calling tasks, 3 runs each) and `tau2` (12 multi-turn tasks, 3 runs each, all three models; Qwen3-4B also has one intervention run).

## Fields every run has

| Field | Meaning |
| --- | --- |
| `_ng_task_index` | Number of the task (0 to 29 for xLAM, 0 to 11 for tau2). |
| `_ng_rollout_index` | Number of the run for that task (0, 1 or 2). |
| `reward` | 1.0 if the run succeeded, otherwise 0.0. This is the main result. |

## xLAM: `rollouts.jsonl`

| Field | Meaning |
| --- | --- |
| `predicted_calls` | The calls the model made, as a list of `{"name": ..., "arguments": {...}}`. Empty if the model made no call. |
| `num_expected` | How many calls the task expects. |
| `num_predicted` | How many calls the model made. |
| `num_correct` | How many expected calls were matched by name and exact arguments. |
| `input_tokens`, `output_tokens` | Token counts for the run. |

Extra fields in the agent settings (`code`, `json_smol`, `code_coerce_lists`), where the model may try several times:

| Field | Meaning |
| --- | --- |
| `reward_first_step` | Reward using only the first attempt. This is the fair comparison with the plain settings. |
| `predicted_calls_first_step`, `num_correct_first_step` | Calls and matches from the first attempt only. |
| `reward_strict` | Reward when the de-duplicated calls must equal the expected calls exactly. |
| `run_error` | Error name if the run failed to finish, for example `AgentMaxStepsError` (the agent hit the step limit). Otherwise `null`. |

## xLAM: `rollouts_meta.jsonl`

| Field | Meaning |
| --- | --- |
| `model`, `env`, `intervention` | Which model, environment and setting produced the run (for example `qwen3-4b`, `xlam`, `own`). |
| `date` | Date of the run. |
| `num_retries` | How many retries the validation fix used. |
| `extra_model_calls` | Extra model calls caused by the fix. |
| `final_valid` | Whether the final call passed the format check. |
| `validation_errors` | The format errors that were found, if any. |

The task file `xlam_30.jsonl` has, for each task, an `id`, the prompt and tools (`responses_create_params`) and the expected calls (`expected_answers`).

## tau2: `rollouts.jsonl`

| Field | Meaning |
| --- | --- |
| `config.domain` | `airline` or `retail`. |
| `task` | The task: description, user scenario and `evaluation_criteria` (the gold actions that the final database must reflect). |
| `result.messages` | The whole conversation between the simulated user and the agent, including tool calls and tool results. |
| `result.agent_messages` | The agent's side of the conversation. |
| `result.reward_info` | How the reward was computed. `db_check` says whether the final database matches the gold database. |
| `result.termination_reason` | Why the chat ended (here always `user_stop`, meaning the user ended it). |
| `duration` | Run time in seconds. |
| `num_steps`, `agent_steps` | Number of steps in total and by the agent. |
| `mean_prompt_tokens`, `mean_completion_tokens` | Average tokens per model call. |

## Files made by the analysis scripts

| File | Columns |
| --- | --- |
| `failures_xlam_<tag>.csv` | `setting, task, run, request, expected, predicted, auto_labels, auto_primary, human_label, notes` |
| `failures_tau2.csv` (also `failures_tau2_phi4mini.csv`, `failures_tau2_granite4micro.csv`) | `setting, domain, task, run, gold_actions, agent_calls, user_last_signal, agent_steps, last_user_message, last_agent_message, auto_labels, auto_primary, human_label, notes` |
| `taxonomy_counts_*.csv` | One row per setting, one column per label, plus the number of failed runs. |
| `results_summary_xlam_all_models.csv` | `model, setting, success_rate, ci_low, ci_high, diff_vs_no_fix, diff_ci_low, diff_ci_high, first_step_success, strict_success, pass_3, runs_hit_max_steps` |

`auto_labels` lists every label that applies, `auto_primary` is the first one in the priority order, and `human_label` and `notes` are filled in by hand during the hand-check.

## What is not logged

- The time one xLAM run took (only tau2 logs `duration`).
- Whether the text-parse fix was used in a given run (we only have the totals from Person B).
