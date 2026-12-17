# interventions/

Interventions for tool-calling reliability. Standalone: no dependency on the runner or log format.
Tool definitions can be OpenAI/JSON-schema or flat xLAM format (auto-detected).

| File | Intervention |
|---|---|
| `retry.py` | **Validation + retry**: checks each tool call with a Pydantic model built from the tool schema (`bad_json`, `unknown_tool`, `missing_argument`, `extra_argument`, `wrong_type`, `invalid_enum`), sends a short error back, max 2 retries. |
| `few_shot.py` | **Few-shot**: 3 short examples with made-up tools (not from xLAM/tau2), as JSON calls or Python calls. |
| `agent_mode.py` | **Code vs JSON**: smolagents `CodeAgent` or `ToolCallingAgent`, built from tool definitions; combines all three interventions. |
| `text_parse.py` | **Text-parse fallback**: when the API returns no tool call, reads JSON calls the model wrote in its text (plain list, ```json block, misspelled tags like `functs[...]`). Setting `textparse` = `own` + this fallback. |
| `make_distractors.py` | **Distractor tools** (stretch goal): adds k extra tools to each xLAM task, sampled with a fixed seed from the other tasks' tools (no duplicate names, list shuffled, expected answers unchanged). |

## Turning them on

Runner uses smolagents:

```python
from agent_mode import make_agent, make_model, get_tool_calls, get_retry_stats

agent = make_agent(mode="json",          # or "code"
                   model=make_model(),   # vLLM at http://localhost:8000/v1
                   tool_defs=tools,      # list of tool definitions
                   executor=run_tool,    # run_tool(name, arguments) -> result (e.g. NeMo Gym)
                   few_shot=True, retry=True)
answer = agent.run(task)
```

Runner calls the model directly: `retry.call_with_retry(call_model, tools)`, where
`call_model(feedback)` returns the model's tool call(s); the result has `.to_dict()` for logging.
`few_shot.add_few_shot(system_prompt, style="json")` adds the examples to any system prompt.

## Reading results (after `agent.run`)

- `get_tool_calls(agent)` -> `[{"step", "name", "arguments"}]` (real tool names, no `final_answer`).
- `get_retry_stats(agent)` -> `{"retries", "gave_up", "error_types", "errors": [...]}`.

## Tests and demo

```bash
./venv/bin/python -m unittest discover -s interventions -p "test_*.py"   # no GPU needed
```

On Colab, with the vLLM server running (`notebooks/01_vllm_server.ipynb`):

```bash
!python interventions/demo_colab.py [--few-shot] [--retry] [--verbose]
```

## Code vs JSON on xLAM (comparable to `notebooks/interventions_xlam.ipynb`)

`xlam_harness.py` has the notebook's task loading, `score()`, `validate()`, coercion and output writing
(copied exactly). `run_code_xlam.py` adds three settings: `code`, `json_smol`, `code_coerce_lists`.
On Colab: start vLLM and mount Drive as in the notebook (steps 1-3), clone this repo, then:

```bash
!python interventions/run_code_xlam.py --settings code --limit 2 --runs 1   # quick test
!python interventions/run_code_xlam.py                  # all 3 settings, 3 runs, resumable
!python interventions/check_consistency.py              # identical calls across rollouts, per setting
```

Results go to `project-b/results/<model-folder>/xlam_<setting>/` (same files and keys as the notebook).
**Main score = all agent steps, de-duplicated** (`reward`, `num_correct`, `predicted_calls`):
smolagents' ToolCallingAgent makes about one call per step, so a 2-call task needs 2 steps (it may then
repeat calls until max steps; repeats count once). Extra keys: `reward_first_step` (only the first
answer, like the notebook's single attempt), `reward_strict` (exact multiset match: nothing missing,
no extra wrong call), `run_error`. `summarize()` prints all of them.
`!python interventions/strict_score.py` computes lenient and strict success and pass^k for *every*
setting, including the notebook's own ones (from `predicted_calls` and `xlam_30.jsonl`).
Other difference: the task's system message is added to smolagents' own system prompt.
Errors: the script first checks that `<api-base>/models` serves `--model` (else it stops, writing
nothing). A model/server error during a run stops it without writing that rollout (rerun to resume);
agent-side failures (e.g. max steps) are written with `run_error`, counted by `summarize()`.

## Text-parse fallback (setting `textparse`)

Same as the notebook's `own` setting, plus `text_parse.with_text_parse`: when vLLM's parser finds no
tool call, the calls written as JSON in the message text are used (nothing is retried or changed).
In the notebook, after its code cell (steps 1-4):

```python
import sys; sys.path.insert(0, "/content/repo/interventions")
from text_parse import with_text_parse
_orig_ask = ask
ask = with_text_parse(_orig_ask)
run_setting("textparse"); summarize("textparse")
ask = _orig_ask
```

## Distractor tools (setting `distractors`)

Tests whether a longer tool list makes tool selection harder. Build the task file once:

```bash
!python interventions/make_distractors.py /content/drive/MyDrive/project-b/xlam_30.jsonl \
    /content/drive/MyDrive/project-b/xlam_30_distractors.jsonl --k 10 --seed 0
```

Each task then offers 11-17 tools instead of 1-7. In the notebook (steps 1-4), load this file instead of
`xlam_30.jsonl` and run `run_setting("distractors"); summarize("distractors")`. Results go to
`project-b/results/<model-folder>/xlam_distractors/` (copies are in `rollouts/<model-folder>/xlam_distractors/` in this repo; summary in `analysis/results/distractors_summary.csv`). A call to a tool that is not in the task's
original tool list counts as a distractor call. Tests: `test_make_distractors.py`.

## Known limitations

- **JSON baseline already validates.** smolagents' `ToolCallingAgent` rejects unknown tools, missing/extra
  arguments and wrong types itself and shows the model an error, also with `retry=False`. Only with
  `retry=True` are these caught by our check first and counted in `get_retry_stats`.
- **Retries are counted per tool name**, not per call: a valid call to the same tool resets the count,
  so with parallel calls to one tool an invalid call can get more than 2 retries.
- **`unknown_tool` is not counted in code mode**: calling a non-existent function fails inside
  smolagents' Python interpreter before it reaches our tools.
- **JSON vs code logging differ**: in JSON mode `get_tool_calls` lists the calls the model *requested*
  (from memory); in code mode it lists the calls the code *made* (recorded by the tools). A call after
  a line that crashed is never made, so it is not listed.
- After 2 retries an invalid call is let through as without the intervention (`gave_up`): executed in
  JSON mode or for schema errors, a Python `TypeError` for bad positional/keyword arguments in code mode.
