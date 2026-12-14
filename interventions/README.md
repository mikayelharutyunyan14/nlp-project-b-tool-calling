# interventions/

Three interventions for tool-calling reliability. Standalone: no dependency on the runner or log format.
Tool definitions can be OpenAI/JSON-schema or flat xLAM format (auto-detected).

| File | Intervention |
|---|---|
| `retry.py` | **Validation + retry**: checks each tool call with a Pydantic model built from the tool schema (`bad_json`, `unknown_tool`, `missing_argument`, `extra_argument`, `wrong_type`, `invalid_enum`), sends a short error back, max 2 retries. |
| `few_shot.py` | **Few-shot**: 3 short examples with made-up tools (not from xLAM/tau2), as JSON calls or Python calls. |
| `agent_mode.py` | **Code vs JSON**: smolagents `CodeAgent` or `ToolCallingAgent`, built from tool definitions; combines all three interventions. |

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
