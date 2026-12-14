"""Code vs JSON intervention on xLAM, comparable to notebooks/interventions_xlam.ipynb.

Settings (results in <root>/results/<model-folder>/xlam_<setting>/, same files as the notebook):
- code:              smolagents CodeAgent (agent_mode.make_agent(mode="code"))
- json_smol:         smolagents ToolCallingAgent (mode="json"), for a smolagents-vs-smolagents comparison
- code_coerce_lists: code mode, then coerce_value_lists on the final calls before scoring (as the notebook)

Same as the notebook: tasks, system prompt (the task's system message, added to
smolagents' own prompt), user text, temperature 0.7, max_tokens 1024, score().
Agents get max_steps=3; tools are fake (every call returns "Not Found", like the
xLAM server).

Scoring (smolagents' ToolCallingAgent makes about one tool call per step, so a task
with 2 calls needs 2 steps; the agent may also repeat calls until max steps):
- main score ("reward", "num_correct", "predicted_calls", "num_predicted"): the calls
  of ALL agent steps, de-duplicated (same name + arguments counted once, first
  occurrence order), scored with the notebook's score();
- extra keys "reward_first_step", "num_correct_first_step", "predicted_calls_first_step":
  only the first agent step (the model's first answer);
- extra key "reward_strict": 1.0 only if the de-duplicated calls equal the expected calls
  as a multiset (no missing, no extra wrong calls). strict_score.py computes it post-hoc
  for any setting, including the notebook's.
summarize() prints the main score, then first-step, strict and run_error lines.

Error handling:
- pre-flight: before any setting runs, GET <api-base>/models must work and list --model,
  else the script stops with a clear message and writes nothing;
- model/server errors during a run (connection, timeout, HTTP 4xx/5xx, also wrapped in
  smolagents' AgentGenerationError) stop the script; that rollout is NOT written (like the
  notebook), finished rollouts are kept, so rerunning the same command resumes;
- agent-side failures (another exception from agent.run, or reaching max steps) are written,
  with "run_error": "<ExceptionType: message>" (None for a normal run).

On Colab (vLLM running, Drive mounted):
    !python interventions/run_code_xlam.py                      # all settings, 3 runs
    !python interventions/run_code_xlam.py --settings code --limit 2 --runs 1   # quick test
"""

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from typing import Any, Callable, Dict, List, Optional

import openai

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# smolagents has no type stubs (no py.typed marker).
from smolagents import Model  # type: ignore[import-untyped]  # noqa: E402
from smolagents.memory import ActionStep  # type: ignore[import-untyped]  # noqa: E402
from smolagents.utils import AgentMaxStepsError  # type: ignore[import-untyped]  # noqa: E402

from agent_mode import get_tool_calls, make_agent, make_model  # noqa: E402
from xlam_harness import (  # noqa: E402
    base_system, chat_tools, coerce_value_lists, dedupe_calls, load_tasks, run_setting, score,
    strict_reward, summarize, user_text, validate,
)

SETTINGS = ("code", "json_smol", "code_coerce_lists")
DRIVE_ROOT = "/content/drive/MyDrive/project-b"
TEMPERATURE = 0.7
MAX_TOKENS = 1024   # as the notebook's ask()
MAX_STEPS = 3


# Errors meaning "the model server could not be called" (openai.APIError covers
# connection errors, timeouts and HTTP 4xx/5xx responses).
SERVER_ERRORS = (openai.APIError, ConnectionError, TimeoutError)


class ServerCallError(RuntimeError):
    """The model server could not be called during a run; the rollout must not be written."""


def check_server(api_base: str, model: str, timeout: float = 10.0) -> None:
    """Pre-flight: stop (SystemExit) unless GET <api_base>/models works and lists `model`."""
    url = f"{api_base.rstrip('/')}/models"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            served = [m["id"] for m in json.load(response)["data"]]
    except (urllib.error.URLError, OSError, ValueError, KeyError, TypeError) as e:
        raise SystemExit(f"Pre-flight check failed: cannot get the model list from {url} "
                         f"({type(e).__name__}: {e}). Is the vLLM server running?") from e
    if model not in served:
        raise SystemExit(f"Pre-flight check failed: model {model!r} is not served at {api_base}. "
                         f"Served models: {', '.join(served) or 'none'}")


def _server_error(error: BaseException) -> Optional[BaseException]:
    """The server error in `error` or in what it wraps (__cause__/__context__), else None."""
    seen: List[BaseException] = []
    current: Optional[BaseException] = error
    while current is not None and not any(current is s for s in seen):
        if isinstance(current, SERVER_ERRORS):
            return current
        seen.append(current)
        current = current.__cause__ or current.__context__
    return None


def _short(error: BaseException) -> str:
    """'ExceptionType: first line of the message' (max 200 characters)."""
    lines = str(error).strip().splitlines()
    return f"{type(error).__name__}: {lines[0][:200] if lines else ''}"


def not_found(name: str, arguments: Dict[str, Any]) -> str:
    """Fake environment: every tool returns "Not Found" (like the xLAM server)."""
    return "Not Found"


def _as_notebook_call(call: dict) -> dict:
    """{"name", "arguments"} as the notebook stores it: JSON-safe; arguments None if not a dict (bad JSON)."""
    args = call["arguments"]
    if not isinstance(args, dict):
        return {"name": call["name"], "arguments": None}
    return {"name": call["name"], "arguments": json.loads(json.dumps(args, default=str))}


def run_one(task: dict, setting: str, model: Model, system: str) -> Dict[str, Any]:
    """One rollout; returns the notebook's result dict (see xlam_harness.run_setting)."""
    tools = chat_tools(task)
    mode = "json" if setting == "json_smol" else "code"
    agent = make_agent(mode, model, tools, not_found, system_prompt=system,
                       max_steps=MAX_STEPS, verbosity_level=-1)
    run_error: Optional[str] = None
    try:
        agent.run(user_text(task))
    except Exception as e:
        server_error = _server_error(e)
        if server_error is not None:  # model not called: don't write this rollout
            raise ServerCallError(_short(server_error)) from e
        run_error = _short(e)  # agent-side failure: keep the calls made so far

    steps = [s for s in agent.memory.steps if isinstance(s, ActionStep)]  # one model call each
    if run_error is None and steps and isinstance(steps[-1].error, AgentMaxStepsError):
        run_error = _short(steps[-1].error)
    first_step = steps[0].step_number if steps else None
    agent_calls = get_tool_calls(agent)
    all_calls = dedupe_calls([_as_notebook_call(c) for c in agent_calls])
    first_calls = dedupe_calls([_as_notebook_call(c) for c in agent_calls if c["step"] == first_step])

    exp = task["expected_answers"]
    # coerce first, then de-duplicate again: coercion can make two calls identical
    final_all = dedupe_calls(_coerce(all_calls, setting))
    final_first = dedupe_calls(_coerce(first_calls, setting))
    correct, correct_first = score(final_all, exp), score(final_first, exp)
    usage = [s.token_usage for s in steps if s.token_usage is not None]
    return {"calls": final_all, "reward": 1.0 if correct == len(exp) else 0.0, "num_expected": len(exp),
            "num_correct": correct, "retries": 0, "model_calls": max(len(steps), 1), "errs": [],
            "in_tok": sum(u.input_tokens for u in usage), "out_tok": sum(u.output_tokens for u in usage),
            "final_valid": len(validate(all_calls, tools)) == 0 and bool(all_calls),
            "extra_rollout_keys": {
                "reward_first_step": 1.0 if correct_first == len(exp) else 0.0,
                "num_correct_first_step": correct_first,
                "predicted_calls_first_step": final_first,
                "reward_strict": strict_reward(final_all, exp),
                "run_error": run_error,
            }}


def _coerce(calls: List[dict], setting: str) -> List[dict]:
    """code_coerce_lists: coerce_value_lists on every argument, as the notebook's "coerce_lists"."""
    if setting != "code_coerce_lists":
        return calls
    return [{"name": c["name"], "arguments": {k: coerce_value_lists(v) for k, v in c["arguments"].items()}}
            if c["arguments"] is not None else c for c in calls]


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Command-line options."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    p.add_argument("--model-folder", default="qwen3-4b")
    p.add_argument("--settings", nargs="+", choices=SETTINGS, default=list(SETTINGS))
    p.add_argument("--limit", type=int, default=None, help="only the first N tasks")
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--root", default=DRIVE_ROOT, help="project-b folder (tasks file and results/)")
    p.add_argument("--tasks", default=None, help="tasks file (default: <root>/xlam_30.jsonl)")
    p.add_argument("--api-base", default="http://localhost:8000/v1")
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None, model_factory: Optional[Callable[[], Model]] = None) -> None:
    """Run the chosen settings, then print success rate and pass^k for each.

    Without model_factory (real runs) the server is checked first (check_server).
    """
    args = parse_args(argv)
    if model_factory is None:
        check_server(args.api_base, args.model)
    tasks = load_tasks(args.tasks or f"{args.root}/xlam_30.jsonl")
    system = base_system(tasks)
    if args.limit is not None:
        tasks = tasks[:args.limit]
    if model_factory is None:
        def model_factory() -> Model:
            return make_model(model_id=args.model, api_base=args.api_base,
                              temperature=TEMPERATURE, max_tokens=MAX_TOKENS)

    for setting in args.settings:
        def one(task: dict, setting: str = setting) -> Dict[str, Any]:
            return run_one(task, setting, model_factory(), system)
        try:
            run_setting(setting, tasks, one, args.root, args.model_folder, args.runs, args.workers)
        except ServerCallError as e:
            raise SystemExit(f"Stopped in setting {setting!r}: model server error ({e}). The failed "
                             "rollout was not written; finished ones are saved, so rerun the same "
                             "command to resume.") from e
    print()
    for setting in args.settings:
        summarize(setting, args.root, args.model_folder, args.runs)


if __name__ == "__main__":
    main()
