"""Intervention 3: code actions (CodeAgent) vs JSON actions (ToolCallingAgent).

When to use which:
- runner uses smolagents -> make_agent(mode=..., few_shot=..., retry=...) from this module;
- runner calls the model directly -> retry.call_with_retry (no agent needed).

Standalone: no dependency on the runner or the log format.
Needs the interventions/ folder on sys.path (imports retry.py and few_shot.py).

Tools are built from tool definitions (OpenAI/JSON-schema or flat xLAM format).
Each tool only forwards the call to executor(name, arguments), so the
environment (e.g. NeMo Gym) can run the real tool.

Interventions: few_shot=True (JSON or code-style examples, per mode) and
retry=True: each call is validated with retry.validate_tool_call first; an
invalid call is not executed and the model gets the error (JSON mode: as the
tool result; code mode: as an exception that stops the code block), max 2
retries.

Note: in code mode an unknown tool name fails inside smolagents' Python
interpreter (InterpreterError "Forbidden function evaluation", like a
NameError) before it reaches our tools, so unknown_tool is only counted in
JSON mode.
"""

import json
import keyword
import re
import threading
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

# smolagents has no type stubs (no py.typed marker).
from smolagents import CodeAgent, Model, OpenAIServerModel, Tool, ToolCallingAgent  # type: ignore[import-untyped]
from smolagents.agents import MultiStepAgent  # type: ignore[import-untyped]
from smolagents.memory import ActionStep, FinalAnswerStep  # type: ignore[import-untyped]
from smolagents.tools import AUTHORIZED_TYPES  # type: ignore[import-untyped]

from few_shot import add_few_shot
from retry import (
    EXTRA_ARGUMENT, WRONG_TYPE, error_feedback, tool_params, tool_spec, validate_tool_call,
)

Executor = Callable[[str, Dict[str, Any]], Any]

MODES = ("json", "code")


# ---------------------------------------------------------------- call recording

class CallRecorder:
    """Records tool calls and retry errors, grouped by agent step.

    Also keeps the retry state: consecutive invalid calls per tool name.
    """

    def __init__(self, max_retries: int = 2) -> None:
        self.max_retries = max_retries
        self.pending: List[dict] = []
        self.by_step: Dict[int, List[dict]] = {}
        self.pending_errors: List[dict] = []
        self.errors_by_step: Dict[int, List[dict]] = {}
        # Retries are counted per tool NAME, not per individual call: there is
        # no id linking a retry to the call it fixes. A valid call to the same
        # tool resets the count, so with parallel calls to one tool an invalid
        # call can get more than max_retries retries.
        self.failures: Dict[str, int] = {}  # tool name -> invalid calls in a row
        self._lock = threading.Lock()  # JSON mode runs parallel calls in threads

    def check(self, call_name: str, arguments: Any, check_defs: List[dict],
              record_name: Optional[str] = None) -> Optional[str]:
        """Validate one call; return feedback text if the model should retry, else None.

        check_defs use the names the model sees. After max_retries invalid
        calls in a row for this tool, the next invalid call returns None
        (gave_up), so it is executed as without the intervention.
        """
        ok, error_type, message = validate_tool_call({"name": call_name, "arguments": arguments}, check_defs)
        return self.handle(record_name or call_name, ok, error_type or "", message or "")

    def handle(self, name: str, ok: bool, error_type: str = "", message: str = "") -> Optional[str]:
        """Apply the retry counting to one checked call.

        Returns feedback text if the model should retry, None if the call is
        valid or the retries are used up (gave_up).
        """
        with self._lock:
            if ok:
                self.failures[name] = 0
                return None
            gave_up = self.failures.get(name, 0) >= self.max_retries
            self.record_error(name, error_type, message, gave_up)
            self.failures[name] = 0 if gave_up else self.failures.get(name, 0) + 1
        return None if gave_up else error_feedback([(False, error_type, message)])

    def record(self, name: str, arguments: Dict[str, Any]) -> None:
        """Remember one call the tool received (until the step ends)."""
        self.pending.append({"name": name, "arguments": arguments})

    def record_error(self, name: str, error_type: str, message: str, gave_up: bool) -> None:
        """Remember one invalid call found by the retry check."""
        self.pending_errors.append({"name": name, "error_type": error_type,
                                    "message": message, "gave_up": gave_up})

    def end_step(self, memory_step: ActionStep) -> None:
        """Step callback: move pending calls and errors to the finished step."""
        self.by_step[memory_step.step_number] = self.pending
        self.errors_by_step[memory_step.step_number] = self.pending_errors
        self.pending, self.pending_errors = [], []

    def end_run(self, _memory_step: FinalAnswerStep) -> None:
        """Final-answer callback: reset the retry counters for the next run."""
        self.failures = {}


# ---------------------------------------------------------------- tools

def _safe_name(name: str) -> str:
    """Make a valid Python identifier from a tool name (smolagents requires one)."""
    safe = re.sub(r"\W", "_", name)
    if not safe or safe[0].isdigit():
        safe = "t_" + safe
    if keyword.iskeyword(safe):
        safe += "_"
    return safe


def _input_spec(prop: dict, optional: bool) -> dict:
    """Convert a normalized JSON-schema property to a smolagents input spec."""
    t = prop.get("type")
    nullable = optional
    if isinstance(t, list):
        nullable = nullable or "null" in t
        types = [x for x in t if x in AUTHORIZED_TYPES and x != "null"]
        typ: Any = types[0] if len(types) == 1 else (types or "any")
    else:
        typ = t if t in AUTHORIZED_TYPES else "any"
    description = prop.get("description", "")
    if "enum" in prop:
        description += " Allowed values: " + ", ".join(str(v) for v in prop["enum"]) + "."
    spec: Dict[str, Any] = {"type": typ, "description": description.strip()}
    for key in ("enum", "items"):
        if key in prop:
            spec[key] = prop[key]
    if nullable:
        spec["nullable"] = True
    return spec


class InvalidToolCallError(ValueError):
    """Raised by EnvTool (retry on) for an invalid call; the message is the feedback text."""


class EnvTool(Tool):
    """A smolagents tool that forwards every call to an executor."""

    skip_forward_signature_validation = True  # forward takes **kwargs

    def __init__(self, tool_def: dict, executor: Executor, recorder: Optional[CallRecorder] = None,
                 retry: bool = False):
        spec = tool_spec(tool_def)
        props, required = tool_params(tool_def)
        self.env_name: str = spec["name"]
        self.name = _safe_name(self.env_name)
        self.description = spec.get("description") or self.env_name
        self.inputs = {arg: _input_spec(p, arg not in required) for arg, p in props.items()}
        self.output_type = "any"
        self.check_def = {**spec, "name": self.name}  # for validation, with the name the model sees
        self.executor = executor
        self.recorder = recorder if recorder is not None else CallRecorder()
        self.retry = retry
        super().__init__()

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        """Call executor(env_name, arguments); positional args are mapped to input names.

        With retry (used in code mode): an invalid call is not executed;
        InvalidToolCallError with the feedback text is raised instead, so the
        code block stops and the model sees the error as a failed step.
        Too many positional args or an argument given twice: like Python,
        TypeError without retry (or after the retries are used up).
        """
        arguments = dict(zip(self.inputs, args))
        signature_error = self._signature_error(args, kwargs)
        arguments.update(kwargs)
        self.recorder.record(self.env_name, arguments)
        if self.retry:
            if signature_error is not None:
                feedback = self.recorder.handle(self.env_name, False, *signature_error)
            else:
                feedback = self.recorder.check(self.name, arguments, [self.check_def], self.env_name)
            if feedback is not None:
                raise InvalidToolCallError(feedback)
        if signature_error is not None:  # no retry, or retries used up: like Python
            raise TypeError(signature_error[1])
        return self.executor(self.env_name, arguments)

    def _signature_error(self, args: tuple, kwargs: Dict[str, Any]) -> Optional[Tuple[str, str]]:
        """(error_type, message) if the positional/keyword args don't fit the inputs, else None."""
        names = list(self.inputs)
        if len(args) > len(names):
            return EXTRA_ARGUMENT, (
                f"Tool '{self.name}' got {len(args)} positional arguments but takes at most "
                f"{len(names)} ({', '.join(names) or 'no arguments'})."
            )
        duplicates = [n for n in names[:len(args)] if n in kwargs]
        if duplicates:
            return WRONG_TYPE, " ".join(
                f"Tool '{self.name}' got multiple values for argument '{n}'." for n in duplicates
            )
        return None


def _env_names(tools: Any) -> Dict[str, str]:
    """Map the tool names the model sees to the environment's tool names."""
    return {t.name: t.env_name for t in tools if isinstance(t, EnvTool)}


def make_tools(tool_defs: List[dict], executor: Executor, recorder: Optional[CallRecorder] = None,
               retry: bool = False) -> List[Tool]:
    """Build smolagents tools from OpenAI/JSON-schema or flat xLAM tool definitions.

    retry=True makes each tool check its calls (code mode); max_retries is
    taken from the recorder.
    """
    recorder = recorder if recorder is not None else CallRecorder()
    return [EnvTool(t, executor, recorder, retry) for t in tool_defs]


class RetryToolCallingAgent(ToolCallingAgent):
    """ToolCallingAgent that runs our retry check before smolagents' own validation.

    An invalid call (also an unknown tool) is not executed; the feedback text
    becomes the tool result. Valid calls (and gave_up calls) go through the
    normal smolagents path unchanged.
    """

    def __init__(self, *args: Any, recorder: CallRecorder, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.recorder = recorder
        self.check_defs = [t.check_def for t in self.tools.values() if isinstance(t, EnvTool)]
        self.env_names = _env_names(self.tools.values())

    def execute_tool_call(self, tool_name: str, arguments: Any) -> Any:
        """Check the call first; return feedback instead of executing an invalid call."""
        if tool_name != "final_answer" and tool_name not in self.managed_agents:
            feedback = self.recorder.check(tool_name, arguments, self.check_defs,
                                           self.env_names.get(tool_name, tool_name))
            if feedback is not None:
                return feedback
        return super().execute_tool_call(tool_name, arguments)


# ---------------------------------------------------------------- model and agent

def make_model(model_id: str = "Qwen/Qwen3-4B-Instruct-2507",
               api_base: str = "http://localhost:8000/v1",
               api_key: str = "none",
               **kwargs: Any) -> OpenAIServerModel:
    """OpenAI-compatible model for the vLLM server (extra kwargs, e.g. temperature, are passed on)."""
    return OpenAIServerModel(model_id=model_id, api_base=api_base, api_key=api_key, **kwargs)


def make_agent(mode: str, model: Model, tool_defs: List[dict], executor: Executor,
               system_prompt: Optional[str] = None, few_shot: bool = False,
               retry: bool = False, max_retries: int = 2,
               max_steps: int = 5, **agent_kwargs: Any) -> MultiStepAgent:
    """Return a ToolCallingAgent (mode="json") or a CodeAgent (mode="code").

    system_prompt is added to smolagents' own system prompt as instructions;
    few_shot=True appends the few-shot examples to it (JSON calls for
    mode="json", Python calls for mode="code"). retry=True validates each
    call before executing it (json: RetryToolCallingAgent, code:
    EnvTool.forward; stats: get_retry_stats).
    The CodeAgent gets no extra imports (only smolagents' safe base modules
    such as math, re). Extra agent_kwargs (e.g. verbosity_level) go to the agent.
    """
    if mode not in MODES:
        raise ValueError(f"Unknown mode {mode!r}: use one of {', '.join(MODES)}.")
    instructions = system_prompt
    if few_shot:
        instructions = add_few_shot(system_prompt or "", style=mode)
    recorder = CallRecorder(max_retries)
    # code mode: the tools check calls; json mode: RetryToolCallingAgent does
    tools = make_tools(tool_defs, executor, recorder, retry=retry and mode == "code")
    callbacks = {ActionStep: recorder.end_step, FinalAnswerStep: recorder.end_run}
    common: Dict[str, Any] = {
        "tools": tools, "model": model, "instructions": instructions, "max_steps": max_steps,
        "step_callbacks": callbacks, **agent_kwargs,
    }
    agent: MultiStepAgent
    if mode == "code":
        agent = CodeAgent(additional_authorized_imports=[], executor_type="local", **common)
    elif retry:
        agent = RetryToolCallingAgent(recorder=recorder, **common)
    else:
        agent = ToolCallingAgent(**common)  # baseline: smolagents' default behavior
    # plain attribute, read by get_tool_calls / get_retry_stats (setattr: smolagents
    # classes don't declare it, so type checkers would flag agent.recorder = ...)
    setattr(agent, "recorder", recorder)
    return agent


# ---------------------------------------------------------------- reading calls back

def _parse_arguments(arguments: Any) -> Any:
    """Parse JSON-string arguments; leave anything else as it is."""
    if isinstance(arguments, str):
        try:
            return json.loads(arguments)
        except json.JSONDecodeError:
            return arguments
    return arguments


def _action_steps(agent: MultiStepAgent) -> Iterator[ActionStep]:
    """The action steps of the agent's last run."""
    return (s for s in agent.memory.steps if isinstance(s, ActionStep))


def _requested_calls(step: ActionStep) -> List[Tuple[str, Any]]:
    """(name, arguments) the model requested in a JSON-mode step.

    smolagents fills step.tool_calls only after the calls ran; if its own
    argument check rejected a call, the step only has the model's message.
    """
    if step.tool_calls:
        return [(tc.name, tc.arguments) for tc in step.tool_calls]
    message = step.model_output_message
    return [(tc.function.name, tc.function.arguments) for tc in (message.tool_calls if message else None) or []]


def get_tool_calls(agent: MultiStepAgent) -> List[dict]:
    """Tool calls made in the agent's last run, from its memory steps.

    Returns [{"step", "name", "arguments"}], with the environment's tool
    names, without final_answer.
    - json mode: the calls the model requested (also invalid ones).
    - code mode: the calls the code made (recorded by the tools, including
      calls blocked by retry; only for agents built with make_agent).
    """
    recorder: Optional[CallRecorder] = getattr(agent, "recorder", None)
    is_code = isinstance(agent, CodeAgent)
    env_names = _env_names(agent.tools.values())
    calls = []
    for step in _action_steps(agent):
        if is_code:
            step_calls = recorder.by_step.get(step.step_number, []) if recorder else []
        else:
            step_calls = [
                {"name": env_names.get(name, name), "arguments": _parse_arguments(arguments)}
                for name, arguments in _requested_calls(step) if name != "final_answer"
            ]
        calls += [{"step": step.step_number, **c} for c in step_calls]
    return calls


def get_retry_stats(agent: MultiStepAgent) -> dict:
    """Retry statistics of the agent's last run (like RetryResult.to_dict()).

    Returns {"retries": feedback messages sent to the model,
             "gave_up": invalid calls let through after max retries (as without retry),
             "error_types": one per invalid call,
             "errors": [{"step", "name", "error_type", "message", "gave_up"}]}.
    """
    recorder: Optional[CallRecorder] = getattr(agent, "recorder", None)
    errors: List[dict] = []
    if recorder is not None:
        for step in _action_steps(agent):
            errors += [{"step": step.step_number, **e}
                       for e in recorder.errors_by_step.get(step.step_number, [])]
    return {
        "retries": sum(not e["gave_up"] for e in errors),
        "gave_up": sum(e["gave_up"] for e in errors),
        "error_types": [e["error_type"] for e in errors],
        "errors": errors,
    }
