"""Intervention 1: validate tool calls with Pydantic and retry on errors.

When to use which:
- runner uses smolagents -> agent_mode.make_agent(..., retry=True) (uses this module's checks);
- runner calls the model directly -> call_with_retry() from this module.

Standalone: no dependency on the runner or the log format.

Tools use the OpenAI function-calling format, either
    {"type": "function", "function": {"name", "description", "parameters"}}
or the inner dict {"name", "description", "parameters"} directly.
Parameter types may be JSON-schema names ("integer") or xLAM-style names
("int", "List[str]", "str, optional"). "parameters" may be a JSON-schema
object or the flat xLAM format {arg: {"type", "description", "default"}}
(auto-detected).

A tool call is {"name": ..., "arguments": <JSON string or dict>}, or the
OpenAI shape {"function": {"name": ..., "arguments": ...}}. A model answer
may contain one tool call or a list of them.

Error types: bad_json, unknown_tool, missing_argument, extra_argument,
wrong_type, invalid_enum.
"""

import json
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Literal, Optional, Tuple, Type, Union

from pydantic import BaseModel, ConfigDict, Field, ValidationError, create_model
from pydantic_core import ErrorDetails

# (ok, error_type, error_message) for one tool call; (True, None, None) if valid.
Check = Tuple[bool, Optional[str], Optional[str]]

BAD_JSON = "bad_json"
UNKNOWN_TOOL = "unknown_tool"
MISSING_ARGUMENT = "missing_argument"
EXTRA_ARGUMENT = "extra_argument"
WRONG_TYPE = "wrong_type"
INVALID_ENUM = "invalid_enum"

# JSON schema type -> Python type. Strict mode: "5" is NOT accepted as an int.
_TYPES = {
    "string": str,
    "integer": int,
    "number": float,
    "boolean": bool,
    "array": list,
    "object": dict,
    "null": type(None),
}

# Type name as written in a schema (lowercased) -> JSON schema type (None = Any).
_TYPE_NAMES = {
    **{t: t for t in _TYPES},
    "int": "integer",
    "str": "string",
    "float": "number",
    "bool": "boolean",
    "list": "array",
    "tuple": "array",
    "dict": "object",
    "any": None,
}

_OPTIONAL_SUFFIX = re.compile(r",\s*optional\b.*$", re.IGNORECASE | re.DOTALL)
_GENERIC = re.compile(r"(\w+)\s*\[(.*)\]$", re.DOTALL)


# ---------------------------------------------------------------- schema normalization

def tool_spec(tool: dict) -> dict:
    """Return the inner {"name", "description", "parameters"} dict."""
    return tool.get("function", tool)


def _parse_type_name(type_name: str) -> Tuple[dict, bool]:
    """Parse a type string like "List[int], optional".

    Returns (JSON-schema dict with "type"/"items", is_optional).
    Unknown types give {} (= Any).
    """
    s = type_name.strip()
    optional = bool(_OPTIONAL_SUFFIX.search(s))
    s = _OPTIONAL_SUFFIX.sub("", s).strip()

    m = _GENERIC.match(s)
    base, inner = (m.group(1), m.group(2).strip()) if m else (s, None)
    if base.lower() == "optional" and inner:  # Optional[int]
        schema, _ = _parse_type_name(inner)
        return schema, True

    json_type = _TYPE_NAMES.get(base.lower())
    if json_type is None:
        return {}, optional
    schema = {"type": json_type}
    if base.lower() == "list" and inner:  # List[int]; Tuple[...] items are not checked
        schema["items"], _ = _parse_type_name(inner)
    return schema, optional


def _normalize_prop(prop: dict) -> Tuple[dict, bool]:
    """Convert a property to plain JSON schema. Returns (prop, is_optional)."""
    prop = dict(prop)
    optional = False
    t = prop.get("type")
    if isinstance(t, str):
        prop.pop("type")
        parsed, optional = _parse_type_name(t)
        if "items" in prop:  # explicit items win over List[...] items
            parsed.pop("items", None)
        prop.update(parsed)
    if isinstance(prop.get("items"), dict):
        prop["items"], _ = _normalize_prop(prop["items"])
    return prop, optional


def _is_flat_xlam(params: dict) -> bool:
    """True if parameters use the flat xLAM format {arg: {"type", "description", "default"}}.

    JSON-schema parameters have "type": "object" or a "properties" dict of dicts.
    (A flat xLAM argument may itself be called "type" or "properties"; its value
    is then a single arg spec, so it is not mistaken for JSON schema.)
    """
    props = params.get("properties")
    if params.get("type") == "object":
        return False
    if isinstance(props, dict) and all(isinstance(v, dict) for v in props.values()):
        return False
    return bool(params) and all(isinstance(v, dict) for v in params.values())


def _flat_xlam_params(params: dict) -> Tuple[Dict[str, dict], set]:
    """Normalize flat xLAM parameters. Optional if ", optional" type or a "default" key."""
    props, required = {}, set()
    for arg, spec in params.items():
        props[arg], optional = _normalize_prop(spec)
        if not optional and "default" not in spec:
            required.add(arg)
    return props, required


def tool_params(tool: dict) -> Tuple[Dict[str, dict], set]:
    """Return (normalized properties, required argument names) of a tool."""
    params = tool_spec(tool).get("parameters") or {}
    if _is_flat_xlam(params):
        return _flat_xlam_params(params)
    required = set(params.get("required", []))
    props = {}
    for arg, prop in params.get("properties", {}).items():
        props[arg], optional = _normalize_prop(prop)
        if optional:
            required.discard(arg)
    return props, required


# ---------------------------------------------------------------- schema -> model

def _python_type(prop: dict) -> Any:
    """Map one (normalized) JSON-schema property to a Python type annotation."""
    if "enum" in prop:
        # Literal values come from the schema at runtime (PyCharm expects literals).
        # noinspection PyTypeHints
        enum_typ: Any = Literal[tuple(prop["enum"])]
        return enum_typ
    t = prop.get("type")
    if isinstance(t, list):  # e.g. ["string", "null"]
        # Union members built at runtime (PyCharm expects static types).
        # noinspection PyTypeHints
        union_typ: Any = Union[tuple(_TYPES.get(x, Any) for x in t)]
        return union_typ
    if t == "array" and isinstance(prop.get("items"), dict):
        # Item type built at runtime (PyCharm and mypy expect a static type).
        # noinspection PyTypeHints
        list_typ: Any = List[_python_type(prop["items"])]  # type: ignore[misc]
        return list_typ
    return _TYPES.get(t, Any) if isinstance(t, str) else Any


def build_model(tool: dict) -> Type[BaseModel]:
    """Build a strict Pydantic model (extra args forbidden) for a tool's parameters.

    Fields get safe internal names (a0, a1, ...) with the real argument name as
    alias, so names like "model_config", "json" or "_id" work.
    """
    props, required = tool_params(tool)
    fields: Dict[str, Any] = {}
    for i, (arg, prop) in enumerate(props.items()):
        typ = _python_type(prop)
        if arg in required:
            fields[f"a{i}"] = (typ, Field(..., alias=arg))
        else:
            # typ is built at runtime (PyCharm expects a static type).
            # noinspection PyTypeHints
            opt_typ: Any = Optional[typ]
            fields[f"a{i}"] = (opt_typ, Field(None, alias=arg))
    return create_model(
        "ToolArgs",
        __config__=ConfigDict(extra="forbid", strict=True),
        **fields,
    )


# ---------------------------------------------------------------- validation

def _allowed(prop: dict) -> str:
    """Return ' Allowed values: a, b.' if the property is an enum, else ''."""
    if "enum" in prop:
        return " Allowed values: " + ", ".join(str(v) for v in prop["enum"]) + "."
    return ""


def _expected(prop: dict) -> str:
    """Human-readable expected type of a property."""
    t = prop.get("type", "any")
    return " or ".join(t) if isinstance(t, list) else t


def _describe_error(name: str, err: ErrorDetails, props: dict) -> Tuple[str, str]:
    """Turn one Pydantic error into (error_type, short message for the model)."""
    arg = str(err["loc"][0]) if err["loc"] else "?"
    prop = props.get(arg, {})
    kind = err["type"]
    if kind == "missing":
        return MISSING_ARGUMENT, (
            f"Tool '{name}' is missing required argument '{arg}'.{_allowed(prop)}"
        )
    if kind == "extra_forbidden":
        allowed = ", ".join(props) or "none"
        return EXTRA_ARGUMENT, (
            f"Tool '{name}' got unexpected argument '{arg}'. Allowed arguments: {allowed}."
        )
    if kind == "literal_error":
        return INVALID_ENUM, (
            f"Tool '{name}' got invalid value {err['input']!r} for '{arg}'.{_allowed(prop)}"
        )
    where = ".".join(str(x) for x in err["loc"])
    for part in err["loc"][1:]:  # list index -> look at the item schema
        if isinstance(part, int) and isinstance(prop.get("items"), dict):
            prop = prop["items"]
    return WRONG_TYPE, (
        f"Tool '{name}' argument '{where}' should be of type {_expected(prop)}, "
        f"got {err['input']!r}."
    )


def _load_arguments(name: str, args: Any) -> Tuple[Optional[dict], Optional[str]]:
    """Turn raw arguments into a dict. Returns (arguments, None) or (None, bad_json message)."""
    if isinstance(args, str):
        if not args.strip():
            return {}, None  # some servers send "" for tools without arguments
        try:
            args = json.loads(args)
        except json.JSONDecodeError as e:
            return None, f"Arguments for tool '{name}' are not valid JSON ({e.msg} at position {e.pos})."
    if args is None:
        return {}, None
    if not isinstance(args, dict):
        return None, f"Arguments for tool '{name}' must be a JSON object, got {type(args).__name__}."
    return args, None


def validate_tool_call(tool_call: dict, tools: List[dict]) -> Check:
    """Validate one tool call against the tool definitions.

    Returns (ok, error_type, error_message). On success: (True, None, None).
    If there are several errors, error_type is the first one and the message
    lists all of them.
    """
    if not isinstance(tool_call, dict):
        return False, BAD_JSON, "A tool call must be an object with 'name' and 'arguments'."
    call = tool_call.get("function", tool_call)
    name, args = call.get("name"), call.get("arguments", {})

    specs = {tool_spec(t)["name"]: t for t in tools}
    if name not in specs:
        available = ", ".join(specs) or "none"
        return False, UNKNOWN_TOOL, f"Unknown tool '{name}'. Available tools: {available}."

    args, json_error = _load_arguments(name, args)
    if json_error is not None:
        return False, BAD_JSON, json_error

    tool = specs[name]
    props, _ = tool_params(tool)
    try:
        build_model(tool).model_validate(args)
    except ValidationError as e:
        described = [_describe_error(name, err, props) for err in e.errors()]
        return False, described[0][0], " ".join(msg for _, msg in described)
    return True, None, None


def validate_tool_calls(tool_calls: List[dict], tools: List[dict]) -> List[Check]:
    """Validate several tool calls. Returns one (ok, error_type, error_message) per call."""
    return [validate_tool_call(c, tools) for c in tool_calls]


# ---------------------------------------------------------------- retry wrapper

def error_feedback(results: List[Check]) -> str:
    """Short message sent back to the model, listing the errors of all invalid calls."""
    bad = [(i, msg) for i, (ok, _, msg) in enumerate(results, 1) if not ok]
    if len(results) == 1:
        return f"Error: {bad[0][1]} Please call the tool again with corrected arguments."
    lines = [f"Error in {len(bad)} of {len(results)} tool calls:"]
    lines += [f"- Call {i}: {msg}" for i, msg in bad]
    lines.append("Please send all tool calls again with corrected arguments.")
    return "\n".join(lines)


@dataclass
class RetryResult:
    """Outcome of call_with_retry."""
    tool_call: Any                     # last model output: dict, list of dicts, or None
    ok: bool                           # True if every call is valid (or model made no call)
    retries: int = 0                   # number of retries used (0..max_retries)
    error_types: List[str] = field(default_factory=list)              # all invalid calls, all attempts
    error_types_per_attempt: List[List[str]] = field(default_factory=list)  # one list per failed attempt
    error_messages: List[str] = field(default_factory=list)           # feedback text per failed attempt

    def to_dict(self) -> dict:
        """Plain dict for logging."""
        return {
            "ok": self.ok,
            "retries": self.retries,
            "error_types": self.error_types,
            "error_types_per_attempt": self.error_types_per_attempt,
            "error_messages": self.error_messages,
            "tool_call": self.tool_call,
        }


def call_with_retry(
    call_model: Callable[[Optional[str]], Any],
    tools: List[dict],
    max_retries: int = 2,
) -> RetryResult:
    """Ask the model for tool call(s) and retry up to max_retries times if any is invalid.

    call_model(feedback) must return one tool call (dict), a list of tool
    calls, or None / [] if the model answered without calling a tool.
    `feedback` is None on the first attempt; on a retry it is the error text
    to show the model. How the feedback is added to the conversation
    (user message, tool message, ...) is up to call_model, so this works
    with any client.
    """
    result = RetryResult(tool_call=None, ok=False)
    feedback = None
    for attempt in range(max_retries + 1):
        output = call_model(feedback)
        result.tool_call = output
        result.retries = attempt
        calls = output if isinstance(output, list) else ([] if output is None else [output])
        checks = validate_tool_calls(calls, tools)
        if all(ok for ok, _, _ in checks):  # also true when the model made no call
            result.ok = True
            return result
        types = [t for ok, t, _ in checks if not ok and t is not None]  # invalid -> t is set
        feedback = error_feedback(checks)
        result.error_types.extend(types)
        result.error_types_per_attempt.append(types)
        result.error_messages.append(feedback)
    return result
