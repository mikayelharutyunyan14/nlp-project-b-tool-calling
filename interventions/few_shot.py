"""Intervention 2: few-shot examples of correct tool calls.

Standalone: no dependency on the runner or the log format.

The examples use made-up tools that are NOT in xLAM or tau2, so no test
answers leak. Two ways to use them:
- add_few_shot(system_prompt, style="json"|"code"): examples appended to the
  system prompt as text, with calls as JSON (ToolCallingAgent) or as Python
  code (CodeAgent).
- few_shot_messages(): examples as chat turns (OpenAI message format), to put
  between the system prompt and the real user message. The example tools are
  not in the real request's tool list, so these turns only show the format.
"""

import json
from typing import Any, List

# Each example: user request, tool definitions (OpenAI format), correct calls,
# fake tool results (one per call), final answer, and a one-line note.
EXAMPLES = [
    {   # (1) single call with an enum argument
        "user": "Translate 'good morning' into German.",
        "tools": [{
            "type": "function",
            "function": {
                "name": "translate_text",
                "description": "Translate text into another language.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "text": {"type": "string"},
                        "target_language": {"type": "string",
                                            "enum": ["english", "french", "german", "spanish"]},
                    },
                    "required": ["text", "target_language"],
                },
            },
        }],
        "calls": [{"name": "translate_text",
                   "arguments": {"text": "good morning", "target_language": "german"}}],
        "results": ['{"translation": "Guten Morgen"}'],
        "answer": "In German, 'good morning' is 'Guten Morgen'.",
        "note": "Use the exact enum value (\"german\", not \"German\" or \"de\").",
    },
    {   # (2) several calls in one answer
        "user": "What time is it in Tokyo and in Paris?",
        "tools": [{
            "type": "function",
            "function": {
                "name": "get_local_time",
                "description": "Get the current local time in a city.",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            },
        }],
        "calls": [{"name": "get_local_time", "arguments": {"city": "Tokyo"}},
                  {"name": "get_local_time", "arguments": {"city": "Paris"}}],
        "results": ['{"time": "21:40"}', '{"time": "13:40"}'],
        "answer": "It is 21:40 in Tokyo and 13:40 in Paris.",
        "note": "Independent requests: make all calls in one answer, one call per city.",
    },
    {   # (3) optional argument left out, integer type
        "user": "Find 3 recipes with mushrooms.",
        "tools": [{
            "type": "function",
            "function": {
                "name": "search_recipes",
                "description": "Search recipes by ingredient.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "ingredient": {"type": "string"},
                        "max_results": {"type": "integer"},
                        "diet": {"type": "string", "enum": ["vegan", "vegetarian", "keto"]},
                    },
                    "required": ["ingredient", "max_results"],
                },
            },
        }],
        "calls": [{"name": "search_recipes",
                   "arguments": {"ingredient": "mushrooms", "max_results": 3}}],
        "results": ['{"recipes": ["Mushroom risotto", "Mushroom soup", "Stuffed mushrooms"]}'],
        "answer": "Here are 3: mushroom risotto, mushroom soup and stuffed mushrooms.",
        "note": "Integers without quotes (3, not \"3\"); leave out optional arguments "
                "the user did not ask for (no \"diet\").",
    },
]


STYLES = ("json", "code")


def _first_n(n: int) -> List[dict]:
    """Return the first n examples (n is capped at the number of examples)."""
    if n < 0:
        raise ValueError("n must be >= 0")
    return EXAMPLES[:n]


def _signature(tool: dict) -> str:
    """Compact one-line tool description, e.g. f(a: string, b: integer, optional)."""
    spec = tool.get("function", tool)
    params = spec.get("parameters", {})
    required = set(params.get("required", []))
    parts = []
    for arg, prop in params.get("properties", {}).items():
        if "enum" in prop:
            typ = "one of " + "|".join(json.dumps(v) for v in prop["enum"])
        else:
            typ = prop.get("type", "any")
        parts.append(f"{arg}: {typ}" + ("" if arg in required else " (optional)"))
    return f"{spec['name']}({', '.join(parts)}) - {spec.get('description', '')}"


def _py_value(value: Any) -> str:
    """Python source for a JSON value (strings with double quotes)."""
    return json.dumps(value) if isinstance(value, str) else repr(value)


def code_call(call: dict) -> str:
    """A call as Python code, e.g. translate_text(text="good morning", target_language="german")."""
    args = ", ".join(f"{k}={_py_value(v)}" for k, v in call["arguments"].items())
    return f"{call['name']}({args})"


def few_shot_text(n: int = 3, style: str = "json") -> str:
    """The examples as a text block for the system prompt ('' if n == 0).

    style="json": calls as {"name": ..., "arguments": {...}} (ToolCallingAgent).
    style="code": calls as Python, e.g. f(a="x", b=3) (CodeAgent).
    """
    if style not in STYLES:
        raise ValueError(f"Unknown style {style!r}: use one of {', '.join(STYLES)}.")
    examples = _first_n(n)
    if not examples:
        return ""
    render = code_call if style == "code" else json.dumps
    lines = ["Here are examples of correct tool calls (example tools only, not your tools):"]
    for i, ex in enumerate(examples, 1):
        lines.append(f"\nExample {i}")
        lines.append(f"User: {ex['user']}")
        lines += [f"Tool: {_signature(t)}" for t in ex["tools"]]
        lines.append("Correct tool call(s):")
        lines += [render(c) for c in ex["calls"]]
        lines.append(f"Note: {ex['note']}")
    return "\n".join(lines)


def add_few_shot(system_prompt: str, n: int = 3, style: str = "json") -> str:
    """Return system_prompt with n examples appended (style: "json" or "code")."""
    text = few_shot_text(n, style)
    if not text:
        return system_prompt
    return f"{system_prompt.rstrip()}\n\n{text}" if system_prompt.strip() else text


def few_shot_messages(n: int = 3) -> List[dict]:
    """The examples as OpenAI chat messages.

    Per example: user -> assistant with tool_calls -> one tool message per
    call -> short assistant answer (so the next real user turn follows an
    assistant turn).
    """
    messages = []
    for i, ex in enumerate(_first_n(n), 1):
        ids = [f"example{i}_call{j}" for j in range(1, len(ex["calls"]) + 1)]
        messages.append({"role": "user", "content": ex["user"]})
        messages.append({
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": cid, "type": "function",
                 "function": {"name": c["name"], "arguments": json.dumps(c["arguments"])}}
                for cid, c in zip(ids, ex["calls"])
            ],
        })
        for cid, result in zip(ids, ex["results"]):
            messages.append({"role": "tool", "tool_call_id": cid, "content": result})
        messages.append({"role": "assistant", "content": ex["answer"]})
    return messages
