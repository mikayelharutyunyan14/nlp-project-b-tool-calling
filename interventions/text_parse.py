"""Intervention: text-parse fallback for tool calls written as plain text.

Standalone: no dependency on the runner or the log format.

Some models (e.g. Phi-4-mini on vLLM) often write a correct tool call in the
message text instead of the tool-call format the vLLM parser expects: a plain
JSON list, a ```json block, "Function calls: [...]" or a misspelled tag such
as "functs[...]". The API then returns no tool call and the rollout scores 0.
When the API returns no tool call, this fallback finds JSON calls in the text
({"name": ..., "arguments": {...}}, alone or in a list, also wrapped as
{"type": "function", "function": {...}}). It only reads calls the model
already wrote: nothing is retried or changed.

Use with the notebook's harness (notebooks/interventions_xlam.ipynb), after
running its code cell; the setting is the same as "own" plus this fallback:

    from text_parse import with_text_parse
    _orig_ask = ask
    ask = with_text_parse(_orig_ask)
    run_setting("textparse"); summarize("textparse")
    ask = _orig_ask
"""

import json
from typing import Any, Callable, Dict, List, Optional, Tuple

_DECODER = json.JSONDecoder()


def _to_call(item: Any) -> Optional[Dict[str, Any]]:
    """One call as {"name", "arguments"}, or None if `item` is not a valid call."""
    if not isinstance(item, dict):
        return None
    if isinstance(item.get("function"), dict):
        item = item["function"]
    name = item.get("name")
    args = item.get("arguments", item.get("parameters", {}))
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except ValueError:
            return None
    if isinstance(name, str) and isinstance(args, dict):
        return {"name": name, "arguments": args}
    return None


def parse_calls_from_text(text: str) -> List[Dict[str, Any]]:
    """All tool calls written as JSON in `text`, in order ([] if none)."""
    calls: List[Dict[str, Any]] = []
    i = 0
    while i < len(text):
        if text[i] not in "[{":
            i += 1
            continue
        try:
            obj, end = _DECODER.raw_decode(text, i)
        except ValueError:
            i += 1
            continue
        found = [c for c in map(_to_call, obj if isinstance(obj, list) else [obj]) if c]
        if found:
            calls += found
            i = end
        else:
            i += 1
    return calls


AskFn = Callable[[List[Dict[str, Any]], List[Dict[str, Any]]], Tuple[Any, List[Dict[str, Any]], Any]]


def with_text_parse(ask: AskFn) -> AskFn:
    """Wrap the notebook's ask(messages, tools) -> (message, calls, usage):
    if `calls` is empty, use the calls found in the message text."""
    def ask_text_parse(messages: List[Dict[str, Any]], tools: List[Dict[str, Any]]):
        message, calls, usage = ask(messages, tools)
        if not calls:
            calls = parse_calls_from_text(getattr(message, "content", None) or "")
        return message, calls, usage
    return ask_text_parse
