"""Demo: JSON vs code agent against the real vLLM server (run on Colab).

Start the vLLM server first (see notebooks/01_vllm_server.ipynb), then:
    !python interventions/demo_colab.py
    !python interventions/demo_colab.py --few-shot --verbose
    !python interventions/demo_colab.py --retry
"""

import argparse
import json
import os
import sys
from typing import Any, Dict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from agent_mode import get_retry_stats, get_tool_calls, make_agent, make_model  # noqa: E402

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather in a city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "City name, e.g. Paris."},
                    "unit": {"type": "string", "enum": ["celsius", "fahrenheit"],
                             "description": "Temperature unit."},
                },
                "required": ["city", "unit"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_time",
            "description": "Get the current local time in a city.",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string", "description": "City name."}},
                "required": ["city"],
            },
        },
    },
]

QUESTIONS = [
    "What is the weather in Paris in celsius?",
    "What time is it in Tokyo?",
    "What is the weather in Berlin in fahrenheit, and what time is it there?",
]

_TEMPS_C = {"paris": 18, "tokyo": 24, "berlin": 12}
_TIMES = {"paris": "14:05", "tokyo": "21:05", "berlin": "14:05"}


def fake_executor(name: str, arguments: Dict[str, Any]) -> str:
    """Fake environment: returns made-up weather and times."""
    city = str(arguments.get("city", "")).strip().lower()
    if name == "get_weather":
        temp = _TEMPS_C.get(city, 20)
        if arguments.get("unit") == "fahrenheit":
            return f"{round(temp * 9 / 5 + 32)} F, sunny"
        return f"{temp} C, sunny"
    if name == "get_time":
        return _TIMES.get(city, "12:00")
    return f"Error: unknown tool {name}"


def main() -> None:
    """Run every question in both modes and print tool calls and answers."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-id", default="Qwen/Qwen3-4B-Instruct-2507")
    parser.add_argument("--api-base", default="http://localhost:8000/v1")
    parser.add_argument("--few-shot", action="store_true")
    parser.add_argument("--retry", action="store_true", help="validate calls, max 2 retries")
    parser.add_argument("--max-steps", type=int, default=5)
    parser.add_argument("--verbose", action="store_true", help="show smolagents step logs")
    args = parser.parse_args()

    model = make_model(model_id=args.model_id, api_base=args.api_base)
    for mode in ("json", "code"):
        print(f"\n{'=' * 20} mode: {mode} (few_shot={args.few_shot}, retry={args.retry}) {'=' * 20}")
        for question in QUESTIONS:
            agent = make_agent(mode, model, TOOLS, fake_executor, few_shot=args.few_shot,
                               retry=args.retry,
                               max_steps=args.max_steps, verbosity_level=1 if args.verbose else -1)
            print(f"\nQ: {question}")
            try:
                answer = agent.run(question)
            except Exception as e:  # keep the demo going if one run fails
                answer = f"<run failed: {type(e).__name__}: {e}>"
            for call in get_tool_calls(agent):
                print(f"  step {call['step']}: {call['name']}({json.dumps(call['arguments'])})")
            print(f"  steps: {len(agent.memory.steps) - 1}")
            if args.retry:
                stats = get_retry_stats(agent)
                print(f"  retries: {stats['retries']}, gave up: {stats['gave_up']}, "
                      f"errors: {stats['error_types']}")
            print(f"A: {answer}")


if __name__ == "__main__":
    main()
