"""Tests for interventions/agent_mode.py (no GPU, no server: a scripted fake model).

Run: python -m unittest interventions/test_agent_mode.py -v
"""

import os
import sys
import unittest
from typing import Any, List, Optional

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# smolagents has no type stubs (no py.typed marker).
from smolagents import CodeAgent, Model, OpenAIServerModel, ToolCallingAgent  # type: ignore[import-untyped]  # noqa: E402
from smolagents.models import (  # type: ignore[import-untyped]  # noqa: E402
    ChatMessage, ChatMessageToolCall, ChatMessageToolCallFunction, MessageRole,
)

from agent_mode import (  # noqa: E402
    EnvTool, InvalidToolCallError, RetryToolCallingAgent, get_retry_stats, get_tool_calls, make_agent,
    make_model, make_tools,
)

QUIET = -1  # smolagents LogLevel.OFF

OPENAI_TOOLS = [{
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather for a city.",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string", "description": "City name."},
                "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
            },
            "required": ["city", "unit"],
        },
    },
}]

XLAM_TOOLS = [{
    "name": "stock.quote",  # not a Python identifier
    "description": "Fetch the latest price for a stock symbol.",
    "parameters": {
        "symbol": {"description": "Ticker symbol.", "type": "str"},
        "days": {"description": "Past days.", "type": "int, optional"},
        "exchanges": {"description": "Exchanges.", "type": "List[str]", "default": ["NYSE"]},
    },
}]


class FakeExecutor:
    """Records (name, arguments) and returns a fixed result."""

    def __init__(self) -> None:
        self.calls: List[tuple] = []

    def __call__(self, name: str, arguments: dict) -> Any:
        self.calls.append((name, arguments))
        return f"result of {name}"


class ScriptedModel(Model):
    """Returns pre-set ChatMessages in order and keeps the prompts it got."""

    def __init__(self, outputs: List[ChatMessage]) -> None:
        super().__init__(model_id="fake")
        self.outputs = list(outputs)
        self.prompts: List[Any] = []

    def generate(self, messages: Any, stop_sequences: Optional[List[str]] = None,
                 response_format: Any = None, tools_to_call_from: Any = None,
                 **kwargs: Any) -> ChatMessage:
        self.prompts.append(messages)
        return self.outputs.pop(0)


def tool_call_message(*calls: tuple) -> ChatMessage:
    """Assistant message with JSON tool calls: tool_call_message(("name", {...}), ...)."""
    return ChatMessage(role=MessageRole.ASSISTANT, content="", tool_calls=[
        ChatMessageToolCall(id=f"call{i}", type="function",
                            function=ChatMessageToolCallFunction(name=name, arguments=args))
        for i, (name, args) in enumerate(calls)
    ])


def code_message(code: str) -> ChatMessage:
    """Assistant message with a code action."""
    return ChatMessage(role=MessageRole.ASSISTANT, content=f"Thought: use the tool.\n<code>\n{code}\n</code>")


class TestTools(unittest.TestCase):
    def test_openai_format(self):
        ex = FakeExecutor()
        (tool,) = make_tools(OPENAI_TOOLS, ex)
        self.assertEqual(tool.name, "get_weather")
        self.assertEqual(tool.inputs["unit"]["type"], "string")
        self.assertEqual(tool.inputs["unit"]["enum"], ["celsius", "fahrenheit"])
        self.assertIn("Allowed values: celsius, fahrenheit", tool.inputs["unit"]["description"])
        self.assertNotIn("nullable", tool.inputs["city"])
        self.assertEqual(tool(city="Paris", unit="celsius"), "result of get_weather")
        self.assertEqual(ex.calls, [("get_weather", {"city": "Paris", "unit": "celsius"})])

    def test_flat_xlam_format(self):
        ex = FakeExecutor()
        (tool,) = make_tools(XLAM_TOOLS, ex)
        self.assertIsInstance(tool, EnvTool)
        self.assertEqual(tool.name, "stock_quote")  # safe name for smolagents
        self.assertEqual({k: v["type"] for k, v in tool.inputs.items()},
                         {"symbol": "string", "days": "integer", "exchanges": "array"})
        self.assertNotIn("nullable", tool.inputs["symbol"])
        self.assertTrue(tool.inputs["days"]["nullable"])       # ", optional"
        self.assertTrue(tool.inputs["exchanges"]["nullable"])  # has a default
        tool("AAPL", 3)  # positional args are mapped to input names
        self.assertEqual(ex.calls, [("stock.quote", {"symbol": "AAPL", "days": 3})])  # real env name


class TestAgents(unittest.TestCase):
    def test_agent_class_per_mode(self):
        model = ScriptedModel([])
        self.assertIsInstance(make_agent("json", model, OPENAI_TOOLS, FakeExecutor()), ToolCallingAgent)
        code = make_agent("code", model, OPENAI_TOOLS, FakeExecutor())
        self.assertIsInstance(code, CodeAgent)
        self.assertEqual(code.additional_authorized_imports, [])

    def test_unknown_mode(self):
        with self.assertRaisesRegex(ValueError, "Unknown mode 'xml': use one of json, code"):
            make_agent("xml", ScriptedModel([]), OPENAI_TOOLS, FakeExecutor())

    def test_system_prompt_and_few_shot(self):
        for mode in ("json", "code"):
            plain = make_agent(mode, ScriptedModel([]), OPENAI_TOOLS, FakeExecutor(),
                               system_prompt="Be brief.")
            shot = make_agent(mode, ScriptedModel([]), OPENAI_TOOLS, FakeExecutor(),
                              system_prompt="Be brief.", few_shot=True)
            self.assertIn("Be brief.", plain.system_prompt)
            self.assertNotIn("examples of correct tool calls", plain.system_prompt)
            self.assertIn("Be brief.", shot.system_prompt)
            self.assertIn("examples of correct tool calls", shot.system_prompt)
            self.assertIn("search_recipes", shot.system_prompt)  # format per mode: TestFewShotStyle

    def test_few_shot_without_system_prompt(self):
        agent = make_agent("json", ScriptedModel([]), OPENAI_TOOLS, FakeExecutor(), few_shot=True)
        self.assertIn("examples of correct tool calls", agent.system_prompt)

    def test_make_model(self):
        model = make_model()
        self.assertIsInstance(model, OpenAIServerModel)
        self.assertEqual(model.model_id, "Qwen/Qwen3-4B-Instruct-2507")
        self.assertEqual(model.client_kwargs["base_url"], "http://localhost:8000/v1")
        other = make_model(model_id="m", api_base="http://x/v1", api_key="k")
        self.assertEqual((other.model_id, other.client_kwargs["base_url"]), ("m", "http://x/v1"))


class TestRuns(unittest.TestCase):
    def test_json_mode_run(self):
        ex = FakeExecutor()
        model = ScriptedModel([
            tool_call_message(("get_weather", {"city": "Paris", "unit": "celsius"}),
                              ("get_weather", '{"city": "Oslo", "unit": "celsius"}')),
            tool_call_message(("final_answer", {"answer": "Sunny in both."})),
        ])
        agent = make_agent("json", model, OPENAI_TOOLS, ex, verbosity_level=QUIET)
        self.assertEqual(agent.run("Weather in Paris and Oslo?"), "Sunny in both.")
        # parallel calls may run in any order
        self.assertEqual(sorted(ex.calls, key=lambda c: c[1]["city"]), [("get_weather", {"city": "Oslo", "unit": "celsius"}),
                                            ("get_weather", {"city": "Paris", "unit": "celsius"})])
        calls = get_tool_calls(agent)
        self.assertEqual(calls, [
            {"step": 1, "name": "get_weather", "arguments": {"city": "Paris", "unit": "celsius"}},
            {"step": 1, "name": "get_weather", "arguments": {"city": "Oslo", "unit": "celsius"}},
        ])

    def test_json_mode_logs_call_rejected_by_smolagents(self):
        # smolagents' own check rejects city=7 before running it: the request is still logged
        ex = FakeExecutor()
        model = ScriptedModel([tool_call_message(("get_weather", {"city": 7, "unit": "celsius"})),
                               tool_call_message(GOOD_UNIT), tool_call_message(FINAL)])
        agent = make_agent("json", model, OPENAI_TOOLS, ex, verbosity_level=QUIET)
        agent.run("Weather in Paris?")
        self.assertIsNotNone(agent.memory.steps[1].error)
        self.assertEqual(get_tool_calls(agent), [
            {"step": 1, "name": "get_weather", "arguments": {"city": 7, "unit": "celsius"}},
            {"step": 2, "name": "get_weather", "arguments": {"city": "Paris", "unit": "celsius"}},
        ])

    def test_json_mode_flat_tool_env_name(self):
        ex = FakeExecutor()
        model = ScriptedModel([
            tool_call_message(("stock_quote", {"symbol": "AAPL"})),
            tool_call_message(("final_answer", {"answer": "ok"})),
        ])
        agent = make_agent("json", model, XLAM_TOOLS, ex, verbosity_level=QUIET)
        agent.run("Price of AAPL?")
        self.assertEqual(ex.calls, [("stock.quote", {"symbol": "AAPL"})])
        self.assertEqual(get_tool_calls(agent), [{"step": 1, "name": "stock.quote",
                                                  "arguments": {"symbol": "AAPL"}}])

    def test_code_mode_run(self):
        ex = FakeExecutor()
        model = ScriptedModel([
            code_message("a = get_weather(city='Paris', unit='celsius')\n"
                         "b = get_weather('Oslo', 'fahrenheit')\nprint(a, b)"),
            code_message("final_answer('Sunny in both.')"),
        ])
        agent = make_agent("code", model, OPENAI_TOOLS, ex, verbosity_level=QUIET)
        self.assertEqual(agent.run("Weather in Paris and Oslo?"), "Sunny in both.")
        self.assertEqual(ex.calls, [("get_weather", {"city": "Paris", "unit": "celsius"}),
                                    ("get_weather", {"city": "Oslo", "unit": "fahrenheit"})])
        self.assertEqual(get_tool_calls(agent), [
            {"step": 1, "name": "get_weather", "arguments": {"city": "Paris", "unit": "celsius"}},
            {"step": 1, "name": "get_weather", "arguments": {"city": "Oslo", "unit": "fahrenheit"}},
        ])

    def test_code_mode_blocks_imports(self):
        ex = FakeExecutor()
        model = ScriptedModel([
            code_message("import os\nprint(os.listdir('.'))"),
            code_message("final_answer('done')"),
        ])
        agent = make_agent("code", model, OPENAI_TOOLS, ex, verbosity_level=QUIET)
        self.assertEqual(agent.run("List files."), "done")
        first = agent.memory.steps[1]  # steps[0] is the task
        self.assertIn("Import of os is not allowed", str(first.error))

    def test_new_run_resets_calls(self):
        ex = FakeExecutor()
        model = ScriptedModel([
            code_message("get_weather(city='Paris', unit='celsius')"),
            code_message("final_answer('a')"),
            code_message("final_answer('b')"),
        ])
        agent = make_agent("code", model, OPENAI_TOOLS, ex, verbosity_level=QUIET)
        agent.run("first")
        self.assertEqual(len(get_tool_calls(agent)), 1)
        agent.run("second")
        self.assertEqual(get_tool_calls(agent), [])



class TestCodeRetryRaises(unittest.TestCase):
    def test_error_stops_code_block(self):
        # without raising, the error text would become the final answer here
        ex = FakeExecutor()
        model = ScriptedModel([
            code_message("final_answer(get_weather(city='Paris', unit='kelvin'))"),
            code_message("final_answer(get_weather(city='Paris', unit='celsius'))"),
        ])
        agent = make_agent("code", model, OPENAI_TOOLS, ex, retry=True, verbosity_level=QUIET)
        self.assertEqual(agent.run("Weather in Paris?"), "result of get_weather")
        self.assertIn("invalid value 'kelvin'", str(agent.memory.steps[1].error))
        self.assertEqual(get_retry_stats(agent)["retries"], 1)

    def test_tool_raises_directly(self):
        (tool,) = make_tools(OPENAI_TOOLS, FakeExecutor(), retry=True)
        with self.assertRaisesRegex(InvalidToolCallError, "missing required argument 'unit'"):
            tool(city="Paris")

    def test_code_gives_up_after_two_retries(self):
        ex = FakeExecutor()
        bad = code_message("print(get_weather(city='Paris', unit='kelvin'))")
        model = ScriptedModel([bad, bad, bad, code_message("final_answer('x')")])
        agent = make_agent("code", model, OPENAI_TOOLS, ex, retry=True, verbosity_level=QUIET)
        agent.run("Weather in Paris?")
        self.assertEqual(ex.calls, [BAD_UNIT])  # 3rd invalid call executed
        stats = get_retry_stats(agent)
        self.assertEqual((stats["retries"], stats["gave_up"]), (2, 1))


class TestSignatureErrors(unittest.TestCase):
    """Too many positional args, or an argument given positionally and as keyword."""

    TOO_MANY = "Tool 'get_weather' got 3 positional arguments but takes at most 2 (city, unit)."
    TWICE = "Tool 'get_weather' got multiple values for argument 'city'."

    def test_without_retry_raises_type_error(self):
        ex = FakeExecutor()
        (tool,) = make_tools(OPENAI_TOOLS, ex)
        with self.assertRaises(TypeError) as cm:
            tool("Paris", "celsius", "extra")
        self.assertEqual(str(cm.exception), self.TOO_MANY)
        with self.assertRaises(TypeError) as cm:
            tool("Paris", city="Oslo", unit="celsius")
        self.assertEqual(str(cm.exception), self.TWICE)
        self.assertEqual(ex.calls, [])

    def test_no_inputs_message(self):
        tools = [{"name": "ping", "parameters": {"type": "object", "properties": {}}}]
        (tool,) = make_tools(tools, FakeExecutor())
        with self.assertRaisesRegex(TypeError, r"got 1 positional arguments but takes at most 0 \(no arguments\)"):
            tool(1)

    def test_with_retry_feedback_then_type_error(self):
        ex = FakeExecutor()
        (tool,) = make_tools(OPENAI_TOOLS, ex, retry=True)
        for _ in range(2):  # 2 retries: feedback
            with self.assertRaises(InvalidToolCallError) as cm:
                tool("Paris", "celsius", "extra")
            self.assertEqual(str(cm.exception),
                             f"Error: {self.TOO_MANY} Please call the tool again with corrected arguments.")
        with self.assertRaises(TypeError) as cm2:  # retries used up: like Python
            tool("Paris", "celsius", "extra")
        self.assertNotIsInstance(cm2.exception, InvalidToolCallError)
        self.assertEqual(ex.calls, [])
        assert isinstance(tool, EnvTool)
        errors = tool.recorder.pending_errors
        self.assertEqual([e["error_type"] for e in errors], ["extra_argument"] * 3)
        self.assertEqual([e["gave_up"] for e in errors], [False, False, True])

    def run_code(self, code: str, retry: bool) -> Any:
        ex = FakeExecutor()
        model = ScriptedModel([code_message(code),
                               code_message("final_answer(get_weather('Paris', 'celsius'))")])
        agent = make_agent("code", model, OPENAI_TOOLS, ex, retry=retry, verbosity_level=QUIET)
        self.assertEqual(agent.run("Weather in Paris?"), "result of get_weather")
        self.assertEqual(ex.calls, [GOOD_UNIT])  # the bad call never reached the executor
        return agent

    def test_code_agent_with_retry(self):
        for code, error_type, message in [
            ("print(get_weather('Paris', 'celsius', 'extra'))", "extra_argument", self.TOO_MANY),
            ("print(get_weather('Paris', city='Oslo', unit='celsius'))", "wrong_type", self.TWICE),
        ]:
            with self.subTest(error_type):
                agent = self.run_code(code, retry=True)
                error = str(agent.memory.steps[1].error)
                print(f"\n  {error_type}: {error}")
                self.assertIn(f"InvalidToolCallError: Error: {message} Please call the tool again", error)
                stats = get_retry_stats(agent)
                self.assertEqual((stats["retries"], stats["error_types"]), (1, [error_type]))

    def test_code_agent_without_retry(self):
        for code, message in [
            ("print(get_weather('Paris', 'celsius', 'extra'))", self.TOO_MANY),
            ("print(get_weather('Paris', city='Oslo', unit='celsius'))", self.TWICE),
        ]:
            with self.subTest(message):
                agent = self.run_code(code, retry=False)
                error = str(agent.memory.steps[1].error)
                self.assertIn(f"TypeError: {message}", error)
                self.assertEqual(get_retry_stats(agent)["error_types"], [])

    def test_code_unknown_tool_not_counted(self):
        ex = FakeExecutor()
        model = ScriptedModel([code_message("print(get_wether(city='Paris'))"),
                               code_message("final_answer('x')")])
        agent = make_agent("code", model, OPENAI_TOOLS, ex, retry=True, verbosity_level=QUIET)
        agent.run("Weather?")
        self.assertIn("get_wether", str(agent.memory.steps[1].error))
        print("\n  code unknown tool:", str(agent.memory.steps[1].error).splitlines()[0])
        self.assertEqual(get_retry_stats(agent)["error_types"], [])  # documented limitation


class TestJsonRetryAllErrors(unittest.TestCase):
    """In JSON mode our check runs before smolagents' own validation."""

    def run_json(self, bad: tuple, retry: bool = True) -> Any:
        ex = FakeExecutor()
        model = ScriptedModel([tool_call_message(bad), tool_call_message(GOOD_UNIT), tool_call_message(FINAL)])
        agent = make_agent("json", model, OPENAI_TOOLS, ex, retry=retry, verbosity_level=QUIET)
        agent.run("Weather in Paris?")
        self.assertEqual(ex.calls, [GOOD_UNIT])  # the bad call never reached the executor
        return agent

    def test_each_error_type_counted(self):
        cases = {
            "missing_argument": ("get_weather", {"city": "Paris"}),
            "extra_argument": ("get_weather", {"city": "Paris", "unit": "celsius", "lang": "fr"}),
            "wrong_type": ("get_weather", {"city": 7, "unit": "celsius"}),
            "invalid_enum": BAD_UNIT,
            "unknown_tool": ("get_wether", {"city": "Paris"}),
            "bad_json": ("get_weather", '{"city": "Paris", "unit": '),
        }
        for error_type, bad in cases.items():
            with self.subTest(error_type):
                agent = self.run_json(bad)
                stats = get_retry_stats(agent)
                self.assertEqual(stats["error_types"], [error_type])
                self.assertEqual(stats["retries"], 1)
                obs = observations(agent)[0]
                self.assertIn("Please call the tool again", obs)  # our feedback, not smolagents' error
                self.assertIsNone(agent.memory.steps[1].error)
                print(f"\n  {error_type}: {obs}")

    def test_unknown_tool_lists_model_facing_names(self):
        ex = FakeExecutor()
        model = ScriptedModel([tool_call_message(("quote", {"symbol": "A"})),
                               tool_call_message(("stock_quote", {"symbol": "A"})),
                               tool_call_message(FINAL)])
        agent = make_agent("json", model, XLAM_TOOLS, ex, retry=True, verbosity_level=QUIET)
        agent.run("AAPL?")
        self.assertIn("Available tools: stock_quote.", observations(agent)[0])
        self.assertEqual(get_retry_stats(agent)["errors"][0]["name"], "quote")
        self.assertEqual(ex.calls, [("stock.quote", {"symbol": "A"})])

    def test_baseline_unchanged(self):
        model = ScriptedModel([tool_call_message(("get_weather", {"city": "Paris"})),
                               tool_call_message(GOOD_UNIT), tool_call_message(FINAL)])
        agent = make_agent("json", model, OPENAI_TOOLS, FakeExecutor(), verbosity_level=QUIET)
        self.assertIs(type(agent), ToolCallingAgent)
        agent.run("Weather in Paris?")
        self.assertIn("Argument unit is required", str(agent.memory.steps[1].error))  # smolagents' own
        self.assertEqual(get_retry_stats(agent)["error_types"], [])

    def test_retry_agent_class(self):
        agent = make_agent("json", ScriptedModel([]), OPENAI_TOOLS, FakeExecutor(), retry=True)
        self.assertIsInstance(agent, RetryToolCallingAgent)
        self.assertFalse(any(t.retry for t in agent.tools.values() if isinstance(t, EnvTool)))


class TestFewShotStyle(unittest.TestCase):
    def test_code_mode_uses_code_examples(self):
        agent = make_agent("code", ScriptedModel([]), OPENAI_TOOLS, FakeExecutor(), few_shot=True)
        self.assertIn('search_recipes(ingredient="mushrooms", max_results=3)', agent.system_prompt)
        self.assertNotIn('"name": "search_recipes"', agent.system_prompt)

    def test_json_mode_uses_json_examples(self):
        agent = make_agent("json", ScriptedModel([]), OPENAI_TOOLS, FakeExecutor(), few_shot=True)
        self.assertIn('"name": "search_recipes"', agent.system_prompt)
        self.assertNotIn('search_recipes(ingredient="mushrooms"', agent.system_prompt)


BAD_UNIT = ("get_weather", {"city": "Paris", "unit": "kelvin"})
GOOD_UNIT = ("get_weather", {"city": "Paris", "unit": "celsius"})
FINAL = ("final_answer", {"answer": "done"})


def observations(agent: Any) -> List[str]:
    """Observation text of each action step."""
    return [str(s.observations) for s in agent.memory.steps[1:]]


class TestRetry(unittest.TestCase):
    def run_json(self, outputs: List[tuple], retry: bool = True) -> tuple:
        ex = FakeExecutor()
        model = ScriptedModel([tool_call_message(o) for o in outputs])
        agent = make_agent("json", model, OPENAI_TOOLS, ex, retry=retry, verbosity_level=QUIET)
        agent.run("Weather in Paris?")
        return agent, ex

    def test_json_invalid_then_fixed(self):
        agent, ex = self.run_json([BAD_UNIT, GOOD_UNIT, FINAL])
        self.assertEqual(ex.calls, [GOOD_UNIT])  # invalid call never reached the executor
        obs = observations(agent)
        print("\n  observation step 1:", obs[0])
        self.assertIn("got invalid value 'kelvin' for 'unit'. Allowed values: celsius, fahrenheit.", obs[0])
        self.assertIn("result of get_weather", obs[1])
        stats = get_retry_stats(agent)
        self.assertEqual((stats["retries"], stats["gave_up"], stats["error_types"]),
                         (1, 0, ["invalid_enum"]))
        self.assertEqual(stats["errors"][0]["step"], 1)
        self.assertEqual(len(get_tool_calls(agent)), 2)  # both requested calls are logged

    def test_json_gives_up_after_two_retries(self):
        agent, ex = self.run_json([BAD_UNIT, BAD_UNIT, BAD_UNIT, FINAL])
        self.assertEqual(ex.calls, [BAD_UNIT])  # 3rd invalid call is executed anyway
        stats = get_retry_stats(agent)
        print("\n  stats:", stats)
        self.assertEqual((stats["retries"], stats["gave_up"]), (2, 1))
        self.assertEqual(stats["error_types"], ["invalid_enum"] * 3)
        self.assertEqual([e["gave_up"] for e in stats["errors"]], [False, False, True])

    def test_valid_call_resets_counter(self):
        agent, ex = self.run_json([BAD_UNIT, BAD_UNIT, GOOD_UNIT, BAD_UNIT, FINAL])
        self.assertEqual(ex.calls, [GOOD_UNIT])
        self.assertEqual(get_retry_stats(agent)["retries"], 3)

    def test_retry_off(self):
        agent, ex = self.run_json([BAD_UNIT, FINAL], retry=False)
        self.assertEqual(ex.calls, [BAD_UNIT])
        self.assertEqual(get_retry_stats(agent), {"retries": 0, "gave_up": 0, "error_types": [], "errors": []})

    def test_code_mode_retry(self):
        ex = FakeExecutor()
        model = ScriptedModel([
            code_message("w = get_weather(city='Paris', unit='kelvin', lang='fr')\nprint(w)"),
            code_message("w = get_weather('Paris', 'celsius')\nprint(w)"),
            code_message("final_answer('done')"),
        ])
        agent = make_agent("code", model, OPENAI_TOOLS, ex, retry=True, verbosity_level=QUIET)
        agent.run("Weather in Paris?")
        self.assertEqual(ex.calls, [GOOD_UNIT])
        error = str(agent.memory.steps[1].error)
        print("\n  code step 1 error:", error)
        self.assertIn("Please call the tool again with corrected arguments", error)
        self.assertIsNone(agent.memory.steps[2].error)
        stats = get_retry_stats(agent)
        self.assertEqual((stats["retries"], stats["error_types"]), (1, ["invalid_enum"]))
        self.assertIn("unexpected argument 'lang'", stats["errors"][0]["message"])
        self.assertEqual([c["step"] for c in get_tool_calls(agent)], [1, 2])  # blocked call logged too

    def test_stats_and_counter_reset_per_run(self):
        ex = FakeExecutor()
        model = ScriptedModel([tool_call_message(o) for o in [BAD_UNIT, BAD_UNIT, FINAL, BAD_UNIT, FINAL]])
        agent = make_agent("json", model, OPENAI_TOOLS, ex, retry=True, verbosity_level=QUIET)
        agent.run("first")
        self.assertEqual(get_retry_stats(agent)["retries"], 2)
        agent.run("second")
        stats = get_retry_stats(agent)
        self.assertEqual((stats["retries"], stats["gave_up"]), (1, 0))  # not gave_up: counter was reset
        self.assertEqual(ex.calls, [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
