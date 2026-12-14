"""Local tests (no GPU) for run_code_xlam.py and check_consistency.py, with a fake model.

Run: python -m unittest interventions/test_xlam.py -v
"""

import io
import json
import os
import sys
import tempfile
import threading
import unittest
from contextlib import redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional

import openai

try:  # the HTTP library openai uses for its request/response types (httpx2 in openai >= 3)
    import httpx2 as http
except ImportError:  # older openai versions use httpx
    import httpx as http  # type: ignore[no-redef]

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# smolagents has no type stubs (no py.typed marker).
from smolagents import Model  # type: ignore[import-untyped]  # noqa: E402
from smolagents.models import (  # type: ignore[import-untyped]  # noqa: E402
    ChatMessage, ChatMessageToolCall, ChatMessageToolCallFunction, MessageRole,
)
from smolagents.monitoring import AgentLogger, LogLevel  # type: ignore[import-untyped]  # noqa: E402
from smolagents.utils import AgentGenerationError  # type: ignore[import-untyped]  # noqa: E402

import check_consistency  # noqa: E402
import run_code_xlam  # noqa: E402
import strict_score  # noqa: E402
from xlam_harness import coerce_value_lists, dedupe_calls, score, strict_reward  # noqa: E402

SYSTEM = "You are an expert in composing functions."  # the tasks' own system message

TASKS: List[Dict[str, Any]] = [
    {
        "responses_create_params": {
            "input": [{"role": "system", "content": SYSTEM},
                      {"role": "user", "content": "What is the weather in Paris in celsius?"}],
            "tools": [{"name": "get_weather", "description": "Weather in a city.",
                       "parameters": {"type": "object",
                                      "properties": {"city": {"type": "string"},
                                                     "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}},
                                      "required": ["city", "unit"]}}],
        },
        "expected_answers": [{"name": "get_weather", "arguments": {"city": "Paris", "unit": "celsius"}}],
    },
    {
        "responses_create_params": {
            "input": [{"role": "system", "content": SYSTEM},
                      {"role": "user", "content": "Average of the numbers 1, 2, 3."}],
            "tools": [{"name": "average", "description": "Average of numbers.",
                       "parameters": {"type": "object",
                                      "properties": {"numbers": {"type": "array", "items": {"type": "integer"}}},
                                      "required": ["numbers"]}}],
        },
        "expected_answers": [{"name": "average", "arguments": {"numbers": [1, 2, 3]}}],
    },
]


class FakeXlamModel(Model):
    """Answers from the task text: 1st step a tool call, 2nd step final_answer.

    For the 'numbers' task it alternates numbers="1,2,3" (text, wrong) and [1, 2, 3].
    """

    def __init__(self) -> None:
        super().__init__(model_id="fake")
        self.lock = threading.Lock()
        self.count: Dict[str, int] = {}
        self.system_prompts: List[str] = []

    def generate(self, messages: Any, stop_sequences: Optional[List[str]] = None,
                 response_format: Any = None, tools_to_call_from: Any = None, **kwargs: Any) -> ChatMessage:
        json_mode = tools_to_call_from is not None
        text = " ".join(str(m.content) for m in messages)
        first_step = not any(m.role == MessageRole.ASSISTANT for m in messages)
        if not first_step:
            if json_mode:
                return self._tool_call("final_answer", {"answer": "done"})
            return ChatMessage(role=MessageRole.ASSISTANT, content="<code>\nfinal_answer('done')\n</code>")
        with self.lock:
            self.system_prompts.append(str(messages[0].content))
            args: Dict[str, Any]
            if "Paris" in text:
                name, args = "get_weather", {"city": "Paris", "unit": "celsius"}
            else:
                n = self.count.get(f"numbers-{json_mode}", 0)
                self.count[f"numbers-{json_mode}"] = n + 1
                name, args = "average", {"numbers": "1,2,3" if n % 2 == 0 else [1, 2, 3]}
        if json_mode:
            return self._tool_call(name, args)
        code_args = ", ".join(f"{k}={v!r}" for k, v in args.items())
        return ChatMessage(role=MessageRole.ASSISTANT, content=f"<code>\nprint({name}({code_args}))\n</code>")

    @staticmethod
    def _tool_call(name: str, args: dict) -> ChatMessage:
        return ChatMessage(role=MessageRole.ASSISTANT, content="", tool_calls=[
            ChatMessageToolCall(id="c1", type="function",
                                function=ChatMessageToolCallFunction(name=name, arguments=args))])


def read_jsonl(path: str) -> List[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f]


class TestRunCodeXlam(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = self.tmp.name
        with open(f"{self.root}/xlam_30.jsonl", "w") as f:
            for t in TASKS:
                f.write(json.dumps(t) + "\n")
        self.model = FakeXlamModel()

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def run_main(self, *extra: str) -> str:
        out = io.StringIO()
        with redirect_stdout(out):
            run_code_xlam.main(["--root", self.root, "--workers", "1", *extra],
                               model_factory=lambda: self.model)
        return out.getvalue()

    def rows(self, setting: str, name: str = "rollouts") -> List[dict]:
        return read_jsonl(f"{self.root}/results/qwen3-4b/xlam_{setting}/{name}.jsonl")

    def test_all_settings_files_and_keys(self):
        out = self.run_main()
        print("\n" + out)
        for setting in run_code_xlam.SETTINGS:
            rolls, metas = self.rows(setting), self.rows(setting, "rollouts_meta")
            self.assertEqual(len(rolls), 6)  # 2 tasks x 3 runs
            self.assertEqual(set(rolls[0]), {"_ng_task_index", "_ng_rollout_index", "reward", "predicted_calls",
                                             "num_expected", "num_predicted", "num_correct",
                                             "input_tokens", "output_tokens",  # notebook keys, then extras:
                                             "reward_first_step", "num_correct_first_step",
                                             "predicted_calls_first_step", "reward_strict", "run_error"})
            self.assertTrue(all(r["run_error"] is None for r in rolls))
            self.assertEqual(set(metas[0]), {"_ng_task_index", "_ng_rollout_index", "model", "env",
                                             "intervention", "date", "num_retries", "extra_model_calls",
                                             "final_valid", "validation_errors"})
            for m in metas:
                self.assertEqual((m["num_retries"], m["validation_errors"], m["env"], m["intervention"]),
                                 (0, [], "xlam", setting))
                self.assertEqual(m["extra_model_calls"], 1)  # tool call step + final_answer step
            self.assertIn(f"{setting:9s} success rate", out)
            for r in rolls:  # one tool step, one call: all scores agree
                self.assertEqual(r["reward_first_step"], r["reward"])
                self.assertEqual(r["reward_strict"], r["reward"])
                self.assertEqual(r["predicted_calls_first_step"], r["predicted_calls"])
        self.assertEqual(out.count("first-step success rate"), 3)
        self.assertEqual(out.count("rollouts with run_error = 0"), 3)

    def test_scores(self):
        self.run_main()
        rewards = {s: [(r["_ng_task_index"], r["_ng_rollout_index"], r["reward"]) for r in self.rows(s)]
                   for s in run_code_xlam.SETTINGS}
        # numbers task: text "1,2,3" on rollouts 0 and 2 -> wrong, unless coerced
        self.assertEqual(sorted(rewards["code"]),
                         [(0, 0, 1.0), (0, 1, 1.0), (0, 2, 1.0), (1, 0, 0.0), (1, 1, 1.0), (1, 2, 0.0)])
        self.assertTrue(all(r == 1.0 for _, _, r in rewards["code_coerce_lists"]))
        calls = {(r["_ng_task_index"], r["_ng_rollout_index"]): r["predicted_calls"] for r in self.rows("code")}
        self.assertEqual(calls[(0, 0)], [{"name": "get_weather", "arguments": {"city": "Paris", "unit": "celsius"}}])
        self.assertEqual(calls[(1, 0)], [{"name": "average", "arguments": {"numbers": "1,2,3"}}])
        metas = {(m["_ng_task_index"], m["_ng_rollout_index"]): m for m in self.rows("code", "rollouts_meta")}
        self.assertFalse(metas[(1, 0)]["final_valid"])  # notebook's validate: wrong_type
        self.assertTrue(metas[(1, 1)]["final_valid"])

    def test_json_smol_records_requested_calls(self):
        self.run_main("--settings", "json_smol")
        calls = {(r["_ng_task_index"], r["_ng_rollout_index"]): r["predicted_calls"] for r in self.rows("json_smol")}
        # smolagents rejects the text argument itself, but the requested call is still scored
        self.assertEqual(calls[(1, 0)], [{"name": "average", "arguments": {"numbers": "1,2,3"}}])
        self.assertEqual(calls[(1, 1)], [{"name": "average", "arguments": {"numbers": [1, 2, 3]}}])

    def test_system_prompt_and_limit(self):
        self.run_main("--settings", "code", "--limit", "1", "--runs", "2")
        self.assertEqual(len(self.rows("code")), 2)
        self.assertTrue(all(SYSTEM in p for p in self.model.system_prompts))

    def test_resume(self):
        self.run_main("--settings", "code", "--runs", "2")
        out = self.run_main("--settings", "code", "--runs", "3")
        self.assertIn("code: 2 runs to do (4 already done)", out)
        rows = self.rows("code")
        self.assertEqual(sorted((r["_ng_task_index"], r["_ng_rollout_index"]) for r in rows),
                         [(i, k) for i in range(2) for k in range(3)])

    def test_coerce_lists_matches_notebook(self):
        self.assertEqual(coerce_value_lists("1,2,3"), [1, 2, 3])
        self.assertEqual(coerce_value_lists("7"), "7")  # numbers are not coerced in coerce_lists
        self.assertEqual(score([{"name": "a", "arguments": {"x": 1}}], [{"name": "a", "arguments": {"x": 1}}]), 1)


class SecondTryModel(FakeXlamModel):
    """Numbers task: 1st step numbers="1,2,3" (wrong), 2nd step [1, 2, 3] (right), then final_answer."""

    def generate(self, messages: Any, stop_sequences: Optional[List[str]] = None,
                 response_format: Any = None, tools_to_call_from: Any = None, **kwargs: Any) -> ChatMessage:
        step = 1 + sum(m.role == MessageRole.ASSISTANT for m in messages)
        text = " ".join(str(m.content) for m in messages)
        if "Paris" in text or step > 2:
            return super().generate(messages, stop_sequences, response_format, tools_to_call_from, **kwargs)
        numbers: Any = "1,2,3" if step == 1 else [1, 2, 3]
        if tools_to_call_from is not None:
            return self._tool_call("average", {"numbers": numbers})
        return ChatMessage(role=MessageRole.ASSISTANT, content=f"<code>\nprint(average(numbers={numbers!r}))\n</code>")


class ScriptedStepsModel(FakeXlamModel):
    """Step n makes the n-th call of `calls` (get_weather arguments); after them: final_answer,
    or nothing more if finish=False (the agent then reaches max steps)."""

    def __init__(self, calls: List[Dict[str, Any]], finish: bool = True) -> None:
        super().__init__()
        self.calls = calls
        self.finish = finish

    def generate(self, messages: Any, stop_sequences: Optional[List[str]] = None,
                 response_format: Any = None, tools_to_call_from: Any = None, **kwargs: Any) -> ChatMessage:
        step = 1 + sum(m.role == MessageRole.ASSISTANT for m in messages)
        json_mode = tools_to_call_from is not None
        if step <= len(self.calls):
            args = self.calls[step - 1]
            if json_mode:
                return self._tool_call("get_weather", args)
            code_args = ", ".join(f"{k}={v!r}" for k, v in args.items())
            return ChatMessage(role=MessageRole.ASSISTANT, content=f"<code>\nprint(get_weather({code_args}))\n</code>")
        if not self.finish:  # no final_answer call; also the answer smolagents asks for after max steps
            return ChatMessage(role=MessageRole.ASSISTANT, content="done")
        if json_mode:
            return self._tool_call("final_answer", {"answer": "done"})
        return ChatMessage(role=MessageRole.ASSISTANT, content="<code>\nfinal_answer('done')\n</code>")


PARIS = {"city": "Paris", "unit": "celsius"}
OSLO = {"city": "Oslo", "unit": "celsius"}
TWO_CALL_TASK = {
    "responses_create_params": {
        "input": [{"role": "system", "content": SYSTEM},
                  {"role": "user", "content": "Weather in Paris and in Oslo, in celsius?"}],
        "tools": TASKS[0]["responses_create_params"]["tools"],
    },
    "expected_answers": [{"name": "get_weather", "arguments": PARIS},
                         {"name": "get_weather", "arguments": OSLO}],
}


class TestScoring(unittest.TestCase):
    """Main = all steps de-duplicated; first-step and strict as extra keys."""

    def run_model(self, model: Model, tasks: List[dict], settings: List[str]) -> Dict[str, List[dict]]:
        with tempfile.TemporaryDirectory() as root:
            with open(f"{root}/xlam_30.jsonl", "w") as f:
                for t in tasks:
                    f.write(json.dumps(t) + "\n")
            out = io.StringIO()
            with redirect_stdout(out):
                run_code_xlam.main(["--root", root, "--workers", "1", "--runs", "1", "--settings", *settings],
                                   model_factory=lambda: model)
            self.summary = out.getvalue()
            print("\n" + self.summary)
            result = {}
            for setting in settings:
                d = f"{root}/results/qwen3-4b/xlam_{setting}"
                rolls, metas = read_jsonl(f"{d}/rollouts.jsonl"), read_jsonl(f"{d}/rollouts_meta.jsonl")
                result[setting] = [{**r, "meta": m} for r, m in zip(
                    sorted(rolls, key=lambda r: r["_ng_task_index"]), sorted(metas, key=lambda m: m["_ng_task_index"]))]
            return result

    def test_calls_split_over_steps_then_repeated(self):
        # step 1: Paris, step 2: Oslo, step 3: Paris again, never final_answer
        res = self.run_model(ScriptedStepsModel([PARIS, OSLO, PARIS], finish=False), [TWO_CALL_TASK],
                             ["code", "json_smol"])
        for setting, (r,) in res.items():
            with self.subTest(setting):
                self.assertEqual((r["reward"], r["reward_first_step"], r["reward_strict"]), (1.0, 0.0, 1.0))
                self.assertEqual(r["predicted_calls"], [{"name": "get_weather", "arguments": PARIS},
                                                        {"name": "get_weather", "arguments": OSLO}])  # repeat dropped
                self.assertEqual(r["num_predicted"], 2)
                self.assertEqual((r["num_correct"], r["num_correct_first_step"]), (2, 1))
                self.assertEqual(r["predicted_calls_first_step"], [{"name": "get_weather", "arguments": PARIS}])
                self.assertEqual(r["run_error"], "AgentMaxStepsError: Reached max steps.")
                self.assertTrue(r["meta"]["final_valid"])
        self.assertIn("first-step success rate = 0.000   strict success rate = 1.000   "
                      "rollouts with run_error = 1", self.summary)

    def test_wrong_extra_call(self):
        # step 1: right call, step 2: an extra wrong call, then final_answer
        res = self.run_model(ScriptedStepsModel([PARIS, {"city": "Paris", "unit": "fahrenheit"}]), [TASKS[0]],
                             ["code", "json_smol"])
        for setting, (r,) in res.items():
            with self.subTest(setting):
                self.assertEqual((r["reward"], r["reward_strict"], r["reward_first_step"]), (1.0, 0.0, 1.0))
                self.assertEqual(r["num_predicted"], 2)
                self.assertIsNone(r["run_error"])

    def test_wrong_then_right_and_coercion(self):
        res = self.run_model(SecondTryModel(), TASKS, list(run_code_xlam.SETTINGS))
        for setting in ("code", "json_smol"):
            with self.subTest(setting):
                r = res[setting][1]  # numbers task: "1,2,3" first, then [1, 2, 3]
                self.assertEqual((r["reward"], r["reward_first_step"], r["reward_strict"]), (1.0, 0.0, 0.0))
                self.assertEqual(r["predicted_calls"], [
                    {"name": "average", "arguments": {"numbers": "1,2,3"}},
                    {"name": "average", "arguments": {"numbers": [1, 2, 3]}},
                ])
                self.assertFalse(r["meta"]["final_valid"])  # the text call is a wrong_type
                self.assertEqual(r["meta"]["extra_model_calls"], 2)  # 3 steps
        # coerce_lists: both calls become [1, 2, 3] -> one call after de-duplication -> strict
        r = res["code_coerce_lists"][1]
        self.assertEqual(r["predicted_calls"], [{"name": "average", "arguments": {"numbers": [1, 2, 3]}}])
        self.assertEqual((r["reward"], r["reward_first_step"], r["reward_strict"]), (1.0, 1.0, 1.0))


class TestStrictScore(unittest.TestCase):
    def test_dedupe_and_strict_reward(self):
        a, b = {"name": "f", "arguments": {"x": 1}}, {"name": "f", "arguments": {"x": 2}}
        self.assertEqual(dedupe_calls([a, b, dict(a), b]), [a, b])
        self.assertEqual(strict_reward([a, a], [a]), 1.0)          # repeats are ignored
        self.assertEqual(strict_reward([a, b], [a]), 0.0)          # extra wrong call
        self.assertEqual(strict_reward([a], [a, b]), 0.0)          # missing call
        self.assertEqual(strict_reward([b, a], [a, b]), 1.0)       # order does not matter
        self.assertEqual(strict_reward([{"name": "f", "arguments": None}], [a]), 0.0)  # bad JSON

    def test_script_on_agent_and_notebook_settings(self):
        with tempfile.TemporaryDirectory() as root:
            write_tasks(root)
            model = FakeXlamModel()
            with redirect_stdout(io.StringIO()):
                run_code_xlam.main(["--root", root, "--workers", "1", "--settings", "code"],
                                   model_factory=lambda: model)
            # a notebook-style setting (only the notebook's keys): task 0 has an extra wrong call
            own = f"{root}/results/qwen3-4b/xlam_own"
            os.makedirs(own)
            extra = {"name": "get_weather", "arguments": {"city": "Paris", "unit": "fahrenheit"}}
            with open(f"{own}/rollouts.jsonl", "w") as f:
                for i, t in enumerate(TASKS):
                    for k in range(3):
                        calls = t["expected_answers"] + ([extra] if i == 0 else [])
                        f.write(json.dumps({"_ng_task_index": i, "_ng_rollout_index": k, "reward": 1.0,
                                            "predicted_calls": calls, "num_expected": 1,
                                            "num_predicted": len(calls), "num_correct": 1,
                                            "input_tokens": 0, "output_tokens": 0}) + "\n")
            out = io.StringIO()
            with redirect_stdout(out):
                strict_score.main(["--root", root])
            text = out.getvalue()
            print("\n" + text)
            self.assertIn("own                success = 1.000  strict = 0.500   pass^3 = 1.000  strict pass^3 = 0.500",
                          text)
            # agent setting: post-hoc strict equals the saved reward_strict
            path = f"{root}/results/qwen3-4b/xlam_code/rollouts.jsonl"
            saved = read_jsonl(path)
            s = strict_score.strict_scores(path, TASKS)
            self.assertAlmostEqual(s["strict_success"], sum(r["reward_strict"] for r in saved) / len(saved))
            self.assertIn("code               success = 0.667  strict = 0.667", text)


def write_tasks(root: str) -> None:
    with open(f"{root}/xlam_30.jsonl", "w") as f:
        for t in TASKS:
            f.write(json.dumps(t) + "\n")


class ModelsHandler(BaseHTTPRequestHandler):
    """Fake vLLM /v1/models endpoint."""

    def do_GET(self) -> None:  # noqa: N802 (http.server API)
        body = json.dumps({"data": [{"id": "Qwen/Qwen3-4B-Instruct-2507"}]}).encode()
        self.send_response(200 if self.path == "/v1/models" else 404)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args: Any) -> None:  # keep test output quiet
        pass


class RaisingModel(Model):
    """Every model call raises the given exception."""

    def __init__(self, error: Exception) -> None:
        super().__init__(model_id="fake")
        self.error = error

    def generate(self, messages: Any, stop_sequences: Optional[List[str]] = None,
                 response_format: Any = None, tools_to_call_from: Any = None, **kwargs: Any) -> ChatMessage:
        raise self.error


class NeverFinishModel(FakeXlamModel):
    """Always calls the tool again, never final_answer: the agent reaches max steps."""

    def generate(self, messages: Any, stop_sequences: Optional[List[str]] = None,
                 response_format: Any = None, tools_to_call_from: Any = None, **kwargs: Any) -> ChatMessage:
        if tools_to_call_from is not None:
            return self._tool_call("get_weather", {"city": "Paris", "unit": "celsius"})
        return ChatMessage(role=MessageRole.ASSISTANT,
                           content="<code>\nprint(get_weather(city='Paris', unit='celsius'))\n</code>")


REQUEST = http.Request("POST", "http://localhost:8000/v1/chat/completions")
SERVER_ERRORS = {
    "connection": openai.APIConnectionError(request=REQUEST),
    "timeout": openai.APITimeoutError(request=REQUEST),
    "http 500": openai.InternalServerError("server error", response=http.Response(500, request=REQUEST), body=None),
    "http 404": openai.NotFoundError("model not found", response=http.Response(404, request=REQUEST), body=None),
}


class TestErrorHandling(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = self.tmp.name
        write_tasks(self.root)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def results_written(self) -> List[str]:
        out = []
        for dirpath, _, files in os.walk(f"{self.root}/results"):
            out += [os.path.join(dirpath, f) for f in files]
        return out

    def test_preflight_unreachable_server(self):
        with self.assertRaises(SystemExit) as cm:
            run_code_xlam.main(["--root", self.root, "--api-base", "http://127.0.0.1:9/v1"])
        print("\n  " + str(cm.exception.code))
        self.assertIn("Pre-flight check failed: cannot get the model list", str(cm.exception.code))
        self.assertFalse(os.path.exists(f"{self.root}/results"))

    def test_preflight_unknown_model(self):
        server = ThreadingHTTPServer(("127.0.0.1", 0), ModelsHandler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{server.server_address[1]}/v1"
        try:
            run_code_xlam.check_server(base, "Qwen/Qwen3-4B-Instruct-2507")  # served: passes
            with self.assertRaises(SystemExit) as cm:
                run_code_xlam.main(["--root", self.root, "--api-base", base, "--model", "Qwen/Qwen3.5-4B"])
        finally:
            server.shutdown()
            server.server_close()
        print("\n  " + str(cm.exception.code))
        self.assertIn("model 'Qwen/Qwen3.5-4B' is not served", str(cm.exception.code))
        self.assertIn("Served models: Qwen/Qwen3-4B-Instruct-2507", str(cm.exception.code))
        self.assertFalse(os.path.exists(f"{self.root}/results"))

    def test_server_error_raises_and_writes_nothing(self):
        for name, error in SERVER_ERRORS.items():
            for setting in ("code", "json_smol"):
                with self.subTest(name, setting=setting):
                    with self.assertRaises(run_code_xlam.ServerCallError):
                        run_code_xlam.run_one(TASKS[0], setting, RaisingModel(error), SYSTEM)

        out = io.StringIO()
        with redirect_stdout(out), self.assertRaises(SystemExit) as cm:
            run_code_xlam.main(["--root", self.root, "--workers", "1", "--settings", "code"],
                               model_factory=lambda: RaisingModel(SERVER_ERRORS["http 500"]))
        print("\n  " + str(cm.exception.code))
        self.assertIn("Stopped in setting 'code': model server error (InternalServerError", str(cm.exception.code))
        self.assertEqual(self.results_written(), [])

    def test_agent_side_failure_is_written(self):
        out = io.StringIO()
        with redirect_stdout(out):
            run_code_xlam.main(["--root", self.root, "--workers", "1", "--runs", "1",
                                "--settings", "code", "json_smol"],
                               model_factory=lambda: NeverFinishModel())
        print("\n" + out.getvalue())
        for setting in ("code", "json_smol"):
            rows = read_jsonl(f"{self.root}/results/qwen3-4b/xlam_{setting}/rollouts.jsonl")
            self.assertEqual(len(rows), 2)
            self.assertTrue(all(r["run_error"] == "AgentMaxStepsError: Reached max steps." for r in rows))
            first = {r["_ng_task_index"]: r for r in rows}[0]
            self.assertEqual(first["reward"], 1.0)  # first answer was right; still scored
        self.assertEqual(out.getvalue().count("rollouts with run_error = 2"), 2)

    def test_other_model_exception_is_agent_side(self):
        r = run_code_xlam.run_one(TASKS[0], "code", RaisingModel(RuntimeError("bad output")), SYSTEM)
        self.assertEqual(r["extra_rollout_keys"]["run_error"].split(":")[0], "AgentGenerationError")
        self.assertEqual(r["calls"], [])

    def test_server_error_follows_wrapping(self):
        inner = SERVER_ERRORS["connection"]
        try:
            try:
                raise inner
            except openai.APIError as e:
                raise AgentGenerationError("Error while generating output",
                                           logger=AgentLogger(level=LogLevel.OFF)) from e
        except AgentGenerationError as wrapped:
            self.assertIs(run_code_xlam._server_error(wrapped), inner)
        refused = ConnectionRefusedError()
        self.assertIs(run_code_xlam._server_error(refused), refused)
        self.assertIsNone(run_code_xlam._server_error(RuntimeError("x")))


class TestCheckConsistency(unittest.TestCase):
    def test_report(self):
        with tempfile.TemporaryDirectory() as root:
            with open(f"{root}/xlam_30.jsonl", "w") as f:
                for t in TASKS:
                    f.write(json.dumps(t) + "\n")
            model = FakeXlamModel()
            with redirect_stdout(io.StringIO()):
                run_code_xlam.main(["--root", root, "--workers", "1", "--settings", "code", "code_coerce_lists"],
                                   model_factory=lambda: model)
            c = check_consistency.consistency(f"{root}/results/qwen3-4b/xlam_code/rollouts.jsonl")
            self.assertEqual(c, {"tasks": 2, "identical": 1, "differing": {1: 2}})
            out = io.StringIO()
            with redirect_stdout(out):
                check_consistency.main(["--root", root])
            print("\n" + out.getvalue())
            self.assertIn("code               identical across rollouts: 1/2 tasks", out.getvalue())
            self.assertIn("differ: task 1 (2 variants)", out.getvalue())
            self.assertIn("code_coerce_lists  identical across rollouts: 2/2 tasks", out.getvalue())

    def test_no_results(self):
        with tempfile.TemporaryDirectory() as root:
            out = io.StringIO()
            with redirect_stdout(out):
                check_consistency.main(["--root", root])
            self.assertIn("No rollouts.jsonl found", out.getvalue())


if __name__ == "__main__":
    unittest.main(verbosity=2)
