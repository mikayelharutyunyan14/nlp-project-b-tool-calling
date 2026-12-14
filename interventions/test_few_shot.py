"""Tests for interventions/few_shot.py. Run: python -m unittest interventions/test_few_shot.py -v"""

import ast
import json
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from few_shot import EXAMPLES, add_few_shot, code_call, few_shot_messages, few_shot_text  # noqa: E402
from retry import validate_tool_call, validate_tool_calls  # noqa: E402

BASE = "You are a helpful assistant."


class TestExamples(unittest.TestCase):
    def test_three_examples_cover_cases(self):
        self.assertEqual(len(EXAMPLES), 3)
        self.assertIn("enum", json.dumps(EXAMPLES[0]["tools"]))       # (1) enum
        self.assertGreater(len(EXAMPLES[1]["calls"]), 1)               # (2) parallel calls
        args = EXAMPLES[2]["calls"][0]["arguments"]                    # (3) optional left out, int
        self.assertNotIn("diet", args)
        self.assertIs(type(args["max_results"]), int)

    def test_example_calls_are_valid(self):
        for ex in EXAMPLES:
            for ok, err_type, msg in validate_tool_calls(ex["calls"], ex["tools"]):
                self.assertTrue(ok, msg)
            self.assertEqual(len(ex["results"]), len(ex["calls"]))

    def test_made_up_tools(self):
        names = {t["function"]["name"] for ex in EXAMPLES for t in ex["tools"]}
        self.assertEqual(names, {"translate_text", "get_local_time", "search_recipes"})


class TestPrompt(unittest.TestCase):
    def test_contains_all_examples(self):
        prompt = add_few_shot(BASE)
        print(f"\n--- prompt ({len(prompt)} chars) ---\n{prompt}\n---")
        self.assertTrue(prompt.startswith(BASE))
        self.assertIn("Here are examples of correct tool calls", prompt)
        for i, ex in enumerate(EXAMPLES, 1):
            self.assertIn(f"Example {i}", prompt)
            self.assertIn(ex["user"], prompt)
            for c in ex["calls"]:
                self.assertIn(json.dumps(c), prompt)

    def test_calls_in_prompt_parse_and_validate(self):
        lines = [ln for ln in few_shot_text().splitlines() if ln.startswith('{"name"')]
        self.assertEqual(len(lines), 4)  # 1 + 2 + 1 calls
        tools = [t for ex in EXAMPLES for t in ex["tools"]]
        for ln in lines:
            self.assertEqual(validate_tool_call(json.loads(ln), tools), (True, None, None))

    def test_n_limits_count(self):
        for n in range(4):
            text = few_shot_text(n)
            self.assertEqual(text.count("\nExample "), n)
        self.assertEqual(add_few_shot(BASE, n=0), BASE)
        self.assertEqual(few_shot_text(10), few_shot_text(3))
        self.assertNotIn("Example 2", add_few_shot(BASE, n=1))
        with self.assertRaises(ValueError):
            few_shot_text(-1)

    def test_empty_system_prompt(self):
        self.assertEqual(add_few_shot(""), few_shot_text())

    def test_short(self):
        # rough budget: ~4 chars per token -> under ~400 tokens of the 8192 context
        self.assertLess(len(few_shot_text()), 1600)


class TestCodeStyle(unittest.TestCase):
    def test_code_call(self):
        self.assertEqual(code_call(EXAMPLES[0]["calls"][0]),
                         'translate_text(text="good morning", target_language="german")')
        self.assertEqual(code_call({"name": "f", "arguments": {"a": 3, "b": True, "c": None, "d": [1]}}),
                         "f(a=3, b=True, c=None, d=[1])")

    def test_code_prompt(self):
        prompt = add_few_shot(BASE, style="code")
        print(f"\n--- code prompt ({len(prompt)} chars) ---\n{prompt}\n---")
        self.assertTrue(prompt.startswith(BASE))
        self.assertNotIn('{"name"', prompt)
        self.assertIn('get_local_time(city="Tokyo")', prompt)
        self.assertIn('search_recipes(ingredient="mushrooms", max_results=3)', prompt)
        self.assertEqual(add_few_shot(BASE, n=0, style="code"), BASE)
        self.assertEqual(few_shot_text(1, style="code").count("\nExample "), 1)
        self.assertLess(len(few_shot_text(style="code")), 1600)

    def test_code_lines_are_valid_python_and_match_calls(self):
        names = {c["name"] for ex in EXAMPLES for c in ex["calls"]}
        lines = [ln for ln in few_shot_text(style="code").splitlines() if ln.split("(")[0] in names]
        expected = [c for ex in EXAMPLES for c in ex["calls"]]
        self.assertEqual(len(lines), len(expected))
        for line, call in zip(lines, expected):
            node = ast.parse(line, mode="eval").body
            assert isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            self.assertEqual(node.func.id, call["name"])
            self.assertEqual({k.arg: ast.literal_eval(k.value) for k in node.keywords}, call["arguments"])

    def test_json_default_unchanged_and_bad_style(self):
        self.assertEqual(add_few_shot(BASE), add_few_shot(BASE, style="json"))
        with self.assertRaisesRegex(ValueError, "Unknown style 'xml'"):
            few_shot_text(style="xml")


class TestMessages(unittest.TestCase):
    def test_well_formed(self):
        msgs = few_shot_messages()
        self.assertEqual([m["role"] for m in msgs], [
            "user", "assistant", "tool", "assistant",
            "user", "assistant", "tool", "tool", "assistant",
            "user", "assistant", "tool", "assistant",
        ])
        pending = set()
        for m in msgs:
            self.assertIn("content", m)
            if m["role"] == "assistant" and "tool_calls" in m:
                self.assertEqual(pending, set())
                for tc in m["tool_calls"]:
                    self.assertEqual(tc["type"], "function")
                    self.assertIsInstance(tc["function"]["arguments"], str)  # JSON string
                    json.loads(tc["function"]["arguments"])
                    pending.add(tc["id"])
            elif m["role"] == "tool":
                self.assertIn(m["tool_call_id"], pending)  # answers an open call
                pending.discard(m["tool_call_id"])
                json.loads(m["content"])
            else:
                self.assertEqual(pending, set())  # every call answered before moving on
        ids = [tc["id"] for m in msgs for tc in m.get("tool_calls", [])]
        self.assertEqual(len(ids), len(set(ids)))

    def test_message_calls_valid(self):
        tools = [t for ex in EXAMPLES for t in ex["tools"]]
        calls = [tc["function"] for m in few_shot_messages() for tc in m.get("tool_calls", [])]
        self.assertTrue(all(ok for ok, _, _ in validate_tool_calls(calls, tools)))

    def test_n_and_copies(self):
        self.assertEqual(few_shot_messages(0), [])
        self.assertEqual(sum(m["role"] == "user" for m in few_shot_messages(2)), 2)
        few_shot_messages()[0]["content"] = "changed"
        self.assertEqual(few_shot_messages()[0]["content"], EXAMPLES[0]["user"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
