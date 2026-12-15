"""Local tests (no GPU) for text_parse.py.

Run: python -m unittest interventions/test_text_parse.py -v
"""

import os
import sys
import unittest
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from text_parse import parse_calls_from_text, with_text_parse  # noqa: E402

A = {"name": "search", "arguments": {"q": "cat videos"}}
B = {"name": "search", "arguments": {"q": "tech news"}}


class TestParse(unittest.TestCase):
    def test_plain_list_after_text(self):
        text = 'Sure, here are the calls: [{"name": "search", "arguments": {"q": "cat videos"}}, ' \
               '{"name": "search", "arguments": {"q": "tech news"}}]'
        self.assertEqual(parse_calls_from_text(text), [A, B])

    def test_json_code_block(self):
        text = '```json\n[{"name": "search", "arguments": {"q": "cat videos"}}]\n```'
        self.assertEqual(parse_calls_from_text(text), [A])

    def test_misspelled_tags(self):
        for prefix in ["functs", "funcuntions", "Function calls: "]:
            text = prefix + '[{"name": "search", "arguments": {"q": "cat videos"}}]'
            self.assertEqual(parse_calls_from_text(text), [A], prefix)
        self.assertEqual(parse_calls_from_text('func([{"name": "search", "arguments": {"q": "cat videos"}}])'), [A])

    def test_openai_wrapper_and_string_arguments(self):
        text = '[{"type": "function", "function": {"name": "search", "arguments": "{\\"q\\": \\"cat videos\\"}"}}]'
        self.assertEqual(parse_calls_from_text(text), [A])

    def test_parameters_key_and_separate_objects(self):
        text = '{"name": "search", "parameters": {"q": "cat videos"}} then {"name": "search", "arguments": {"q": "tech news"}}'
        self.assertEqual(parse_calls_from_text(text), [A, B])

    def test_no_call(self):
        for text in ["", "Function calls: [] are not required.", 'I will call search with {"q": "x"}',
                     '[{"name": ["search"], "arguments": [["x"]]}]', '[{"name": "search", "arguments": "not json"}]']:
            self.assertEqual(parse_calls_from_text(text), [], text)


class TestWrapper(unittest.TestCase):
    def test_fallback_only_without_tool_calls(self):
        text = '[{"name": "search", "arguments": {"q": "tech news"}}]'
        native = with_text_parse(lambda m, t: (SimpleNamespace(content=text), [A], "u"))
        self.assertEqual(native([], [])[1], [A])
        fallback = with_text_parse(lambda m, t: (SimpleNamespace(content=text), [], "u"))
        self.assertEqual(fallback([], []), (SimpleNamespace(content=text), [B], "u"))
        empty = with_text_parse(lambda m, t: (SimpleNamespace(content=None), [], "u"))
        self.assertEqual(empty([], [])[1], [])


if __name__ == "__main__":
    unittest.main()
