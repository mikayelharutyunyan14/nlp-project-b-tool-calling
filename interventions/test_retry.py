"""Tests for interventions/retry.py. Run: python -m unittest interventions/test_retry.py -v"""

import json
import os
import sys
import unittest
import warnings

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from retry import (  # noqa: E402
    BAD_JSON, EXTRA_ARGUMENT, INVALID_ENUM, MISSING_ARGUMENT, UNKNOWN_TOOL, WRONG_TYPE,
    call_with_retry, validate_tool_call, validate_tool_calls,
)

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string"},
                    "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                    "days": {"type": "integer"},
                },
                "required": ["city", "unit"],
            },
        },
    },
    {   # bare format (no "type"/"function" wrapper)
        "name": "search",
        "description": "Search the web.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "tags": {"type": "array", "items": {"type": "string"}},
                "safe": {"type": "boolean"},
            },
            "required": ["query"],
        },
    },
]


def call(name, args):
    return {"name": name, "arguments": args}


class TestValidate(unittest.TestCase):
    def check(self, tool_call, expected_type):
        ok, err_type, msg = validate_tool_call(tool_call, TOOLS)
        print(f"\n  {expected_type or 'valid'}: {msg}")
        self.assertEqual(ok, expected_type is None)
        self.assertEqual(err_type, expected_type)
        return msg

    def test_valid_json_string(self):
        self.check(call("get_weather", '{"city": "Paris", "unit": "celsius"}'), None)

    def test_valid_dict_and_openai_shape(self):
        self.check({"function": call("search", {"query": "x", "tags": ["a"], "safe": True})}, None)

    def test_valid_empty_string_args(self):
        tools = [{"name": "ping", "parameters": {"type": "object", "properties": {}}}]
        self.assertEqual(validate_tool_call(call("ping", ""), tools), (True, None, None))

    def test_bad_json(self):
        self.check(call("get_weather", '{"city": "Paris", "unit": '), BAD_JSON)

    def test_args_not_object(self):
        self.check(call("get_weather", '["Paris"]'), BAD_JSON)

    def test_unknown_tool(self):
        msg = self.check(call("get_wether", {"city": "Paris"}), UNKNOWN_TOOL)
        self.assertIn("get_weather, search", msg)

    def test_missing_argument(self):
        msg = self.check(call("get_weather", {"city": "Paris"}), MISSING_ARGUMENT)
        self.assertEqual(
            msg,
            "Tool 'get_weather' is missing required argument 'unit'. "
            "Allowed values: celsius, fahrenheit.",
        )

    def test_extra_argument(self):
        msg = self.check(call("get_weather", {"city": "Paris", "unit": "celsius", "lang": "fr"}),
                         EXTRA_ARGUMENT)
        self.assertIn("'lang'", msg)

    def test_wrong_type(self):
        self.check(call("get_weather", {"city": "Paris", "unit": "celsius", "days": "3"}), WRONG_TYPE)

    def test_wrong_type_bool_and_array_items(self):
        self.check(call("search", {"query": "x", "safe": "yes"}), WRONG_TYPE)
        msg = self.check(call("search", {"query": "x", "tags": ["a", 2]}), WRONG_TYPE)
        self.assertIn("'tags.1' should be of type string", msg)
        self.check(call("get_weather", {"city": "P", "unit": "celsius", "days": True}), WRONG_TYPE)

    def test_invalid_enum(self):
        msg = self.check(call("get_weather", {"city": "Paris", "unit": "kelvin"}), INVALID_ENUM)
        self.assertIn("celsius, fahrenheit", msg)

    def test_multiple_errors(self):
        msg = self.check(call("get_weather", {"unit": "kelvin", "x": 1}), MISSING_ARGUMENT)
        self.assertIn("kelvin", msg)
        self.assertIn("'x'", msg)


XLAM_TOOLS = [{
    "name": "find_hotels",
    "description": "xLAM-style type names.",
    "parameters": {
        "type": "object",
        "properties": {
            "city": {"type": "str"},
            "nights": {"type": "int"},
            "budget": {"type": "float, optional"},
            "pets": {"type": "bool, optional"},
            "stars": {"type": "List[int], optional"},
            "tags": {"type": "list"},
            "filters": {"type": "dict, optional"},
            "coords": {"type": "tuple, optional"},
            "extra": {"type": "any, optional"},
            "weird": {"type": "SomeCustomType, optional"},
            "nested": {"type": "Optional[List[str]]"},
        },
        "required": ["city", "nights", "tags", "budget"],  # budget is ", optional" -> optional
    },
}]


class TestXlamTypes(unittest.TestCase):
    def check(self, args, expected_type, contains=None):
        ok, err_type, msg = validate_tool_call(call("find_hotels", args), XLAM_TOOLS)
        print(f"\n  {expected_type or 'valid'}: {msg}")
        self.assertEqual(err_type, expected_type)
        self.assertEqual(ok, expected_type is None)
        if contains:
            self.assertIn(contains, msg)

    def test_valid_full(self):
        self.check({"city": "Rome", "nights": 2, "budget": 99, "pets": False, "stars": [3, 4],
                    "tags": ["a", 1], "filters": {"wifi": True}, "coords": [1.0, 2.0],
                    "extra": object, "weird": [1], "nested": ["x"]}, None)

    def test_optional_suffix_makes_optional(self):
        self.check({"city": "Rome", "nights": 2, "tags": []}, None)  # budget not needed
        self.check({"city": "Rome", "nights": 2, "tags": [], "budget": None}, None)

    def test_required_still_required(self):
        self.check({"city": "Rome", "tags": []}, MISSING_ARGUMENT, "'nights'")

    def test_int_str_bool_float(self):
        self.check({"city": "Rome", "nights": "2", "tags": []}, WRONG_TYPE, "type integer")
        self.check({"city": 5, "nights": 2, "tags": []}, WRONG_TYPE, "type string")
        self.check({"city": "R", "nights": 2, "tags": [], "pets": "no"}, WRONG_TYPE, "type boolean")
        self.check({"city": "R", "nights": 2, "tags": [], "budget": "cheap"}, WRONG_TYPE, "type number")

    def test_list_item_type(self):
        self.check({"city": "R", "nights": 2, "tags": [], "stars": [3, "4"]}, WRONG_TYPE,
                   "'stars.1' should be of type integer")
        self.check({"city": "R", "nights": 2, "tags": "a,b"}, WRONG_TYPE, "type array")
        self.check({"city": "R", "nights": 2, "tags": [], "nested": [1]}, WRONG_TYPE,
                   "'nested.0' should be of type string")

    def test_dict_and_tuple(self):
        self.check({"city": "R", "nights": 2, "tags": [], "filters": "wifi"}, WRONG_TYPE, "type object")
        self.check({"city": "R", "nights": 2, "tags": [], "coords": "1,2"}, WRONG_TYPE, "type array")

    def test_extra_argument_still_detected(self):
        self.check({"city": "R", "nights": 2, "tags": [], "foo": 1}, EXTRA_ARGUMENT, "'foo'")


# Real-looking tools from the xLAM dataset (flat "parameters", no "properties").
FLAT_TOOLS = [
    {
        "name": "live_giveaways_by_type",
        "description": "Retrieve live giveaways from the GamerPower API based on the specified type.",
        "parameters": {
            "type": {"description": "The type of giveaways to retrieve (e.g., game, loot, beta).",
                     "type": "str", "default": "game"},
        },
    },
    {
        "name": "get_stock_quote",
        "description": "Fetch the latest price for a stock symbol.",
        "parameters": {
            "symbol": {"description": "Ticker symbol, e.g. AAPL.", "type": "str"},
            "days": {"description": "Number of past days to include.", "type": "int"},
            "exchanges": {"description": "Exchanges to search.", "type": "List[str], optional"},
            "adjusted": {"description": "Return adjusted prices.", "type": "bool", "default": True},
        },
    },
]


class TestFlatXlam(unittest.TestCase):
    def check(self, name, args, expected_type, contains=None):
        ok, err_type, msg = validate_tool_call(call(name, json.dumps(args)), FLAT_TOOLS)
        print(f"\n  flat {expected_type or 'valid'}: {msg}")
        self.assertEqual(err_type, expected_type)
        self.assertEqual(ok, expected_type is None)
        if contains:
            self.assertIn(contains, msg)

    def test_valid(self):
        self.check("get_stock_quote", {"symbol": "AAPL", "days": 5, "exchanges": ["NYSE"],
                                       "adjusted": False}, None)

    def test_optional_omitted(self):
        self.check("get_stock_quote", {"symbol": "AAPL", "days": 5}, None)  # ", optional" + default
        self.check("live_giveaways_by_type", {}, None)  # default only

    def test_arg_named_type(self):
        self.check("live_giveaways_by_type", {"type": "loot"}, None)
        self.check("live_giveaways_by_type", {"type": 3}, WRONG_TYPE, "'type' should be of type string")

    def test_missing_required(self):
        self.check("get_stock_quote", {"symbol": "AAPL"}, MISSING_ARGUMENT,
                   "missing required argument 'days'")

    def test_wrong_type(self):
        self.check("get_stock_quote", {"symbol": "AAPL", "days": "5"}, WRONG_TYPE,
                   "'days' should be of type integer")
        self.check("get_stock_quote", {"symbol": "AAPL", "days": 5, "exchanges": "NYSE"}, WRONG_TYPE,
                   "type array")

    def test_extra_argument(self):
        self.check("get_stock_quote", {"symbol": "AAPL", "days": 5, "currency": "USD"}, EXTRA_ARGUMENT,
                   "Allowed arguments: symbol, days, exchanges, adjusted.")

    def test_retry_with_flat_tools(self):
        model = FakeModel([call("get_stock_quote", {"symbol": "AAPL"}),
                           call("get_stock_quote", {"symbol": "AAPL", "days": 1})])
        r = call_with_retry(model, FLAT_TOOLS)
        self.assertEqual((r.ok, r.retries, r.error_types), (True, 1, [MISSING_ARGUMENT]))

    def test_json_schema_not_treated_as_flat(self):
        no_args = [{"name": "ping", "parameters": {"type": "object", "properties": {}}}]
        self.assertEqual(validate_tool_call(call("ping", {}), no_args), (True, None, None))
        ok, t, _ = validate_tool_call(call("ping", {"type": "x"}), no_args)
        self.assertEqual(t, EXTRA_ARGUMENT)
        no_type = [{"name": "f", "parameters": {"properties": {"q": {"type": "string"}}, "required": ["q"]}}]
        self.assertEqual(validate_tool_call(call("f", {}), no_type)[1], MISSING_ARGUMENT)


CLASH_TOOLS = [{
    "name": "clashy",
    "parameters": {
        "type": "object",
        "properties": {
            "model_config": {"type": "string"},
            "_id": {"type": "integer"},
            "json": {"type": "string", "enum": ["yes", "no"]},
            "schema": {"type": "string"},
            "copy": {"type": "boolean"},
            "dict": {"type": "str, optional"},
        },
        "required": ["model_config", "_id", "json", "schema", "copy"],
    },
}]
CLASH_OK = {"model_config": "m", "_id": 1, "json": "yes", "schema": "s", "copy": True}


class TestNameClashes(unittest.TestCase):
    def test_valid_no_warnings(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            self.assertEqual(validate_tool_call(call("clashy", CLASH_OK), CLASH_TOOLS), (True, None, None))
            self.assertEqual(
                validate_tool_call(call("clashy", {**CLASH_OK, "dict": "d"}), CLASH_TOOLS),
                (True, None, None))

    def test_missing_shows_real_name(self):
        args = {k: v for k, v in CLASH_OK.items() if k != "_id"}
        ok, t, msg = validate_tool_call(call("clashy", args), CLASH_TOOLS)
        print("\n ", msg)
        self.assertEqual((ok, t), (False, MISSING_ARGUMENT))
        self.assertIn("'_id'", msg)

    def test_wrong_type_and_enum_show_real_name(self):
        ok, t, msg = validate_tool_call(call("clashy", {**CLASH_OK, "json": "maybe", "copy": "y"}),
                                        CLASH_TOOLS)
        print("\n ", msg)
        self.assertEqual(t, INVALID_ENUM)
        self.assertIn("for 'json'", msg)
        self.assertIn("'copy' should be of type boolean", msg)

    def test_internal_names_are_extra(self):
        ok, t, msg = validate_tool_call(call("clashy", {**CLASH_OK, "a0": "x"}), CLASH_TOOLS)
        self.assertEqual(t, EXTRA_ARGUMENT)
        self.assertIn("'a0'", msg)
        self.assertNotIn("a1", msg.replace("'a0'", ""))  # allowed list shows real names


class TestMultipleCalls(unittest.TestCase):
    def test_validate_tool_calls(self):
        results = validate_tool_calls(
            [GOOD, call("nope", {}), call("get_weather", {"city": "P", "unit": "K"})], TOOLS)
        self.assertEqual([r[1] for r in results], [None, UNKNOWN_TOOL, INVALID_ENUM])
        self.assertEqual(validate_tool_calls([], TOOLS), [])

    def test_retry_with_list(self):
        first = [GOOD, call("nope", {}), call("get_weather", {"city": "P", "unit": "K", "x": 1})]
        model = FakeModel([first, [GOOD, GOOD]])
        r = call_with_retry(model, TOOLS)
        print("\n  feedback sent:\n" + model.feedback[1])
        self.assertEqual((r.ok, r.retries), (True, 1))
        self.assertEqual(r.error_types, [UNKNOWN_TOOL, INVALID_ENUM])
        self.assertEqual(r.error_types_per_attempt, [[UNKNOWN_TOOL, INVALID_ENUM]])
        fb = model.feedback[1]
        self.assertIn("2 of 3 tool calls", fb)
        self.assertIn("Call 2: Unknown tool 'nope'", fb)
        self.assertIn("Call 3:", fb)
        self.assertIn("'x'", fb)
        self.assertNotIn("Call 1:", fb)

    def test_list_gives_up(self):
        model = FakeModel([[GOOD, "garbage"], [call("x", {})], [GOOD, call("get_weather", "{")]])
        r = call_with_retry(model, TOOLS)
        self.assertFalse(r.ok)
        self.assertEqual(r.retries, 2)
        self.assertEqual(r.error_types_per_attempt, [[BAD_JSON], [UNKNOWN_TOOL], [BAD_JSON]])
        self.assertEqual(r.error_types, [BAD_JSON, UNKNOWN_TOOL, BAD_JSON])

    def test_empty_list_is_no_call(self):
        r = call_with_retry(FakeModel([[]]), TOOLS)
        self.assertEqual((r.ok, r.retries, r.error_types), (True, 0, []))


class FakeModel:
    """Returns pre-set tool calls in order and records the feedback it got."""

    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.feedback = []

    def __call__(self, feedback):
        self.feedback.append(feedback)
        return self.outputs.pop(0)


GOOD = call("get_weather", json.dumps({"city": "Paris", "unit": "celsius"}))


class TestRetry(unittest.TestCase):
    def test_valid_first_try(self):
        model = FakeModel([GOOD])
        r = call_with_retry(model, TOOLS)
        self.assertEqual((r.ok, r.retries, r.error_types), (True, 0, []))
        self.assertEqual(model.feedback, [None])

    def test_fixed_after_one_retry(self):
        model = FakeModel([call("get_weather", {"city": "Paris"}), GOOD])
        r = call_with_retry(model, TOOLS)
        self.assertEqual((r.ok, r.retries, r.error_types), (True, 1, [MISSING_ARGUMENT]))
        print("\n  feedback sent:", model.feedback[1])
        self.assertIn("missing required argument 'unit'", model.feedback[1])

    def test_gives_up_after_two_retries(self):
        bad = [call("get_weather", "{oops"), call("weather", {}),
               call("get_weather", {"city": "P", "unit": "kelvin"}), GOOD]
        model = FakeModel(bad)
        r = call_with_retry(model, TOOLS)
        self.assertFalse(r.ok)
        self.assertEqual(r.retries, 2)
        self.assertEqual(r.error_types, [BAD_JSON, UNKNOWN_TOOL, INVALID_ENUM])
        self.assertEqual(len(model.outputs), 1)  # 4th output never requested
        print("\n  log:", json.dumps(r.to_dict())[:200], "...")

    def test_no_tool_call(self):
        r = call_with_retry(FakeModel([None]), TOOLS)
        self.assertEqual((r.ok, r.tool_call, r.retries), (True, None, 0))


if __name__ == "__main__":
    unittest.main(verbosity=2)
