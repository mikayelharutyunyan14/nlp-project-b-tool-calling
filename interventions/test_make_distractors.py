"""Local tests (no GPU) for make_distractors.py.

Run: python -m unittest interventions/test_make_distractors.py -v
"""

import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from typing import Any, Dict, List

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from make_distractors import add_distractors, main  # noqa: E402


def tool(name: str) -> Dict[str, Any]:
    return {"name": name, "description": f"tool {name}",
            "parameters": {"x": {"type": "str", "description": "x"}}}


def make_tasks() -> List[Dict[str, Any]]:
    """6 tasks with 2 tools each; "shared" appears in tasks 0 and 1."""
    tasks = []
    for i in range(6):
        names = ["shared", f"t{i}"] if i < 2 else [f"t{i}a", f"t{i}b"]
        tasks.append({
            "responses_create_params": {"input": [{"role": "user", "content": f"question {i}"}],
                                        "tools": [tool(n) for n in names]},
            "expected_answers": [{"name": names[-1], "arguments": {"x": str(i)}}],
        })
    return tasks


def names(task: Dict[str, Any]) -> List[str]:
    return [t["name"] for t in task["responses_create_params"]["tools"]]


class TestAddDistractors(unittest.TestCase):
    def setUp(self) -> None:
        self.tasks = make_tasks()
        self.new = add_distractors(self.tasks, k=3, seed=0)

    def test_everything_but_tools_unchanged(self):
        self.assertEqual(len(self.new), len(self.tasks))
        for a, b in zip(self.tasks, self.new):
            self.assertEqual(b["expected_answers"], a["expected_answers"])
            self.assertEqual(b["responses_create_params"]["input"], a["responses_create_params"]["input"])
            self.assertEqual(set(b), set(a))

    def test_original_tools_kept_and_k_added(self):
        for a, b in zip(self.tasks, self.new):
            new_tools = b["responses_create_params"]["tools"]
            for t in a["responses_create_params"]["tools"]:
                self.assertIn(t, new_tools)
            self.assertEqual(len(new_tools), len(a["responses_create_params"]["tools"]) + 3)

    def test_no_duplicate_names(self):
        for b in self.new:
            self.assertEqual(len(names(b)), len(set(names(b))))
        # "shared" is in task 0 already: never added a second time
        self.assertEqual(names(self.new[0]).count("shared"), 1)

    def test_small_pool_adds_all(self):
        # 11 unique names; each pool has the 9 names a task lacks, so k=100 adds all of them
        new = add_distractors(self.tasks, k=100, seed=0)
        all_names = {n for t in self.tasks for n in names(t)}
        for b in new:
            self.assertEqual(set(names(b)), all_names)

    def test_same_seed_same_output(self):
        self.assertEqual(add_distractors(self.tasks, k=3, seed=0), self.new)
        self.assertEqual(add_distractors(self.tasks, k=3, seed=0), add_distractors(self.tasks, k=3, seed=0))

    def test_input_not_modified_and_copies(self):
        before = json.dumps(make_tasks())
        add_distractors(self.tasks, k=3, seed=0)
        self.assertEqual(json.dumps(self.tasks), before)
        self.new[0]["responses_create_params"]["tools"][0]["description"] = "changed"
        self.assertNotIn("changed", json.dumps(self.tasks))


class TestMain(unittest.TestCase):
    def test_cli_writes_jsonl(self):
        with tempfile.TemporaryDirectory() as d:
            inp, out = f"{d}/in.jsonl", f"{d}/out.jsonl"
            with open(inp, "w") as f:
                for t in make_tasks():
                    f.write(json.dumps(t) + "\n")
            buf = io.StringIO()
            with redirect_stdout(buf):
                main([inp, out, "--k", "2", "--seed", "1"])
            with open(out) as f:
                rows = [json.loads(line) for line in f]
            self.assertEqual(rows, add_distractors(make_tasks(), k=2, seed=1))
            self.assertIn("task   0: 2 -> 4 tools", buf.getvalue())
            self.assertEqual(buf.getvalue().count("tools"), 6)


if __name__ == "__main__":
    unittest.main()
