"""Strict score, computed post-hoc for every results/<model-folder>/xlam_<setting>/rollouts.jsonl
(also the notebook's own settings), from "predicted_calls" and the expected answers in xlam_30.jsonl.

Strict: 1.0 only if the de-duplicated predicted calls equal the expected calls as a multiset
(nothing missing, no extra wrong call). Lenient: the "reward" saved in the file.

    !python interventions/strict_score.py                          # Drive, qwen3-4b
    !python interventions/strict_score.py --model-folder other --root /path/to/project-b
"""

import argparse
import glob
import json
import os
import sys
from typing import Dict, List, Optional

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from xlam_harness import load_tasks, strict_reward  # noqa: E402

DRIVE_ROOT = "/content/drive/MyDrive/project-b"


def _pass_k(by_task: Dict[int, List[float]]) -> float:
    """Share of tasks where every rollout succeeded."""
    return sum(all(v == 1.0 for v in vals) for vals in by_task.values()) / len(by_task)


def strict_scores(rollouts_path: str, tasks: List[dict]) -> Dict[str, float]:
    """Lenient and strict success rate and pass^k of one rollouts.jsonl; k = rollouts per task."""
    with open(rollouts_path) as f:
        rows = [json.loads(line) for line in f]
    lenient: Dict[int, List[float]] = {}
    strict: Dict[int, List[float]] = {}
    for r in rows:
        i = r["_ng_task_index"]
        lenient.setdefault(i, []).append(r["reward"])
        strict.setdefault(i, []).append(strict_reward(r["predicted_calls"], tasks[i]["expected_answers"]))
    return {
        "rollouts": len(rows), "tasks": len(lenient), "k": max(len(v) for v in lenient.values()),
        "success": sum(v == 1.0 for vals in lenient.values() for v in vals) / len(rows),
        "strict_success": sum(v == 1.0 for vals in strict.values() for v in vals) / len(rows),
        "pass_k": _pass_k(lenient), "strict_pass_k": _pass_k(strict),
    }


def main(argv: Optional[List[str]] = None) -> None:
    """Print lenient and strict scores of every xlam_<setting> folder of one model."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default=DRIVE_ROOT)
    p.add_argument("--model-folder", default="qwen3-4b")
    p.add_argument("--tasks", default=None, help="tasks file (default: <root>/xlam_30.jsonl)")
    args = p.parse_args(argv)

    tasks = load_tasks(args.tasks or f"{args.root}/xlam_30.jsonl")
    paths = sorted(glob.glob(f"{args.root}/results/{args.model_folder}/xlam_*/rollouts.jsonl"))
    if not paths:
        print(f"No rollouts.jsonl found under {args.root}/results/{args.model_folder}/")
    for path in paths:
        setting = os.path.basename(os.path.dirname(path))[len("xlam_"):]
        s = strict_scores(path, tasks)
        k = s["k"]
        print(f"{setting:18s} success = {s['success']:.3f}  strict = {s['strict_success']:.3f}   "
              f"pass^{k} = {s['pass_k']:.3f}  strict pass^{k} = {s['strict_pass_k']:.3f}   "
              f"({s['rollouts']} runs, {s['tasks']} tasks)")


if __name__ == "__main__":
    main()
