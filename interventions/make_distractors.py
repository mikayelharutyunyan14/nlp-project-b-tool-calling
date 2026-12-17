"""Make a "distractor tools" version of xLAM tasks: add k tools from other tasks to each task.

    python interventions/make_distractors.py IN.jsonl OUT.jsonl --k 10 --seed 0

For each task (in file order) the pool is the tools of all other tasks (in file order),
skipping names the task already has and names already in the pool. k tools are sampled
from the pool, deep-copied, added to the task's tools, and the list is shuffled.
Prompt and expected_answers are unchanged.
"""

import argparse
import copy
import json
import random
from typing import Any, Dict, List, Optional


def add_distractors(tasks: List[Dict[str, Any]], k: int = 10, seed: int = 0) -> List[Dict[str, Any]]:
    """New tasks (deep copies) with up to k distractor tools each."""
    rng = random.Random(seed)
    out = []
    for i, task in enumerate(tasks):
        tools = task["responses_create_params"]["tools"]
        names = {t["name"] for t in tools}
        pool: List[Dict[str, Any]] = []
        for j, other in enumerate(tasks):
            if j == i:
                continue
            for t in other["responses_create_params"]["tools"]:
                if t["name"] not in names:
                    names.add(t["name"])
                    pool.append(t)
        extra = rng.sample(pool, min(k, len(pool)))
        new_tools = list(tools) + [copy.deepcopy(t) for t in extra]
        rng.shuffle(new_tools)
        new_task = copy.deepcopy(task)
        new_task["responses_create_params"]["tools"] = copy.deepcopy(new_tools)
        out.append(new_task)
    return out


def main(argv: Optional[List[str]] = None) -> None:
    """Read IN.jsonl, write OUT.jsonl, print tools per task before and after."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("inp", metavar="IN.jsonl")
    p.add_argument("out", metavar="OUT.jsonl")
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)

    with open(args.inp) as f:
        tasks = [json.loads(line) for line in f if line.strip()]
    new = add_distractors(tasks, args.k, args.seed)
    with open(args.out, "w") as f:
        for t in new:
            f.write(json.dumps(t) + "\n")
    for i, (a, b) in enumerate(zip(tasks, new)):
        print(f"task {i:3d}: {len(a['responses_create_params']['tools'])} -> "
              f"{len(b['responses_create_params']['tools'])} tools")


if __name__ == "__main__":
    main()
