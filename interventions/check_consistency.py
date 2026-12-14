"""How consistent are rollouts? For each results/<model-folder>/xlam_<setting>/rollouts.jsonl,
count tasks whose predicted_calls are identical across all rollouts, and list the others.

    !python interventions/check_consistency.py                          # Drive, qwen3-4b
    !python interventions/check_consistency.py --model-folder other --root /path/to/project-b
"""

import argparse
import glob
import json
import os
from typing import Any, Dict, List, Optional

DRIVE_ROOT = "/content/drive/MyDrive/project-b"


def consistency(rollouts_path: str) -> Dict[str, Any]:
    """{"tasks", "identical", "differing": {task_index: number of distinct predicted_calls}}."""
    by_task: Dict[int, List[str]] = {}
    with open(rollouts_path) as f:
        for line in f:
            r = json.loads(line)
            by_task.setdefault(r["_ng_task_index"], []).append(json.dumps(r["predicted_calls"], sort_keys=True))
    differing = {t: len(set(v)) for t, v in sorted(by_task.items()) if len(set(v)) > 1}
    return {"tasks": len(by_task), "identical": len(by_task) - len(differing), "differing": differing}


def main(argv: Optional[List[str]] = None) -> None:
    """Print the consistency of every xlam_<setting> folder of one model."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default=DRIVE_ROOT)
    p.add_argument("--model-folder", default="qwen3-4b")
    args = p.parse_args(argv)

    paths = sorted(glob.glob(f"{args.root}/results/{args.model_folder}/xlam_*/rollouts.jsonl"))
    if not paths:
        print(f"No rollouts.jsonl found under {args.root}/results/{args.model_folder}/")
    for path in paths:
        setting = os.path.basename(os.path.dirname(path))[len("xlam_"):]
        c = consistency(path)
        print(f"{setting:18s} identical across rollouts: {c['identical']}/{c['tasks']} tasks")
        if c["differing"]:
            print("    differ: " + ", ".join(f"task {t} ({n} variants)" for t, n in c["differing"].items()))


if __name__ == "__main__":
    main()
