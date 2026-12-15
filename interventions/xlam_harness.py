"""Shared xLAM harness pieces, so new settings are directly comparable to the notebook.

Copied from notebooks/interventions_xlam.ipynb (cell "Step 4. The code"):
chat_tools, user_text, PYTYPES, type_ok, validate, coerce_value, coerce_call,
coerce_value_lists, score: copied exactly.
load_tasks, base_system, run_setting, summarize: the notebook's code, with its
globals (TASKS_FILE, ROOT, MODEL_FOLDER, RUNS, worker count) turned into
parameters and files closed after reading. Output files and keys are unchanged.

run_setting(setting, tasks, run_one, ...) writes
<root>/results/<model_folder>/xlam_<setting>/rollouts.jsonl and rollouts_meta.jsonl,
resumable: (task, rollout) pairs already in rollouts.jsonl are skipped.
run_one(task) must return the notebook's result dict: calls, reward,
num_expected, num_correct, retries, model_calls, errs, in_tok, out_tok, final_valid.
Optional "extra_rollout_keys" (dict) are added to the rollout after the notebook's keys;
summarize() prints extra lines for agent settings (rollouts with "reward_first_step").

Not from the notebook: dedupe_calls and strict_reward (strict metric, also used by
strict_score.py for the notebook's own settings).
"""

import datetime
import json
import os
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Dict, List, Optional


# ---------------------------------------------------------------- loading (notebook, parameterized)

def load_tasks(tasks_file: str) -> List[dict]:
    """Notebook: tasks = [json.loads(l) for l in open(TASKS_FILE)] (here the file is closed)."""
    with open(tasks_file) as f:
        return [json.loads(l) for l in f]


def base_system(tasks: List[dict]) -> str:
    """Notebook: BASE_SYSTEM = tasks[0]["responses_create_params"]["input"][0]["content"]"""
    return tasks[0]["responses_create_params"]["input"][0]["content"]


# ---------------------------------------------------------------- copied exactly from the notebook

def chat_tools(task):
    return [{"type": "function", "function": {"name": t["name"], "description": t.get("description", ""),
             "parameters": t["parameters"]}} for t in task["responses_create_params"]["tools"]]

def user_text(task):
    return [m for m in task["responses_create_params"]["input"] if m["role"] == "user"][0]["content"]

PYTYPES = {"string": str, "integer": int, "number": (int, float), "boolean": bool, "array": list, "object": dict}

def type_ok(v, t):
    if not isinstance(t, str) or t not in PYTYPES:
        return True
    if t in ("integer", "number") and isinstance(v, bool):
        return False
    return isinstance(v, PYTYPES[t])

def validate(calls, tools):
    """Return a list of {type, detail}. Types: bad_json, unknown_tool, missing_argument, wrong_type, bad_enum_value"""
    errs, by = [], {t["function"]["name"]: t["function"] for t in tools}
    for c in calls:
        if c["arguments"] is None:
            errs.append({"type": "bad_json", "detail": f"tool={c['name']}"}); continue
        if c["name"] not in by:
            errs.append({"type": "unknown_tool", "detail": c["name"]}); continue
        schema = by[c["name"]]["parameters"] or {}
        props = schema.get("properties", {})
        for r in schema.get("required", []):
            if r not in c["arguments"]:
                errs.append({"type": "missing_argument", "detail": f"tool={c['name']}, missing={r}"})
        for k, v in c["arguments"].items():
            p = props.get(k)
            if not isinstance(p, dict):
                continue
            if "enum" in p and v not in p["enum"]:
                errs.append({"type": "bad_enum_value", "detail": f"tool={c['name']}, arg={k}, value={v}"})
            if not type_ok(v, p.get("type")):
                errs.append({"type": "wrong_type", "detail": f"tool={c['name']}, arg={k}, expected={p.get('type')}"})
    return errs

def coerce_value(v):
    """Generic clean-up: text that is really a number or a list becomes one.
    Known risk: an ID like "123456" would also become a number."""
    if not isinstance(v, str):
        return v
    t = v.strip()
    try:
        x = json.loads(t)
        if isinstance(x, (int, float, list, dict)) and not isinstance(x, bool):
            return x
    except Exception:
        pass
    if re.fullmatch(r"[\d.\-\s]+(,[\d.\-\s]+)+", t):
        return [float(p) if "." in p else int(p) for p in t.split(",")]
    return v

def coerce_call(c):
    return {"name": c["name"], "arguments": {k: coerce_value(v) for k, v in c["arguments"].items()}}

def coerce_value_lists(v):
    r = coerce_value(v)
    return r if isinstance(r, (list, dict)) else v

def score(pred, exp):
    """Same rule as the baseline: every expected call must be matched by name + exact arguments."""
    used, correct = set(), 0
    for p in pred:
        for i, e in enumerate(exp):
            if i not in used and p["name"] == e["name"] and p["arguments"] == e["arguments"]:
                used.add(i); correct += 1; break
    return correct


# ---------------------------------------------------------------- strict metric (new, not in the notebook)

def dedupe_calls(calls: List[dict]) -> List[dict]:
    """Drop repeated calls (same name + same arguments), keeping the first occurrence order."""
    seen, out = set(), []
    for c in calls:
        key = (c["name"], json.dumps(c["arguments"], sort_keys=True, default=str))
        if key not in seen:
            seen.add(key)
            out.append(c)
    return out


def strict_reward(pred: List[dict], exp: List[dict]) -> float:
    """1.0 only if the de-duplicated predicted calls equal the expected calls as a multiset
    (nothing missing, no extra wrong call); same name/argument equality as score()."""
    pred = dedupe_calls(pred)
    return 1.0 if len(pred) == len(exp) and score(pred, exp) == len(exp) else 0.0


# ---------------------------------------------------------------- writing and summary (notebook, parameterized)

def setting_dir(root: str, model_folder: str, setting: str) -> str:
    """Notebook: f"{ROOT}/results/{MODEL_FOLDER}/xlam_{setting}" """
    return f"{root}/results/{model_folder}/xlam_{setting}"


def run_setting(setting: str, tasks: List[dict], run_one: Callable[[dict], Dict[str, Any]],
                root: str, model_folder: str, runs: int = 3, workers: int = 4,
                today: Optional[str] = None) -> None:
    """Notebook's run_setting: run every (task, rollout) not yet written, append rollouts + meta."""
    today = today or datetime.date.today().isoformat()
    lock = threading.Lock()
    out_dir = setting_dir(root, model_folder, setting)
    os.makedirs(out_dir, exist_ok=True)
    roll_path, meta_path = f"{out_dir}/rollouts.jsonl", f"{out_dir}/rollouts_meta.jsonl"
    done = set()
    if os.path.exists(roll_path):                       # resume after a disconnect
        with open(roll_path) as f:
            for l in f:
                r = json.loads(l); done.add((r["_ng_task_index"], r["_ng_rollout_index"]))
    jobs = [(i, k) for i in range(len(tasks)) for k in range(runs) if (i, k) not in done]
    print(f"{setting}: {len(jobs)} runs to do ({len(done)} already done)")

    def work(job):
        i, k = job
        res = run_one(tasks[i])
        roll = {"_ng_task_index": i, "_ng_rollout_index": k, "reward": res["reward"],
                "predicted_calls": res["calls"], "num_expected": res["num_expected"],
                "num_predicted": len(res["calls"]), "num_correct": res["num_correct"],
                "input_tokens": res["in_tok"], "output_tokens": res["out_tok"],
                **res.get("extra_rollout_keys", {})}
        meta = {"_ng_task_index": i, "_ng_rollout_index": k, "model": model_folder, "env": "xlam",
                "intervention": setting, "date": today, "num_retries": res["retries"],
                "extra_model_calls": res["model_calls"] - 1, "final_valid": res["final_valid"],
                "validation_errors": res["errs"]}
        with lock:
            with open(roll_path, "a") as f: f.write(json.dumps(roll) + "\n")
            with open(meta_path, "a") as f: f.write(json.dumps(meta) + "\n")

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(work, jobs))


def summarize(setting: str, root: str, model_folder: str, runs: int = 3) -> None:
    """Notebook's summarize: print success rate and pass^runs for one setting."""
    with open(f"{setting_dir(root, model_folder, setting)}/rollouts.jsonl") as f:
        rows = [json.loads(l) for l in f]
    by: Dict[int, List[bool]] = {}
    for r in rows: by.setdefault(r["_ng_task_index"], []).append(r["reward"] == 1.0)
    succ = sum(r["reward"] == 1.0 for r in rows) / len(rows)
    passk = sum(all(v) for v in by.values()) / len(by)
    print(f"{setting:9s} success rate = {succ:.3f}   pass^{runs} = {passk:.3f}   ({len(rows)} runs, {len(by)} tasks)")
    if all("reward_first_step" in r for r in rows):  # agent settings (run_code_xlam.py)
        def rate(key: str) -> float:
            return sum(r[key] == 1.0 for r in rows) / len(rows)
        print(f"{'':9s} first-step success rate = {rate('reward_first_step'):.3f}   "
              f"strict success rate = {rate('reward_strict'):.3f}   "
              f"rollouts with run_error = {sum(r['run_error'] is not None for r in rows)}")
