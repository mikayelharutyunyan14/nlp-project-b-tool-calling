"""Failure taxonomy + charts for xLAM rollouts (Person C: analysis).

What it does
  1. Reads the task file (xlam_30.jsonl) and one rollouts.jsonl per setting.
  2. Labels every FAILED rollout with rule-based failure types.
  3. Writes: failures_xlam.csv (all failures), handcheck_xlam.csv (random sample to label by hand),
     taxonomy_counts_xlam.csv, fig_success_rate_xlam.png, fig_failure_types_xlam.png.

Run (Colab or laptop), for example:
  python failure_taxonomy_xlam.py --tasks xlam_30.jsonl --out analysis_out \
      --run "No fix=results/qwen3-4b/xlam_own/rollouts.jsonl" \
      --run "Few-shot=results/qwen3-4b/xlam_fewshot/rollouts.jsonl" \
      --reference "Gym baseline=results/qwen3-4b/xlam_baseline/rollouts.jsonl"

Failure labels (a run can have several; the PRIMARY label is the first that applies in this order):
  no_tool_call      the model made no function call (stopped early / answered in text)
  wrong_tool        called a tool that was not expected
  missing_call      fewer calls than expected
  extra_call        more calls than expected
  over_coercion     a text value that must stay text (an ID, a code) was turned into a number/list by our
                    coercion fix; only appears in the coercion settings
  wrong_value       an argument value is different from the expected one (invented or misread value)
  missing_argument  an expected argument is absent
  extra_argument    an argument that was not expected (usually an optional one)
  type_mismatch     right value but wrong type, e.g. "2" instead of 2 or "[1, 2]" instead of a list
  unexplained       failed according to the reward, but none of the rules above fits
Not seen so far (single-step tasks): malformed JSON, looping. They are counted as 0 when absent.
"""
import argparse, collections, csv, json, os, random, re

# ---------------------------------------------------------------- labelling
PRIORITY = ["no_tool_call", "wrong_tool", "missing_call", "extra_call", "over_coercion", "wrong_value",
            "missing_argument", "extra_argument", "type_mismatch", "unexplained"]


def coerce_value(v):
    """Same generic clean-up as the notebook: text that is really a number/list becomes one."""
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


def arg_distance(p, e):
    keys = set(p["arguments"]) | set(e["arguments"])
    return sum(p["arguments"].get(k, object()) != e["arguments"].get(k, object()) for k in keys)


def label_failure(pred, exp):
    if not pred:
        return {"no_tool_call"}
    labels = set()
    en = collections.Counter(e["name"] for e in exp)
    pn = collections.Counter(p["name"] for p in pred)
    missing, extra = en - pn, pn - en
    if missing and extra:
        labels.add("wrong_tool")
    elif missing:
        labels.add("missing_call")
    elif extra:
        labels.add("extra_call")
    used = set()
    for e in exp:
        cands = [(i, p) for i, p in enumerate(pred) if i not in used and p["name"] == e["name"]]
        if not cands:
            continue
        i, p = min(cands, key=lambda ip: arg_distance(ip[1], e))
        used.add(i)
        pk, ek = set(p["arguments"]), set(e["arguments"])
        if pk - ek: labels.add("extra_argument")
        if ek - pk: labels.add("missing_argument")
        for k in pk & ek:
            pv, ev = p["arguments"][k], e["arguments"][k]
            if pv != ev:
                if coerce_value(pv) == ev:
                    labels.add("type_mismatch")
                elif isinstance(ev, str) and pv == coerce_value(ev):
                    labels.add("over_coercion")
                else:
                    labels.add("wrong_value")
    return labels or {"unexplained"}


def primary(labels):
    return next(l for l in PRIORITY if l in labels)

# ---------------------------------------------------------------- stats
def load_rows(path):
    return [json.loads(l) for l in open(path)]


def per_task(rows):
    d = collections.defaultdict(list)
    for r in rows:
        d[r["_ng_task_index"]].append(int(r["reward"] >= 1.0))
    return d


def bootstrap_ci(d, n=5000, seed=1):
    rng = random.Random(seed)
    tasks = list(d)
    vals = []
    for _ in range(n):
        s = [rng.choice(tasks) for _ in tasks]
        vals.append(sum(sum(d[t]) for t in s) / sum(len(d[t]) for t in s))
    vals.sort()
    return vals[int(0.025 * n)], vals[int(0.975 * n)]

# ---------------------------------------------------------------- charts
SURFACE, INK, INK2, GRID = "#ffffff", "#191919", "#666666", "#e6e6e6"
SERIES = {"no_tool_call": "#8e6bd8", "type_mismatch": "#257de0", "wrong_value": "#f47230", "extra_argument": "#00b894",
          "over_coercion": "#f2a600", "other": "#ee7fac"}
NICE = {"no_tool_call": "No tool call (answered in text)", "type_mismatch": "Wrong type (text instead of number/list)", "wrong_value": "Wrong or invented value",
        "extra_argument": "Extra argument", "over_coercion": "Text turned into a number by our coercion fix", "other": "Other (wrong tool, missing call/argument)"}


def make_charts(summary, failcounts, out, model_title, tag=""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK, "axes.edgecolor": GRID})

    # ---- chart 1: success rate with 95% CI (one measure, one axis)
    labels = [s["label"] for s in summary][::-1]
    fig, ax = plt.subplots(figsize=(9, 0.62 * len(labels) + 1.6), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    for y, s in enumerate(summary[::-1]):
        col = "#8a8a8a" if s["reference"] else SERIES["type_mismatch"]
        ax.plot([s["lo"], s["hi"]], [y, y], color=col, lw=2, solid_capstyle="round", zorder=2)
        ax.scatter([s["rate"]], [y], s=70, color=col, zorder=3, edgecolor=SURFACE, linewidth=2)
        ax.text(1.02, y, f"{s['rate']:.3f}  [{s['lo']:.2f}, {s['hi']:.2f}]", va="center", ha="left",
                fontsize=10, color=INK, transform=ax.get_yaxis_transform())
    ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels, fontsize=10.5)
    ax.set_xlim(0, 1); ax.set_ylim(-0.6, len(labels) - 0.4)
    ax.set_xlabel("Success rate (all expected calls correct), 95% bootstrap interval over tasks", fontsize=9.5)
    ax.xaxis.grid(True, color=GRID, lw=1); ax.set_axisbelow(True)
    for sp in ("top", "right", "left"): ax.spines[sp].set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.suptitle(f"Success rate by setting ({model_title}, xLAM, 30 tasks x 3 runs)", x=0.02, ha="left",
                 fontsize=12.5, fontweight="bold", color=INK)
    if any(x["reference"] for x in summary):
        fig.text(0.02, 0.01, "Grey = Gym's own baseline, shown only as a cross-check (different harness).", fontsize=8.5, color=INK2)
    fig.subplots_adjust(left=0.31, right=0.79, top=0.86, bottom=0.2 if len(labels) < 8 else 0.14)
    fig.savefig(os.path.join(out, f"fig_success_rate_xlam{tag}.png"), dpi=200, facecolor=SURFACE)
    plt.close(fig)

    # ---- chart 2: failed runs by primary failure type (fixed colour order)
    order = ["no_tool_call", "type_mismatch", "wrong_value", "extra_argument", "over_coercion", "other"]
    fig, ax = plt.subplots(figsize=(9, 0.62 * len(failcounts) + 1.9), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    names = [f["label"] for f in failcounts][::-1]
    left = [0] * len(names)
    for cat in order:
        vals = [f["groups"].get(cat, 0) for f in failcounts][::-1]
        if not any(vals):
            continue
        ax.barh(names, vals, left=left, color=SERIES[cat], edgecolor=SURFACE, linewidth=2, height=0.58, label=NICE[cat], zorder=3)
        for i, v in enumerate(vals):
            if v >= 3:
                ax.text(left[i] + v / 2, i, str(v), ha="center", va="center", fontsize=9, color="#ffffff" if cat in ("no_tool_call", "type_mismatch", "wrong_value") else INK, fontweight="bold", zorder=4)
        left = [l + v for l, v in zip(left, vals)]
    ax.set_xlabel("Number of failed runs (out of 90 per setting)", fontsize=9.5)
    ax.xaxis.grid(True, color=GRID, lw=1); ax.set_axisbelow(True)
    for sp in ("top", "right", "left"): ax.spines[sp].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="upper center", bbox_to_anchor=(0.4, -0.22), ncol=1, frameon=False, fontsize=9)
    fig.suptitle(f"Why runs fail ({model_title}, xLAM)", x=0.02, ha="left", fontsize=12.5, fontweight="bold", color=INK)
    fig.subplots_adjust(left=0.31, right=0.96, top=0.88, bottom=0.33)
    fig.savefig(os.path.join(out, f"fig_failure_types_xlam{tag}.png"), dpi=200, facecolor=SURFACE)
    plt.close(fig)

# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--run", action="append", default=[], help='"Label=path/to/rollouts.jsonl"')
    ap.add_argument("--reference", action="append", default=[], help="same format; drawn in grey")
    ap.add_argument("--out", default="analysis_out")
    ap.add_argument("--title", default="Qwen3-4B")
    ap.add_argument("--handcheck", type=int, default=30)
    ap.add_argument("--tag", default="", help="suffix for output names, e.g. phi4mini -> failures_xlam_phi4mini.csv")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    tag = "_" + a.tag if a.tag else ""
    tasks = [json.loads(l) for l in open(a.tasks)]

    specs = [(s.split("=", 1)[0], s.split("=", 1)[1], True) for s in a.reference] + \
            [(s.split("=", 1)[0], s.split("=", 1)[1], False) for s in a.run]
    summary, failcounts, all_fail = [], [], []
    for label, path, ref in specs:
        rows = load_rows(path)
        d = per_task(rows)
        lo, hi = bootstrap_ci(d)
        rate = sum(sum(v) for v in d.values()) / sum(len(v) for v in d.values())
        summary.append({"label": label, "rate": rate, "lo": lo, "hi": hi, "reference": ref})
        groups = collections.Counter()
        for r in rows:
            if r["reward"] >= 1.0:
                continue
            t = tasks[r["_ng_task_index"]]
            labs = label_failure(r["predicted_calls"], t["expected_answers"])
            prim = primary(labs)
            groups[prim if prim in SERIES else "other"] += 1
            user = [m["content"] for m in t["responses_create_params"]["input"] if m["role"] == "user"][0]
            all_fail.append({"setting": label, "task": r["_ng_task_index"], "run": r["_ng_rollout_index"],
                             "request": user[:160].replace("\n", " "),
                             "expected": json.dumps(t["expected_answers"])[:300],
                             "predicted": json.dumps(r["predicted_calls"])[:300],
                             "auto_labels": "; ".join(sorted(labs, key=PRIORITY.index)), "auto_primary": prim,
                             "human_label": "", "notes": ""})
        if not ref:
            failcounts.append({"label": label, "groups": dict(groups)})

    cols = ["setting", "task", "run", "request", "expected", "predicted", "auto_labels", "auto_primary",
            "human_label", "notes"]  # fixed list, so a run with no failures still writes a valid (empty) file
    with open(os.path.join(a.out, f"failures_xlam{tag}.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(all_fail)
    rng = random.Random(0)
    own = [r for r in all_fail if r["setting"] not in [s[0] for s in specs if s[2]]]
    sample = rng.sample(own, min(a.handcheck, len(own)))
    with open(os.path.join(a.out, f"handcheck_xlam{tag}.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(sample)
    cnt = collections.Counter((r["setting"], r["auto_primary"]) for r in all_fail)
    with open(os.path.join(a.out, f"taxonomy_counts_xlam{tag}.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["setting"] + PRIORITY + ["total_failed_runs"])
        for label, _, _ in specs:
            row = [cnt.get((label, p), 0) for p in PRIORITY]
            w.writerow([label] + row + [sum(row)])
    make_charts(summary, failcounts, a.out, a.title, tag)
    print("Wrote files to", a.out)
    for s in summary:
        print("{:36s} {:.3f} [{:.2f}, {:.2f}]".format(s["label"], s["rate"], s["lo"], s["hi"]))


if __name__ == "__main__":
    main()
