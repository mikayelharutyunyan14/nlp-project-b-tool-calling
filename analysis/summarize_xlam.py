"""Summary table and all-models chart for the xLAM runs (Person C: analysis).

Reads one rollouts.jsonl per setting, for each model, and writes
  results_summary_xlam_all_models.csv   success rate, 95% CI, change vs no fix (paired CI), first-step score,
                                        strict score, pass^3 and the number of runs that hit the step limit
  fig_success_all_models_xlam.png       one panel per model, success rate with 95% CI, dashed line = no fix

Run (from the folder that contains results/):
  python summarize_xlam.py --results results --out analysis_out

Folder layout expected: results/<model>/xlam_<setting>/rollouts.jsonl
Definitions: success = reward 1 (lenient). first-step = reward_first_step (agent settings, otherwise the
normal reward). strict = reward_strict (agent settings, otherwise the normal reward). pass^3 = share of
tasks where all 3 runs succeed. CIs: bootstrap over tasks (5000 resamples, seed 1); the change vs no fix
resamples the same tasks for both settings.
"""
import argparse, collections, csv, json, os, random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

MODELS = [("qwen3-4b", "Qwen3-4B"), ("phi4-mini", "Phi-4-mini"), ("granite-4-micro", "Granite 4.0 Micro")]
SETTINGS = [("own", "No fix"), ("textparse", "Text parse (fallback)"), ("fewshot", "Few-shot"),
            ("retry", "Validation + retry"), ("coerce", "Coercion"),
            ("coerce_lists", "Coercion, lists only (exploratory)"), ("code", "Code agent (smolagents)"),
            ("json_smol", "JSON agent (smolagents)"), ("code_coerce_lists", "Code + list coercion (exploratory)")]


def load(path, key="reward"):
    d = collections.defaultdict(list)
    maxsteps = 0
    for line in open(path):
        r = json.loads(line)
        v = r.get(key)
        if v is None:
            v = r["reward"]
        d[r["_ng_task_index"]].append(int(v >= 1.0))
        if "MaxSteps" in str(r.get("run_error")):
            maxsteps += 1
    return d, maxsteps


def mean(d, tasks):
    return sum(sum(d[t]) for t in tasks) / sum(len(d[t]) for t in tasks)


def ci(d, n=5000, seed=1):
    rng = random.Random(seed)
    tasks = list(d)
    vals = sorted(mean(d, [rng.choice(tasks) for _ in tasks]) for _ in range(n))
    return vals[int(0.025 * n)], vals[int(0.975 * n)]


def diff_ci(d, base, n=5000, seed=1):
    rng = random.Random(seed)
    tasks = list(d)
    vals = []
    for _ in range(n):
        s = [rng.choice(tasks) for _ in tasks]
        vals.append(mean(d, s) - mean(base, s))
    vals.sort()
    return vals[int(0.025 * n)], vals[int(0.975 * n)]


SHORT = {"No fix": "No fix", "Text parse (fallback)": "Text parse", "Few-shot": "Few-shot",
         "Validation + retry": "Validation + retry", "Coercion": "Coercion",
         "Coercion, lists only (exploratory)": "Coercion, lists only*", "Code agent (smolagents)": "Code agent",
         "JSON agent (smolagents)": "JSON agent", "Code + list coercion (exploratory)": "Code agent + lists*"}


def make_chart(rows, path):
    INK, INK2, GRID, BLUE = "#191919", "#666666", "#e6e6e6", "#257de0"
    labels = [SHORT[l] for _, l in SETTINGS]
    fig, axes = plt.subplots(1, 3, figsize=(13, 5.6), sharey=True)
    fig.suptitle("xLAM: success rate by model and setting (30 tasks x 3 runs)", x=0.01, ha="left",
                 fontsize=15, fontweight="bold", color=INK)
    for ax, (_, name) in zip(axes, MODELS):
        mine = {r["setting"]: r for r in rows if r["model"] == name}
        for i, (_, label) in enumerate(SETTINGS):
            r = mine.get(label)
            if r is None:
                continue
            ax.plot([r["ci_low"], r["ci_high"]], [i, i], color=BLUE, lw=2.4, solid_capstyle="round", zorder=2)
            ax.plot(r["success_rate"], i, "o", color=BLUE, ms=8, mec="white", mew=1.5, zorder=3)
            ax.text(1.04, i, f"{r['success_rate']:.2f}", va="center", fontsize=10, color=INK)
        if "No fix" in mine:
            ax.axvline(mine["No fix"]["success_rate"], color="#999999", ls="--", lw=1.3, zorder=1)
        ax.set_xlim(0, 1)
        ax.set_ylim(len(SETTINGS) - 0.4, -0.6)
        ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.xaxis.grid(True, color=GRID, lw=1.2)
        ax.set_axisbelow(True)
        ax.set_title(name, loc="left", fontsize=13, fontweight="bold", color=INK)
        ax.set_xlabel("Success rate (95% interval over tasks)", fontsize=9.5, color=INK2)
        ax.tick_params(axis="x", colors=INK2, length=0)
        ax.tick_params(axis="y", length=0)
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
    axes[0].set_yticks(range(len(SETTINGS)))
    axes[0].set_yticklabels(labels, fontsize=11, color=INK)
    fig.text(0.01, 0.01, "Dashed line = no fix for that model. * exploratory (chosen after seeing errors). "
             "Code/JSON agent scores count all agent steps, de-duplicated. Qwen has no text-parse run.",
             fontsize=8.5, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="analysis_out")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows = []
    for folder, name in MODELS:
        base = None
        for sfolder, label in SETTINGS:
            p = os.path.join(a.results, folder, "xlam_" + sfolder, "rollouts.jsonl")
            if not os.path.exists(p):
                continue
            d, ms = load(p)
            if sfolder == "own":
                base = d
            lo, hi = ci(d)
            tasks = list(d)
            if base is None:  # this model has no "No fix" run, so there is nothing to compare with
                diff, dl, dh = "", "", ""
            else:
                diff = round(mean(d, tasks) - mean(base, tasks), 3)
                dl, dh = (round(v, 3) for v in diff_ci(d, base))
            rows.append({"model": name, "setting": label, "success_rate": round(mean(d, tasks), 3),
                         "ci_low": round(lo, 3), "ci_high": round(hi, 3),
                         "diff_vs_no_fix": diff, "diff_ci_low": dl, "diff_ci_high": dh,
                         "first_step_success": round(mean(load(p, "reward_first_step")[0], tasks), 3),
                         "strict_success": round(mean(load(p, "reward_strict")[0], tasks), 3),
                         "pass_3": round(sum(all(v) for v in d.values()) / len(d), 3),
                         "runs_hit_max_steps": ms if sfolder in ("code", "json_smol", "code_coerce_lists") else ""})
    cols = ["model", "setting", "success_rate", "ci_low", "ci_high", "diff_vs_no_fix", "diff_ci_low", "diff_ci_high",
            "first_step_success", "strict_success", "pass_3", "runs_hit_max_steps"]
    with open(os.path.join(a.out, "results_summary_xlam_all_models.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    make_chart(rows, os.path.join(a.out, "fig_success_all_models_xlam.png"))
    print("wrote", len(rows), "rows and the chart")


if __name__ == "__main__":
    main()
