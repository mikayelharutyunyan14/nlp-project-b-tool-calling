"""Failure taxonomy + charts for tau2 rollouts (Person C: analysis). Companion to failure_taxonomy_xlam.py (xLAM).

tau2 tasks are multi-turn conversations (airline and retail domains). A run succeeds when reward == 1,
i.e. the final database state matches the gold state (and, for some tasks, required information was
communicated). Everything needed is inside each rollouts.jsonl line (messages, gold actions, reward_info),
so no separate task file is needed.

Run (Colab or laptop), for example:
  python failure_taxonomy_tau2.py --out analysis_out_tau2 --title "Qwen3-4B" \
      --run "No fix=results/qwen3-4b/tau2_baseline/rollouts.jsonl" \
      --run "Validation + retry (built-in)=results/qwen3-4b/tau2_retry/rollouts.jsonl"

Writes: failures_tau2.csv (every failed run, with a readable summary), handcheck_tau2.csv (all failures,
or a random sample if there are more than --handcheck), taxonomy_counts_tau2.csv, fig_success_rate_tau2.png,
fig_failure_types_tau2.png.

Failure labels. A failed run can have several; the PRIMARY label is the first that applies in this order:
  wrong_tool           the agent used a database-changing tool that the gold solution never uses (wrong tool,
                       or an action the policy forbids, e.g. cancelling a booking that may not be cancelled)
  stopped_early        the gold solution needs a database-changing call but the agent never attempted it
                       (it only asked questions or gave information, and the conversation ended)
  hallucinated_arguments  a database-changing call used an ID or value that never appeared earlier in the
                       conversation (not said by the user, not returned by a tool): the agent made it up
  wrong_arguments      the agent called the right changing tool, but with arguments that differ from gold
  looping              the same call with identical arguments was made 3 or more times
  duplicate_write      a changing tool was called more often than in the gold solution (repeated or redone update)
  missing_information  a required piece of information was not communicated to the user
  tool_error           the environment returned an error for a call (bad arguments, unknown id/tool)
  unexplained          reward < 1 but none of the rules above fits
Also recorded for every failed run: tool_error (as a secondary label) and the user's last signal
(STOP / TRANSFER / OUT-OF-SCOPE).
Not seen in the current data: malformed JSON (the serving layer parses calls before the environment sees them).
"""
import argparse, collections, csv, json, os, random

WRITE_TOOLS = {
    # airline
    "book_reservation", "cancel_reservation", "send_certificate", "update_reservation_baggages",
    "update_reservation_flights", "update_reservation_passengers",
    # retail
    "cancel_pending_order", "exchange_delivered_order_items", "modify_pending_order_address",
    "modify_pending_order_items", "modify_pending_order_payment", "modify_user_address",
    "return_delivered_order_items",
}
PRIORITY = ["wrong_tool", "stopped_early", "hallucinated_arguments", "wrong_arguments", "looping", "duplicate_write",
            "missing_information", "tool_error", "unexplained"]


# ---------------------------------------------------------------- reading one rollout
def agent_calls(res):
    return [c for m in res["messages"] if m["role"] == "assistant" and m.get("tool_calls") for c in m["tool_calls"]]


def user_signal(res):
    users = [m for m in res["messages"] if m["role"] == "user" and m.get("content")]
    last = users[-1]["content"] if users else ""
    for tag in ("###STOP###", "###TRANSFER###", "###OUT-OF-SCOPE###"):
        if tag in last:
            return tag.strip("#")
    return "none"


def leaves(v):
    if isinstance(v, dict):
        for x in v.values(): yield from leaves(x)
    elif isinstance(v, list):
        for x in v: yield from leaves(x)
    elif isinstance(v, (str, int)) and not isinstance(v, bool):
        yield str(v)


def hallucinated(res):
    """True if a changing call contains an ID-like value (5+ characters with a digit) that never appeared
    in any earlier message or tool result."""
    seen = ""
    for m in res["messages"]:
        for c in (m.get("tool_calls") or []) if m["role"] == "assistant" else []:
            if c["name"] in WRITE_TOOLS:
                for v in leaves(c["arguments"]):
                    if len(v) >= 5 and any(ch.isdigit() for ch in v) and v not in seen:
                        return True
        seen += " " + str(m.get("content") or "")
        for c in m.get("tool_calls") or []:
            seen += " " + json.dumps(c["arguments"])
    return False


def label_run(r):
    res = r["result"]
    ri = res["reward_info"]
    calls = agent_calls(res)
    checks = ri.get("action_checks") or []
    gold_writes = collections.Counter(a["action"]["name"] for a in checks if a["action"]["name"] in WRITE_TOOLS)
    got_writes = collections.Counter(c["name"] for c in calls if c["name"] in WRITE_TOOLS)
    labels = set()

    if any(n not in gold_writes for n in got_writes):
        labels.add("wrong_tool")
    if gold_writes and not any(n in got_writes for n in gold_writes):
        labels.add("stopped_early")
    for a in checks:
        n = a["action"]["name"]
        if n in WRITE_TOOLS and not a["action_match"] and n in got_writes:
            labels.add("wrong_arguments")
    if hallucinated(res):
        labels.add("hallucinated_arguments")
    ident = collections.Counter((c["name"], json.dumps(c["arguments"], sort_keys=True)) for c in calls)
    if any(v >= 3 for v in ident.values()):
        labels.add("looping")
    if any(got_writes[n] > gold_writes[n] for n in got_writes if n in gold_writes):
        labels.add("duplicate_write")
    comm = ri.get("reward_breakdown") or {}
    if comm.get("COMMUNICATE", 1.0) < 1.0:
        labels.add("missing_information")
    if any(m["role"] == "tool" and m.get("error") for m in res["messages"]):
        labels.add("tool_error")
    return (labels or {"unexplained"}), calls


def primary(labels):
    return next(l for l in PRIORITY if l in labels)


def short(calls, n=320):
    return json.dumps([{"name": c["name"], "args": c["arguments"]} for c in calls])[:n]


# ---------------------------------------------------------------- statistics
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
COLORS = {"wrong_tool": "#f47230", "stopped_early": "#257de0", "hallucinated_arguments": "#6a4ce2",
          "wrong_arguments": "#00b894", "duplicate_write": "#f2a600", "other": "#ee7fac"}
NICE = {"wrong_tool": "Wrong tool or forbidden change (e.g. cancelled when not allowed)",
        "stopped_early": "Stopped early (required change never attempted)",
        "hallucinated_arguments": "Made-up IDs or values in a change call",
        "wrong_arguments": "Right tool, wrong arguments",
        "duplicate_write": "Change repeated or redone",
        "other": "Other (looping, tool error, missing information, unexplained)"}


def make_charts(summary, failcounts, out, title, n_tasks, n_runs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK, "axes.edgecolor": GRID})

    labels = [s["label"] for s in summary][::-1]
    fig, ax = plt.subplots(figsize=(9, 0.62 * len(labels) + 1.7), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    for y, s in enumerate(summary[::-1]):
        ax.plot([s["lo"], s["hi"]], [y, y], color="#257de0", lw=2, solid_capstyle="round", zorder=2)
        ax.scatter([s["rate"]], [y], s=70, color="#257de0", zorder=3, edgecolor=SURFACE, linewidth=2)
        ax.text(1.02, y, f"{s['rate']:.3f}  [{s['lo']:.2f}, {s['hi']:.2f}]", va="center", ha="left",
                fontsize=10, color=INK, transform=ax.get_yaxis_transform())
    ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels, fontsize=10.5)
    ax.set_xlim(0, 1); ax.set_ylim(-0.6, len(labels) - 0.4)
    ax.set_xlabel("Success rate (reward = 1), 95% bootstrap interval over tasks", fontsize=9.5)
    ax.xaxis.grid(True, color=GRID, lw=1); ax.set_axisbelow(True)
    for sp in ("top", "right", "left"): ax.spines[sp].set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.suptitle(f"tau2 success rate by setting ({title}, {n_tasks} tasks x {n_runs} runs)", x=0.02, ha="left",
                 fontsize=12.5, fontweight="bold", color=INK)
    fig.text(0.02, 0.01, f"Only {n_tasks} tasks, so the intervals are wide.", fontsize=8.5, color=INK2)
    fig.subplots_adjust(left=0.27, right=0.79, top=0.85, bottom=0.2)
    fig.savefig(os.path.join(out, "fig_success_rate_tau2.png"), dpi=200, facecolor=SURFACE)
    plt.close(fig)

    order = ["wrong_tool", "stopped_early", "hallucinated_arguments", "wrong_arguments", "duplicate_write", "other"]
    used = [c for c in order if any(f["groups"].get(c, 0) for f in failcounts)]
    legend_h = 0.27 * len(used) + 0.3                      # inches reserved for the legend
    fig_h = 0.62 * len(failcounts) + 1.7 + legend_h
    fig, ax = plt.subplots(figsize=(9, fig_h), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    names = [f["label"] for f in failcounts][::-1]
    left = [0] * len(names)
    for cat in order:
        vals = [f["groups"].get(cat, 0) for f in failcounts][::-1]
        if not any(vals):
            continue
        ax.barh(names, vals, left=left, color=COLORS[cat], edgecolor=SURFACE, linewidth=2, height=0.58,
                label=NICE[cat], zorder=3)
        for i, v in enumerate(vals):
            if v >= 1:
                ax.text(left[i] + v / 2, i, str(v), ha="center", va="center", fontsize=9, fontweight="bold",
                        color="#ffffff" if cat in ("wrong_tool", "stopped_early", "hallucinated_arguments") else INK, zorder=4)
        left = [l + v for l, v in zip(left, vals)]
    ax.set_xlabel(f"Number of failed runs (out of {n_tasks * n_runs} per setting)", fontsize=9.5)
    ax.xaxis.grid(True, color=GRID, lw=1); ax.set_axisbelow(True)
    for sp in ("top", "right", "left"): ax.spines[sp].set_visible(False)
    ax.tick_params(axis="y", length=0)
    handles, labs = ax.get_legend_handles_labels()
    fig.legend(handles, labs, loc="lower left", bbox_to_anchor=(0.27, 0.02), ncol=1, frameon=False, fontsize=9)
    fig.suptitle(f"Why tau2 runs fail ({title})", x=0.02, ha="left", fontsize=12.5, fontweight="bold", color=INK)
    fig.subplots_adjust(left=0.27, right=0.96, top=1 - 0.55 / fig_h, bottom=(legend_h + 0.75) / fig_h)
    fig.savefig(os.path.join(out, "fig_failure_types_tau2.png"), dpi=200, facecolor=SURFACE)
    plt.close(fig)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", default=[], required=True, help='"Label=path/to/rollouts.jsonl"')
    ap.add_argument("--out", default="analysis_out_tau2")
    ap.add_argument("--title", default="Qwen3-4B")
    ap.add_argument("--handcheck", type=int, default=30)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    specs = [(s.split("=", 1)[0], s.split("=", 1)[1]) for s in a.run]

    summary, failcounts, all_fail = [], [], []
    n_tasks = n_runs = 0
    for label, path in specs:
        rows = [json.loads(l) for l in open(path)]
        d = per_task(rows)
        n_tasks, n_runs = len(d), max(len(v) for v in d.values())
        lo, hi = bootstrap_ci(d)
        rate = sum(sum(v) for v in d.values()) / sum(len(v) for v in d.values())
        summary.append({"label": label, "rate": rate, "lo": lo, "hi": hi})
        groups = collections.Counter()
        for r in rows:
            if r["reward"] >= 1.0:
                continue
            labs, calls = label_run(r)
            prim = primary(labs)
            groups[prim if prim in COLORS else "other"] += 1
            res = r["result"]
            gold = [a["action"] for a in (res["reward_info"].get("action_checks") or [])]
            msgs = [m for m in res["messages"] if m["role"] in ("user", "assistant") and m.get("content")]
            all_fail.append({
                "setting": label, "domain": r["config"]["domain"], "task": res["task_id"], "run": r["_ng_rollout_index"],
                "gold_actions": short(gold), "agent_calls": short(calls),
                "user_last_signal": user_signal(res), "agent_steps": res["agent_steps"],
                "last_user_message": next((m["content"] for m in reversed(msgs) if m["role"] == "user"), "")[:200].replace("\n", " "),
                "last_agent_message": next((m["content"] for m in reversed(msgs) if m["role"] == "assistant"), "")[:200].replace("\n", " "),
                "auto_labels": "; ".join(sorted(labs, key=PRIORITY.index)), "auto_primary": prim,
                "human_label": "", "notes": ""})
        failcounts.append({"label": label, "groups": dict(groups)})

    if not all_fail:
        print("No failed runs found."); return
    cols = list(all_fail[0].keys())
    with open(os.path.join(a.out, "failures_tau2.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(all_fail)
    sample = random.Random(0).sample(all_fail, min(a.handcheck, len(all_fail)))
    with open(os.path.join(a.out, "handcheck_tau2.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(sample)
    cnt = collections.Counter((r["setting"], r["auto_primary"]) for r in all_fail)
    with open(os.path.join(a.out, "taxonomy_counts_tau2.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["setting"] + PRIORITY + ["total_failed_runs"])
        for label, _ in specs:
            row = [cnt.get((label, p), 0) for p in PRIORITY]
            w.writerow([label] + row + [sum(row)])
    make_charts(summary, failcounts, a.out, a.title, n_tasks, n_runs)
    print("Wrote files to", a.out)
    for s in summary:
        print("{:30s} {:.3f} [{:.2f}, {:.2f}]".format(s["label"], s["rate"], s["lo"], s["hi"]))


if __name__ == "__main__":
    main()
