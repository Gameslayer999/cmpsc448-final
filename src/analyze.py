"""Turn results/*.jsonl into tables (results/summary.md, results/summary.json) and figures.

  python3 src/analyze.py
"""
import json
import math
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402,F401

sys.path.insert(0, os.path.dirname(__file__))
from llm import extract_code  # noqa: E402
from run import ROOT, load_problems  # noqa: E402
from sandbox import hidden_test, run_agent_tests  # noqa: E402
from systems import parse_tests  # noqa: E402

ORDER = ["single", "self_refine", "coder_tester", "team_v1", "team_no_plan", "team", "team_clean_tests"]
LABEL = {
    "single": "Single agent",
    "self_refine": "Self-refine (1 agent)",
    "coder_tester": "Coder + tester",
    "team_v1": "Team v1 (rejection bug)",
    "team_no_plan": "Team, no planner",
    "team": "Full team",
    "team_clean_tests": "Team, wrong tests removed*",
}
RESULTS = os.environ.get("RESULTS_DIR", os.path.join(ROOT, "results"))
FIGURES = os.environ.get("FIGURES_DIR", os.path.join(ROOT, "figures"))
BLUE, ORANGE = "#257de0", "#f47230"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.family": "Helvetica", "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.spines.top": False, "axes.spines.right": False,
})


def load(name):
    path = os.path.join(RESULTS, name + ".jsonl")
    if not os.path.exists(path):
        return None
    recs = {}
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            recs[r["task_id"]] = r
    return recs


def mcnemar_p(b, c):
    """Exact two-sided McNemar test (binomial on the discordant pairs)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def first_draft_code(rec):
    for turn in rec["transcript"]:
        if turn["role"] == "coder":
            return extract_code(turn["output"])
    return ""


def tester_tests(rec, entry_point):
    for turn in rec["transcript"]:
        if turn["role"] == "tester":
            return parse_tests(turn["output"], entry_point)
    return []


def main():
    problems = {p["task_id"]: p for p in load_problems()}
    data = {s: load(s) for s in ORDER}
    need = int(os.environ.get("MIN_PROBLEMS", len(problems)))
    data = {s: d for s, d in data.items() if d and len(d) >= need}
    common = set.intersection(*(set(d) for d in data.values()))
    data = {s: {t: r for t, r in d.items() if t in common} for s, d in data.items()}
    base = data.get("single")
    rows, extra = [], {}

    for s, recs in data.items():
        R = list(recs.values())
        n = len(R)
        row = {
            "system": s,
            "label": LABEL[s],
            "pass@1": sum(r["passed"] for r in R) / n,
            "solved": sum(r["passed"] for r in R),
            "calls": sum(r["calls"] for r in R) / n,
            "out_tokens": sum(r["output_tokens"] for r in R) / n,
            "total_tokens": sum(r["prompt_tokens"] + r["output_tokens"] for r in R) / n,
            "llm_seconds": sum(r["llm_seconds"] for r in R) / n,
            "llm_errors": sum(r.get("llm_errors", 0) for r in R),
        }
        if base and s != "single":
            wins = sum(recs[t]["passed"] and not base[t]["passed"] for t in recs)
            losses = sum(base[t]["passed"] and not recs[t]["passed"] for t in recs)
            row.update(wins_vs_single=wins, losses_vs_single=losses, p_mcnemar=mcnemar_p(wins, losses))

        # Did the later agents fix or break the system's own first draft?
        if s != "single":
            fixed = broken = 0
            for t, r in recs.items():
                draft_ok, _ = hidden_test(problems[t], first_draft_code(r))
                fixed += (not draft_ok) and r["passed"]
                broken += draft_ok and not r["passed"]
                r["_draft_ok"] = draft_ok
            row.update(draft_pass=sum(r["_draft_ok"] for r in R) / n, fixed=fixed, broken=broken)
        rows.append(row)

        # Tester quality: run the tester's asserts against the reference solution
        if s in ("coder_tester", "team", "team_no_plan", "team_v1"):
            n_tests = n_bad = probs_with_bad = 0
            rej_total = rej_correct = 0
            false_ok = 0
            for t, r in recs.items():
                p = problems[t]
                tests = tester_tests(r, p["entry_point"])
                ref = p["prompt"] + p["canonical_solution"]
                res, crash = run_agent_tests(p, ref, tests) if tests else ([], "")
                if crash:
                    # One slow or crashing test sinks the whole run; judge each test on its own
                    res = [run_agent_tests(p, ref, [x])[0][0] for x in tests]
                bad = {x["test"] for x in res if not x["passed"]}
                n_tests += len(tests)
                n_bad += len(bad)
                probs_with_bad += bool(bad)
                # tests the debugger rejected: were they really wrong?
                for turn in r["transcript"]:
                    if turn["role"] == "debugger":
                        for line in turn["output"].splitlines():
                            if "WRONG TEST:" in line:
                                tl = line.split("WRONG TEST:", 1)[1].strip().strip("`").strip()
                                match = [t for t in tests if tl.startswith(t.strip())]
                                if match:
                                    rej_total += 1
                                    rej_correct += match[0] in bad
                false_ok += bool(r.get("agent_tests_pass")) and not r["passed"]
            extra[s] = {
                "tests_per_problem": n_tests / n,
                "wrong_test_rate": n_bad / max(n_tests, 1),
                "problems_with_a_wrong_test": probs_with_bad,
                "debugger_rejections": rej_total,
                "rejections_that_were_right": rej_correct,
                "agent_tests_passed_but_hidden_failed": false_ok,
                "avg_debug_rounds": sum(r.get("rounds", 0) for r in R) / n,
            }

    os.makedirs(os.path.join(FIGURES), exist_ok=True)
    with open(os.path.join(RESULTS, "summary.json"), "w") as f:
        json.dump({"systems": rows, "testing": extra}, f, indent=2)

    # ---------------------------------------------------------------- markdown tables
    md = ["| System | pass@1 | Solved | LLM calls | Tokens (in+out) | LLM sec | Wins/losses vs single | McNemar p |",
          "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        wl = "%d / %d" % (r["wins_vs_single"], r["losses_vs_single"]) if "wins_vs_single" in r else "-"
        pv = "%.3f" % r["p_mcnemar"] if "p_mcnemar" in r else "-"
        md.append("| %s | %.1f%% | %d/%d | %.2f | %.0f | %.1f | %s | %s |" % (
            r["label"], 100 * r["pass@1"], r["solved"], len(common), r["calls"], r["total_tokens"], r["llm_seconds"], wl, pv))
    md += ["", "| System | First draft pass@1 | Final pass@1 | Drafts fixed | Drafts broken |", "|---|---|---|---|---|"]
    for r in rows:
        if "fixed" in r:
            md.append("| %s | %.1f%% | %.1f%% | %d | %d |" % (
                r["label"], 100 * r["draft_pass"], 100 * r["pass@1"], r["fixed"], r["broken"]))
    md += ["", "| System | Tests/problem | Wrong tests | Problems with a wrong test | Debugger rejections (right) | Tests passed, hidden failed |",
           "|---|---|---|---|---|---|"]
    for s, e in extra.items():
        md.append("| %s | %.1f | %.1f%% | %d | %d (%d) | %d |" % (
            LABEL[s], e["tests_per_problem"], 100 * e["wrong_test_rate"], e["problems_with_a_wrong_test"],
            e["debugger_rejections"], e["rejections_that_were_right"], e["agent_tests_passed_but_hidden_failed"]))
    with open(os.path.join(RESULTS, "summary.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))

    # ---------------------------------------------------------------- figure 1: pass@1
    fig, ax = plt.subplots(figsize=(6.4, 2.8))
    ys = list(range(len(rows)))[::-1]
    vals = [100 * r["pass@1"] for r in rows]
    ax.barh(ys, vals, color=BLUE, height=0.6)
    for y, v in zip(ys, vals):
        ax.annotate("%.1f%%" % v, (v, y), xytext=(4, 0), textcoords="offset points", va="center", color=TEXT, fontsize=9)
    ax.set_yticks(ys, [r["label"] for r in rows], color=TEXT)
    lo = max(0, math.floor(min(vals) / 10) * 10 - 10)
    ax.set_xlim(lo, 100)
    ax.set_xlabel("HumanEval pass@1 (%%), %d problems" % len(common))
    ax.xaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES, "pass_at_1.png"), dpi=200)

    # ---------------------------------------------------------------- figure 2: cost vs accuracy
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    # Hand-placed labels (offset in points, alignment) so no label sits next to the wrong dot
    place = {"single": (0, 9, "center"), "self_refine": (0, -15, "center"), "team_clean_tests": (0, 9, "center"),
             "team_no_plan": (0, 9, "center"), "coder_tester": (-9, -4, "right"), "team": (0, 9, "center"),
             "team_v1": (-9, -4, "right")}
    for r in rows:
        ax.scatter(r["total_tokens"], 100 * r["pass@1"], s=60, color=BLUE, edgecolor="white", linewidth=2, zorder=3)
        dx, dy, ha = place.get(r["system"], (6, 4, "left"))
        ax.annotate(r["label"], (r["total_tokens"], 100 * r["pass@1"]), xytext=(dx, dy),
                    textcoords="offset points", ha=ha, fontsize=9, color=TEXT)
    ax.set_xlabel("Average tokens per problem, prompt + output (log scale)")
    ax.set_ylabel("pass@1 (%)")
    ax.grid(True, color=GRID)
    ax.set_axisbelow(True)
    ax.set_xscale("log")
    ax.set_xlim(min(r["total_tokens"] for r in rows) / 1.5, max(r["total_tokens"] for r in rows) * 1.6)
    ax.xaxis.set_major_locator(matplotlib.ticker.FixedLocator([100, 200, 500, 1000, 2000, 5000, 10000]))
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: "{:,.0f}".format(v)))
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ys_ = [100 * r["pass@1"] for r in rows]
    ax.set_ylim(min(ys_) - 3, max(ys_) + 3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES, "cost_vs_accuracy.png"), dpi=200)

    # ---------------------------------------------------------------- figure 3: fixed vs broken
    fr = [r for r in rows if "fixed" in r]
    if fr:
        fig, ax = plt.subplots(figsize=(6.4, 2.8))
        ys = list(range(len(fr)))[::-1]
        h = 0.36
        ax.barh([y + h / 2 + 0.01 for y in ys], [r["fixed"] for r in fr], height=h, color=BLUE, label="Wrong draft fixed")
        ax.barh([y - h / 2 - 0.01 for y in ys], [r["broken"] for r in fr], height=h, color=ORANGE, label="Correct draft broken")
        for y, r in zip(ys, fr):
            for v, yy in ((r["fixed"], y + h / 2 + 0.01), (r["broken"], y - h / 2 - 0.01)):
                ax.annotate(str(v), (v, yy), xytext=(4, 0), textcoords="offset points",
                            va="center", fontsize=9, color=TEXT)
        ax.set_yticks(ys, [r["label"] for r in fr], color=TEXT)
        ax.set_xlabel("Problems (out of %d)" % len(common))
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
        ax.set_xlim(0, max(1, max(max(r["fixed"], r["broken"]) for r in fr)) * 1.15)
        ax.xaxis.grid(True, color=GRID)
        ax.set_axisbelow(True)
        ax.legend(frameon=False, loc="lower right", fontsize=9)
        fig.tight_layout()
        fig.savefig(os.path.join(FIGURES, "fixed_vs_broken.png"), dpi=200)


if __name__ == "__main__":
    main()
