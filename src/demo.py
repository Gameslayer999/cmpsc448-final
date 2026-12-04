"""Live demo: watch the agent team solve one HumanEval problem.

  python3 src/demo.py                 # default problem
  python3 src/demo.py 32              # HumanEval/32
  python3 src/demo.py 32 --system single
  python3 src/demo.py --custom        # type your own function spec (end with an empty line)
"""
import argparse
import os
import sys
import textwrap

sys.path.insert(0, os.path.dirname(__file__))
import systems  # noqa: E402
from llm import MODEL, Usage  # noqa: E402
from run import load_problems  # noqa: E402
from sandbox import hidden_test  # noqa: E402

COLORS = {"planner": "35", "coder": "34", "tester": "33", "debugger": "31", "critic": "36"}


def c(text, code):
    return "\033[%sm%s\033[0m" % (code, text)


class LiveLog(list):
    """A transcript list that also prints each agent message as it arrives."""

    def append(self, item):
        super().append(item)
        role = item["role"]
        print(c("\n━━ %s " % role.upper() + "━" * (60 - len(role)), "1;" + COLORS.get(role, "37")))
        print(textwrap.indent(item["output"].strip() or "(no reply)", "  "))


_orig_run_tests = systems.run_agent_tests


def show_tests(problem, code, tests):
    results, crash = _orig_run_tests(problem, code, tests)
    print(c("\n━━ TEST RUNNER (executes the tester's asserts) " + "━" * 17, "1;32"))
    if crash:
        print(c("  code crashed: " + crash, "31"))
    for r in results:
        mark = c("PASS", "32") if r["passed"] else c("FAIL", "31")
        print("  %s  %s%s" % (mark, r["test"], ("   # " + r["detail"]) if r["detail"] else ""))
    return results, crash


systems.run_agent_tests = show_tests


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("index", nargs="?", type=int, default=129)
    ap.add_argument("--system", default="team", choices=list(systems.SYSTEMS))
    ap.add_argument("--custom", action="store_true")
    args = ap.parse_args()

    if args.custom:
        print("Paste a Python function signature with a docstring, then an empty line:")
        lines = []
        while True:
            line = input()
            if not line.strip() and lines:
                break
            lines.append(line)
        prompt = "\n".join(lines) + "\n"
        name = prompt.split("def ", 1)[1].split("(", 1)[0].strip()
        problem = {"task_id": "custom", "prompt": prompt, "entry_point": name}
    else:
        problem = load_problems()[args.index]

    print(c("Model: %s   System: %s   Problem: %s" % (MODEL, args.system, problem["task_id"]), "1"))
    print(c("\n━━ PROBLEM " + "━" * 54, "1"))
    print(textwrap.indent(problem["prompt"].strip(), "  "))

    usage = Usage()
    code, info = systems.SYSTEMS[args.system](problem, usage, LiveLog())

    print(c("\n━━ FINAL CODE " + "━" * 51, "1"))
    print(textwrap.indent(code, "  "))
    print(c("\n━━ RESULT " + "━" * 55, "1"))
    print("  LLM calls: %d   tokens out: %d   LLM time: %.1fs   %s"
          % (usage.calls, usage.output_tokens, usage.seconds, info))
    if "test" in problem:
        passed, msg = hidden_test(problem, code)
        verdict = c("PASSED", "1;32") if passed else c("FAILED " + msg, "1;31")
        print("  Hidden HumanEval tests (never shown to the agents): " + verdict)


if __name__ == "__main__":
    main()
