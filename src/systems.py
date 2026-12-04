"""The five systems compared in the experiments.

Every system gets only the HumanEval prompt (signature + docstring). None of them ever
sees the hidden tests; those are used only for scoring in run.py.

  single        one coder call
  self_refine   one agent writes code, then critiques and revises its own code (no execution)
  coder_tester  coder + tester; tester writes and runs tests, coder fixes its own code
  team          planner + coder + tester + debugger, debugger can reject a wrong test
  team_no_plan  team without the planner (ablation)
"""
import re

from llm import chat, extract_code
from sandbox import run_agent_tests

MAX_ROUNDS = 3

CODER_SYS = (
    "You are an expert Python programmer. Complete the function described by the user. "
    "Reply with the complete function (signature and body) in one ```python block. "
    "Include any imports it needs. Do not include tests or example usage."
)

PLANNER_SYS = (
    "You are a software planner. Read the function specification and write a short, "
    "numbered plan for implementing it: the algorithm in plain steps, then a list of edge "
    "cases the implementation must handle. Do not write code."
)

TESTER_SYS = (
    "You are a software tester. Read the function specification and write test cases for "
    "it. Include every example given in the docstring, then add edge cases. Write each test "
    "as a single-line Python assert of the form `assert f(args) == expected`, one per line, "
    "in one ```python block. Write between 5 and 10 tests. Only use behavior the "
    "specification clearly defines. Do not write the function itself."
)

DEBUGGER_SYS = (
    "You are a debugging expert. You are given a function specification, an implementation, "
    "and test cases that the implementation failed, with the actual outputs. Find the bug and "
    "fix it. The tests were written by another agent and can be wrong: check each failing "
    "test against the specification. For each test you are sure contradicts the "
    "specification, add a line `WRONG TEST: <the assert line>` before your code. "
    "Then reply with the complete corrected function in one ```python block."
)

CRITIC_SYS = (
    "You are reviewing your own Python code. Check it carefully against the specification "
    "and its examples, tracing through the examples by hand. If the code is correct, reply "
    "with exactly `LGTM`. Otherwise explain the bugs, then give the complete corrected "
    "function in one ```python block."
)


def spec(problem):
    return "Specification:\n```python\n" + problem["prompt"].strip() + "\n```"


def parse_tests(text, entry_point):
    code = extract_code(text)
    tests = []
    for line in code.splitlines():
        line = line.strip()
        if line.startswith("assert ") and entry_point in line and line not in tests:
            tests.append(line)
    return tests[:10]


def failures_text(results):
    lines = []
    for r in results:
        if not r["passed"]:
            lines.append("%s   # %s" % (r["test"], r["detail"] or "failed"))
    return "\n".join(lines)


# ---------------------------------------------------------------- baselines

def single(problem, usage, log):
    reply = chat(CODER_SYS, spec(problem), usage, "coder", log=log)
    return extract_code(reply), {}


def self_refine(problem, usage, log):
    code = extract_code(chat(CODER_SYS, spec(problem), usage, "coder", log=log))
    rounds = 0
    for _ in range(MAX_ROUNDS):
        reply = chat(
            CRITIC_SYS,
            spec(problem) + "\n\nYour code:\n```python\n" + code + "\n```",
            usage, "critic", log=log,
        )
        rounds += 1
        if "LGTM" in reply and "```" not in reply:
            break
        new_code = extract_code(reply)
        if "def " in new_code:
            code = new_code
    return code, {"rounds": rounds}


# ---------------------------------------------------------------- multi-agent

def _test_loop(problem, code, tests, usage, log, fixer, allow_disputes):
    """Run tests; on failure hand the failures to `fixer`. Returns code and loop info."""
    info = {"rounds": 0, "tests_written": len(tests), "tests_rejected": 0, "agent_tests_pass": None}
    for _ in range(MAX_ROUNDS):
        results, crash = run_agent_tests(problem, code, tests)
        if not tests or all(r["passed"] for r in results):
            info["agent_tests_pass"] = True
            return code, info
        info["rounds"] += 1
        msg = (
            spec(problem)
            + "\n\nImplementation:\n```python\n" + code + "\n```\n\n"
            + ("The code crashed: %s\n\n" % crash if crash else "")
            + "Failed tests (with actual output):\n" + failures_text(results)
        )
        if fixer == "debugger":
            reply = chat(DEBUGGER_SYS, msg, usage, "debugger", log=log)
        else:
            reply = chat(CODER_SYS, msg + "\n\nFix the function.", usage, "coder", log=log)
        if allow_disputes:
            # The debugger usually copies the line as shown, including the "# got ..." comment,
            # so match on the test text as a prefix instead of an exact string.
            wrong = [w.strip() for w in re.findall(r"WRONG TEST:\s*`?(assert[^`\n]*)`?", reply)]
            kept = [t for t in tests if not any(w.startswith(t.strip()) for w in wrong)]
            # Never let the debugger throw away every test at once
            if kept:
                info["tests_rejected"] += len(tests) - len(kept)
                tests = kept
        new_code = extract_code(reply)
        if "def " in new_code:
            code = new_code
    results, _ = run_agent_tests(problem, code, tests)
    info["agent_tests_pass"] = bool(tests) and all(r["passed"] for r in results)
    return code, info


def coder_tester(problem, usage, log):
    code = extract_code(chat(CODER_SYS, spec(problem), usage, "coder", log=log))
    tests = parse_tests(chat(TESTER_SYS, spec(problem), usage, "tester", log=log), problem["entry_point"])
    return _test_loop(problem, code, tests, usage, log, fixer="coder", allow_disputes=False)


def _team(problem, usage, log, use_planner):
    coder_input = spec(problem)
    if use_planner:
        plan = chat(PLANNER_SYS, spec(problem), usage, "planner", log=log)
        coder_input += "\n\nImplementation plan from the planner:\n" + plan
    code = extract_code(chat(CODER_SYS, coder_input, usage, "coder", log=log))
    tests = parse_tests(chat(TESTER_SYS, spec(problem), usage, "tester", log=log), problem["entry_point"])
    return _test_loop(problem, code, tests, usage, log, fixer="debugger", allow_disputes=True)


def team_clean_tests(problem, usage, log):
    """Upper-bound analysis, NOT a fair system: the tester's tests that fail on HumanEval's
    reference solution are removed before the loop, as if the tester never made mistakes.
    Same agents as team_no_plan otherwise."""
    code = extract_code(chat(CODER_SYS, spec(problem), usage, "coder", log=log))
    tests = parse_tests(chat(TESTER_SYS, spec(problem), usage, "tester", log=log), problem["entry_point"])
    ref = problem["prompt"] + problem["canonical_solution"]
    results, _ = run_agent_tests(problem, ref, tests)
    tests = [r["test"] for r in results if r["passed"]]
    return _test_loop(problem, code, tests, usage, log, fixer="debugger", allow_disputes=False)


def team(problem, usage, log):
    return _team(problem, usage, log, use_planner=True)


def team_no_plan(problem, usage, log):
    return _team(problem, usage, log, use_planner=False)


SYSTEMS = {
    "single": single,
    "self_refine": self_refine,
    "coder_tester": coder_tester,
    "team": team,
    "team_no_plan": team_no_plan,
    "team_clean_tests": team_clean_tests,
}
