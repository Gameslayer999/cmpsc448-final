"""Run generated code in a separate Python process with a timeout.

The program is always: the HumanEval prompt (signature + docstring, plus any helper
functions it defines), then the candidate code, then the tests. A function whose body is
only a docstring is valid Python, so the candidate's own `def` simply replaces it.
"""
import json
import os
import subprocess
import sys
import tempfile

TIMEOUT = 10


def _run(program, timeout=TIMEOUT):
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "prog.py")
        with open(path, "w") as f:
            f.write(program)
        try:
            p = subprocess.run(
                [sys.executable, "-I", path], cwd=d, capture_output=True, text=True, timeout=timeout
            )
            return p.returncode, p.stdout, p.stderr
        except subprocess.TimeoutExpired:
            return -1, "", "TimeoutError: code took longer than %ds" % timeout


def build_program(problem, code):
    return problem["prompt"] + "\n\n" + code + "\n"


def hidden_test(problem, code):
    """Official HumanEval check. Used only for scoring, never shown to agents."""
    program = (
        build_program(problem, code)
        + "\n\n"
        + problem["test"]
        + "\n\ncheck(%s)\n" % problem["entry_point"]
    )
    rc, _, err = _run(program)
    return rc == 0, err.strip().splitlines()[-1] if err.strip() else ""


HARNESS = r'''
import json as __json
__results = []
for __t in __TESTS:
    __res = {"test": __t, "passed": False, "detail": ""}
    try:
        exec(__t, globals())
        __res["passed"] = True
    except AssertionError:
        __lhs = __t[len("assert "):].split(" == ")[0] if " == " in __t else None
        if __lhs is not None:
            try:
                __res["detail"] = "got " + repr(eval(__lhs, globals()))
            except Exception as __e:
                __res["detail"] = "%s: %s" % (type(__e).__name__, __e)
        else:
            __res["detail"] = "assertion failed"
    except Exception as __e:
        __res["detail"] = "%s: %s" % (type(__e).__name__, __e)
    __results.append(__res)
print("__RESULTS__" + __json.dumps(__results))
'''


def run_agent_tests(problem, code, tests):
    """Run the tester agent's assert lines one by one; return per-test results."""
    program = build_program(problem, code) + "\n__TESTS = " + repr(tests) + "\n" + HARNESS
    rc, out, err = _run(program)
    for line in out.splitlines():
        if line.startswith("__RESULTS__"):
            return json.loads(line[len("__RESULTS__"):]), ""
    # The code failed before tests could run (syntax error, timeout, crash at import)
    msg = err.strip().splitlines()[-1] if err.strip() else "program produced no output"
    return [{"test": t, "passed": False, "detail": msg} for t in tests], msg
