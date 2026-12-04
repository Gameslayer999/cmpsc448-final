"""Run one or more systems over HumanEval and save one JSON line per problem.

Resumable: problems already in the output file are skipped.

  python3 src/run.py --systems single team --workers 4
  python3 src/run.py --systems team --limit 5 --out results/smoke
"""
import argparse
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(__file__))
from llm import MODEL, Usage  # noqa: E402
from sandbox import hidden_test  # noqa: E402
from systems import SYSTEMS  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_problems():
    with open(os.path.join(ROOT, "data", "HumanEval.jsonl")) as f:
        return [json.loads(line) for line in f]


def solve(system_name, problem):
    usage, log = Usage(), []
    t0 = time.time()
    try:
        code, info = SYSTEMS[system_name](problem, usage, log)
        error = ""
    except Exception as e:  # keep the sweep alive; count as a failure
        code, info, error = "", {}, "%s: %s" % (type(e).__name__, e)
    passed, fail_msg = hidden_test(problem, code) if code else (False, "no code")
    return {
        "task_id": problem["task_id"],
        "system": system_name,
        "model": MODEL,
        "passed": passed,
        "fail_msg": fail_msg,
        "error": error,
        "wall_seconds": round(time.time() - t0, 2),
        **usage.as_dict(),
        **info,
        "code": code,
        "transcript": log,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--systems", nargs="+", default=list(SYSTEMS))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default=os.path.join(ROOT, "results"))
    args = ap.parse_args()

    problems = load_problems()[: args.limit]
    os.makedirs(args.out, exist_ok=True)
    for name in args.systems:
        path = os.path.join(args.out, "%s.jsonl" % name)
        done = set()
        if os.path.exists(path):
            with open(path) as f:
                done = {json.loads(line)["task_id"] for line in f}
        todo = [p for p in problems if p["task_id"] not in done]
        print("[%s] %s: %d done, %d to go" % (time.strftime("%H:%M:%S"), name, len(done), len(todo)), flush=True)
        lock = threading.Lock()
        n, n_pass, t0 = 0, 0, time.time()
        with ThreadPoolExecutor(args.workers) as ex, open(path, "a") as out:
            futures = [ex.submit(solve, name, p) for p in todo]
            for fut in as_completed(futures):
                rec = fut.result()
                with lock:
                    out.write(json.dumps(rec) + "\n")
                    out.flush()
                    n += 1
                    n_pass += rec["passed"]
                    if n % 10 == 0 or n == len(todo):
                        print(
                            "[%s] %s %d/%d  pass so far %.1f%%  %.1fs/problem"
                            % (time.strftime("%H:%M:%S"), name, n, len(todo), 100 * n_pass / n, (time.time() - t0) / n),
                            flush=True,
                        )
    print("[%s] all done" % time.strftime("%H:%M:%S"), flush=True)


if __name__ == "__main__":
    main()
