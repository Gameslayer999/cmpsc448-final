"""Thin wrapper around a local Ollama model, with per-problem usage counting."""
import json
import os
import re
import time
import urllib.request

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434/api/chat")
MODEL = os.environ.get("AGENT_MODEL", "qwen2.5-coder:3b")


class Usage:
    """Counts LLM calls, tokens and seconds for one problem."""

    def __init__(self):
        self.calls = 0
        self.prompt_tokens = 0
        self.output_tokens = 0
        self.seconds = 0.0
        self.by_role = {}
        self.llm_errors = 0

    def as_dict(self):
        return {
            "calls": self.calls,
            "prompt_tokens": self.prompt_tokens,
            "output_tokens": self.output_tokens,
            "llm_seconds": round(self.seconds, 2),
            "calls_by_role": self.by_role,
            "llm_errors": self.llm_errors,
        }


def chat(system, user, usage, role, temperature=0.0, max_tokens=1024, log=None):
    """One LLM call. `role` is the agent name, used for counting and logging."""
    body = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "stream": False,
        "options": {
            "temperature": temperature,
            "num_predict": max_tokens,
            "num_ctx": 4096,
            "seed": 0,
        },
    }
    t0 = time.time()
    out = None
    for attempt in range(3):
        if attempt:
            # A failure is often deterministic for one (input, seed): vary the sampling on retry
            body["options"]["seed"] = attempt
            body["options"]["temperature"] = max(temperature, 0.3)
            time.sleep(3)
        req = urllib.request.Request(
            OLLAMA_URL, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
        )
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                out = json.loads(r.read())
            break
        except Exception:
            continue
    if out is None:
        # Give up on this call; callers treat an empty reply as "no change"
        usage.llm_errors += 1
        usage.seconds += time.time() - t0
        if log is not None:
            log.append({"role": role, "input": user, "output": "", "error": True})
        return ""
    text = out["message"]["content"]
    usage.calls += 1
    usage.prompt_tokens += out.get("prompt_eval_count", 0)
    usage.output_tokens += out.get("eval_count", 0)
    usage.seconds += time.time() - t0
    usage.by_role[role] = usage.by_role.get(role, 0) + 1
    if log is not None:
        log.append({"role": role, "input": user, "output": text})
    return text


def extract_code(text):
    """Pull the Python code out of a reply.

    Takes the longest closed ```python block. If the reply was cut off before the closing
    fence (output token cap), takes everything after the opening fence. Only falls back
    to the raw text when there is no fence at all.
    """
    blocks = re.findall(r"```(?:python|py)?[ \t]*\n(.*?)```", text, flags=re.S)
    if blocks:
        return max(blocks, key=len).strip()
    m = re.search(r"```(?:python|py)?[ \t]*\n(.*)$", text, flags=re.S)
    if m:
        return _drop_broken_tail(m.group(1)).strip()
    return text.strip()


def _drop_broken_tail(code):
    """Truncated code: drop trailing lines until it compiles (keeps the complete part)."""
    lines = code.rstrip().splitlines()
    while lines:
        try:
            compile("\n".join(lines), "<reply>", "exec")
            return "\n".join(lines)
        except SyntaxError:
            lines.pop()
    return code
