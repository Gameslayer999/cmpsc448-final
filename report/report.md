---
title: "A Team of Small Coding Agents: Does Splitting the Work Help a 3B Model Write Correct Code?"
subtitle: "CMPSC 448 Final Project"
author: "Gabriel Chan (team leader; individual project)"
date: "December 2026"
---

**Code and results:** <https://github.com/Gameslayer999/cmpsc448-final>

# 1. Problem and why multiple agents

## 1.1 The problem

LLMs are now a normal part of writing code. The usual way to use one is to paste in a description of a function and take the code it gives back. The problem is that the first answer is often wrong in a small way, like a missed edge case or an off-by-one error, and the model has no way of knowing that. A person then has to read the code, test it, and send it back.

My project asks whether a team of LLM agents can do that checking themselves. Each agent gets one job: one plans, one writes code, one writes tests, and one debugs. The agents pass work between each other and actually run the code, so the feedback comes from real program output instead of the model's guess about its own code.

I used a small model on purpose. All the agents run on **Qwen2.5-Coder-3B-Instruct** through Ollama on my laptop (an M2 MacBook with 16 GB of RAM). Small local models are free, private, and fast enough to run on a normal computer, but they make more mistakes than large API models. If a team structure can make a small model more reliable, that is useful for anyone who can't send their code to a cloud API.

## 1.2 Why a multi-agent design

A single LLM call has a few limits that splitting the work could help with.

- **It can't run its own code.** A single call writes code once and stops. A tester agent can write test cases and the system can actually execute them, so mistakes show up as real failing outputs.
- **It grades its own work.** When the same model writes code and then reviews it, it tends to agree with itself. A tester that only sees the specification, and never the code, writes tests without being biased by how the code was written.
- **Each role needs a different prompt.** A prompt that asks for a plan, code, tests and fixes all at once is long and confusing for a 3B model. Separate agents keep each prompt short and focused.

There is also a real risk. The tester is the same small model, so some of its tests will be wrong. If the debugger trusts a wrong test, it can "fix" correct code into broken code. I built in a way for the debugger to reject tests it thinks are wrong, and a big part of my evaluation looks at how often this happens.

The question I want to answer is whether the team does better than a single agent, and whether that is because of the team structure or just because it uses more LLM calls. To check the second part, I compare against a single agent that gets the same extra calls to review and fix its own code.

# 2. Design and implementation

## 2.1 Agents

All agents use the same model with temperature 0, so every difference between them comes from the role prompt and the information they receive. The full prompts are in `src/systems.py`.

| Agent | Sees | Produces |
|---|---|---|
| Planner | The function specification (signature + docstring) | A numbered plan: algorithm steps, then edge cases. No code. |
| Coder | The specification, plus the planner's plan | The complete function in a Python code block |
| Tester | The specification only (never the code) | 5 to 10 one-line `assert` tests, including the docstring examples |
| Test runner (not an LLM) | The code and the tests | Pass or fail for each test, with the actual output, e.g. `got [1, 2]` |
| Debugger | The specification, the current code, and the failed tests with actual outputs | `WRONG TEST:` lines for tests it thinks are wrong, then the fixed function |

## 2.2 How the agents work together

![The full team's workflow. The planner and tester both work from the specification only. The loop between the test runner and the debugger runs at most 3 times.](../figures/workflow.png){width=95%}

1. The planner writes a plan from the specification.
2. The coder writes the function using the specification and the plan.
3. The tester writes tests from the specification alone. It never sees the code, so it can't just write tests that match whatever the coder did.
4. The test runner executes each test in a separate Python process with a 10 second timeout and records the result.
5. If every test passes, the team stops and returns the code. If not, the debugger gets the failures and returns a new version. Steps 4 and 5 repeat up to 3 times.

**Handling disagreements.** The tester and the coder can disagree, and either one can be the one who is wrong. The debugger is told that the tests were written by another agent and might be wrong. For each failing test it believes contradicts the specification, it writes a `WRONG TEST:` line, and that test is removed for later rounds. To stop the debugger from deleting every test to make the problem go away, it can never remove all of the tests at once.

**Communication.** Agents talk through structured text. Code is passed in Python code blocks, tests as single-line asserts, and test results as the failing assert plus its actual output. Each agent only gets what it needs for its job instead of the full chat history, which keeps the prompts short for the small model.

## 2.3 Systems compared

| System | Agents | What it tests |
|---|---|---|
| Single agent | Coder only, one call | The baseline |
| Self-refine | One agent writes code, then reviews and rewrites its own code up to 3 times, without running anything | Whether extra LLM calls alone help |
| Coder + tester | Tester writes and runs tests; the coder fixes its own code from the failures; no debugger and no rejecting tests | Whether running tests helps, without separate roles |
| Team, no planner | Coder, tester, debugger | The full team minus the planner (ablation) |
| Full team | Planner, coder, tester, debugger | The complete system |

## 2.4 Implementation details

- **Model and serving.** `qwen2.5-coder:3b` (Q4 quantized, 1.9 GB) on Ollama 0.40.19 with 4 parallel request slots, on a MacBook with an Apple M2 chip and 16 GB of RAM. Each call has a 4,096-token context and at most 1,024 output tokens. Temperature is 0 with a fixed seed.
- **Running code safely.** Generated code runs in a separate `python3 -I` process in a temporary folder with a 10 second timeout, so infinite loops and crashes can't break the experiment.
- **Code extraction.** The longest Python code block is taken from each reply. If a reply hit the token limit before its closing fence, lines are dropped from the end until the code compiles.
- **Failures.** If an Ollama call fails 3 times (with a different seed each retry), the agent's reply counts as empty and the system keeps its current code.
- **Logging.** For every problem, the runner saves the final code, the full transcript of every agent message, the number of calls and tokens per agent, and the time.

The code is about 780 lines of Python with no dependencies besides the standard library and matplotlib. `src/run.py` runs the experiments, `src/analyze.py` makes the tables and figures, and `src/demo.py` shows a live run in the terminal.

# 3. Evaluation

## 3.1 Setup

**Dataset.** HumanEval (Chen et al., 2021) has 164 hand-written Python problems. Each one gives a function signature and a docstring with examples, and comes with hidden unit tests (7.7 per problem on average, according to the paper). I used all 164.

**No peeking.** The hidden tests are only used to score the final code. No agent ever sees them. The only tests the agents get are the ones the tester writes.

**Metrics.**

- **pass@1**: the percentage of problems where the system's one final answer passes every hidden test. This is the main metric.
- **Cost**: average LLM calls, tokens (prompt + output) and LLM time per problem.
- **Wins and losses vs. the single agent**: since every system solves the same 164 problems, I count the problems a system solves that the single agent fails (wins) and the reverse (losses). I use an exact McNemar test on those counts to check whether the difference could just be chance.
- **Fixed vs. broken drafts**: for each multi-step system, how often the later agents turn a wrong first draft into a correct one, and how often they turn a correct first draft into a wrong one.
- **Tester quality**: I run the tester's tests against HumanEval's reference solution. Any test the reference solution fails is a wrong test.

<!-- RESULTS -->
