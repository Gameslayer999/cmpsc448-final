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

![The full team's workflow. The planner and tester both work from the specification only. The loop between the test runner and the debugger runs at most 3 times.](../figures/workflow.png){width=88%}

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
| Team v1 | Same as the full team, but with a bug that ignored the debugger's `WRONG TEST:` lines | Kept because it shows what happens when nobody can overrule the tester (Section 3.4) |
| Team, wrong tests removed* | Coder, tester, debugger, but tests that fail on HumanEval's reference solution are thrown out first | *Not a fair system.* An upper bound for "what if the tester never made mistakes" |

All systems use the exact same coder prompt. Since temperature is 0, the single agent, self-refine, coder + tester, the no-planner team and the wrong-tests-removed team all start from the same first draft for each problem. Only the full team's first draft is different, because its coder also gets the plan. This makes it possible to see exactly which agent changed what.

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

## 3.2 Main results

| System | pass@1 | Solved | LLM calls | Tokens | Wins / losses vs. single | McNemar p |
|---|---|---|---|---|---|---|
| Single agent | **82.9%** | 136 | 1.00 | 332 | | |
| Self-refine | **82.9%** | 136 | 2.00 | 678 | 0 / 0 | 1.00 |
| Coder + tester | 78.7% | 129 | 4.04 | 2,407 | 7 / 14 | 0.19 |
| Team v1 (rejection bug) | 76.8% | 126 | 4.70 | 3,630 | 10 / 20 | 0.10 |
| Team, no planner | 79.9% | 131 | 2.95 | 1,620 | 1 / 6 | 0.13 |
| Full team | 79.3% | 130 | 3.96 | 2,933 | 10 / 16 | 0.33 |
| Team, wrong tests removed* | 84.1% | 138 | 2.38 | 1,090 | 2 / 0 | 0.50 |

Table: Results on all 164 HumanEval problems. Calls and tokens are averages per problem; tokens count prompt plus output. *Uses the reference solution, so it is an upper bound and not a real system.

![pass@1 for each system.](../figures/pass_at_1.png){width=68%}

The main result is that **none of the real multi-agent systems beat the single agent.** The single agent solved 136 of 164 problems. The best team (no planner) solved 131, and the full team solved 130 while using about 4 LLM calls and almost 9 times as many tokens. None of the differences are statistically significant (every McNemar p is above 0.09), so the fair way to say it is that the teams did not help and probably hurt a little.

Self-refine did exactly as well as the single agent, and that was not by chance. The reviewer replied "LGTM" on **all 164 problems**, so it never changed a single line. When the same small model checks its own code without running it, it just agrees with itself.

![Accuracy against cost. More tokens did not buy more correct answers.](../figures/cost_vs_accuracy.png){width=68%}

## 3.3 Where the wins and losses come from

Because all systems share the same first draft (except the full team), I can split each system's result into "what the first draft got" and "what the later agents changed".

![For each system, how many wrong first drafts the later agents fixed, and how many correct first drafts they broke.](../figures/fixed_vs_broken.png){width=68%}

| System | First draft pass@1 | Final pass@1 | Wrong drafts fixed | Correct drafts broken |
|---|---|---|---|---|
| Coder + tester | 82.9% | 78.7% | 7 | 14 |
| Team v1 (rejection bug) | 79.9% | 76.8% | 1 | 6 |
| Team, no planner | 82.9% | 79.9% | 1 | 6 |
| Full team | 79.9% | 79.3% | 1 | 2 |
| Team, wrong tests removed* | 82.9% | 84.1% | 2 | 0 |

The test-and-fix loop broke more correct code than it fixed in every real system. Coder + tester was the most active. It fixed 7 drafts but broke 14.

**The planner.** The full team's first draft (79.9%) was already worse than the single agent's (82.9%). Compared with the single agent, the plan turned 9 wrong drafts right and 14 right drafts wrong. Almost all of the full team's 10 wins and 16 losses come from this, and only 3 come from the test loop.

Here is one problem the plan broke. For `modp(n, p)` (return 2^n mod p), the single agent wrote a correct square-and-multiply loop. The planner described the same idea but in the wrong order: "if the current bit is 1, multiply `result` by 2 ... square `result`". The coder followed the plan line by line and squared the result instead of the base, which gives wrong answers. The coder trusted the plan even though it already knew how to solve the problem.

The plan also helped sometimes. For `largest_prime_factor(n)`, the single agent's loop returns 1 for `n = 2048` because it divides out every factor of 2 and then returns what's left. The plan said to keep track of the largest factor found so far, and the team's code got it right.

## 3.4 The tester is the weak link

| System | Wrong tests | Problems with at least one wrong test | Debugger rejections (correct) | Own tests pass but hidden tests fail |
|---|---|---|---|---|
| Coder + tester | 20.8% | 106 / 164 | none possible | 2 |
| Team v1 (rejection bug) | 20.8% | 106 / 164 | 780 tried, 597 correct, none applied | 7 |
| Team, no planner | 20.8% | 106 / 164 | 321 (261 correct, 81%) | 22 |
| Full team | 20.8% | 106 / 164 | 345 (256 correct, 74%) | 27 |

The tester wrote 9.4 tests per problem, and **20.8% of them were wrong**, meaning HumanEval's own reference solution fails them. (I ran each test on its own, so one slow test can't make the others look wrong.) 106 of the 164 problems had at least one wrong test. Almost all of the wrong tests have the right input but the wrong expected answer. The model has to work out the answer in its head, and a 3B model often gets that wrong. For example, it wrote `car_race_collision(100000) == 100000` when the answer is n squared (10 billion), and in some tests it got the ordering wrong for cases the docstring doesn't clearly define. For example, for `find_closest_elements` the tester wrote `[10, 20, 30, 40, 50, 25] -> (25.0, 30.0)`, but (20, 25) is just as close and is what the reference solution returns.

This explains the results above. When a correct draft fails a wrong test, the agent fixing it can only change correct code into something else. That is what happened in coder + tester, which has no way to question a test.

**Letting the debugger reject tests.** In my first full run (team v1), the debugger's `WRONG TEST:` lines were never applied because of a matching bug. It copied each test with my `# got ...` comment attached, so it never exactly matched the original test. In that run the debugger kept rewriting correct code for 3 rounds trying to satisfy tests it had already said were wrong. After I fixed the matching, the full team went from 76.8% to 79.3% and broke 2 correct drafts instead of 6. The `find_closest_elements` problem above is one of them. v1 failed it after 3 rounds, while the fixed team threw out the 7 bad tests and passed.

The debugger's rejections were right most of the time (74% to 81%), but rejecting tests has a cost. When the code really is wrong, the debugger can blame the test that caught the bug instead of fixing the code. In 27 problems the full team ended with all of its own tests passing on code that fails the hidden tests. Without rejections (coder + tester) that only happened 2 times. So rejection stops the team from breaking good code, but it also stops it from fixing bad code. That is why the fixed teams only fixed 1 draft each.

There is also a third kind of mistake. In `can_arrange`, the debugger correctly marked 4 tests as wrong and then rewrote the code anyway, even though the code was right. After rejecting the tests, nothing was left for it to fix, but it still changed the code.

## 3.5 What if the tests were right?

To check that the tester is really the problem, I ran the no-planner team again but first removed every test that fails on the reference solution. This is cheating on purpose, since a real system doesn't have the reference solution, but it shows how well the team structure works when the tests can be trusted.

The team scored **84.1%**, the best of any system, and broke **zero** correct drafts. So once the tests are right, the test-and-fix loop stops doing damage. This confirms that the wrong tests caused most of the losses in Sections 3.2 to 3.4.

The gain is still small, though. The team fixed only 2 of the 28 wrong first drafts, which is +2 problems over the single agent and not significant (p = 0.50). I looked at the 26 problems it still failed:

| Why it still failed | Problems |
|---|---|
| The correct tests caught the bug, but the debugger couldn't fix it in 3 rounds | 20 |
| The correct tests all passed, so they missed the bug | 4 |
| No tests were left after removing the wrong ones | 2 |

So the tests usually did their job and pointed at the bug, but the 3B debugger couldn't fix it. That makes sense: these are the problems the same model already got wrong on its first try, so they're the ones it finds hardest. With a 3B model, the team structure has two weak spots in a row. The tester writes wrong tests, and even with right tests the debugger usually can't fix the code.

## 3.6 Limitations

- **One small model.** All results are for a 3B model. A larger model would likely write better tests and plans, so the team might do better. I could only run a small model on my laptop in the time I had.
- **One run per system.** I ran each system once at temperature 0 and didn't try other seeds or temperatures. With 164 problems, a difference of 3 or 4 problems is within noise, which is why I report the McNemar test. Temperature 0 is also not perfectly repeatable in Ollama, since requests that run at the same time are batched together and that changes the math slightly. Across my runs the first drafts matched in all 164 problems and the tester's tests matched in 161 to 163 of 164, but running a single problem alone (like in my demo) can give a different answer.
- **HumanEval may be in the training data.** HumanEval is public and from 2021, so Qwen2.5-Coder may have seen the problems. That could make the first draft unusually strong and leave less room for a team to help. The single agent's 82.9% is close to the 84.1% that the Qwen team reports for this model, so my setup matches theirs.
- **Short problems.** HumanEval functions are usually under 15 lines. A team might help more on bigger tasks where planning and testing matter more.

# 4. Lessons learned

*[Draft. Gabriel: rewrite this section in your own words before submitting.]*

**More agents and more calls did not mean better answers.** Going in, I expected the full team to beat the single agent since it uses about 4 times as many calls. It didn't. The extra calls only help if the information they add is correct, and with a 3B model a lot of it wasn't. Self-refine was the clearest example. Asking the model to review its own code cost twice as much and changed nothing, since it said "LGTM" every time. A model checking its own work, without running it, just agrees with itself.

**A team is only as good as its weakest agent.** About 1 in 5 of the tester's tests were wrong, and that one agent decided most of the results. It reminded me of training on noisy labels. If the labels are wrong, the model learns the wrong thing, and here the debugger "learned" from wrong tests and changed correct code to match them. Before this project I thought of the tester as a safety check. I didn't think about the case where the safety check itself is wrong. When I removed the wrong tests, the team stopped breaking correct code completely, which showed me how much that one agent mattered.

**Resolving disagreements is a trade-off.** Letting the debugger reject tests fixed one problem and caused another. It stopped the team from breaking good code (6 broken drafts down to 2), but the debugger also started rejecting good tests that caught real bugs. This is like picking a threshold for a classifier. Trusting the tests more gives one kind of mistake, and trusting them less gives the other. I didn't find a setting that only had upsides.

**More context can make an LLM worse.** I expected the planner to help, but it hurt more than it helped (14 drafts broken, 9 fixed). The coder followed the plan even when the plan was wrong and the coder could solve the problem on its own. Giving a small model more instructions also gives it more ways to go wrong.

**Look at more than the final score.** If I had only looked at pass@1, I would have just said "the team is a bit worse". Splitting the results into first drafts, fixes, breaks, and wrong tests is what showed me why. Reading the actual transcripts is how I found the bug where the debugger's rejections were ignored. The end-to-end number looked believable, so I wouldn't have noticed it otherwise.

**If I did this again**, I would try a bigger model for only the tester, since that is the agent that matters most. I would also have the tester write fewer tests and only use cases spelled out in the docstring, since those are much less likely to be wrong.

# References

- M. Chen et al. "Evaluating Large Language Models Trained on Code." arXiv:2107.03374, 2021. (HumanEval)
- B. Hui et al. "Qwen2.5-Coder Technical Report." arXiv:2409.12186, 2024.
- A. Madaan et al. "Self-Refine: Iterative Refinement with Self-Feedback." NeurIPS 2023.
- S. Hong et al. "MetaGPT: Meta Programming for a Multi-Agent Collaborative Framework." ICLR 2024.
- D. Huang et al. "AgentCoder: Multi-Agent-based Code Generation with Iterative Testing and Optimisation." arXiv:2312.13010, 2023.
