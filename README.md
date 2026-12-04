# CMPSC 448 final project: a team of small coding agents

A planner, coder, tester and debugger, all running on Qwen2.5-Coder-3B through Ollama, write Python functions for the 164 HumanEval problems. The team is compared against a single agent, a self-refining agent, a coder + tester pair, and two ablations. Hidden HumanEval tests are used only for scoring.

Report: [`report/report.pdf`](report/report.pdf)

| System | pass@1 |
|---|---|
| Single agent | 82.9% |
| Self-refine | 82.9% |
| Coder + tester | 78.7% |
| Team, no planner | 79.9% |
| Full team | 79.3% |
| Team, wrong tests removed (upper bound, uses the reference solution) | 84.1% |

## Setup

```sh
brew install ollama
OLLAMA_NUM_PARALLEL=4 ollama serve &
ollama pull qwen2.5-coder:3b
```

Only the Python standard library is needed to run the agents; `matplotlib` is needed for the figures.

## Running

```sh
python3 src/run.py --systems single team --workers 4    # results/<system>.jsonl, resumable
python3 src/analyze.py                                   # results/summary.md and figures/
python3 src/workflow_figure.py                           # figures/workflow.png
sh report/build.sh                                       # report/report.pdf (needs pandoc + Chrome)
```

## Demo

```sh
python3 src/demo.py 101            # team fixes a missing import, then passes (~35 s)
python3 src/demo.py 20             # debugger rejects the tester's wrong tests (~80 s)
python3 src/demo.py 32 --system single
python3 src/demo.py --custom       # paste your own function signature + docstring
```

Each agent's message is printed as it arrives, then the tester's asserts are run and the final code is scored against the hidden HumanEval tests.

## Files

- `src/llm.py` Ollama client, usage counting, code extraction
- `src/sandbox.py` runs generated code in a separate process with a timeout
- `src/systems.py` agent prompts and the seven systems
- `src/run.py` experiment runner
- `src/analyze.py` tables, McNemar tests, tester-quality analysis, figures
- `results/*.jsonl` one line per problem with final code, full transcript, calls and tokens
