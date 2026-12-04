| System | pass@1 | Solved | LLM calls | Tokens (in+out) | LLM sec | Wins/losses vs single | McNemar p |
|---|---|---|---|---|---|---|---|
| Single agent | 82.9% | 136/164 | 1.00 | 332 | 16.0 | - | - |
| Self-refine (1 agent) | 82.9% | 136/164 | 2.00 | 678 | 16.8 | 0 / 0 | 1.000 |
| Coder + tester | 78.7% | 129/164 | 4.04 | 2407 | 73.7 | 7 / 14 | 0.189 |
| Team v1 (rejection bug) | 76.8% | 126/164 | 4.70 | 3630 | 133.3 | 10 / 20 | 0.099 |
| Team, no planner | 79.9% | 131/164 | 2.95 | 1620 | 52.9 | 1 / 6 | 0.125 |
| Full team | 79.3% | 130/164 | 3.96 | 2933 | 109.8 | 10 / 16 | 0.327 |
| Team, wrong tests removed* | 84.1% | 138/164 | 2.38 | 1090 | 38.9 | 2 / 0 | 0.500 |

| System | First draft pass@1 | Final pass@1 | Drafts fixed | Drafts broken |
|---|---|---|---|---|
| Self-refine (1 agent) | 82.9% | 82.9% | 0 | 0 |
| Coder + tester | 82.9% | 78.7% | 7 | 14 |
| Team v1 (rejection bug) | 79.9% | 76.8% | 1 | 6 |
| Team, no planner | 82.9% | 79.9% | 1 | 6 |
| Full team | 79.9% | 79.3% | 1 | 2 |
| Team, wrong tests removed* | 82.9% | 84.1% | 2 | 0 |

| System | Tests/problem | Wrong tests | Problems with a wrong test | Debugger rejections (right) | Tests passed, hidden failed |
|---|---|---|---|---|---|
| Coder + tester | 9.4 | 20.8% | 106 | 0 (0) | 2 |
| Team v1 (rejection bug) | 9.4 | 20.8% | 106 | 780 (597) | 7 |
| Team, no planner | 9.4 | 20.8% | 106 | 321 (261) | 22 |
| Full team | 9.4 | 20.8% | 106 | 345 (256) | 27 |
