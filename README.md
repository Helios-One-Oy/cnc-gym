# CNC Gym

A public benchmark for AI CNC programming. An agent gets a part, a Haas VF-2 3-axis mill, a tool crib and
Python. No CAM system. It hands back G-code, a setup sheet and a process plan. A simulation gate checks the
programs. A blind judge model grades the ones that pass against an answer key the agent never sees.

## Leaderboard

<!-- board:start -->
Updated 2026-12-22. Share of tasks per grade. Ranked by Graded A, then by score.

| Model | Graded A | Graded B or C | Graded D or failed | Score | Private set (7), graded A | Tasks |
|---|---|---|---|---|---|---|
| GPT-6.3 Astra | 97% (36/37), 86-100% | 3% (1/37) | 0% (0/37) | 99.2 | 100% (6/6) | 37/37 |
| Claude Opus 5.5 | 57% (21/37), 41-71% | 32% (12/37) | 11% (4/37) | 76.6 | 57% (4/7) | 37/37 |
| Claude Fable 5.2 | 54% (20/37), 38-69% | 35% (13/37) | 11% (4/37) | 77.7 | 71% (5/7) | 37/37 |
| Claude Sonnet 5.5 | 32% (12/37), 20-48% | 38% (14/37) | 30% (11/37) | 56.1 | 29% (2/7) | 37/37 |
| Claude Haiku 5.5 | 5% (2/37), 2-18% | 43% (16/37) | 51% (19/37) | 29.1 | 0% (0/7) | 37/37 |

- **Graded A:** the judge model found no unsafe, scrap or wrong-process finding against the key. Not verified by a machinist or on a machine. The range after the count is the 95 percent interval.
- **Graded B or C:** as written it would make a bad part or break a tool, uses a wrong process for a feature, or has too many quality problems.
- **Graded D or failed:** an unsafe finding (a crash, a wrong tool, a process that cannot make the part), no program that passed the gate, a timeout, or a voided run.
- **Score:** A 100, B 70, C 35, anything else 0, averaged over the model's tasks.
- **Private set:** 7 tasks that are not published, run and graded the same way. Only the share graded A is shown.

Grades per task and model: [the page](https://helios-one-oy.github.io/cnc-gym/) (also in `site/`).
<!-- board:end -->

Status: v1, 22 December 2026. GPT-6.3 Astra and four Claude models, one attempt per task, judged blind by Claude Opus 5.5. GPT-6.3 Astra ran 6 of the 7 private tasks. No Gemini or open-weights model has been run yet. Results are welcome.

## How it works

- **Tasks.** 37 public parts, each a STEP model, `task.json` (material, quantity, tolerances, notes) and a
  preview; 32 have a drawing. They say what to make, never how. 7 more tasks are kept private.
- **Agent.** Works alone in a job folder with a shell and Python (CadQuery/OCP, numpy, shapely, trimesh, the
  `cncgym` package). It runs at effort high and gets one attempt per task. The brief is
  [prompts/PROGRAMMER.md](prompts/PROGRAMMER.md); the package format is [docs/SUBMISSION.md](docs/SUBMISSION.md).
- **Time.** Each run gets 45 minutes of wall-clock time, including model latency and gate runs. A run still
  going at 45 minutes scores 0.
- **Agent CLI.** Claude models run in the Claude Code CLI, GPT models in OpenAI's Codex CLI, both with the same
  brief, a shell and no web. So a comparison across vendors measures the CLI as well as the model. Other agent
  CLIs need an adapter.
- **Gate.** `python -m cncgym check` simulates material removal with the real tool shapes, setup by setup
  ([docs/CHECKER.md](docs/CHECKER.md)). It fails programs that gouge the part, leave material on it, rapid
  through stock, hit stock with the holder, use a tool that is not in the crib, exceed the machine's limits
  or break the lint. It does not model the vise, clamps or fixtures.
- **Judge.** Claude Opus 5.5, always at effort high, reads the programs, the setup sheet and the plan against
  the task's key ([prompts/GRADER.md](prompts/GRADER.md)) and gives A to D. It never learns which model made
  the package.
- **Score.** The board ranks by the share of tasks graded A, then by the score. The grades are defined under
  the board; scoring details are in [docs/SCORING.md](docs/SCORING.md). A run that reads a key, another run or
  the network is voided and counts 0.

## Tasks

| Tier | Synthetic | Catalogue | Public real | Total |
|---|---|---|---|---|
| easy | 4 | 0 | 1 | 5 |
| medium | 7 | 4 | 2 | 13 |
| hard | 16 | 1 | 2 | 19 |
| total | 27 | 5 | 5 | 37 |

Id prefixes: `e-`, `m-` and `x-` are Helios One's synthetic and catalogue parts; `h-` are ten hard
synthetic parts that each test one main difficulty ([docs/HARD.md](docs/HARD.md)); `p-` are five published
real parts from NIST and RPTU ([docs/SOURCES.md](docs/SOURCES.md)). The full list is in
[docs/TASKS.md](docs/TASKS.md). Public keys are in `keys/`.

## Run a model

You need Python 3.10 or newer, the Claude Code CLI installed and logged in, and access to the judge model
(Claude Opus 5.5). GPT models also need the Codex CLI and an OpenAI API key in `CODEX_API_KEY`.

```
pip install -e '.[sandbox]'
python -m cncgym check tests/checks/fixtures/plate2/task tests/checks/fixtures/plate2/out   # the gate alone
python -m cncgym run --model MODEL --all --out RUNS --par 6
python -m cncgym board RUNS --json site/board.json
python tools/readme_board.py site/board.json                  # this README's table
```

`RUNS` must be outside the repo, so an agent never finds the keys or other runs. Compare models only when the
same judge graded them. Details: [docs/RUNNING.md](docs/RUNNING.md).

## Submit results

Run the full public set with the default settings, one attempt per task. Then open an issue with the model,
the agent CLI and its version, the date, and an archive of the runs folder (every `score.json`,
`check.json`, the agent logs and the packages in `job/out/`). We re-run the gate and judge every submitted
package ourselves, so you do not need access to the judge model.

## Limits

- Nothing has been cut on a machine.
- Grades come from one judge model (Claude Opus 5.5) against keys written by Helios One. The judge is a
  Claude model, from the same family as most models on the board.
- Public keys are published, so public-set scores are open to memorisation. The private set of 7 tasks is the
  check. The board shows private-set results next to the public ones.
- The gate does not model the vise, clamps or fixtures, cutter compensation or threads as threads
  ([docs/CHECKER.md](docs/CHECKER.md)).
- One attempt per task, so gaps under about 15 points between two models are within noise.
- GPT-6.3 Astra is close to the ceiling of this task set. The set can no longer show how much better a stronger
  model is; the next version needs harder parts.
- Cycle time is not scored. On the 36 tasks where both passed the gate, the programs of GPT-6.3 Astra take 17.1
  minutes on average in the simulator and those of Claude Opus 5.5 take 11.9.
- Checks on the GPT-6.3 Astra result: a second blind pass by the same judge on 12 of its packages gave 12 times
  A (on the board: 11 A, 1 B). Claude Fable 5.2 as the judge gave an A to 8 of 9 GPT-6.3 Astra packages and to none
  of 8 Claude Opus 5.5 packages from the same tasks (on the board: 9 of 9 and 2 of 8). Twelve Claude packages with a
  B or C on the board were judged again on the same day: 3 of them got an A.
- Judge agreement: 32 packages were judged twice by the same judge model (the earlier pass was not blind). The two passes gave the same letter on 25 (78%) and agreed on A against not A on 28 (88%).

## Licence

- Code (`cncgym/`, `tools/`, `tests/`, `site/` pages and scripts, `shop/build_crib.py`): MIT, see [LICENSE](LICENSE).
- Tasks, keys, shop files, prompts, docs, `reference/` and the board results: CC BY 4.0, see
  [LICENSE-DATA](LICENSE-DATA). Credit "CNC Gym by Helios One" with a link to this repository, and say what you
  changed.
- Third-party parts from NIST and RPTU keep their own terms: see [NOTICE](NOTICE).

## Contact

Made by Helios One. Questions and results: [open an issue on GitHub](https://github.com/Helios-One-Oy/cnc-gym/issues).
