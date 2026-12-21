# CNC Gym: formats and interfaces

CNC Gym is a benchmark for AI CNC programming. An agent gets a part and a shop and must deliver programs a
job shop could run. An automatic gate checks the posted G-code against the part. A judge model then grades
packages that pass, against an answer key the agent never sees.

Track in v1: **open**. The agent gets no CAM system. It has a Python sandbox (CadQuery/OCP, numpy, shapely,
trimesh) and the same checker the gate uses, and may write any code it likes.

## Shop (shop/)
- `machine.json`: Haas VF-2, 3-axis vertical mill (travels, 8,100 rpm, 30 hp, CT40, 20 tools, 650 ipm feed,
  1,000 ipm rapid, 6 in vise, flood coolant).
- `crib.json`: the only tools that exist. Never invent a cutter.
- `SHOP.md`: what the agent is told about the shop (vise, jaws, parallels, stops, how zero is picked up).

## Task (tasks/<id>/)
- `part.step`: one solid.
- `drawing.pdf`: when the task has one.
- `task.json`: customer side only: id, name, tier (easy | medium | hard), source (synthetic | catalogue |
  public-real), material, quantity, units, default_tolerance, notes[], features[] (sizes, threads,
  tolerances; never how to make them), licence, attribution.
- `preview.png`.
- `tasks/index.json`: every public task with id, tier, source.
No answer key ever sits inside tasks/.

## Key (keys/<id>.json)
Stock, expected setups, each feature's intended process (with acceptable alternatives), the flags a good
programmer raises (drawing against model, lathe part, and so on). Keys of the public set are in the repo.
Keys and tasks of the private set are not.

## Submission (<out>/)
- `job.json`: units, stock box, setups in machining order (name, WCS, NC files, rotation and translation
  from part to setup frame), as documented in docs/SUBMISSION.md.
- `tools.json`: the tools used, all from the crib.
- `nc/*.nc`: posted programs, Haas (Fanuc-style) G-code.
- `setup_sheet.md`: what the operator does: stock, workholding, zero, tools, what to measure and when,
  and every question for the customer.
- `process_plan.md`: features, operations, tools, cutting data, order, and why.
- `summary.json`: {task, setups, tools, cycle_time_min, questions[]}.

## Commands (python -m cncgym ...)
- `prepare TASK_DIR JOB_DIR`: copy what the agent may see (part, drawing, task.json, shop/) into JOB_DIR.
- `check TASK_DIR OUT_DIR [--json PATH] [--png]`: the gate. Exit 0 pass, 1 fail, 2 invalid submission.
  JSON: {gate: "pass" | "fail" | "invalid", passed, failures[{code, severity, setup, file, line, message}],
  warnings[], stats{cycle_time_min, ...}}.
- `run --model M --tasks ID... --out RUNS [--par N] [--minutes 45]`: run agents, gate, judge. Resumable.
- `grade TASK_ID OUT_DIR [--judge MODEL]`: judge one package against its key, write grade.json.
- `board RUNS --json site/board.json`: aggregate scores.

## Score
Gate fail, invalid, timeout, no package or a contaminated run: 0. Otherwise the judge's grade maps to a task score from 0 to 100
(docs/SCORING.md). A model's score is the mean over tasks, shown per tier and overall.
