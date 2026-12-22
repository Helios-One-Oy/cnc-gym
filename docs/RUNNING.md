# Running the benchmark

## Requirements

- Python 3.10 or newer, and this repo installed with `pip install -e '.[sandbox]'`.
- The Claude Code CLI (`claude`) installed and logged in. It runs the Claude models and the judge.
- For a GPT model: the Codex CLI (`codex`) and an OpenAI API key in `CODEX_API_KEY` or `OPENAI_API_KEY`.
- Access to the judge model (`claude-opus-5-5` by default), also when you test another model.
- Network access only to build the runtime venv the first time (below). The runs themselves need the model
  API and nothing else. A run that fetches anything from the network is marked contaminated.
- Tokens. For claude-opus-5-5 at effort high, one agent run used on average about 1.47 million input tokens
  (about 1.37 million of them cache reads) and 57,000 output tokens. A full sweep of the 37 public tasks is
  then about 54 million input tokens and 2.1 million output tokens for the agent. The judge adds one session
  per run that passes the gate.

## Time cap

Each run gets 45 minutes (`--minutes`) of wall-clock time. The cap includes model latency and the agent's own
gate runs, which share the machine's CPU with the other runs of `--par`. A run
still going at the cap is killed and scores 0.

## Commands

```
python -m cncgym run --model MODEL (--tasks ID... | --all) [--out RUNS] [--par 6] [--minutes 45]
                     [--attempt 1] [--tasks-dir tasks] [--keys-dir keys] [--judge claude-opus-5-5]
                     [--effort high] [--judge-effort high] [--stagger 45] [--stop-after MINUTES] [--no-judge] [--display TEXT]
python -m cncgym grade TASK_ID OUT_DIR [--judge MODEL] [--judge-effort high] [--dest DIR] [--check check.json] [--force]
python -m cncgym recheck RUNS [--rejudge-changed] [--par 4] [--runtime-venv VENV]
python -m cncgym recheck RUNS --audit-only [--runtime-venv VENV] [--tasks-dir tasks] [--keys-dir keys]
python -m cncgym recheck RUNS --rejudge-all [--par 4] [--stagger 0] [--judge MODEL] [--judge-effort high]
python -m cncgym submit --label LABEL --task ID PACKAGE_DIR --runs RUNS [--kind external|reference|assisted]
                        [--machine FILE] [--note TEXT] [--display TEXT] [--judge MODEL] [--judge-effort high] [--replace]
python -m cncgym board RUNS --json site/board.json
```

Run them from the repo with the repo's venv. `--tasks-dir` and `--keys-dir` point at a private set.

## What one run does

For each (model, task, attempt):

1. Makes a fresh job folder `RUNS/<model>/<task>/a<K>/job` with `cncgym prepare`: the part, the drawing,
   task.json and the shop. It adds PROGRAMMER.md (the brief) and SUBMISSION.md (the formats). Nothing else.
   Before the agent starts, the harness checks that every file the brief's "What you have" section names is
   in the folder (the drawing only when the task has one), plus SUBMISSION.md and shop/SHOP.md. A missing
   file stores the run as `error` and no agent starts.
2. Starts the agent CLI in that folder with a short prompt that points at PROGRAMMER.md and fences the agent
   in the folder. The agent's `python` is the runtime venv (below). The run is killed, with its whole process
   group, at `--minutes` of wall-clock time, and scores 0.
3. Audits the agent's log (`audit.json`): a call that names a protected place (other runs, the repo, the
   tasks, the keys, the judge's folders, another job's CLI project folder) makes the run contaminated, and so
   does a call that fetches from the network (`network_access`); other paths outside the job folder are
   recorded as `outside_access` (docs/SCORING.md).
4. Runs the gate with the repo's own code on the original task folder: `check.json`, `check.log`.
5. If the gate passed and the agent finished in time, starts a fresh judge session with prompts/GRADER.md,
   the key, the task, the package and check.json. The judge runs blind (below). Its `grade.json` and
   `grade.md` are copied next to the job folder.
6. Writes `score.json` (docs/SCORING.md).

Files per attempt: `agent.jsonl` (the agent's stream-json log), `agent.stderr.log`, `agent.json`,
`audit.json`, `check.json`, `check.log`, `judge.jsonl`, `judge.json`, `grade.json`, `grade.md`,
`score.json`, and `job/` with the package in `job/out/`.

## Blind judging

The judge must not know which model made the package. So it never runs in the run folder, whose path names
the model. Before each judge session the harness makes a fresh folder with a random name under a temp root
(`$CNCGYM_JUDGE_TMP`, else the system temp folder). It copies into it:

- `package/`: the package (`job/out`), regular files only, no symlinks,
- `task/`: the files the programmer saw (task.json, part.step, drawing.pdf, preview.png),
- `key.json`, `shop/` (with the submission's machine file when there is one), `GRADER.md`,
- `check.json`: the gate report without its `model` fields.

In every copied file and file name, the run paths become the neutral ones and the model name or label
becomes `anonymous` (any case). The judge runs in that folder. Afterwards `grade.json` and `grade.md` are
copied back and the folder is deleted. The judge's own log (`judge.jsonl`) stays in the run folder.
score.json records `judged_blind: true` and `grader_version`, a short hash of prompts/GRADER.md.

The scrub cannot catch a package that names its maker in other words (a vendor name, a style). The grader
brief tells the judge to grade the NC and the key only.

## Gate only, judge later

`run --no-judge` does the agent, the audit and the gate, then stops. A run whose gate passed is stored with
status `gated`: score.json has the gate, minutes, turns and tokens, but no grade and no score. A gated run is
not on the board. A gate fail, a timeout or a missing package is scored 0 as usual.

The judge comes later, without running the agent again:

- `run` with the same arguments and without `--no-judge` judges each gated run and scores it.
- `recheck RUNS --rejudge-all` judges every gated run too (below).

`run --no-judge` skips the judge's health check. A second `run --no-judge` skips gated runs.
Plain `recheck` runs the gate on gated runs as well: a gated run whose gate now fails scores 0, the others
stay gated.

## Resuming

`run` is safe to start again with the same arguments. A run with a scored `score.json` is skipped. A run
that stopped after the agent finished (gate crash, judge error) keeps the agent's work and continues from the
next step. A run whose agent died from an API or quota error starts again from a fresh job folder. A new
attempt of the same task is `--attempt 2`.

## Where runs live

Runs must be outside the repo, so an agent never finds the repo, the keys or other runs near its folder.
The default root is `$CNCGYM_HOME/runs`. `CNCGYM_HOME` defaults to `~/.cache/cnc-gym`. `run` refuses an
`--out` inside the repo.

## The runtime venv

The agent's Python is `$CNCGYM_HOME/runtime-venv` (or `CNCGYM_RUNTIME_VENV`). `run` builds it the first time
and rebuilds the package when the source changes: it builds a wheel from a clean copy of `cncgym/` and
pyproject.toml alone, refuses a wheel that holds anything else, and installs it with the `sandbox` extra
(CadQuery, shapely; numpy, trimesh and OCP come with the package). The agent's environment puts this venv
first on PATH and sets `CNCGYM_SHOP` to the job's own `shop/`, so `python -m cncgym check . out` works inside
the job folder without the repo.

The venv also gets numba (the `fast` extra). The gate's kernels are compiled the first time they run, which
takes minutes. So the build step runs the gate once on a task that has a reference package, with
`NUMBA_CACHE_DIR` set to `runtime-venv/numba-cache`, and then times a second fresh process. The agent's
environment gets the same `NUMBA_CACHE_DIR`, so its first gate call uses the compiled code. A rebuild clears
the cache and warms it again.

## Agents and adapters

The harness talks to an agent CLI through an adapter (cncgym/harness/adapters.py): the command for the
agent, the command for the judge, a health check, the environment, and how to read the log (tokens, turns,
errors, tool calls). There are two: `claude` for model names that start with `claude`, and `codex` for names that
start with `gpt-` (`--adapter` overrides). To add another CLI, write one class with those methods and register it
in `ADAPTERS`.

The claude adapter runs:

```
claude -p PROMPT --model MODEL --permission-mode bypassPermissions --output-format stream-json --verbose \
  --safe-mode --strict-mcp-config --disable-slash-commands --tools Bash,Read,Write,Edit,Glob,Grep
```

`--safe-mode`, `--strict-mcp-config` and `--disable-slash-commands` keep the user's own CLAUDE.md, skills,
hooks, plugins and MCP servers out of the run, so every model gets the same brief. `--tools` leaves files and
a shell: no subagents, no web, no scheduling or messaging tools. Settings files installed system-wide for the
CLI still load; run the benchmark on a machine without them. `IS_SANDBOX=1` is set.
The CLI's usual endpoint and login are used as they are.

The codex adapter runs `codex exec --json --model MODEL` with the effort in `model_reasoning_effort`, no
sandbox and no approvals (as for claude). HOME and CODEX_HOME are `$CNCGYM_HOME/codex-home`, a folder that holds
nothing of the user's, so no AGENTS.md, skills or config reach the model. Web search, subagents, apps, plugins,
browser and image generation are off. The agent has a shell, a file editor and an image viewer. Unlike Claude
Code, the CLI cannot open a PDF itself: the agent turns drawing.pdf into an image or text with a shell command.
The environment is built from a short list, and the API key is hidden from the commands the model runs. After
the run the harness copies the CLI's session file to `agent.rollout.jsonl`: tokens, served models and the audit's
tool calls, file edits included, are read from it.

## Model calls and concurrency

- `--par` runs at once, default 6, never more than 10. Each run holds one model session at a time (agent,
  then judge).
- `--stagger SECONDS` (default 45) is the least time between two agent starts, so a batch does not open all
  its sessions at once.
- `--effort LEVEL` (low, medium or high; default high) is passed to the agent as `claude --effort`, or as
  `model_reasoning_effort` for codex.
  xhigh and max are refused. score.json and the board record it per run as `effort`.
- `--judge-effort LEVEL` (default high) is the judge's `claude --effort`, independent of `--effort`. score.json
  records it as `judge_effort`. Keep it at high so grades compare across models. `grade`, `submit` and
  `recheck` take `--judge-effort` too (`--effort` there is an old name for it).
- The harness reads the model name on every assistant message of the agent's and the judge's logs (for codex:
  on every response in the session file) and records the sets as `served_models` and `judge_served_models`. If the agent's log shows any model
  other than the one asked for, the run is stored as `error` with `reason: model_mismatch`: it is not scored
  and the next invocation runs the agent again. The same holds for the judge (its grade is set aside as
  grade.mismatch.json and the next invocation judges again).
- Before a batch, the harness asks the agent model and the judge model for "pong". If either does not
  answer after three tries, it stops with exit code 3 and runs nothing.
- On an API or quota error or a rate limit the harness waits (1, 2, 4 minutes) and tries the same step again, up to
  `--retries` times (default 3). After that the run is stored as `error`. Exit code 4 means some runs ended
  in error; start the same command again later.

## Stopping a sweep

- `--stop-after MINUTES`: after that many minutes no new run starts. Runs already going finish (agent, gate,
  judge), then `run` exits 0. Runs not started stay unstarted and the next invocation picks them up.
- A first SIGTERM does the same at once. A second SIGTERM kills the process groups of every running agent,
  judge and gate and exits with code 143. Those runs start again from the agent next time.

## Re-running the audit and the gate

Every `recheck` first runs the contamination audit again, with the current rules, on every finished (scored
or gated) run that has an agent log. It keeps the old audit as audit.prev.json (only when the result changed,
so a second recheck keeps the first copy) and updates score.json: `contaminated`, `contamination`,
`contamination_reasons`, `network_access`, `outside_access`, `audit_version`, and `prev_contaminated` when
the verdict changed. Runs made before the network rule are checked against it this way. The score is not
touched: score.json always holds what the run earned and the board zeroes contaminated runs, so a run that is
no longer contaminated counts again at once. A gated run stays gated. Pass the `--tasks-dir` and
`--keys-dir` the runs used, and `--runtime-venv` when it is not the default. `recheck RUNS --audit-only` does
only this: no gate, no judge.

Then `recheck RUNS` runs the gate with the current repo code on the package of every finished (scored) run under
RUNS. It keeps the old report as check.prev.json, writes a new check.json and updates score.json (gate,
gate failures, cycle time, score, `prev_gate` when the gate changed). check.json and score.json record
`checker_version`: the package version plus a short hash of the cncgym/checks sources.

A run whose gate now passes but has no grade is stored as `error` at the judge stage, so the next `run` judges
it without running the agent again. With `--rejudge-changed`, `recheck` runs the judge itself for those runs.
A run whose gate no longer passes scores 0; its old grade.json stays on disk. When the checker itself crashes,
the old check.json is put back and score.json is not touched.

## Judging again

`recheck RUNS --rejudge-all` judges every finished run whose gate passed again, blind, with the current
prompts/GRADER.md. It also judges every gated run (`run --no-judge`) for the first time and scores it. It does
not run the gate; run plain `recheck` first when the gate code changed.

- The old grade is kept as grade.prev.json (and grade.prev.md, judge.prev.json, judge.prev.jsonl).
- score.json gets the new grade and score, `prev_grade`, `grader_version`, `judged_blind: true` and
  `rejudged`.
- Each run gets a marker, `rejudge.json`, with the grader version. A second invocation skips runs whose
  marker names the current version, so a stopped pass continues where it stopped. A changed GRADER.md starts a
  new round.
- `--par N` judges at once, at most 8. `--stagger S` is the least time in seconds between two judge starts.
- When the judge fails or another model served it, the old grade is put back, score.json is not touched and
  the run is tried again next time. A gated run stays gated. Exit code 4 means some runs were not judged again.

## Outside packages

`submit` puts a finished package from anywhere on the board: a result from another harness or lab, a human
reference program, or a package made with tools such as CAM. It takes a submission folder as in
docs/SUBMISSION.md (job.json, tools.json, nc/ and the papers).

1. Copies the package to `RUNS/<label>/<task>/a1/job/out` (regular files only).
2. Runs the gate, with `--machine FILE` when given. The file is kept as `machine.json` in the run folder, so
   `recheck` and `--rejudge-all` use it too, and the judge sees it as the shop's machine.
3. Runs the blind judge when the gate passed. Missing papers (setup sheet, process plan) do not make the
   package invalid; the judge grades what is there.
4. Writes score.json with `kind` (external, reference or assisted; default external), `label`, `note`,
   `judge_effort` and `machine` (the file name). It has no agent, so no minutes, turns or tokens.

The label is the entry's folder and key on the board, so it holds letters, digits, - _ . only. A label holds
one kind only. A scored entry is not replaced
unless `--replace` is given. Exit code 2 means the arguments were wrong, 4 that the gate or the judge broke.

## Display names

`submit --display "TEXT"` and `run --display "TEXT"` store a free-text name in score.json as `display`: one line,
at most 80 characters. The board's model entry carries `display`; without one it is the label (for `run`, the
model name). When the runs of one label differ, the most recently finished one wins.

An optional file `RUNS/labels.json` fixes names without touching runs. The board applies it last:

```json
{"shop-ref": {"display": "Shop reference program", "kind": "reference", "note": "hand-written"}}
```

Each field is optional. `kind` must be one of model, external, reference, assisted. It changes the entry's kind
on the board, its runs' kind and whether they count in the task statistics. score.json files stay as they are.

## Tests

```
pip install -e '.[sandbox]' pytest && python -m pytest -q tests
```

`python -m pytest -q tests/harness` runs the harness tests alone, without the gate's slower tests.

The harness tests use a fake agent CLI and make no model calls. They cover scoring, resume, the timeout kill,
API error retries, the contamination audit (paths and network fetches), the judge's own effort, the board, served model checks, the stagger, the graceful and the hard
stop, missing job files, recheck, blind judging (no judge prompt, path or file names the model), judging
again, submit, the board's kinds and grade counts, `run --no-judge` and judging gated runs later, display names,
labels.json and the board's pending counts.
