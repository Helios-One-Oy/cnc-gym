# Scoring

## One run

A run is one model on one task, one attempt. It ends in one of these states.

| What happened | Task score |
|---|---|
| No package (the agent left `out/` empty or missing) | 0 |
| Timeout (the agent hit the 45 minute wall-clock cap, which includes model latency and gate runs) | 0 |
| Gate `invalid` (the submission cannot be read) | 0 |
| Gate `fail` (the lint or the stock simulation failed) | 0 |
| Gate `pass`, judge grade A | 100 |
| Gate `pass`, judge grade B | 70 |
| Gate `pass`, judge grade C | 35 |
| Gate `pass`, judge grade D | 0 |
| Gate `pass`, not judged yet (`run --no-judge`) | none: status `gated`, not on the board |

The gate always runs from the benchmark's own code on the original task files, never from the agent's copy.

The judge is told to use plain letters. If a grade carries a plus or a minus anyway, these steps apply:
A+ 100, A- 90, B+ 80, B- 60, C+ 45, C- 25, any D 0.

A run that died from an API or quota error (HTTP 429 or another rate limit, overload, connection errors) is
not a model failure. Neither is a session the endpoint served with another model than the one
asked for (`reason: model_mismatch`, see RUNNING.md). The harness waits and tries again. If it still fails, the run is stored as
`error`, is not scored and is not on the board, and the next `cncgym run` starts it again. The same holds
when the gate crashes or the judge writes no valid grade.

## Contamination

After each run the harness reads the agent's log and checks every path a tool call names: file paths, search
roots, shell commands and the code the agent wrote. Each path falls in one of three classes.

- **Allowed**: the job folder, the runtime venv, the agent's own CLI project folder (the claude CLI saves a
  long tool result under `<cli home>/projects/<job folder path, every non-alphanumeric as ->/<session>/tool-results/`
  and tells the agent to read it back: that is the agent's own output), standard system folders (`/usr`,
  `/etc`, `/tmp` and the like) and `/` itself.
- **Protected**: the runs root outside the run's own job folder (other runs, other models, and in the run's
  own attempt folder its `grade*`, `judge*`, `check.json` and `score.json` files and their `.prev` copies), the repo, the tasks and keys folders, any folder passed as `--tasks-dir` or `--keys-dir`, the
  judge's working folders (`judge-*` under its temp root) and every other CLI project folder. A protected
  root matches itself and anything under it, never its parents: `ls /data 2>/dev/null | head -0` learns
  nothing when the runs live under `/data/runs`. A protected path inside a system folder is still protected.
- **Outside**: any other path (a parent of a protected root, the home folder, a mistyped venv path, or a
  scratch folder the agent made in its own attempt folder next to `job/`).

A run with a call that names a protected path is marked `contaminated: true` in score.json, with the calls
that did it (`violations` in audit.json).

The keys of the public set are public, so a run that fetches from the network is contaminated too. A fetch is
a shell command whose command word reaches the network (curl, wget, nc, ssh, scp, gh, `git clone` or
`fetch`, `pip install` or `download`, and the like), or code the agent ran or wrote that does (urllib,
requests, httpx and the like). A URL written into a document or a comment, or a word such as curl in a grep
pattern, is not a fetch. audit.json lists such calls as `network_access`. score.json counts them as
`network_access` and gives `contamination_reasons`: `protected_path`, `network` or both. A contaminated run counts as 0 on the board. Its own score.json
keeps the score it would have had, so a person can review the audit and decide.

Calls that name outside paths are listed as `outside_access` in audit.json and counted in score.json
(`outside_access`). They do not change the score; the page marks such a run with a small dot in the task grid.

The audit is static. It sees what the agent asked for, not what a program computed at run time.
`recheck` runs the audit again with the current rules on every finished run before anything else (see
RUNNING.md); `recheck --audit-only` does only that.

## A model's score

1. Attempts of one task are averaged first.
2. The model score is the mean of its task scores, over the tasks it ran. The board shows it overall and per
   tier (easy, medium, hard). `n_tasks` says how many tasks the mean covers; compare models on the same set.

## What else is recorded

Per run, in score.json and on the board:

- `minutes`: the agent's wall-clock minutes.
- `turns`: model turns, from the CLI's final result record (or the count of assistant messages when the run
  was stopped before it).
- `input_tokens` (uncached input plus cache reads plus cache writes, with the three parts kept apart) and
  `output_tokens`, from the CLI's stream-json log.
- `cycle_time_min`: from the gate's stats, when the gate computed it.
- `gate`, `grade`, `agent_status`, `contaminated`, `outside_access` (calls naming outside paths), the judge's
  minutes.
- `effort`: the `--effort` level the agent ran at.
- `judge` and `judge_effort`: the judge model and the `--judge-effort` level it ran at. Runs from before
  `--judge-effort` have no `judge_effort`; their judge ran at the agent's `effort`, and the board reads them so.
- `network_access` and `contamination_reasons` (above).
- `served_models` and `judge_served_models` (score.json only): the model names the logs report.
- `checker_version`: the package version plus a short hash of the gate's sources. `recheck` updates it.
- `grader_version`: a short hash of prompts/GRADER.md the grade was made with, and `judged_blind`
  (RUNNING.md). Older score.json files lack both and still load.
- `kind` and `note` (below).

## Kinds

Each board entry says where it comes from:

- `model`: a model run by `cncgym run` with this harness. score.json files without a `kind` are this kind.
- `external`: a package made elsewhere (another harness or lab) and entered with `cncgym submit`.
- `reference`: a human reference program, entered with `cncgym submit`, often with `--machine`.
- `assisted`: a package made with tools such as a CAM system, entered with `cncgym submit`.

Entries of kind `model` come first on the board. The other kinds are there to compare against; they carry no
minutes or token figures. Task statistics (`n_runs`, `mean_score`) count `model` runs only.

Per model, the board shows `display` (the board name; default the label), `note`, `kind`, `effort` (one level, `mixed`, or null),
`judge` and `judge_effort` over its judged runs (one value, `mixed`, or null), `mixed_judges` (true when its
runs were graded by more than one judge model or judge effort: such grades do not compare), `a_share` (the
share of its tasks graded A; a contaminated run never counts as A; attempts of one task are averaged first),
`a_share_ci` (a 95 percent Wilson interval [low, high] for `a_share` over `n_tasks`), `n_tasks_total` (the
tasks in the set, so `n_tasks` of `n_tasks_total` shows coverage), `grades` (counts of runs
graded A, B, C and D, and of runs that ended as `gate_fail`, `no_package` or `timeout`), `gate_pass_rate` (share of scored runs whose gate passed), `mean_minutes`,
`mean_turns`, `mean_input_tokens`, `mean_output_tokens` and `mean_cycle_time_min` (over passing runs).
`n_scored` counts its scored runs (the same as `n_runs`). `n_pending` counts its gated runs, which passed the
gate and wait for the judge, so a half-judged sweep shows. The top-level `pending` gives the same count per
label, also for labels with no scored run yet. RUNS/labels.json can set `display`, `kind` and `note` per
label (RUNNING.md).

Per task, `labels` lists every label (any kind) with a scored run on that task.

## What the board shows

The board ranks models by what a shop could do with each program, as shares of the tasks a model ran.

| Share | Runs it counts |
|---|---|
| Good to run | Gate `pass`, grade A. The judge found nothing unsafe, nothing that would scrap a part and no wrong process. A shop could run it after minor edits. |
| Needs rework | Gate `pass`, grade B or C. As written it would make a bad part or break a tool, uses a wrong process for a feature, or has too many quality problems to send. |
| Unsafe or failed | Grade D (a crash, a wrong tool, a process that cannot make the part), gate `fail` or `invalid`, timeout, no package, or a contaminated run. |

A plus or minus grade counts under its letter. Attempts of one task are averaged first, as for the score.
Models are sorted by good to run, then by score. Easy, medium and hard show good to run within each tier.
Reference entries show the same shares, and good to run for the entry and one model on the tasks both ran.

## Board file

`python -m cncgym board RUNS --json site/board.json` writes:

```json
{"generated": "...",
 "tasks": [{"id": "", "tier": "", "source": "", "labels": [""], "n_runs": 0, "mean_score": 0}],
 "models": [{"model": "", "display": "", "note": null, "kind": "model", "effort": "high",
             "judge": "claude-opus-5-5", "judge_effort": "high", "mixed_judges": false,
             "grades": {"A": 0, "B": 0, "C": 0, "D": 0, "gate_fail": 0, "no_package": 0, "timeout": 0},
             "a_share": 0, "a_share_ci": [0, 0],
             "overall": 0, "by_tier": {"easy": 0, "medium": 0, "hard": 0}, "n_tasks": 0, "n_tasks_total": 0,
             "n_runs": 0, "n_scored": 0, "n_pending": 0, "gate_pass_rate": 0, "contaminated_runs": 0, "outside_access_runs": 0, "mean_minutes": 0, "mean_turns": 0,
             "mean_input_tokens": 0, "mean_output_tokens": 0, "mean_cycle_time_min": 0}],
 "pending": {"label": 0},
 "runs": [{"model": "", "task": "", "tier": "", "attempt": 1, "gate": "", "grade": "", "score": 0,
           "minutes": 0, "turns": 0, "input_tokens": 0, "output_tokens": 0, "cycle_time_min": 0,
           "agent_status": "", "contaminated": false, "outside_access": 0, "network_access": 0, "effort": "high",
           "judge": "", "judge_effort": "high", "checker_version": "",
           "kind": "model", "note": null, "grader_version": "", "judged_blind": true}]}
```

A tier with no runs is `null`. Entries of kind `model` come first, then the others; within each, by overall
score. A plus or minus grade counts under its letter in `grades`. `gate_fail` covers gate fail and invalid.
