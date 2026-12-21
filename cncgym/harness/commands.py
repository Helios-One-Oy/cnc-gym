"""Argument parsing for: run, recheck, grade, submit, board."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .adapters import ADAPTERS, DEFAULT_EFFORT, EFFORTS, adapter_for
from .paths import DEFAULT_JUDGE, DEFAULT_PAR, MAX_AGENTS, REPO, default_runs, runtime_venv


def _task_ids(tasks_dir: Path, ids: list[str] | None, all_: bool) -> list[str]:
    if all_:
        idx = json.loads((tasks_dir / "index.json").read_text())
        rows = idx.get("tasks", idx) if isinstance(idx, dict) else idx
        return [r["id"] if isinstance(r, dict) else str(r) for r in rows]
    missing = [t for t in ids or [] if not (tasks_dir / t / "task.json").exists()]
    if missing:
        raise SystemExit(f"unknown tasks in {tasks_dir}: {', '.join(missing)}")
    return list(ids or [])


def cmd_run(a) -> int:
    from .runner import RunConfig, Stopper, run_batch
    from .runtime import ensure_runtime
    if a.par > MAX_AGENTS:
        print(f"--par {a.par} capped at {MAX_AGENTS}", file=sys.stderr)
    from .runner import check_display
    try:
        check_display(a.display)
    except ValueError as e:
        raise SystemExit(f"run: {e}")
    tasks_dir, keys_dir = Path(a.tasks_dir).resolve(), Path(a.keys_dir).resolve()
    tasks = _task_ids(tasks_dir, a.tasks, a.all)
    if not tasks:
        raise SystemExit("no tasks: give --tasks ID... or --all")
    runs = Path(a.out).resolve()
    if runs == REPO or REPO in runs.parents:
        raise SystemExit("--out must be outside the repo (agents must never see the repo)")
    venv = Path(a.runtime_venv).resolve()
    ensure_runtime(venv)
    adapter = adapter_for(a.model, a.adapter)
    judge_adapter = adapter_for(a.judge, None)
    cfg = RunConfig(model=a.model, tasks_dir=tasks_dir, keys_dir=keys_dir, runs=runs, venv=venv,
                    minutes=a.minutes, attempt=a.attempt, judge=a.judge, judge_minutes=a.judge_minutes,
                    retries=a.retries, shop_dir=Path(a.shop_dir).resolve() if a.shop_dir else None,
                    effort=a.effort, judge_effort=a.judge_effort, stagger_s=a.stagger, no_judge=a.no_judge,
                    display=a.display)
    stopper = Stopper(a.stop_after)
    stopper.install_sigterm(lambda m: print(m, file=sys.stderr, flush=True))
    results = run_batch(cfg, tasks, adapter, judge_adapter, par=a.par, health=not a.no_health_check,
                        stopper=stopper)
    errors = [r for r in results if r.get("status") not in ("scored", "gated", "skipped")]
    for r in results:
        print(json.dumps({k: r.get(k) for k in ("model", "task", "attempt", "status", "agent_status", "gate",
                                                  "grade", "score", "minutes", "contaminated", "error")}))
    gated = sum(r.get("status") == "gated" for r in results)
    if gated:
        print(f"{gated} run(s) gated, not judged yet: run again without --no-judge, or recheck --rejudge-all",
              file=sys.stderr)
    if errors:
        print(f"{len(errors)} run(s) ended in error and will be re-run by the next invocation", file=sys.stderr)
    if stopper.stopping():
        skipped = sum(r.get("status") == "skipped" for r in results)
        print(f"stopped ({stopper.reason}): {skipped} run(s) not started", file=sys.stderr)
        return 0
    return 4 if errors else 0


def cmd_recheck(a) -> int:
    from .recheck import MAX_JUDGES, reaudit, recheck, rejudge_all
    runs, venv = Path(a.runs).resolve(), Path(a.runtime_venv).resolve()
    if a.audit_only or a.rejudge_all:   # plain recheck audits inside recheck()
        audits = reaudit(runs, Path(a.tasks_dir).resolve(), Path(a.keys_dir).resolve(), venv)
        for r in audits:
            print(json.dumps(r))
        if a.audit_only:
            return 4 if any(r.get("status") == "error" for r in audits) else 0
    if a.rejudge_all:
        if a.par > MAX_JUDGES:
            print(f"--par {a.par} capped at {MAX_JUDGES}", file=sys.stderr)
        rows = rejudge_all(Path(a.runs).resolve(), Path(a.tasks_dir).resolve(), Path(a.keys_dir).resolve(),
                           judge=a.judge, par=a.par, stagger_s=a.stagger, judge_minutes=a.judge_minutes,
                           effort=a.effort, shop_dir=Path(a.shop_dir).resolve() if a.shop_dir else None)
        for r in rows:
            print(json.dumps(r))
        errors = sum(r.get("status") == "error" for r in rows)
        if errors:
            print(f"{errors} run(s) not rejudged; start the same command again to continue", file=sys.stderr)
        return 4 if errors else 0
    rows = recheck(Path(a.runs).resolve(), Path(a.tasks_dir).resolve(), Path(a.keys_dir).resolve(),
                   rejudge_changed=a.rejudge_changed, judge=a.judge, judge_minutes=a.judge_minutes,
                   effort=a.effort, par=a.par, shop_dir=Path(a.shop_dir).resolve() if a.shop_dir else None,
                   venv=venv)
    for r in rows:
        print(json.dumps(r))
    return 4 if any(r.get("status") == "error" for r in rows) else 0


def cmd_grade(a) -> int:
    from .judge import run_judge
    from .runner import repo_gate, _load
    from .scoring import task_score
    tasks_dir, keys_dir = Path(a.tasks_dir).resolve(), Path(a.keys_dir).resolve()
    task_dir = tasks_dir / a.task_id
    out_dir = Path(a.out_dir).resolve()
    dest = Path(a.dest).resolve() if a.dest else out_dir
    dest.mkdir(parents=True, exist_ok=True)
    key = keys_dir / f"{a.task_id}.json"
    if not key.exists():
        raise SystemExit(f"no key {key}")
    if a.check:
        check_json = Path(a.check).resolve()
        check = _load(check_json) or {}
    else:
        check_json = dest / "check.json"
        check = repo_gate(task_dir, out_dir, check_json, dest / "check.log")
        if not check_json.exists():
            check_json.write_text(json.dumps(check, indent=2) + "\n")
    gate = check.get("gate")
    if gate != "pass" and not a.force:
        print(json.dumps({"task": a.task_id, "gate": gate, "grade": None, "score": 0}))
        return 1
    info = run_judge(adapter_for(a.judge, None), a.judge, a.task_id, task_dir, key, out_dir, check_json, dest,
                     shop_dir=Path(a.shop_dir).resolve() if a.shop_dir else None, minutes=a.judge_minutes,
                     effort=a.effort)
    if info["status"] != "graded":
        print(json.dumps({"task": a.task_id, "gate": gate, "status": "error"}))
        return 4
    score = task_score("pass" if a.force else gate, info["letter"], "done")
    print(json.dumps({"task": a.task_id, "gate": gate, "grade": info["letter"], "score": score,
                      "grade_json": str(dest / "grade.json")}))
    return 0


def cmd_submit(a) -> int:
    from .submit import submit
    try:
        d = submit(a.label, a.task, Path(a.package_dir), Path(a.runs), Path(a.tasks_dir).resolve(),
                   Path(a.keys_dir).resolve(), kind=a.kind, machine=Path(a.machine).resolve() if a.machine else None,
                   note=a.note, judge=a.judge, effort=a.effort, judge_minutes=a.judge_minutes,
                   shop_dir=Path(a.shop_dir).resolve() if a.shop_dir else None, replace=a.replace,
                   display=a.display)
    except ValueError as e:
        print(f"submit: {e}", file=sys.stderr)
        return 2
    print(json.dumps({k: d.get(k) for k in ("label", "kind", "task", "status", "gate", "grade", "score", "error")}))
    return 0 if d.get("status") == "scored" else 4


def cmd_board(a) -> int:
    from .scoring import write_board
    board = write_board(Path(a.runs), Path(a.json), Path(a.tasks_dir) if a.tasks_dir else None)
    for m in board["models"]:
        print(f"{m['model']:32s} {m['kind']:9s} scored {m['n_scored']} pending {m['n_pending']}  overall {m['overall']}  easy {m['by_tier']['easy']}  medium "
              f"{m['by_tier']['medium']}  hard {m['by_tier']['hard']}  tasks {m['n_tasks']}  "
              f"gate pass {m['gate_pass_rate']}")
    print(f"wrote {a.json}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="cncgym")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="run agents, the gate and the judge (resumable)")
    r.add_argument("--model", required=True)
    g = r.add_mutually_exclusive_group(required=True)
    g.add_argument("--tasks", nargs="+", metavar="ID")
    g.add_argument("--all", action="store_true")
    r.add_argument("--out", default=str(default_runs()), help="runs root, outside the repo")
    r.add_argument("--par", type=int, default=DEFAULT_PAR, help=f"runs at once (max {MAX_AGENTS})")
    r.add_argument("--minutes", type=float, default=45, help="hard wall-clock cap per agent")
    r.add_argument("--attempt", type=int, default=1)
    r.add_argument("--tasks-dir", default=str(REPO / "tasks"))
    r.add_argument("--keys-dir", default=str(REPO / "keys"))
    r.add_argument("--shop-dir", default=None, help="shop the judge reads (default: the repo's shop/)")
    r.add_argument("--judge", default=DEFAULT_JUDGE)
    r.add_argument("--judge-minutes", type=float, default=30)
    r.add_argument("--adapter", choices=sorted(ADAPTERS), default=None)
    r.add_argument("--retries", type=int, default=3, help="tries per stage on API or quota errors")
    r.add_argument("--runtime-venv", default=str(runtime_venv()))
    r.add_argument("--no-health-check", action="store_true")
    r.add_argument("--effort", choices=EFFORTS, default=DEFAULT_EFFORT,
                   help="claude --effort for the agent (xhigh and max are not allowed)")
    r.add_argument("--judge-effort", choices=EFFORTS, default=DEFAULT_EFFORT,
                   help="claude --effort for the judge, independent of --effort (default high)")
    r.add_argument("--stagger", type=float, default=45, metavar="SECONDS", help="wait between two agent starts")
    r.add_argument("--no-judge", action="store_true",
                   help="agent, audit and gate only; a passing run is stored as gated and judged later")
    r.add_argument("--display", default=None, metavar="TEXT", help="free-text board name (default: the model)")
    r.add_argument("--stop-after", type=float, default=None, metavar="MINUTES",
                   help="start no new run after this; running ones finish, then exit 0")
    r.set_defaults(fn=cmd_run)

    rc = sub.add_parser("recheck", help="re-run the audit and the gate with the current code on finished runs")
    rc.add_argument("runs")
    rc.add_argument("--rejudge-changed", action="store_true",
                    help="judge runs whose gate changed and that now pass without a grade")
    rc.add_argument("--tasks-dir", default=str(REPO / "tasks"))
    rc.add_argument("--keys-dir", default=str(REPO / "keys"))
    rc.add_argument("--shop-dir", default=None)
    rc.add_argument("--judge", default=DEFAULT_JUDGE)
    rc.add_argument("--judge-minutes", type=float, default=30)
    rc.add_argument("--judge-effort", "--effort", dest="effort", choices=EFFORTS, default=DEFAULT_EFFORT,
                    help="claude --effort for the judge (default high)")
    rc.add_argument("--par", type=int, default=4, help="gate runs (or with --rejudge-all, judges) at once, max 8")
    rc.add_argument("--rejudge-all", action="store_true",
                    help="judge every gate-passing finished run again, and every gated run, blind, with the "
                         "current GRADER.md (no gate run; resumable)")
    rc.add_argument("--audit-only", action="store_true",
                    help="only re-run the contamination audit with the current rules (no gate, no judge)")
    rc.add_argument("--runtime-venv", default=str(runtime_venv()),
                    help="the venv the agents ran with (allowed to the agent by the audit)")
    rc.add_argument("--stagger", type=float, default=0, metavar="SECONDS",
                    help="with --rejudge-all: wait between two judge starts")
    rc.set_defaults(fn=cmd_recheck)

    sm = sub.add_parser("submit", help="gate, judge and score a finished package from anywhere")
    sm.add_argument("package_dir", metavar="PACKAGE_DIR")
    sm.add_argument("--label", required=True, help="the board name of this entry")
    sm.add_argument("--task", required=True, metavar="ID")
    sm.add_argument("--runs", required=True, help="runs root, outside the repo")
    sm.add_argument("--kind", choices=("external", "reference", "assisted"), default="external")
    sm.add_argument("--machine", default=None, help="machine definition JSON for the gate and the judge")
    sm.add_argument("--note", default=None, help="one line shown with the entry")
    sm.add_argument("--display", default=None, metavar="TEXT", help="free-text board name (default: the label)")
    sm.add_argument("--judge", default=DEFAULT_JUDGE)
    sm.add_argument("--judge-minutes", type=float, default=30)
    sm.add_argument("--judge-effort", "--effort", dest="effort", choices=EFFORTS, default=DEFAULT_EFFORT,
                    help="claude --effort for the judge (default high)")
    sm.add_argument("--tasks-dir", default=str(REPO / "tasks"))
    sm.add_argument("--keys-dir", default=str(REPO / "keys"))
    sm.add_argument("--shop-dir", default=None)
    sm.add_argument("--replace", action="store_true", help="submit again over a scored entry")
    sm.set_defaults(fn=cmd_submit)

    gr = sub.add_parser("grade", help="judge one package against its key")
    gr.add_argument("task_id")
    gr.add_argument("out_dir")
    gr.add_argument("--judge", default=DEFAULT_JUDGE)
    gr.add_argument("--judge-minutes", type=float, default=30)
    gr.add_argument("--tasks-dir", default=str(REPO / "tasks"))
    gr.add_argument("--keys-dir", default=str(REPO / "keys"))
    gr.add_argument("--shop-dir", default=None)
    gr.add_argument("--dest", default=None, help="where grade.json goes (default: OUT_DIR)")
    gr.add_argument("--check", default=None, help="an existing gate report; default: run the gate")
    gr.add_argument("--force", action="store_true", help="judge even when the gate did not pass")
    gr.add_argument("--judge-effort", "--effort", dest="effort", choices=EFFORTS, default=DEFAULT_EFFORT,
                    help="claude --effort for the judge (default high)")
    gr.set_defaults(fn=cmd_grade)

    b = sub.add_parser("board", help="aggregate score.json files into the board")
    b.add_argument("runs")
    b.add_argument("--json", required=True)
    b.add_argument("--tasks-dir", default=str(REPO / "tasks"))
    b.set_defaults(fn=cmd_board)
    return p


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    return a.fn(a) or 0
