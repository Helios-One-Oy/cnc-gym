"""cncgym submit: put a finished package from anywhere on the board.

Outside results, human reference programs and tool-assisted packages enter here. The package is copied to
RUNS/<label>/<task>/a1/job/out, then the gate, the blind judge and the scoring run as for a model's run.
There is no agent, so score.json carries no token or time figures.
"""
from __future__ import annotations

import shutil
import time
from pathlib import Path

from . import __version__ as HARNESS_VERSION
from .adapters import DEFAULT_EFFORT, adapter_for, check_effort, mismatched_models
from .judge import run_judge
from .paths import REPO, safe_name
from .runner import _dump, _load, check_display, repo_gate
from .scoring import KINDS, run_kind, task_score

SUBMIT_KINDS = tuple(k for k in KINDS if k != "model")


def _copy_package(src: Path, dst: Path) -> None:
    """Regular files only; symlinks are left out."""
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    for p in sorted(src.rglob("*")):
        if p.is_symlink() or "__pycache__" in p.parts:
            continue
        q = dst / p.relative_to(src)
        if p.is_dir():
            q.mkdir(parents=True, exist_ok=True)
        elif p.is_file():
            q.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, q)


def submit(label: str, task: str, package: Path, runs: Path, tasks_dir: Path, keys_dir: Path,
           kind: str = "external", machine: Path | None = None, note: str | None = None,
           judge: str = "claude-opus-5-5", effort: str = DEFAULT_EFFORT, judge_minutes: float = 30,
           shop_dir: Path | None = None, replace: bool = False, gate=repo_gate, judge_adapter=None,
           retries: int = 3, wait_s: float = 60, display: str | None = None, log=print) -> dict:
    """Gate, judge and score one outside package. Returns the score.json it wrote."""
    if kind not in SUBMIT_KINDS:
        raise ValueError(f"kind {kind!r}: use one of {', '.join(SUBMIT_KINDS)}")
    effort = check_effort(effort)
    display = check_display(display)
    if safe_name(label) != label or not label:
        raise ValueError(f"label {label!r}: use letters, digits, - _ . only")
    package, runs = Path(package).resolve(), Path(runs).resolve()
    if not package.is_dir():
        raise ValueError(f"no package folder {package}")
    if runs == REPO or REPO in runs.parents:
        raise ValueError("--runs must be outside the repo")
    task_dir = Path(tasks_dir) / task
    if not (task_dir / "task.json").is_file():
        raise ValueError(f"unknown task {task}")
    key = Path(keys_dir) / f"{task}.json"
    if not key.is_file():
        raise ValueError(f"no key for {task}")
    if machine is not None and not Path(machine).is_file():
        raise ValueError(f"no machine file {machine}")
    for other in sorted((runs / label).glob("*/a*/score.json")):
        d = _load(other)
        if isinstance(d, dict) and run_kind(d) != kind:
            raise ValueError(f"label {label} already holds runs of kind {run_kind(d)}; pick another label")
    ad = runs / label / task / "a1"
    old = _load(ad / "score.json")
    if isinstance(old, dict) and old.get("status") == "scored" and not replace:
        raise ValueError(f"{label}/{task}/a1 is already scored; pass --replace to submit again")
    if ad.exists():
        shutil.rmtree(ad)
    ad.mkdir(parents=True)
    out_dir = ad / "job" / "out"
    _copy_package(package, out_dir)
    if machine is not None:
        shutil.copyfile(machine, ad / "machine.json")   # recheck and rejudge use it too
    task_json = _load(task_dir / "task.json") or {}
    base = {"model": label, "label": label, "kind": kind, "note": note, "task": task, "tier": task_json.get("tier"),
            "attempt": 1, "judge": judge, "effort": None, "judge_effort": effort, "agent_status": "done",
            "machine": Path(machine).name if machine is not None else None, "harness_version": HARNESS_VERSION,
            "contaminated": False, "submitted": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    if display:
        base["display"] = display

    def error(stage, why, **extra):
        d = {**base, "status": "error", "stage": stage, "error": why, **extra}
        _dump(ad / "score.json", d)
        log(f"{label} {task}: ERROR at {stage}: {why}")
        return d

    m = ad / "machine.json" if machine is not None else None
    check = (gate(task_dir, out_dir, ad / "check.json", ad / "check.log", machine=m) if m
             else gate(task_dir, out_dir, ad / "check.json", ad / "check.log"))
    if check.get("gate") not in ("pass", "fail", "invalid"):
        return error("gate", check.get("error", "checker error"))
    if not (ad / "check.json").exists():
        _dump(ad / "check.json", check)
    gate_now = check["gate"]
    stats = check.get("stats") or {}
    letter, info, served = None, {}, None
    if gate_now == "pass":
        info = run_judge(judge_adapter or adapter_for(judge, None), judge, task, task_dir, key, out_dir,
                         ad / "check.json", ad, shop_dir=shop_dir, minutes=judge_minutes, tries=retries,
                         wait_s=wait_s, log=log, effort=effort, label=label, machine=m)
        _dump(ad / "judge.json", {k: v for k, v in info.items() if k != "grade"})
        served = (info.get("stats") or {}).get("served_models") or []
        bad = mismatched_models(judge, served)
        if bad:
            if (ad / "grade.json").exists():
                (ad / "grade.json").replace(ad / "grade.mismatch.json")
            return error("judge", f"model_mismatch: asked for {judge}, log shows {', '.join(bad)}",
                         gate=gate_now, judge_served_models=served)
        if info["status"] != "graded":
            return error("judge", "judge wrote no valid grade.json", gate=gate_now)
        letter = info["letter"]
    d = {**base, "status": "scored", "gate": gate_now, "grade": letter, "score": task_score(gate_now, letter, "done"),
         "checker_version": check.get("checker_version"), "cycle_time_min": stats.get("cycle_time_min"),
         "gate_failures": len(check.get("failures") or []), "judge_served_models": served,
         "judge_changed_package": info.get("package_changed"),
         "grader_version": info.get("grader_version"), "judged_blind": True if info else None,
         "finished": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    _dump(ad / "score.json", d)
    log(f"{label} {task}: {kind}, gate {gate_now}, grade {letter}, score {d['score']}")
    return d
