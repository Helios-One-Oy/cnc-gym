"""cncgym recheck: re-run the contamination audit with the current rules on every finished run, then the gate
with the current code on every finished run's package, or (--rejudge-all) judge every gate-passing finished
run again with the current grader. --audit-only stops after the audit."""
from __future__ import annotations

import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .adapters import DEFAULT_EFFORT, Adapter, ClaudeAdapter, adapter_for, mismatched_models
from .audit import audit_log
from .judge import grader_version, run_judge
from .paths import PROMPTS, REPO, checker_version, runtime_venv
from .runner import _dump, _load, repo_gate
from .scoring import normalize_letter, task_score


def finished_runs(runs: Path, statuses: tuple[str, ...] = ("scored", "gated")) -> list[Path]:
    """Attempt folders RUNS/<model>/<task>/a<K>/ whose score.json is scored, or gated (run --no-judge:
    gate passed, not judged yet)."""
    out = []
    for p in sorted(Path(runs).glob("*/*/a*/score.json")):
        d = _load(p)
        if isinstance(d, dict) and d.get("status") in statuses:
            out.append(p.parent)
    return out


def reaudit_one(ad: Path, runs: Path, tasks_dir: Path, keys_dir: Path, venv: Path | None = None,
                adapter: Adapter | None = None) -> dict:
    """Audit one finished run's agent log again with the current rules. The old audit is kept as
    audit.prev.json; score.json gets the new contaminated flag and outside_access count. The score itself is
    never changed (score.json always holds the score the run earned; the board zeroes contaminated runs), so a
    run that is no longer contaminated counts again, and a gated run stays gated."""
    s = _load(ad / "score.json") or {}
    row = {"run": "/".join(ad.parts[-3:]), "old_contaminated": bool(s.get("contaminated"))}
    log = ad / "agent.jsonl"
    if not log.is_file():
        return {**row, "status": "skipped", "reason": "no agent log"}
    old = _load(ad / "audit.json")
    allowed = [Path(venv or runtime_venv())]
    if isinstance(old, dict):
        allowed += [Path(p) for p in old.get("allowed") or [] if Path(p) not in allowed]
    if adapter is None:
        try:
            adapter = adapter_for(s.get("model") or ad.parts[-3])
        except SystemExit:
            adapter = ClaudeAdapter()
    new = audit_log(adapter, log, ad / "job", allowed,
                    forbidden=[runs, REPO, REPO / "tasks", REPO / "keys", tasks_dir, keys_dir,
                               *adapter.private_roots()])
    same = isinstance(old, dict) and all(old.get(k) == new.get(k) for k in new)
    if not same:
        if (ad / "audit.json").exists():
            (ad / "audit.json").replace(ad / "audit.prev.json")
        _dump(ad / "audit.json", new)
    changed = bool(s.get("contaminated")) != new["contaminated"]
    s.update(contaminated=new["contaminated"],
             contamination=(new["violations"] + new.get("network_access", []))[:5],
             contamination_reasons=new.get("contamination_reasons", []),
             network_access=new.get("n_network_access", 0),
             outside_access=new["n_outside_access"], audit_version=new["audit_version"],
             audited=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    if changed:
        s["prev_contaminated"] = row["old_contaminated"]
    _dump(ad / "score.json", s)
    return {**row, "status": "audited", "contaminated": new["contaminated"], "changed": changed,
            "reasons": new.get("contamination_reasons", []), "network_access": new.get("n_network_access", 0),
            "outside_access": new["n_outside_access"]}


def reaudit(runs: Path, tasks_dir: Path, keys_dir: Path, venv: Path | None = None,
            adapter: Adapter | None = None) -> list[dict]:
    """reaudit_one on every finished (scored or gated) run under RUNS."""
    rows = []
    for ad in finished_runs(runs):
        try:
            rows.append(reaudit_one(ad, runs, tasks_dir, keys_dir, venv, adapter))
        except Exception as e:  # keep going over the other runs
            rows.append({"run": "/".join(ad.parts[-3:]), "status": "error", "error": f"{type(e).__name__}: {e}"})
    return rows


def recheck_one(ad: Path, tasks_dir: Path, keys_dir: Path, gate=repo_gate, rejudge_changed: bool = False,
                judge: str | None = None, judge_minutes: float = 30, effort: str = DEFAULT_EFFORT,
                shop_dir: Path | None = None, judge_adapter=None, log=print) -> dict:
    s = _load(ad / "score.json") or {}
    task = s.get("task") or ad.parent.name
    task_dir = tasks_dir / task
    out_dir = ad / "job" / "out"
    old = _load(ad / "check.json") or {}
    row = {"run": "/".join(ad.parts[-3:]), "old_gate": old.get("gate")}
    if (ad / "check.json").exists():
        (ad / "check.json").replace(ad / "check.prev.json")
    if s.get("agent_status") == "no_package" or not out_dir.is_dir():
        new = {"gate": "invalid", "passed": False, "failures": [], "warnings": [], "stats": {},
               "harness_notes": ["no package"], "checker_version": checker_version()}
        _dump(ad / "check.json", new)
    else:
        machine = ad / "machine.json"     # a submission checked against its own machine (submit --machine)
        new = (gate(task_dir, out_dir, ad / "check.json", ad / "check.log", machine=machine) if machine.is_file()
               else gate(task_dir, out_dir, ad / "check.json", ad / "check.log"))
    if new.get("gate") not in ("pass", "fail", "invalid"):
        # the checker broke: put the old report back, leave score.json as it was
        (ad / "check.json").unlink(missing_ok=True)
        if (ad / "check.prev.json").exists():
            (ad / "check.prev.json").replace(ad / "check.json")
        return {**row, "status": "error", "error": new.get("error", "checker error")}
    new.setdefault("checker_version", checker_version())
    _dump(ad / "check.json", new)
    gate_now = new["gate"]
    changed = gate_now != old.get("gate")
    row.update(new_gate=gate_now, changed=changed, checker_version=new["checker_version"])

    agent_status = s.get("agent_status")
    letter = None
    if gate_now == "pass" and agent_status == "done":
        g = _load(ad / "grade.json")
        letter = normalize_letter(g.get("overall_grade")) if isinstance(g, dict) else None
        if letter is None and changed and rejudge_changed and judge:
            key = keys_dir / f"{task}.json"
            info = (run_judge(judge_adapter or adapter_for(judge, None), judge, task, task_dir, key, out_dir,
                              ad / "check.json", ad, shop_dir=shop_dir, minutes=judge_minutes, log=log,
                              effort=effort, label=s.get("model") or ad.parts[-3])
                    if key.exists() else {"status": "error", "stats": {}})
            _dump(ad / "judge.json", {k: v for k, v in info.items() if k != "grade"})
            served = (info.get("stats") or {}).get("served_models") or []
            if info["status"] == "graded" and not mismatched_models(judge, served):
                letter = info["letter"]
                s.update(judge=judge, judge_effort=effort, judge_minutes=info.get("minutes"), judge_served_models=served,
                         judge_changed_package=info.get("package_changed"),
                         grader_version=info.get("grader_version"), judged_blind=True)
            elif info["status"] == "graded":
                (ad / "grade.json").replace(ad / "grade.mismatch.json")
    stats = new.get("stats") or {}
    s.update(gate=gate_now, gate_failures=len(new.get("failures") or []),
             cycle_time_min=stats.get("cycle_time_min"), checker_version=new["checker_version"],
             rechecked=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    if changed:
        s["prev_gate"] = old.get("gate")
    if gate_now == "pass" and agent_status == "done" and letter is None and s.get("status") == "gated":
        row["status"] = "gated"    # still waits for its judge (run, or recheck --rejudge-all)
    elif gate_now == "pass" and agent_status == "done" and letter is None:
        # passes now but has no grade: an error, so the next `cncgym run` judges it
        s.update(status="error", stage="judge", error="gate now passes; no grade yet", grade=None, score=None)
        row["status"] = "needs_judge"
    else:
        s.update(status="scored", grade=letter, score=task_score(gate_now, letter, agent_status or "done"))
        row.update(status="scored", score=s["score"])
    _dump(ad / "score.json", s)
    return row


def recheck(runs: Path, tasks_dir: Path, keys_dir: Path, rejudge_changed: bool = False, judge: str | None = None,
            judge_minutes: float = 30, effort: str = DEFAULT_EFFORT, par: int = 4, shop_dir: Path | None = None,
            gate=repo_gate, judge_adapter=None, log=print, venv: Path | None = None, audit_only: bool = False,
            adapter: Adapter | None = None) -> list[dict]:
    audits = reaudit(runs, tasks_dir, keys_dir, venv, adapter)     # the audit first, with the current rules
    if audit_only:
        return audits
    by_run = {a["run"]: a for a in audits}
    ads = finished_runs(runs)

    def one(ad):
        try:
            return recheck_one(ad, tasks_dir, keys_dir, gate, rejudge_changed, judge, judge_minutes, effort,
                               shop_dir, judge_adapter, log)
        except Exception as e:  # keep going over the other runs
            return {"run": "/".join(ad.parts[-3:]), "status": "error", "error": f"{type(e).__name__}: {e}"}

    with ThreadPoolExecutor(max_workers=max(1, par)) as ex:
        rows = list(ex.map(one, ads))
    for r in rows:
        a = by_run.get(r["run"]) or {}
        if a.get("status") == "audited":
            r.update(contaminated=a["contaminated"], audit_changed=a["changed"], outside_access=a["outside_access"])
    return rows


# ---- --rejudge-all ---------------------------------------------------------------------------------

REJUDGE_MARKER = "rejudge.json"   # per run: written when the run was judged again with this grader version
MAX_JUDGES = 8


def rejudge_one(ad: Path, tasks_dir: Path, keys_dir: Path, judge: str, judge_adapter=None,
                judge_minutes: float = 30, effort: str = DEFAULT_EFFORT, shop_dir: Path | None = None,
                grader_md: Path | None = None, retries: int = 3, wait_s: float = 60, before_start=None,
                log=print) -> dict:
    """Judge one finished run again, blind, or a gated run (run --no-judge) for the first time. Old grade
    kept as grade.prev.json. Resumable: a run whose marker names the current grader version is skipped."""
    s = _load(ad / "score.json") or {}
    task = s.get("task") or ad.parent.name
    row = {"run": "/".join(ad.parts[-3:]), "old_grade": s.get("grade")}
    gated = s.get("status") == "gated"
    gv = grader_version(grader_md)
    marker = _load(ad / REJUDGE_MARKER)
    if not gated and isinstance(marker, dict) and marker.get("grader_version") == gv:
        return {**row, "status": "skipped", "reason": "already judged with this grader"}
    if s.get("gate") != "pass" or (s.get("agent_status") or "done") != "done":
        return {**row, "status": "skipped", "reason": "gate did not pass"}
    key = keys_dir / f"{task}.json"
    out_dir = ad / "job" / "out"
    if not key.exists() or not out_dir.is_dir():
        return {**row, "status": "error", "error": f"no key {key.name}" if not key.exists() else "no package"}
    # keep the grade this round replaces; a run left half done by a stopped invocation keeps its first copy
    if not gated and (isinstance(marker, dict) or not (ad / "grade.prev.json").exists()):
        for a, b in (("grade.json", "grade.prev.json"), ("grade.md", "grade.prev.md"),
                     ("judge.json", "judge.prev.json"), ("judge.jsonl", "judge.prev.jsonl")):
            if (ad / a).exists():
                shutil.copy2(ad / a, ad / b)
        (ad / REJUDGE_MARKER).unlink(missing_ok=True)
    if before_start is not None and not before_start():
        return {**row, "status": "skipped", "reason": "stopped"}
    info = run_judge(judge_adapter or adapter_for(judge, None), judge, task, tasks_dir / task, key, out_dir,
                     ad / "check.json", ad, shop_dir=shop_dir, minutes=judge_minutes, grader_md=grader_md,
                     tries=retries, wait_s=wait_s, log=log, effort=effort, label=s.get("model") or ad.parts[-3],
                     machine=(ad / "machine.json") if (ad / "machine.json").is_file() else None)
    served = (info.get("stats") or {}).get("served_models") or []
    bad = mismatched_models(judge, served)
    if info["status"] != "graded" or bad:
        # put the old grade back: the run stays scored as it was, the next invocation tries again
        if bad and (ad / "grade.json").exists():
            (ad / "grade.json").replace(ad / "grade.mismatch.json")
        for a, b in (("grade.prev.json", "grade.json"), ("grade.prev.md", "grade.md")):
            if not gated and (ad / a).exists():
                shutil.copy2(ad / a, ad / b)
        why = f"model_mismatch: {', '.join(bad)}" if bad else "judge wrote no valid grade.json"
        return {**row, "status": "error", "error": why}
    _dump(ad / "judge.json", {k: v for k, v in info.items() if k != "grade"})
    letter = info["letter"]
    if gated:
        s.update(status="scored", judged=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    s.update(grade=letter, score=task_score("pass", letter, "done"), prev_grade=row["old_grade"], judge=judge,
             judge_effort=effort,
             judge_minutes=info.get("minutes"), judge_served_models=served,
             judge_changed_package=info.get("package_changed"), grader_version=gv, judged_blind=True,
             rejudged=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    _dump(ad / "score.json", s)
    _dump(ad / REJUDGE_MARKER, {"grader_version": gv, "judge": judge, "grade": letter,
                                "prev_grade": row["old_grade"], "finished": s["rejudged"]})
    log(f"{row['run']}: {'judged (was gated)' if gated else 'rejudged'} {row['old_grade']} -> {letter}")
    return {**row, "status": "scored", "grade": letter, "score": s["score"]}


def rejudge_all(runs: Path, tasks_dir: Path, keys_dir: Path, judge: str, judge_adapter=None, par: int = 4,
                stagger_s: float = 0, judge_minutes: float = 30, effort: str = DEFAULT_EFFORT,
                shop_dir: Path | None = None, grader_md: Path | None = None, retries: int = 3,
                wait_s: float = 60, log=print) -> list[dict]:
    """Judge every gate-passing finished run under RUNS again, and every gated run without a grade, blind,
    at most MAX_JUDGES at once and stagger_s seconds between two judge starts."""
    grader_md = grader_md or PROMPTS / "GRADER.md"
    ads = finished_runs(runs)
    lock = threading.Lock()
    nxt = [0.0]

    def slot() -> bool:
        with lock:
            wait = nxt[0] - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            nxt[0] = time.monotonic() + stagger_s
        return True

    def one(ad):
        try:
            return rejudge_one(ad, tasks_dir, keys_dir, judge, judge_adapter, judge_minutes, effort, shop_dir,
                               grader_md, retries, wait_s, slot, log)
        except Exception as e:  # keep going over the other runs
            return {"run": "/".join(ad.parts[-3:]), "status": "error", "error": f"{type(e).__name__}: {e}"}

    with ThreadPoolExecutor(max_workers=max(1, min(par, MAX_JUDGES))) as ex:
        return list(ex.map(one, ads))
