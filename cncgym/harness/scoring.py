"""Scores and the board (docs/SCORING.md)."""
from __future__ import annotations

import json
import time
from pathlib import Path
from statistics import mean

# Letter to task score. The grader is told not to use + or -; if it does anyway, these steps apply.
LETTER_SCORE = {
    "A+": 100, "A": 100, "A-": 90,
    "B+": 80, "B": 70, "B-": 60,
    "C+": 45, "C": 35, "C-": 25,
    "D+": 0, "D": 0, "D-": 0,
}
TIERS = ("easy", "medium", "hard")
# Agent outcomes that score 0 without a judge.
ZERO_STATUSES = {"timeout", "no_package"}
# Where a board entry comes from: "model" (made by `cncgym run`), "external" (another harness or lab),
# "reference" (a human reference program), "assisted" (made with tools such as CAM). See docs/SCORING.md.
KINDS = ("model", "external", "reference", "assisted")
GRADE_BUCKETS = ("A", "B", "C", "D", "gate_fail", "no_package", "timeout")


def run_kind(run: dict) -> str:
    """A score.json without a kind was written by `cncgym run`."""
    k = run.get("kind")
    return k if k in KINDS else "model"


def grade_bucket(run: dict) -> str | None:
    """Which of GRADE_BUCKETS one scored run falls in."""
    st = run.get("agent_status")
    if st in ("timeout", "no_package"):
        return st
    if run.get("gate") != "pass":
        return "gate_fail"
    letter = normalize_letter(run.get("grade"))
    return letter[0] if letter else None


def _effort(runs: list[dict]):
    vals = sorted({r.get("effort") for r in runs if r.get("effort")})
    return vals[0] if len(vals) == 1 else ("mixed" if vals else None)


def run_judge_effort(run: dict):
    """The judge's effort of one judged run. Runs from before --judge-effort ran the judge at the agent's
    --effort; a run with no grade had no judge."""
    if normalize_letter(run.get("grade")) is None:
        return None
    return run.get("judge_effort") or run.get("effort")


def _single(vals) -> str | None:
    """One value, "mixed" when there are several, None when there is none."""
    vals = sorted({v for v in vals if v})
    return vals[0] if len(vals) == 1 else ("mixed" if vals else None)


def wilson(successes: float, n: int, z: float = 1.96) -> list[float] | None:
    """95 percent Wilson score interval [low, high] for successes out of n (successes may be a fraction when
    attempts of a task are averaged)."""
    if n <= 0:
        return None
    p = successes / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return [round(max(0.0, c - h), 3), round(min(1.0, c + h), 3)]


def is_a(run: dict) -> bool:
    """Graded A (a plus or minus counts under its letter); a contaminated run never counts as A."""
    letter = normalize_letter(run.get("grade"))
    return (not run.get("contaminated") and run.get("gate") == "pass" and run.get("agent_status") in (None, "done")
            and letter is not None and letter[0] == "A")


def normalize_letter(g) -> str | None:
    if not isinstance(g, str):
        return None
    g = g.strip().upper().replace("\u2212", "-")
    return g if g in LETTER_SCORE else None


def task_score(gate: str | None, grade: str | None, agent_status: str) -> int:
    """Score of one run from 0 to 100."""
    if agent_status in ZERO_STATUSES:
        return 0
    if gate != "pass":
        return 0
    letter = normalize_letter(grade)
    if letter is None:
        raise ValueError(f"no usable grade: {grade!r}")
    return LETTER_SCORE[letter]


def _load(p: Path):
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return None


def collect_runs(runs_root: Path, status: str = "scored") -> list[dict]:
    """Every score.json with this status under RUNS/<model>/<task>/a<K>/: "scored" (the board) or "gated"
    (run --no-judge: gate passed, not judged yet)."""
    out = []
    for p in sorted(Path(runs_root).glob("*/*/a*/score.json")):
        d = _load(p)
        if isinstance(d, dict) and d.get("status") == status:
            d["_path"] = str(p.parent)
            out.append(d)
    return out


def board_score(run: dict) -> int:
    """A contaminated run counts as 0 on the board, whatever it scored."""
    return 0 if run.get("contaminated") else int(run.get("score") or 0)


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return round(mean(xs), 2) if xs else None


LABEL_FIELDS = ("display", "kind", "note")


def load_labels(path: Path) -> dict:
    """RUNS/labels.json: {label: {display, kind, note}}, applied to the board last. Missing file: {}."""
    path = Path(path)
    if not path.exists():
        return {}
    d = _load(path)
    if not isinstance(d, dict) or not all(isinstance(v, dict) for v in d.values()):
        raise ValueError(f"{path.name}: expected {{label: {{display, kind, note}}}}")
    for label, v in d.items():
        extra = set(v) - set(LABEL_FIELDS)
        if extra:
            raise ValueError(f"{path.name}: {label}: unknown fields {', '.join(sorted(extra))}")
        if "kind" in v and v["kind"] not in KINDS:
            raise ValueError(f"{path.name}: {label}: kind {v['kind']!r}, use one of {', '.join(KINDS)}")
    return d


def _latest(runs: list[dict], key: str):
    """The value of key in the most recently finished run that has one."""
    rs = [r for r in runs if r.get(key)]
    rs.sort(key=lambda r: str(r.get("finished") or r.get("submitted") or ""))
    return rs[-1][key] if rs else None


def aggregate(runs: list[dict], task_index: list[dict] | None = None, pending: list[dict] | None = None,
              labels: dict | None = None) -> dict:
    """Board JSON: per model the mean over tasks (attempts of one task averaged first).
    pending: gated runs (counted per model as n_pending, never scored). labels: labels.json, applied last."""
    labels = labels or {}

    def kind_of(r: dict) -> str:
        return (labels.get(r["model"]) or {}).get("kind") or run_kind(r)

    pending_by = {}
    for r in pending or []:
        pending_by[r["model"]] = pending_by.get(r["model"], 0) + 1
    tiers = {t["id"]: t.get("tier") for t in (task_index or []) if "id" in t}
    for r in runs:
        if r.get("tier") and r["task"] not in tiers:
            tiers[r["task"]] = r["tier"]
    by_model: dict[str, dict[str, list[dict]]] = {}
    for r in runs:
        by_model.setdefault(r["model"], {}).setdefault(r["task"], []).append(r)

    n_tasks_total = len({r["task"] for r in runs} | set(tiers))
    models = []
    for model, tasks in sorted(by_model.items()):
        task_means = {tid: mean(board_score(r) for r in rs) for tid, rs in tasks.items()}
        a_tasks = sum(mean(1.0 if is_a(r) else 0.0 for r in rs) for rs in tasks.values())
        all_runs = [r for rs in tasks.values() for r in rs]
        kinds = {kind_of(r) for r in all_runs}
        grades = {b: 0 for b in GRADE_BUCKETS}
        for r in all_runs:
            b = grade_bucket(r)
            if b:
                grades[b] += 1
        by_tier = {}
        for tier in TIERS:
            vals = [v for tid, v in task_means.items() if tiers.get(tid) == tier]
            by_tier[tier] = round(mean(vals), 2) if vals else None
        lab = labels.get(model) or {}
        models.append({
            "model": model,
            "display": lab.get("display") or _latest(all_runs, "display") or model,
            "note": lab.get("note") if "note" in lab else _latest(all_runs, "note"),
            "kind": sorted(kinds - {"model"})[0] if kinds - {"model"} else "model",
            "effort": _effort(all_runs),
            "judge": _single(r.get("judge") for r in all_runs if run_judge_effort(r)),
            "judge_effort": _single(run_judge_effort(r) for r in all_runs),
            "mixed_judges": (len({r.get("judge") for r in all_runs if run_judge_effort(r)}) > 1
                             or len({run_judge_effort(r) for r in all_runs} - {None}) > 1),
            "grades": grades,
            "a_share": round(a_tasks / len(task_means), 3) if task_means else None,
            "a_share_ci": wilson(a_tasks, len(task_means)),
            "overall": round(mean(task_means.values()), 2) if task_means else None,
            "by_tier": by_tier,
            "n_tasks": len(task_means),
            "n_tasks_total": n_tasks_total,
            "n_runs": len(all_runs),
            "n_scored": len(all_runs),
            "n_pending": pending_by.get(model, 0),
            "gate_pass_rate": round(sum(r.get("gate") == "pass" for r in all_runs) / len(all_runs), 3),
            "contaminated_runs": sum(bool(r.get("contaminated")) for r in all_runs),
            "outside_access_runs": sum(bool(r.get("outside_access")) for r in all_runs),
            "mean_minutes": _mean([r.get("minutes") for r in all_runs]),
            "mean_turns": _mean([r.get("turns") for r in all_runs]),
            "mean_input_tokens": _mean([r.get("input_tokens") for r in all_runs]),
            "mean_output_tokens": _mean([r.get("output_tokens") for r in all_runs]),
            "mean_cycle_time_min": _mean([r.get("cycle_time_min") for r in all_runs if r.get("gate") == "pass"]),
        })
    models.sort(key=lambda m: (m["kind"] != "model", -(m["overall"] or 0), m["model"]))

    task_ids = sorted({r["task"] for r in runs} | set(tiers))
    idx = {t["id"]: t for t in (task_index or []) if "id" in t}
    tasks_out = []
    for tid in task_ids:
        rs = [r for r in runs if r["task"] == tid and kind_of(r) == "model"]   # models only
        tasks_out.append({
            "id": tid,
            "tier": tiers.get(tid),
            "source": (idx.get(tid) or {}).get("source"),
            "labels": sorted({r["model"] for r in runs if r["task"] == tid}),   # every kind with a score
            "n_runs": len(rs),
            "mean_score": _mean([board_score(r) for r in rs]),
        })

    run_rows = [{
        "model": r["model"], "task": r["task"], "tier": r.get("tier") or tiers.get(r["task"]),
        "attempt": r.get("attempt"), "gate": r.get("gate"), "grade": r.get("grade"),
        "score": board_score(r), "minutes": r.get("minutes"), "turns": r.get("turns"),
        "input_tokens": r.get("input_tokens"), "output_tokens": r.get("output_tokens"),
        "cycle_time_min": r.get("cycle_time_min"), "agent_status": r.get("agent_status"),
        "contaminated": bool(r.get("contaminated")), "outside_access": int(r.get("outside_access") or 0),
        "network_access": int(r.get("network_access") or 0),
        "effort": r.get("effort"), "judge": r.get("judge"), "judge_effort": run_judge_effort(r),
        "checker_version": r.get("checker_version"), "kind": kind_of(r), "note": r.get("note"),
        "grader_version": r.get("grader_version"), "judged_blind": bool(r.get("judged_blind")),
    } for r in sorted(runs, key=lambda r: (r["model"], r["task"], r.get("attempt") or 0))]

    return {
        "generated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "scoring": {"letters": {k: LETTER_SCORE[k] for k in ("A", "B", "C", "D")},
                    "zero": "gate fail, invalid, timeout, no package, contaminated"},
        "tasks": tasks_out,
        "models": models,
        "pending": dict(sorted(pending_by.items())),   # gated runs per label, also labels with no score yet
        "runs": run_rows,
    }


def write_board(runs_root: Path, json_path: Path, tasks_dir: Path | None = None) -> dict:
    index = None
    if tasks_dir and (Path(tasks_dir) / "index.json").exists():
        d = _load(Path(tasks_dir) / "index.json")
        index = d.get("tasks") if isinstance(d, dict) else d
    board = aggregate(collect_runs(runs_root), index if isinstance(index, list) else None,
                      pending=collect_runs(runs_root, "gated"), labels=load_labels(Path(runs_root) / "labels.json"))
    json_path = Path(json_path)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(board, indent=2) + "\n")
    return board
