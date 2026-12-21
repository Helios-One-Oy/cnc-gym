"""The CNC Gym gate: is a submission safe and finished?

check(task_dir, out_dir) reads the submission (job.json, tools.json, nc/*.nc) against the task's part.step and
the shop (shop/machine.json, shop/crib.json), builds the checker's own job folder in a scratch directory, runs
the G-code lint and the stock-removal simulation, and returns the report of SPEC.md:

    {gate: "pass" | "fail" | "invalid", passed, failures[{code, severity, setup, file, line, message}],
     warnings[...], stats{...}}
"""
from __future__ import annotations

import json
import math
import re
import shutil
import tempfile
import time
from pathlib import Path

from . import crib as CRIB

MM = 25.4
SETUP_KEYS = {"name", "wcs", "nc", "rotation_deg", "translation", "matrix", "min_tool_z", "holding", "notes",
              "description"}
JOB_KEYS = {"units", "stock", "setups", "material", "intended", "notes", "part", "tools", "task"}
LOC_RE = re.compile(r"([\w.\-]+\.(?:nc|NC|tap|txt|ngc)):(\d+)")


class Invalid(Exception):
    pass


def _finding(code, message, setup="", file="", line=0, severity="error"):
    return {"code": code, "severity": severity, "setup": setup, "file": file, "line": int(line or 0),
            "message": message}


def _read_json(path: Path, what: str):
    if not path.exists():
        raise Invalid(f"{what} is missing ({path.name})")
    try:
        return json.loads(path.read_text())
    except Exception as exc:
        raise Invalid(f"{what} is not valid JSON: {exc}")


def _load_submission(task_dir: Path, out_dir: Path):
    if not out_dir.is_dir():
        raise Invalid(f"submission folder {out_dir} does not exist")
    part = task_dir / "part.step"
    if not part.exists():
        raise Invalid(f"task has no part.step ({task_dir})")
    job = _read_json(out_dir / "job.json", "job.json")
    tools = _read_json(out_dir / "tools.json", "tools.json")
    if not isinstance(job, dict):
        raise Invalid("job.json must be an object")
    units = str(job.get("units", "")).lower()
    if units not in ("inch", "mm"):
        raise Invalid("job.json units must be \"inch\" or \"mm\"")
    st = job.get("stock")
    if not isinstance(st, dict) or not (("min" in st and "max" in st) or "size" in st):
        raise Invalid("job.json stock must be {\"min\": [x, y, z], \"max\": [x, y, z]} (or origin + size) in part coordinates")
    setups = job.get("setups")
    if not isinstance(setups, list) or not setups:
        raise Invalid("job.json setups must be a non-empty list")
    for i, s in enumerate(setups):
        if not isinstance(s, dict):
            raise Invalid(f"setup {i + 1} is not an object")
        nc = s.get("nc")
        nc = [nc] if isinstance(nc, str) else nc
        if not nc:
            raise Invalid(f"setup {s.get('name', i + 1)} lists no NC file")
        for p in nc:
            if not (out_dir / p).is_file():
                raise Invalid(f"setup {s.get('name', i + 1)}: NC file {p} does not exist")
            if ".." in Path(p).parts or Path(p).is_absolute():
                raise Invalid(f"NC path {p} must be relative and inside the submission")
    rows = tools.get("tools") if isinstance(tools, dict) else tools
    if not isinstance(rows, list) or not rows:
        raise Invalid("tools.json must be {\"tools\": [...]} with at least one tool")
    for r in rows:
        if not isinstance(r, dict) or not isinstance(r.get("number"), int):
            raise Invalid(f"tools.json row {r!r} needs an integer \"number\"")
    return part, job, rows


def _internal_job(job: dict, part: Path, rows: list, work: Path, out_dir: Path):
    """Write the checker's job folder; returns (failures, warnings, tool numbers)."""
    fails, warns = [], []
    m = CRIB.machine()
    units = job["units"].lower()
    lo_n, hi_n = m.get("tool_numbers", [1, 20])
    itools, seen = [], set()
    for r in rows:
        n = r["number"]
        if n in seen:
            fails.append(_finding("tool_number", f"T{n} is listed twice in tools.json", file="tools.json"))
            continue
        seen.add(n)
        if not (lo_n <= n <= hi_n):
            fails.append(_finding("tool_number", f"T{n}: the tool changer has pockets {lo_n} to {hi_n}",
                                  file="tools.json"))
        t, f, w = CRIB.resolve(r)
        fails += [_finding(c, msg, file="tools.json") for c, msg in f]
        warns += [_finding("tools", msg, file="tools.json", severity="warning") for msg in w]
        if t is not None:
            itools.append(t)
    (work / "tools.json").write_text(json.dumps({"units": "inch", "tools": itools}, indent=1))
    ncdir = work / "nc"
    ncdir.mkdir()
    setups = []
    names = set()
    for i, s in enumerate(job["setups"]):
        extra = sorted(set(s) - SETUP_KEYS)
        if extra:
            warns.append(_finding("job_json", f"setup {s.get('name', i + 1)}: keys {extra} are not read by the gate",
                                  severity="warning"))
        nc = s["nc"]
        nc = [nc] if isinstance(nc, str) else nc
        local = []
        for p in nc:
            name = Path(p).name
            if name in names:
                raise Invalid(f"NC file name {name} is used twice: every program needs its own file name")
            names.add(name)
            shutil.copyfile(out_dir / p, ncdir / name)
            local.append(f"nc/{name}")
        row = {"name": str(s.get("name") or f"OP{i + 1}"), "wcs": str(s.get("wcs", "G54")).upper(), "nc": local,
               "rotation_deg": s.get("rotation_deg", [0, 0, 0]), "translation": s.get("translation", [0, 0, 0])}
        if s.get("matrix") is not None:
            row["matrix"] = s["matrix"]
            row.pop("rotation_deg"), row.pop("translation")
        if s.get("min_tool_z") is not None:
            row["min_tool_z"] = float(s["min_tool_z"])
        if isinstance(s.get("holding"), dict):
            row["holding"] = s["holding"]
        setups.append(row)
    extra = sorted(set(job) - JOB_KEYS)
    if extra:
        warns.append(_finding("job_json", f"job.json keys {extra} are not read by the gate", severity="warning"))
    f = MM if units == "mm" else 1.0
    ij = {
        "units": units, "part": str(part.resolve()), "part_units": "mm", "tools": "tools.json",
        "stock": {k: job["stock"][k] for k in ("min", "max", "origin", "size") if k in job["stock"]},
        "setups": setups,
        "machine": {"max_feed": float(m["max_cutting_feed_ipm"]) * f, "max_rapid": float(m["max_rapid_ipm"]) * f,
                    "max_rpm": float(m["max_rpm"])},
        "lint": {"rapid_below_clearance": "warning", "coolant": "warning", "below_min_z": "error"},
    }
    it = job.get("intended")
    if isinstance(it, dict):
        keep = {k: it[k] for k in ("edge_break", "hole_chamfer") if k in it}
        if keep:
            ij["intended"] = keep
    (work / "job.json").write_text(json.dumps(ij, indent=1))
    return fails, warns, seen


def _code_of(text: str) -> str:
    m = re.match(r"(?:stock_sim|nc_lint)\s+([a-z_]+)", text)
    if m:
        return m.group(1)
    t = text.lower()
    if t.startswith("check did not run"):
        return "check_crashed"
    for key in ("gouge", "leftover", "rapid_through_stock", "holder_collision", "beyond_flute_length",
                "rapid_near_stock", "rapid_beside_wall", "undercut"):
        if key in t:
            return key
    return "check"


def _loc(text: str):
    m = LOC_RE.search(text)
    return (m.group(1), int(m.group(2))) if m else ("", 0)


def _rename(code: str) -> str:
    return {"tool_unknown": "tool_not_in_list"}.get(code, code)


def _travel(job, report) -> list:
    """Program extents against the machine's travels, per setup (tool tip, WCS)."""
    from .gcode import Interpreter
    m = CRIB.machine()
    tr = m.get("travel_in") or {}
    out = []
    f = MM if job.units == "mm" else 1.0
    for s in job.setups:
        xs, ys, zs = [], [], []
        for p in s.nc_files:
            for mv in Interpreter(job.units, 1e9).run_file(p).program().moves:
                if mv.source in ("home",):
                    continue
                for pt in (mv.start, mv.end):
                    if not any(math.isnan(v) for v in pt[:2]):
                        xs.append(pt[0]); ys.append(pt[1])
                    if pt[2] < 1e8:
                        zs.append(pt[2])
        for ax, vals in (("x", xs), ("y", ys), ("z", zs)):
            lim = tr.get(ax)
            if vals and lim and (max(vals) - min(vals)) > lim * f + 1e-6:
                out.append(_finding("travel", f"{s.name}: the program spans {max(vals) - min(vals):.3f} {job.units} in "
                                    f"{ax.upper()}, more than the machine's {lim} in travel", setup=s.name))
    return out


def check(task_dir, out_dir, json_path=None, png=False, res=None, machine=None) -> dict:
    """machine: a machine definition file to judge against instead of shop/machine.json (human references)."""
    t0 = time.perf_counter()
    task_dir, out_dir = Path(task_dir), Path(out_dir)
    rep = {"gate": "invalid", "passed": False, "failures": [], "warnings": [], "stats": {}}
    work = Path(tempfile.mkdtemp(prefix="cncgym-gate-"))
    CRIB.use_machine(machine)
    rep["stats"]["machine"] = str(CRIB.machine().get("name", ""))
    try:
        try:
            part, job, rows = _load_submission(task_dir, out_dir)
            pre_f, pre_w, _ = _internal_job(job, part, rows, work, out_dir)
        except Invalid as exc:
            rep["failures"].append(_finding("invalid_submission", str(exc)))
            return _finish(rep, json_path, t0)
        from .job import load_job
        from .run import run_job
        try:
            ij = load_job(work)
        except Exception as exc:
            rep["failures"].append(_finding("invalid_submission", f"job.json cannot be read: {type(exc).__name__}: {exc}"))
            return _finish(rep, json_path, t0)
        rep["gate"] = "fail"
        fails, warns = list(pre_f), list(pre_w)
        fails += _travel(ij, rep)
        r = run_job(work, work / "check_out", sim=True, res=res, png=png)
        stats = {"setups": len(r["setups"]), "nc_files": 0, "moves": 0, "tools_used": set(), "cycle_time_min": 0.0,
                 "feed_length": 0.0, "rapid_length": 0.0}
        for s in r["setups"]:
            sname = s["setup"]
            for lr in s["nc_lint"]:
                stats["nc_files"] += 1
                st = lr.get("stats") or {}
                stats["moves"] += st.get("moves", 0)
                stats["cycle_time_min"] += st.get("cycle_time_min_est", 0.0)
                stats["feed_length"] += st.get("feed_length", 0.0)
                stats["rapid_length"] += st.get("rapid_length", 0.0)
                stats["tools_used"] |= set(st.get("tools_used") or [])
                for fd in lr["findings"]:
                    if fd.get("superseded_by") or fd["rule"] == "cutter_comp":
                        continue
                    row = _finding(_rename(fd["rule"]), fd["message"], sname, fd.get("file") or lr["file"],
                                   fd.get("line", 0), "error" if fd["severity"] == "error" else fd["severity"])
                    if fd.get("count", 1) > 1:
                        row["count"] = fd["count"]
                    if fd["severity"] == "error":
                        fails.append(row)
                    elif fd["severity"] == "warning":
                        warns.append(row)
            for text in s["failures"]:
                if text.startswith("nc_lint "):
                    continue                      # already taken from the structured findings above
                fl, ln = _loc(text)
                fails.append(_finding(_code_of(text), text, sname, fl, ln))
            for text in s["warnings"]:
                if text.startswith("nc_lint "):
                    continue
                fl, ln = _loc(text)
                warns.append(_finding(_code_of(text), text, sname, fl, ln, "warning"))
        fin = r.get("final") or {}
        for text in fin.get("failures") or []:
            fails.append(_finding("leftover", "unfinished: " + text, "final"))
        for text in fin.get("warnings") or []:
            warns.append(_finding(_code_of(text), text, "final", severity="warning"))
        vx = r.get("voxel") or {}
        for text in vx.get("failures") or []:
            fl, ln = _loc(text)
            fails.append(_finding(_code_of(text), "3D check: " + text, "final", fl, ln))
        for text in vx.get("warnings") or []:
            fl, ln = _loc(text)
            warns.append(_finding(_code_of(text), "3D check: " + text, "final", fl, ln, "warning"))
        for n in r.get("notes") or []:
            if isinstance(n, dict) and n.get("severity") == "error":
                fails.append(_finding(n.get("rule", "note"), n.get("message", ""), ""))
        for e in (r.get("intended_limits") or {}).get("errors") or []:
            fails.append(_finding("intended", str(e), ""))
        for x in r.get("check_crashed") or []:
            if not any(f["message"].endswith(x) or x in f["message"] for f in fails):
                fails.append(_finding("check_crashed", x, ""))
        # one row per leftover / gouge code and place: the final check repeats what the setups said
        for f in fails:
            if f["code"] == "leftover" and not f["message"].startswith("unfinished"):
                f["message"] = "unfinished: " + f["message"]
        stats["tools_used"] = sorted(stats["tools_used"])
        stats["cycle_time_min"] = round(stats["cycle_time_min"], 2)
        stats["feed_length"] = round(stats["feed_length"], 2)
        stats["rapid_length"] = round(stats["rapid_length"], 2)
        stats["units"] = ij.units
        stats["checker_runtime_s"] = round(time.perf_counter() - t0, 2)
        sims = [s.get("stock_sim") or {} for s in r["setups"]]
        stats["gouge_max"] = max([float((x.get("gouge") or {}).get("max") or 0) for x in sims] + [0.0])
        stats["leftover_max"] = max([float((x.get("leftover") or {}).get("max") or 0) for x in sims] + [0.0])
        stats["tolerances"] = {k: ij.tol[k] for k in ("gouge", "leftover", "leftover_max", "leftover_area_pct_max")}
        stats["machine"] = rep["stats"].get("machine", "")
        rep["failures"], rep["warnings"], rep["stats"] = fails, warns, stats
        rep["gate"] = "fail" if fails else "pass"
        rep["passed"] = not fails
        if png:
            dst = out_dir / "gate_png"
            dst.mkdir(exist_ok=True)
            for p in (work / "check_out").glob("*.png"):
                shutil.copyfile(p, dst / p.name)
        return _finish(rep, json_path, t0)
    finally:
        CRIB.use_machine(None)
        shutil.rmtree(work, ignore_errors=True)


def _finish(rep, json_path, t0):
    rep.setdefault("stats", {})["checker_runtime_s"] = round(time.perf_counter() - t0, 2)
    if json_path:
        Path(json_path).parent.mkdir(parents=True, exist_ok=True)
        Path(json_path).write_text(json.dumps(rep, indent=1, default=str))
    return rep


def exit_code(rep: dict) -> int:
    return {"pass": 0, "fail": 1}.get(rep["gate"], 2)


def summary(rep: dict) -> str:
    lines = [f"GATE {rep['gate'].upper()}: {len(rep['failures'])} failure(s), {len(rep['warnings'])} warning(s)"]
    for f in rep["failures"]:
        where = f"{f['file']}:{f['line']}" if f.get("file") else (f.get("setup") or "")
        lines.append(f"  FAIL {f['code']}: {where} {f['message']}")
    return "\n".join(lines)
