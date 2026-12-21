"""python -m cncgym <command>: the CNC Gym command line (see SPEC.md)."""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

HARNESS_COMMANDS = ("run", "recheck", "grade", "submit", "board")


def _prepare(task_dir: Path, job_dir: Path) -> int:
    from .checks.crib import shop_dir
    if not (task_dir / "part.step").exists():
        print(f"no part.step in {task_dir}", file=sys.stderr)
        return 2
    job_dir.mkdir(parents=True, exist_ok=True)
    for name in ("part.step", "drawing.pdf", "task.json", "preview.png"):
        if (task_dir / name).exists():
            shutil.copyfile(task_dir / name, job_dir / name)
    dst = job_dir / "shop"
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(shop_dir(), dst, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "build_crib.py"))
    (job_dir / "out" / "nc").mkdir(parents=True, exist_ok=True)
    print(f"prepared {job_dir}: " + ", ".join(sorted(p.name for p in job_dir.iterdir())))
    return 0


def _lint(path: Path, units: str | None) -> int:
    from .checks import nc_lint
    from .checks.crib import machine
    from .checks.gcode import Interpreter
    text = path.read_text(errors="replace")
    if units is None:
        units = "mm" if "G21" in text.upper() else "inch"
    m = machine()
    f = 25.4 if units == "mm" else 1.0
    prog = Interpreter(units, 10.0 * f).run_file(path).program()
    r = nc_lint.lint(prog, units=units, tools={}, machine={"max_feed": m["max_cutting_feed_ipm"] * f,
                                                           "max_rapid": m["max_rapid_ipm"] * f,
                                                           "max_rpm": m["max_rpm"]},
                     home_z=10.0 * f)
    errs = [x for x in r["findings"] if x["severity"] == "error"]
    for x in r["findings"]:
        print(f"{x['severity'].upper():7s} {x['rule']}: {x['file']}:{x['line']} {x['message']}"
              + (f" (x{x['count']})" if x.get("count", 1) > 1 else ""))
    print(json.dumps(r["stats"]))
    print("LINT " + ("FAIL" if errs else "PASS") + " (no part, no stock: geometry is not checked here; use check)")
    return 1 if errs else 0


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] in HARNESS_COMMANDS:
        try:
            from . import harness
        except ImportError as exc:
            print(f"cncgym: '{argv[0]}' needs cncgym.harness, which is not installed in this checkout ({exc}).",
                  file=sys.stderr)
            return 2
        return int(harness.main(argv) or 0)
    ap = argparse.ArgumentParser(prog="python -m cncgym", description="CNC Gym: benchmark for AI CNC programming")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check", help="the gate: lint and simulate a submission against the task's part")
    c.add_argument("task_dir", type=Path)
    c.add_argument("out_dir", type=Path)
    c.add_argument("--json", type=Path, default=None, help="write the JSON report here")
    c.add_argument("--png", action="store_true", help="write gouge / leftover maps to OUT_DIR/gate_png/")
    c.add_argument("--res", type=float, default=None, help="Z-map cell size in job units (default 0.01 in)")
    c.add_argument("--machine", type=Path, default=None,
                   help="machine definition JSON to judge against instead of shop/machine.json (human references)")
    p = sub.add_parser("prepare", help="copy what the agent may see into JOB_DIR")
    p.add_argument("task_dir", type=Path)
    p.add_argument("job_dir", type=Path)
    l_ = sub.add_parser("lint", help="lint one NC file without a part (no geometry)")
    l_.add_argument("file", type=Path)
    l_.add_argument("--units", choices=("inch", "mm"), default=None)
    l_.add_argument("--machine", type=Path, default=None, help="machine definition JSON (default shop/machine.json)")
    for name in HARNESS_COMMANDS:
        sub.add_parser(name, help=f"(cncgym.harness) {name}")
    a = ap.parse_args(argv)
    if a.cmd == "check":
        from .checks.gate import check, exit_code, summary
        if a.machine is not None and not a.machine.is_file():
            print(f"no machine file {a.machine}", file=sys.stderr)
            return 2
        rep = check(a.task_dir, a.out_dir, json_path=a.json, png=a.png, res=a.res, machine=a.machine)
        print(summary(rep))
        return exit_code(rep)
    if a.cmd == "prepare":
        return _prepare(a.task_dir, a.job_dir)
    if a.cmd == "lint":
        from .checks.crib import use_machine
        use_machine(a.machine)
        return _lint(a.file, a.units)
    return 2


if __name__ == "__main__":
    sys.exit(main())
