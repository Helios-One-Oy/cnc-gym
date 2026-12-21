"""The agent's Python: a venv outside the repo with the cncgym wheel and the sandbox libraries.

The wheel holds the package code only (no tasks/, no keys/), so the agent never needs the repo.
The venv is rebuilt when the package source changes.
"""
from __future__ import annotations

import fcntl
import hashlib
import os
import shutil
import subprocess
import tempfile
import time
import zipfile
from pathlib import Path

from .paths import REPO

SANDBOX_EXTRA = "sandbox,fast"     # fast: numba, so the gate runs in seconds inside the sandbox
PYTHON_VERSION = "3.12"


def source_hash(repo: Path = REPO) -> str:
    h = hashlib.sha256()
    files = sorted((repo / "cncgym").rglob("*.py")) + [repo / "pyproject.toml"]
    for f in files:
        if "__pycache__" in f.parts or not f.exists():
            continue
        h.update(str(f.relative_to(repo)).encode())
        h.update(f.read_bytes())
    return h.hexdigest()[:16]


def check_wheel(wheel: Path) -> list[str]:
    """Names in the wheel outside the package; must be empty."""
    with zipfile.ZipFile(wheel) as z:
        names = z.namelist()
    return [n for n in names if not (n.startswith("cncgym/") or n.split("/")[0].endswith(".dist-info"))
            or n.startswith(("cncgym/tasks/", "cncgym/keys/"))]


def _run(cmd: list[str], cwd: Path | None = None) -> None:
    r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd)} failed ({r.returncode}):\n{r.stdout[-3000:]}\n{r.stderr[-3000:]}")


def numba_cache_dir(venv: Path) -> Path:
    """Compiled gate kernels live here; the agent's environment gets the same NUMBA_CACHE_DIR."""
    return Path(venv) / "numba-cache"


def _warm_cases(repo: Path) -> list[tuple[Path, Path]]:
    """Tasks with a package to run the gate on: passing packages of earlier runs first, then the
    reference packages. Only a package the gate reads (not 'invalid') reaches the compiled kernels."""
    from .paths import default_runs
    out = []
    for check in sorted(default_runs().glob("*/*/a*/check.json")):
        try:
            import json
            ok = json.loads(check.read_text()).get("gate") == "pass"
        except (OSError, ValueError):
            ok = False
        task, pkg = repo / "tasks" / check.parent.parent.name, check.parent / "job" / "out"
        if ok and (task / "part.step").exists() and (pkg / "job.json").exists():
            out.append((task, pkg))
    ref = repo / "reference"
    for pkg in sorted(ref.glob("*/")) if ref.is_dir() else []:
        task = repo / "tasks" / pkg.name
        if (task / "part.step").exists() and (pkg / "job.json").exists() and (pkg / "nc").is_dir():
            out.append((task, pkg))
    return out


def gate_seconds(py: Path, venv: Path, task: Path, pkg: Path, repo: Path = REPO) -> tuple[float, int]:
    """Run the gate once in a fresh process of the runtime venv on a copy of pkg; returns (seconds, exit)."""
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV")}
    env["NUMBA_CACHE_DIR"] = str(numba_cache_dir(venv))
    env["CNCGYM_SHOP"] = str(repo / "shop")
    with tempfile.TemporaryDirectory(prefix="cncgym-warm-") as td:
        out = Path(td) / "out"
        shutil.copytree(pkg, out)
        t0 = time.monotonic()
        r = subprocess.run([str(py), "-m", "cncgym", "check", str(task), str(out), "--json", str(Path(td) / "c.json")],
                       cwd=td, env=env, capture_output=True, text=True, timeout=1800)
        return time.monotonic() - t0, r.returncode


def warm_numba(py: Path, venv: Path, repo: Path = REPO, log=print) -> dict | None:
    """Fill the numba cache with one gate call, then time a second fresh process."""
    numba_cache_dir(venv).mkdir(parents=True, exist_ok=True)
    for task, pkg in _warm_cases(repo):
        cold, rc = gate_seconds(py, venv, task, pkg, repo=repo)
        if rc not in (0, 1):       # invalid or crashed: the simulation did not run
            continue
        warm, rc2 = gate_seconds(py, venv, task, pkg, repo=repo)
        d = {"case": task.name, "cold_s": round(cold, 1), "warm_s": round(warm, 1), "exit": [rc, rc2]}
        log(f"numba warm-up on {task.name}: first gate call {d['cold_s']} s, a fresh second process {d['warm_s']} s")
        return d
    log("numba warm-up skipped: no package the gate can read (run a task once, then rebuild)")
    return None


def ensure_runtime(venv: Path, repo: Path = REPO, log=print) -> Path:
    """Build or refresh the runtime venv; returns its python."""
    venv = Path(venv)
    venv.parent.mkdir(parents=True, exist_ok=True)
    py = venv / "bin" / "python"
    want = source_hash(repo)
    marker = venv / ".cncgym-source"
    with open(venv.parent / (venv.name + ".lock"), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if py.exists() and marker.exists() and marker.read_text().strip() == want:
            return py
        uv = shutil.which("uv")
        with tempfile.TemporaryDirectory(prefix="cncgym-wheel-") as td:
            src = Path(td) / "src"
            # build from a clean copy of the package alone: nothing else of the repo can end up in it
            shutil.copytree(repo / "cncgym", src / "cncgym",
                            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
            shutil.copy2(repo / "pyproject.toml", src / "pyproject.toml")
            for extra in ("README.md", "SPEC.md", "LICENSE"):
                if (repo / extra).exists():
                    shutil.copy2(repo / extra, src / extra)
            dist = Path(td) / "dist"
            if uv:
                _run([uv, "build", "--wheel", "--out-dir", str(dist), str(src)])
            else:
                _run(["python3", "-m", "pip", "wheel", "--no-deps", "-w", str(dist), str(src)])
            wheels = list(dist.glob("cncgym-*.whl"))
            if len(wheels) != 1:
                raise RuntimeError(f"expected one wheel, got {wheels}")
            stray = check_wheel(wheels[0])
            if stray:
                raise RuntimeError(f"wheel holds files outside the package: {stray[:10]}")
            if not py.exists():
                log(f"creating runtime venv {venv}")
                if uv:
                    _run([uv, "venv", "--python", PYTHON_VERSION, str(venv)])
                else:
                    _run(["python3", "-m", "venv", str(venv)])
            spec = f"{wheels[0]}[{SANDBOX_EXTRA}]"
            log(f"installing {wheels[0].name} with [{SANDBOX_EXTRA}] into {venv}")
            if uv:
                _run([uv, "pip", "install", "--python", str(py), "--reinstall-package", "cncgym", spec])
            else:
                _run([str(py), "-m", "pip", "install", "--force-reinstall", "--no-deps", str(wheels[0])])
                _run([str(py), "-m", "pip", "install", spec])
        _run([str(py), "-c", "import cncgym, numpy, trimesh, shapely, cadquery, numba"])
        cache = numba_cache_dir(venv)
        if cache.exists():
            shutil.rmtree(cache)        # kernels of the old package source
        warm_numba(py, venv, repo, log)
        marker.write_text(want + "\n")
    return py
