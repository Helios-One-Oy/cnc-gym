"""Subprocess helpers: a process group with a hard wall-clock cap."""
from __future__ import annotations

import os
import signal
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path


@dataclass
class ProcResult:
    returncode: int | None
    timed_out: bool
    seconds: float


# Process groups this process started and that still run; a hard stop kills them all.
_LIVE: set[int] = set()
_LIVE_LOCK = threading.Lock()


def _register(pid: int) -> None:
    with _LIVE_LOCK:
        _LIVE.add(pid)


def _unregister(pid: int) -> None:
    with _LIVE_LOCK:
        _LIVE.discard(pid)


def live_groups() -> list[int]:
    with _LIVE_LOCK:
        return sorted(_LIVE)


def kill_live_groups(grace: float = 5.0) -> list[int]:
    """SIGTERM every live process group, then SIGKILL after the grace time. Returns the group ids."""
    pids = live_groups()
    for pid in pids:
        _killpg(pid, signal.SIGTERM)
    t_end = time.monotonic() + grace
    while time.monotonic() < t_end and any(_group_alive(p) for p in pids):
        time.sleep(0.2)
    for pid in pids:
        _killpg(pid, signal.SIGKILL)
    return pids


def _group_alive(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
        return True
    except (ProcessLookupError, PermissionError):
        return False


def run_group(cmd: list[str], cwd, env: dict | None, stdout, timeout: float | None) -> int:
    """subprocess.run in its own registered process group (so a hard stop can kill it).
    Raises subprocess.TimeoutExpired after killing the group."""
    p = subprocess.Popen(cmd, cwd=str(cwd), env=env, stdout=stdout, stderr=subprocess.STDOUT,
                         stdin=subprocess.DEVNULL, start_new_session=True)
    _register(p.pid)
    try:
        return p.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        kill_group(p, 5)
        raise
    finally:
        _killpg(p.pid, signal.SIGKILL)
        _unregister(p.pid)


def run_capped(cmd: list[str], cwd: Path, env: dict, stdout: Path, stderr: Path,
               seconds: float, grace: float = 15.0) -> ProcResult:
    """Run cmd in its own process group; kill the whole group at the cap."""
    t0 = time.monotonic()
    with open(stdout, "wb") as out, open(stderr, "wb") as err:
        p = subprocess.Popen(cmd, cwd=str(cwd), env=env, stdout=out, stderr=err,
                             stdin=subprocess.DEVNULL, start_new_session=True)
        _register(p.pid)
        try:
            rc = p.wait(timeout=seconds)
            timed_out = False
        except subprocess.TimeoutExpired:
            timed_out = True
            kill_group(p, grace)
            rc = p.returncode
        finally:
            # nothing the agent started may outlive the run
            _killpg(p.pid, signal.SIGKILL)
            _unregister(p.pid)
    return ProcResult(rc, timed_out, time.monotonic() - t0)


def _killpg(pgid: int, sig: int) -> None:
    try:
        os.killpg(pgid, sig)
    except (ProcessLookupError, PermissionError):
        pass


def kill_group(p: subprocess.Popen, grace: float = 15.0) -> None:
    _killpg(p.pid, signal.SIGTERM)
    try:
        p.wait(timeout=grace)
    except subprocess.TimeoutExpired:
        pass
    _killpg(p.pid, signal.SIGKILL)
    try:
        p.wait(timeout=30)
    except subprocess.TimeoutExpired:
        pass
