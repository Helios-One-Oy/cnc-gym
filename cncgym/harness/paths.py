"""Where things live. Nothing here is specific to one machine except the defaults, which an
environment variable overrides."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PROMPTS = REPO / "prompts"
MAX_AGENTS = 10          # never more model sessions than this at once
DEFAULT_PAR = 6
DEFAULT_JUDGE = "claude-opus-5-5"


def home() -> Path:
    """Root for runs and the runtime venv: $CNCGYM_HOME, else ~/.cache/cnc-gym.
    Always outside the repo, so agents never see the repo."""
    if os.environ.get("CNCGYM_HOME"):
        return Path(os.environ["CNCGYM_HOME"]).expanduser()
    return Path("~/.cache/cnc-gym").expanduser()


def default_runs() -> Path:
    return home() / "runs"


def runtime_venv() -> Path:
    return Path(os.environ.get("CNCGYM_RUNTIME_VENV") or home() / "runtime-venv")


def repo_python() -> str:
    """The interpreter that runs the gate: the repo's own venv, never the agent's."""
    p = REPO / ".venv" / "bin" / "python"
    return str(p) if p.exists() else os.environ.get("CNCGYM_PYTHON") or "python3"


def checker_version(repo: Path = REPO) -> str:
    """The package version plus a short hash of the gate's sources (cncgym/checks/*.py)."""
    try:
        from cncgym import __version__ as v
    except ImportError:
        v = "0"
    h = hashlib.sha256()
    for f in sorted((repo / "cncgym" / "checks").rglob("*.py")):
        if "__pycache__" in f.parts:
            continue
        h.update(str(f.relative_to(repo)).encode())
        h.update(f.read_bytes())
    return f"{v}+{h.hexdigest()[:10]}"


def safe_name(model: str) -> str:
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in model)
