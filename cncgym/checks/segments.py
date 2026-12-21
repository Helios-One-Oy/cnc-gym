"""Operations of a posted program, as the NC marks them."""
from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path

RAPID_FEED = 649.0      # a G1 at or above this feed (in/min) is positioning, as some posts write it
WORD = re.compile(r"([A-Z])\s*([-+]?(?:\d+\.?\d*|\.\d+))")


def _words(line: str) -> dict:
    s = re.sub(r"\([^)]*\)", " ", line).split(";")[0].upper()
    out = defaultdict(list)
    for k, v in WORD.findall(s):
        out[k].append(float(v))
    return out


def segment_nc(path: Path) -> list[dict]:
    """Operations of a posted program: an op starts at a comment-only line after a blank line; a program
    without such comments has one op per tool change."""
    lines = Path(path).read_text(errors="replace").splitlines()
    starts = []
    for i, ln in enumerate(lines):
        s = ln.strip()
        if re.fullmatch(r"\([^)]*\)", s) and i > 0 and not lines[i - 1].strip():
            starts.append((i + 1, s[1:-1].strip()))
    if not starts:
        for i, ln in enumerate(lines):
            if re.search(r"\bM0?6\b", ln):
                t = _words(ln).get("T")
                starts.append((i + 1, f"T{int(t[0])}" if t else "tool change"))
    ops = []
    for k, (ln, name) in enumerate(starts):
        end = starts[k + 1][0] - 1 if k + 1 < len(starts) else len(lines)
        ops.append({"name": name, "file": Path(path).name, "first_line": ln, "last_line": end})
    return ops
