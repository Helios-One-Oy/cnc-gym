"""How often two judge passes agree on the same packages.

    python tools/judge_agreement.py RUNS
    python tools/judge_agreement.py RUNS --json

A rejudge keeps the earlier grade as grade.prev.json next to the new grade.json. This finds every run that
has both and counts the pairs, how many got the same letter, how many agree on A against not A, and the
confusion counts (earlier letter, new letter).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

LETTERS = ("A", "B", "C", "D")


def letter(path: Path) -> str:
    """The grade's letter (A to D, a plus or minus counts under its letter), or ? when it cannot be read."""
    try:
        g = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return "?"
    L = str((g or {}).get("overall_grade") or "").strip()[:1].upper() if isinstance(g, dict) else ""
    return L if L in LETTERS else "?"


def pairs(runs: Path) -> list[dict]:
    out = []
    for prev in sorted(runs.rglob("grade.prev.json")):
        cur = prev.with_name("grade.json")
        if cur.is_file():
            out.append({"run": prev.parent.relative_to(runs).as_posix(), "prev": letter(prev), "new": letter(cur)})
    return out


def summary(rows: list[dict]) -> dict:
    conf: dict[str, dict[str, int]] = {}
    for r in rows:
        conf.setdefault(r["prev"], {}).setdefault(r["new"], 0)
        conf[r["prev"]][r["new"]] += 1
    return {"pairs": len(rows),
            "same_letter": sum(r["prev"] == r["new"] for r in rows),
            "same_a_vs_not_a": sum((r["prev"] == "A") == (r["new"] == "A") for r in rows),
            "confusion": conf, "runs": rows}


def text(s: dict) -> str:
    n = s["pairs"]
    if not n:
        return "No run has both grade.json and grade.prev.json."
    share = lambda k: f"{s[k]}/{n} ({round(100 * s[k] / n)}%)"
    seen = sorted({k for k in s["confusion"]} | {k for v in s["confusion"].values() for k in v})
    head = ["prev \\ new"] + seen
    body = [[p] + [str(s["confusion"].get(p, {}).get(q, 0)) for q in seen] for p in seen]
    w = [max(len(r[i]) for r in [head] + body) for i in range(len(head))]
    table = ["  ".join(c.ljust(w[i]) if i == 0 else c.rjust(w[i]) for i, c in enumerate(r)) for r in [head] + body]
    return "\n".join([f"Pairs: {n}", f"Same letter: {share('same_letter')}",
                      f"Same on A against not A: {share('same_a_vs_not_a')}", "",
                      "Confusion (rows: earlier grade, columns: new grade):"] + table)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("runs", type=Path)
    ap.add_argument("--json", action="store_true", help="print JSON instead of text")
    a = ap.parse_args()
    if not a.runs.is_dir():
        print(f"{a.runs} is not a folder", file=sys.stderr)
        return 2
    s = summary(pairs(a.runs))
    print(json.dumps(s, indent=1) if a.json else text(s))
    return 0


if __name__ == "__main__":
    sys.exit(main())
