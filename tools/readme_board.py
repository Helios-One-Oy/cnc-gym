"""Write the leaderboard block of README.md from a board.json and print it as plain text.

    python tools/readme_board.py                       # site/board.json -> README.md
    python tools/readme_board.py BOARD --readme FILE
    python tools/readme_board.py BOARD --no-write      # print only
    python tools/readme_board.py BOARD --private PRIVATE_BOARD [--private-out site/board-private.json]

The block sits between <!-- board:start --> and <!-- board:end -->. It has the models table (kind
"model"), ranked by the share of tasks graded A and then by score, and then the reference entries, if
any, each compared with the model that shares most of its tasks, the same rules the page uses.

--private adds a column with each model's share of private-set tasks graded A, read from a board file of
the private set. --private-out writes only those per-model counts, the file the page reads. Publish only
that file: the full private board names the private tasks.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
START = "<!-- board:start -->"
END = "<!-- board:end -->"
KIND_LABEL = {"reference": "human reference", "assisted": "CAM-assisted", "external": "external"}
PAGE = "https://helios-one-oy.github.io/cnc-gym/"


def num(v, d=1):
    return "-" if not isinstance(v, (int, float)) else f"{v:.{d}f}"


def pct(v):
    return "-" if not isinstance(v, (int, float)) else f"{round(v * 100)}%"


def tokens(v):
    if not isinstance(v, (int, float)):
        return "-"
    if v >= 1e6:
        return f"{v / 1e6:.1f}M"
    if v >= 1e3:
        return f"{round(v / 1e3)}k"
    return str(round(v))


def kind(m):
    return m.get("kind") or "model"


def name(m):
    return m.get("display") or m["model"]


def score_table(board):
    acc = {}
    for r in board.get("runs", []):
        if not isinstance(r.get("score"), (int, float)):
            continue
        s = 0 if r.get("contaminated") or r.get("voided") else r["score"]
        acc.setdefault(r["model"], {}).setdefault(r["task"], []).append(s)
    return {lab: {t: sum(v) / len(v) for t, v in tasks.items()} for lab, tasks in acc.items()}


def outcome(r):
    """a graded A, s graded B or C, f graded D or failed (gate fail, timeout, no package, voided)."""
    if r.get("contaminated") or r.get("voided") or r.get("agent_status") in ("timeout", "no_package") or r.get("gate") != "pass":
        return "f"
    letter = (r.get("grade") or " ")[0].upper()
    return "a" if letter == "A" else "s" if letter in "BC" else "f"


def shares(label, board, keep=None):
    """Shares of tasks per outcome for one label; attempts of a task are averaged first."""
    per = {}
    for r in board.get("runs", []):
        if r.get("model") != label or not isinstance(r.get("score"), (int, float)):
            continue
        if keep and not keep(r):
            continue
        per.setdefault(r["task"], []).append(outcome(r))
    out = {"a": 0.0, "s": 0.0, "f": 0.0, "n": len(per)}
    for runs in per.values():
        for o in runs:
            out[o] += 1 / len(runs)
    return out


def shares_for(m, board):
    sh = shares(m["model"], board)
    if sh["n"]:
        return sh
    g = m.get("grades") or {}
    a, s = g.get("A", 0), g.get("B", 0) + g.get("C", 0)
    f = sum(g.get(k, 0) for k in ("D", "gate_fail", "no_package", "timeout"))
    return {"a": a, "s": s, "f": f, "n": a + s + f}


def share(sh, k):
    return sh[k] / sh["n"] if sh and sh["n"] else None


def count(v):
    return str(round(v)) if abs(v - round(v)) < 0.05 else f"{v:.1f}"


def share_txt(sh, k):
    return "-" if not sh or not sh["n"] else f"{pct(share(sh, k))} ({count(sh[k])}/{sh['n']})"


def a_ci(m, sh):
    """95 percent interval of the Graded A share: the board's a_share_ci, else a Wilson interval."""
    v = m.get("a_share_ci")
    lo = hi = None
    if isinstance(v, (list, tuple)) and len(v) == 2:
        lo, hi = v
    elif isinstance(v, dict):
        lo, hi = v.get("lo", v.get("low")), v.get("hi", v.get("high"))
    if isinstance(lo, (int, float)) and isinstance(hi, (int, float)):
        return (lo / 100, hi / 100) if hi > 1 else (lo, hi)
    if not sh or not sh["n"]:
        return None
    n, p, z = sh["n"], sh["a"] / sh["n"], 1.959964
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, c - h), min(1.0, c + h)


def a_txt(m, sh):
    ci = a_ci(m, sh)
    t = share_txt(sh, "a")
    return t if not ci else f"{t}, {round(ci[0] * 100)}-{round(ci[1] * 100)}%"


def private_counts(priv):
    """model -> {"graded_a", "n"} from a private board file (full or already reduced)."""
    out = {}
    for m in (priv or {}).get("models", []):
        if kind(m) != "model":
            continue
        if isinstance(m.get("graded_a"), (int, float)) and isinstance(m.get("n"), int):
            sh = {"a": m["graded_a"], "n": m["n"]}
        else:
            sh = shares_for(m, priv)
        if sh["n"]:
            out[m["model"]] = {"model": m["model"], "display": name(m), "graded_a": round(sh["a"], 2), "n": sh["n"]}
    return out


def best_on_same_tasks(entry, board, table):
    mine = table.get(entry["model"], {})
    best = None
    for m in board.get("models", []):
        if kind(m) != "model":
            continue
        theirs = table.get(m["model"], {})
        shared = {t for t in mine if t in theirs}
        if not shared:
            continue
        sh = shares(m["model"], board, lambda r: r["task"] in shared)
        key = (len(shared), share(sh, "a") or 0, sum(theirs[t] for t in shared) / len(shared))
        if best is None or key > best["key"]:
            best = {"model": m, "shared": shared, "sh": sh, "key": key}
    if best:
        best["entry_sh"] = shares(entry["model"], board, lambda r: r["task"] in best["shared"])
    return len(mine) or entry.get("n_tasks") or 0, best


def ranked_models(board):
    models = [m for m in board.get("models", []) if kind(m) == "model"]
    for m in models:
        m["_sh"] = shares_for(m, board)
    return sorted(models, key=lambda m: (-(share(m["_sh"], "a") or 0), -(m.get("overall") or 0)))


def rows(board, priv=None):
    n_all = len(board.get("tasks", [])) or None
    pc = private_counts(priv) if priv is not None else None
    refs = [m for m in board.get("models", []) if kind(m) != "model"]
    mrows = []
    for m in ranked_models(board):
        partial = (m.get("n_pending") or 0) > 0 or (n_all and (m.get("n_tasks") or 0) < n_all)
        sh = m["_sh"]
        row = [name(m) + (" (partial)" if partial else ""), a_txt(m, sh), share_txt(sh, "s"),
               share_txt(sh, "f"), num(m.get("overall"))]
        if pc is not None:
            p = pc.get(m["model"])
            row.append(share_txt({"a": p["graded_a"], "n": p["n"]}, "a") if p else "-")
        row.append(f"{m.get('n_tasks') or 0}/{n_all}" if n_all else str(m.get("n_tasks") or 0))
        mrows.append(row)
    table = score_table(board)
    rrows = []
    for m in refs:
        n, b = best_on_same_tasks(m, board, table)
        sh = shares_for(m, board)
        same = (f"{len(b['shared'])} of {n}" if b and len(b["shared"]) < n else str(n)) if b else "-"
        rrows.append([name(m), KIND_LABEL.get(kind(m), kind(m)), share_txt(sh, "a"), share_txt(sh, "s"),
                      share_txt(sh, "f"), same, share_txt(b["entry_sh"], "a") if b else "-",
                      name(b["model"]) if b else "-", share_txt(b["sh"], "a") if b else "-", m.get("note") or ""])
    return mrows, rrows


M_HEAD = ["Model", "Graded A", "Graded B or C", "Graded D or failed", "Score", "Tasks"]
PRIV_HEAD = "Private set (7), graded A"
R_HEAD = ["Entry", "Kind", "Graded A", "Graded B or C", "Graded D or failed", "Same tasks",
          "Entry on them", "Model", "Model on them", "What it is"]


def m_head(priv):
    return M_HEAD if priv is None else M_HEAD[:5] + [PRIV_HEAD] + M_HEAD[5:]


def md_table(head, body):
    out = ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
    out += ["| " + " | ".join(c.replace("|", "/") for c in r) + " |" for r in body]
    return "\n".join(out)


def text_table(head, body):
    w = [max(len(str(x)) for x in col) for col in zip(head, *body)]
    line = lambda r: "  ".join(str(c).ljust(w[i]) for i, c in enumerate(r)).rstrip()
    return "\n".join([line(head)] + [line(r) for r in body])


def intro(board):
    bits = []
    if board.get("sample"):
        bits.append("Sample data, not results. No model has been scored yet.")
    elif board.get("generated"):
        bits.append(f"Updated {str(board['generated'])[:10]}.")
    bits.append("Share of tasks per grade. Ranked by Graded A, then by score.")
    return " ".join(bits)


def defs(board, priv):
    n_all = len(board.get("tasks", [])) or 0
    partial = any(kind(m) == "model" and ((m.get("n_pending") or 0) > 0 or (m.get("n_tasks") or 0) < n_all)
                  for m in board.get("models", []))
    out = ["- **Graded A:** the judge model found no unsafe, scrap or wrong-process finding against the key. "
           "Not verified by a machinist or on a machine. The range after the count is the 95 percent interval.",
           "- **Graded B or C:** as written it would make a bad part or break a tool, uses a wrong process for a "
           "feature, or has too many quality problems.",
           "- **Graded D or failed:** an unsafe finding (a crash, a wrong tool, a process that cannot make the "
           "part), no program that passed the gate, a timeout, or a voided run.",
           "- **Score:** A 100, B 70, C 35, anything else 0, averaged over the model's tasks."]
    if priv is not None:
        out.append("- **Private set:** 7 tasks that are not published, run and graded the same way. "
                   "Only the share graded A is shown.")
    if partial:
        out.append("- **Partial:** not yet scored on every task, or runs wait for the judge.")
    return "\n".join(out)


def markdown(board, priv=None):
    mrows, rrows = rows(board, priv)
    parts = [intro(board), "", md_table(m_head(priv), mrows) if mrows else "No results yet.", "", defs(board, priv)]
    if rrows:
        parts += ["", "**Reference entries.** Not ranked. Each entry is compared with the model that ran most "
                  "of the same tasks.", "", md_table(R_HEAD, rrows)]
    parts += ["", f"Grades per task and model: [the page]({PAGE}) (also in `site/`)."]
    return "\n".join(parts)


def plain(board, priv=None):
    mrows, rrows = rows(board, priv)
    out = [intro(board), "", text_table(m_head(priv), mrows) if mrows else "No results yet."]
    if rrows:
        out += ["", "Reference entries (graded A on the same tasks):", "",
                text_table(R_HEAD[:-1], [r[:-1] for r in rrows])]
    return "\n".join(out)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("board", nargs="?", type=Path, default=ROOT / "site" / "board.json")
    ap.add_argument("--readme", type=Path, default=ROOT / "README.md")
    ap.add_argument("--no-write", action="store_true")
    ap.add_argument("--private", type=Path, help="board file of the private set: adds the private-set column")
    ap.add_argument("--private-out", type=Path, help="write the per-model private-set counts the page reads")
    a = ap.parse_args()
    board = json.loads(a.board.read_text(encoding="utf-8"))
    priv = json.loads(a.private.read_text(encoding="utf-8")) if a.private else None
    if a.private_out:
        if priv is None:
            print("--private-out needs --private", file=sys.stderr)
            return 2
        reduced = {"generated": priv.get("generated"), "models": list(private_counts(priv).values())}
        a.private_out.write_text(json.dumps(reduced, indent=2) + "\n", encoding="utf-8")
    if not a.no_write:
        text = a.readme.read_text(encoding="utf-8")
        if START not in text or END not in text:
            print(f"{a.readme} lacks the {START} and {END} markers", file=sys.stderr)
            return 2
        i, j = text.index(START) + len(START), text.index(END)
        a.readme.write_text(text[:i] + "\n" + markdown(board, priv) + "\n" + text[j:], encoding="utf-8")
    print(plain(board, priv))
    return 0


if __name__ == "__main__":
    sys.exit(main())
