"""The shop's tool crib (shop/crib.json) and machine (shop/machine.json), as the gate reads them."""
from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

MM = 25.4
REPO = Path(__file__).resolve().parents[2]


def shop_dir() -> Path:
    """shop/ of the repository, or CNCGYM_SHOP when set."""
    env = os.environ.get("CNCGYM_SHOP")
    return Path(env) if env else REPO / "shop"


@lru_cache(maxsize=4)
def _load(path: str) -> dict:
    return json.loads(Path(path).read_text())


def crib() -> dict:
    return _load(str(shop_dir() / "crib.json"))


_MACHINE_FILE: str | None = None


def use_machine(path=None) -> None:
    """Judge against another machine definition (python -m cncgym check --machine FILE), for example the machine a
    human reference program ran on. None goes back to shop/machine.json."""
    global _MACHINE_FILE
    _MACHINE_FILE = str(Path(path).resolve()) if path else None


def machine() -> dict:
    return _load(_MACHINE_FILE or str(shop_dir() / "machine.json"))


def tools_by_id() -> dict[str, dict]:
    return {r["id"]: r for r in crib()["tools"]}


def holders_by_id() -> dict[str, dict]:
    return {h["id"]: h for h in crib()["holders"]}


def _inch(row: dict, key: str, default=0.0) -> float:
    v = row.get(key)
    if v is None:
        return default
    return float(v) / MM if row.get("units", "inch") == "mm" else float(v)


def crib_index() -> dict[str, dict]:
    """{id: {"DC": diameter in, "LCF": flute length in}} for the waiver rule of checks.forms."""
    return {i: {"DC": _inch(r, "diameter"), "LCF": _inch(r, "flute_length")} for i, r in tools_by_id().items()}


def default_stickout(row: dict) -> float:
    """Inches from the holder nose to the tip when tools.json gives none: the overall length less a grip of
    1.2 x shank (at least 0.8 in), never less than the flute length + 0.1 in."""
    if row.get("stickout_fixed") is not None:
        return _inch(row, "stickout_fixed")
    oal, flute = _inch(row, "overall_length"), _inch(row, "flute_length")
    shank = _inch(row, "shank_diameter") or _inch(row, "diameter")
    grip = max(0.8, 1.2 * shank)
    return round(max(oal - grip, min(flute + 0.1, oal)), 4)


def stickout_range(row: dict) -> tuple[float, float]:
    """(min, max) stick-out in inches: the flutes clear of the collet, and at least half a shank diameter (and
    0.5 in) gripped."""
    if row.get("stickout_fixed") is not None:
        s = _inch(row, "stickout_fixed")
        return s, s
    oal, flute = _inch(row, "overall_length"), _inch(row, "flute_length")
    shank = _inch(row, "shank_diameter") or _inch(row, "diameter")
    lo = min(flute + 0.05, oal)
    hi = max(lo, oal - max(0.5, 0.5 * shank))
    if row.get("type") in ("keyseat", "t_slot", "dovetail", "thread_mill"):
        lo = min(lo, _inch(row, "neck_length") + flute)
    return round(lo, 4), round(hi, 4)


def resolve(entry: dict) -> tuple[dict | None, list[tuple[str, str]], list[str]]:
    """One tools.json row of a submission -> (internal tool row in inches, failures [(code, message)], warnings).
    The crib row gives the geometry; the submission may give stickout, holder, and for boring heads set_diameter,
    for single-profile thread mills pitch and thread."""
    fails, warns = [], []
    num = entry.get("number")
    cid = entry.get("crib_id") or entry.get("id")
    row = tools_by_id().get(str(cid)) if cid is not None else None
    if row is None:
        fails.append(("tool_not_in_crib", f"T{num}: crib_id {cid!r} is not a tool of shop/crib.json"))
        return None, fails, warns
    hid = entry.get("holder") or row["holder"]
    holder = holders_by_id().get(hid)
    if holder is None:
        fails.append(("holder_not_in_crib", f"T{num}: holder {hid!r} is not a holder of shop/crib.json"))
        return None, fails, warns
    f_sub = 1.0 / MM if str(entry.get("units", "inch")).lower() in ("mm", "metric") else 1.0
    so = entry.get("stickout")
    stickout = float(so) * f_sub if so is not None else default_stickout(row)
    lo, hi = stickout_range(row)
    if stickout < lo - 1e-4 or stickout > hi + 1e-4:
        fails.append(("stickout", f"T{num} {cid}: stick-out {stickout:.4f} in is outside what the tool allows "
                      f"({lo:.4f} to {hi:.4f} in: flutes clear of the collet, shank gripped)"))
    shank = _inch(row, "shank_diameter") or _inch(row, "diameter")
    if holder.get("max_shank") and shank > float(holder["max_shank"]) + 1e-4:
        fails.append(("holder_fit", f"T{num} {cid}: shank {shank:.4f} in does not fit holder {hid} "
                      f"(max {holder['max_shank']} in)"))
    m = machine()
    gauge = float(holder.get("gauge_length", 0)) + stickout
    if gauge > float(m.get("max_tool_length_in", 1e9)) + 1e-6:
        fails.append(("tool_too_long", f"T{num} {cid}: {gauge:.2f} in from the gauge line, over the machine's "
                      f"{m['max_tool_length_in']} in"))
    if max(_inch(row, "diameter"), _inch(row, "lead_diameter")) > float(m.get("max_tool_diameter_in", 1e9)) + 1e-6:
        fails.append(("tool_too_big", f"T{num} {cid}: diameter over the machine's {m['max_tool_diameter_in']} in"))
    segs = [s for s in holder["segments"]]
    t = {
        "number": int(num), "type": row["type"], "name": row.get("thread") or row.get("description") or cid,
        "description": row.get("description", ""), "crib_code": cid,
        "diameter": _inch(row, "diameter"), "corner_radius": _inch(row, "corner_radius"),
        "flute_length": _inch(row, "flute_length"), "stickout": stickout,
        "shank_diameter": _inch(row, "shank_diameter"),
        "holder_segments": [[float(h), float(a), float(b)] for h, a, b in segs],
        "holder_diameter": max(max(a, b) for _, a, b in segs), "holder_length": sum(h for h, _, _ in segs),
    }
    if row.get("thread"):
        t["name"] = f"{row['thread']} {row.get('description', '')}".strip()
    for k in ("point_angle", "taper_angle", "flutes"):
        if row.get(k) is not None:
            t[k] = row[k]
    for k in ("tip_diameter", "neck_diameter", "neck_length", "pitch", "min_bore", "max_bore", "lead_diameter"):
        if row.get(k) is not None:
            t[k] = _inch(row, k)
    if row["type"] == "boring":
        if entry.get("set_diameter") is not None:
            t["set_diameter"] = float(entry["set_diameter"]) * f_sub
            t["diameter"] = t["set_diameter"]
            if not (t["min_bore"] - 1e-4 <= t["set_diameter"] <= t["max_bore"] + 1e-4):
                fails.append(("boring_range", f"T{num} {cid}: set_diameter {t['set_diameter']:.4f} in outside the "
                              f"head's range {t['min_bore']:g}-{t['max_bore']:g}"))
        t["crib_min_bore"] = t["min_bore"]
    if row["type"] == "thread_mill" and row.get("pitch") is None:
        if entry.get("pitch") is not None:
            t["pitch"] = float(entry["pitch"]) * f_sub
        if entry.get("thread"):
            t["name"] = f"{entry['thread']} {row.get('description', '')}"
    return t, fails, warns
