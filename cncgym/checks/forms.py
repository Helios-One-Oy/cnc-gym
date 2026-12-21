"""Tools and tool forms the simulations do not sweep: what is said about them, and what is waived for them.

Swept with their real form: flat / ball / bull end mills, drills and cone tools, corner-rounding cutters, face
mills with their lead (Z-map and voxel), and the undercut forms of job.Tool.undercut_form (voxel only: disc with
or without corner radii, dovetail / back-chamfer, lollipop, double-angle). NOT swept (`unswept`):

- scope "tool": an undercut cutter with no form the checks know (a dovetail, back-chamfer or double-angle cutter
  with no angle, a lollipop shorter than its ball radius). Nothing of it is swept: what it cuts stays in the
  stock, and its plunge, neck, shank and gouge are not checked. Such a tool FAILS the job, whatever is declared
  for it: no row of shop/crib.json is of this kind (every crib cutter has a form the checks sweep), so it is
  a row typed by hand or a crib row with its angle or flute length lost. The way out is the row's real form.
- scope "form": taps and thread mills. Only their core is swept (job.Tool.sim_radius, to find a missing
  pre-hole); the thread form between the core and the major diameter is not.
- scope "part": a tool whose cut is swept, but not all of its form: a center drill (swept as one cone of its
  point angle from the pilot diameter, never narrower than the tool: the pilot and the 60 deg cone are not
  told apart) and a counterbore with a pilot (the pilot is not swept: the hole under it is not checked).
  Nothing is left in the stock for them, so nothing is waived: they get the line only.

The material such a tool was meant to remove stays in the simulated stock and shows as LEFTOVER in the final 3D
comparison, which fails the job when it is thicker than `leftover_max`. A programmer who uses the tool on purpose
declares how the first part is checked there:

  tools.json row:  "verified_by": "go / no-go plug gauge, every hole"
  (job_extra.json of the kit: "tools": {"7": {"verified_by": "..."}}; or job.json "verified_by": {"7": "..."})

With a declaration, leftover (and only leftover) of a THREAD FORM (scope "form") is waived, and only so:
- The tool is a crib tool as the crib has it: its row names a crib_code of shop/crib.json, and its
  diameter and flute length equal that row's DC and LCF (within CRIB_EQ_INCH, the rounding of one number in
  inch and mm). The waiver is sized by these two numbers, so a row that states its own gets none.
- Inside the ENVELOPE of that tool's own cutting moves: the volume a disc of the tool's radius and its flute
  length sweeps along the feed moves of that tool, in the setup it runs in. For a tap only moves straight along
  the tool axis count (a tap cuts nowhere else).
- Capped to the ring a thread of the tool's pitch can fill there: the outer FORM_DEPTH_P x pitch of the
  envelope's radius (+ one voxel; a pipe tap: + its taper over the flute length). The internal thread is
  0.54127 x pitch high; x 1.2 for a pre-hole a little under the basic minor
  diameter is [judgment]. Stock deeper inside the envelope than that is not thread and stays leftover.
Stock left outside that ring, and every gouge, is judged as always. Without a declaration nothing is waived, and
the line says what to declare.

Every such tool gets one line in the report (a warning, never a failure by itself):
  "T7 LOL-0.250: not simulated, verified by: <text>; <waived volume and place>"
and `sheet_lines` gives the setup sheet "first part: check <text>".
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np

try:
    from numba import njit
except ImportError:  # pragma: no cover
    def njit(*a, **k):
        if a and callable(a[0]):
            return a[0]
        return lambda f: f

MIN_TEXT = 8          # a verified_by shorter than this says nothing ("ok", "yes"): taken as not declared
NOT_DECLARED = "NOT DECLARED"
CRIB_EQ_INCH = 0.0006  # a row's diameter / flute length "equals the crib's" within this: the same number written to
#                        4 decimals in inch or 2 in mm (0.01 mm = 0.0004 in) [judgment]
FORM_DEPTH_P = 0.65    # radial depth of the ring a thread can fill, x pitch: internal thread height 0.54127 P
# x 1.2 for a pre-hole under the basic minor diameter [judgment]


def crib_row(job, tool):
    """(ok, why not) for a tool row against shop/crib.json: its crib_code must be a crib tool and its
    diameter and flute length the crib's own (DC, LCF). Only then is the envelope of a waiver the real tool's."""
    from .crib import crib_index
    code = (getattr(tool, "crib_code", "") or "").strip()
    if not code:
        return False, "its tools.json row names no crib tool (crib_code)"
    row = crib_index().get(code)
    if row is None:
        return False, f"crib_code {code} is not a tool of shop/crib.json"
    f = 25.4 if job.units == "mm" else 1.0
    bad = []
    for name, got, key in (("diameter", tool.diameter, "DC"), ("flute_length", tool.flute_length, "LCF")):
        want = row.get(key)
        if not isinstance(want, float) or abs(float(got) / f - want) > CRIB_EQ_INCH:
            bad.append(f"{name} {float(got):g} against the crib's {key} "
                       + (f"{want * f:g}" if isinstance(want, float) else "(none)"))
    if bad:
        return False, f"its row is not the crib's {code}: " + ", ".join(bad)
    return True, ""


def form_depth(tool, res: float):
    """(radial depth of the ring a thread of this tool can fill + one voxel, the words for it)."""
    R, H = float(tool.radius), float(tool.flute_length)
    p = tool.thread_pitch()
    if not p or p <= 0:
        d = R - float(tool.sim_radius)
        return d + res, f"everything outside the core the checks sweep ({d:.4g}: the row has no pitch)"
    d, how = FORM_DEPTH_P * p, f"{FORM_DEPTH_P:g} x pitch {p:.4g}"
    ta = float(getattr(tool, "taper_angle", 0.0) or 0.0)
    if 0.0 < ta < 10.0:
        d += math.tan(math.radians(ta)) * H; how += f" + the {ta:g} deg taper over the flute length"
    elif re.search(r"NPT|BSPT", tool.name or "", re.I):
        d += H / 32.0; how += " + the 1:16 pipe taper over the flute length"
    return min(d, R) + res, f"{how} = {min(d, R):.4g} on the radius"


def unswept(tool):
    """(scope, what is not swept) for a tool, or None when the simulations sweep its whole stated form."""
    if tool is None:
        return None
    mode = tool.sim_mode
    if mode == "skip" and not tool.undercut_form:
        return "tool", "not simulated"
    if mode == "thread":
        return "form", "thread form not simulated"
    if tool.kind in ("center", "center_drill"):
        return "part", (f"pilot and 60deg cone not simulated (swept as one {tool.point_angle:g}deg cone from the "
                        f"pilot diameter, which cuts at least what the tool cuts)")
    if tool.kind in ("counterbore", "counter_bore") and re.search(r"pilot", tool.name or "", re.I):
        return "part", "pilot not simulated (the hole it runs in is not checked; the counterbore itself is swept)"
    return None


def _job_map(job) -> dict:
    """job.json "verified_by": {"7": "text"} (by tool number), for jobs whose tools.json rows are not edited."""
    cache = job.__dict__.get("_verified_by")
    if cache is None:
        try:
            raw = json.loads((Path(job.root) / "job.json").read_text()).get("verified_by") or {}
        except (OSError, ValueError):
            raw = {}
        cache = {str(k).lstrip("Tt"): str(v) for k, v in raw.items()} if isinstance(raw, dict) else {}
        job.__dict__["_verified_by"] = cache
    return cache


def verified_by(job, number: int) -> str:
    """The declared check of the first part for tool `number`: tools.json row `verified_by`, else job.json
    `verified_by[number]`. "" when nothing (or nothing that says anything) is declared."""
    tl = job.tools.get(int(number))
    text = (getattr(tl, "verified_by", "") or "").strip() or _job_map(job).get(str(int(number)), "").strip()
    return text if len(text) >= MIN_TEXT else ""


def label(job, number: int) -> str:
    """'T7 LOL-0.250' (crib code, else the tool's name or type)."""
    tl = job.tools.get(int(number))
    code = (getattr(tl, "crib_code", "") or "").strip() or (tl.name or tl.type if tl is not None else "")
    return f"T{int(number)} {code}".strip()


@njit(cache=True)
def _in_envelope(W, segs, R, H, axial, eps, out):
    """out[q] = True when point W[q] (WCS of the setup) is inside the volume a disc of radius R and height H
    (bottom at the tool tip) sweeps along one of the tip segments (x0 y0 z0 x1 y1 z1). A segment straight along
    the tool axis counts only when `axial`."""
    R2 = R * R
    for q in range(W.shape[0]):
        px, py, pz = W[q, 0], W[q, 1], W[q, 2]
        for s in range(segs.shape[0]):
            ax, ay, az = segs[s, 0], segs[s, 1], segs[s, 2]
            dx, dy, dz = segs[s, 3] - ax, segs[s, 4] - ay, segs[s, 5] - az
            L2 = dx * dx + dy * dy
            if L2 < 1e-18:
                if not axial:
                    continue
                if (px - ax) ** 2 + (py - ay) ** 2 > R2:
                    continue
                zlo, zhi = min(az, az + dz), max(az, az + dz) + H
            else:
                tl = ((px - ax) * dx + (py - ay) * dy) / L2
                tc = min(max(tl, 0.0), 1.0)
                ex, ey = ax + tc * dx - px, ay + tc * dy - py
                if ex * ex + ey * ey > R2:
                    continue
                if abs(dz) < 1e-12:
                    zlo, zhi = az, az + H
                else:
                    qx, qy = ax + tl * dx - px, ay + tl * dy - py
                    hw = np.sqrt(max(R2 - (qx * qx + qy * qy), 0.0)) / np.sqrt(L2)
                    za = az + dz * max(tl - hw, 0.0)
                    zc = az + dz * min(tl + hw, 1.0)
                    zlo, zhi = min(za, zc), max(za, zc) + H
            if zlo - eps <= pz <= zhi + eps:
                out[q] = True
                break


def record_extra(tk: dict, frame) -> dict:
    """What `judge` needs of a setup, kept in its voxel record: the tip segments with their tool, and the frame."""
    return {"segs": tk["segs"], "stool": tk["stool"], "srapid": tk["srapid"], "tool_ids": list(tk["tool_ids"]),
            "probe": tk["probe"], "R": frame.R, "t": frame.t}


def judge(job, grid, records, li=None, lreal=None):
    """Rows for the tools of the job that are not (fully) swept, and the leftover their declarations waive.

    li (N, 3) voxel indices of the final stock outside the part, lreal (N,) which of them count as leftover
    (None: no final comparison, rows only). Returns (rows, waive (N,) bool): waive marks leftover voxels inside
    the envelope of the cutting moves of a tool that declares `verified_by`.
    Row: tool, label, scope, what, verified_by, declared, setups, voxels, volume, bbox_min, bbox_max (part
    coordinates; of the leftover found inside the envelope), crib (the row is the crib's), ring (words for the
    cap), inside_voxels / inside_volume (leftover in the envelope deeper than a thread: never waived), waived
    (bool), fail (a tool no check sweeps: the failure) and line (the report line)."""
    n = 0 if li is None else len(li)
    waive = np.zeros(n, bool)
    res = float(grid.res)
    u = job.units
    eps = 1e-6 * res
    cand = np.nonzero(lreal)[0] if n else np.zeros(0, np.int64)
    pts = grid.centers(li[cand]) if len(cand) else np.zeros((0, 3))
    found = {}                                   # tool number -> [setup names, mask over cand, deeper than a thread]
    for k, rec in enumerate(records or []):
        if "segs" not in rec:
            continue
        segs, stool, srapid = rec["segs"], rec["stool"], rec["srapid"]
        for i, t in enumerate(rec["tool_ids"]):
            tl = job.tools[t]
            what = unswept(tl)
            if what is None:
                continue
            sel = (stool == i) & (srapid == 0) & ~rec["probe"]
            if not sel.any():
                continue
            row = found.setdefault(int(t), [[], np.zeros(len(cand), bool), np.zeros(len(cand), bool)])
            row[0].append(job.setups[k].name)
            R, H = float(tl.radius), float(tl.flute_length)
            if not len(cand) or R <= 0 or H <= 0 or what[0] == "part":
                continue
            sg = np.ascontiguousarray(segs[sel])
            if tl.kind.startswith("tap"):        # a tap cuts on moves straight along its axis and nowhere else
                sg = np.ascontiguousarray(sg[np.hypot(sg[:, 3] - sg[:, 0], sg[:, 4] - sg[:, 1]) < 1e-9])
                if not len(sg):
                    continue
            W = pts @ rec["R"].T + rec["t"]
            lo = np.minimum(sg[:, :3], sg[:, 3:]).min(axis=0) - [R, R, 0.0] - eps
            hi = np.maximum(sg[:, :3], sg[:, 3:]).max(axis=0) + [R, R, H] + eps
            near = np.nonzero(((W >= lo) & (W <= hi)).all(axis=1))[0]
            if len(near):
                out = np.zeros(len(near), bool)
                _in_envelope(np.ascontiguousarray(W[near]), sg, R, H, what[0] == "form", eps, out)
                row[1][near[out]] = True
                if what[0] == "form":            # deeper inside than a thread of its pitch reaches: not thread form
                    Ri = R - form_depth(tl, res)[0]
                    if Ri > 0:
                        inner = np.zeros(len(near), bool)
                        _in_envelope(np.ascontiguousarray(W[near]), sg, Ri, H, True, eps, inner)
                        row[2][near[out & inner]] = True
    rows = []
    for t in sorted(found):
        names, mask, deep = found[t]
        tl = job.tools[t]
        scope, what = unswept(tl)
        text = verified_by(job, t)
        ring = mask & ~deep                       # the leftover a thread of the tool's pitch can be
        nv, nd = int(ring.sum()) if scope == "form" else int(mask.sum()), int((mask & deep).sum())
        if scope == "form" and not text and not nv and not nd:
            continue                              # a tap in a hole the model shows at the tap-drill size: nothing to say
        crib_ok, crib_why = crib_row(job, tl) if scope == "form" else (False, "")
        can = scope == "form" and bool(text) and crib_ok
        row = {"tool": t, "label": label(job, t), "scope": scope, "what": what, "verified_by": text,
               "declared": bool(text), "setups": sorted(set(names)), "voxels": nv,
               "volume": round(nv * res ** 3, 6), "waived": can and nv > 0, "fail": None}
        if scope == "form":
            row.update(crib=crib_ok, ring=form_depth(tl, res)[1], inside_voxels=nd, inside_volume=round(nd * res ** 3, 6))
        if nv:
            c = pts[ring if scope == "form" else mask]
            row["bbox_min"] = [round(float(v), 4) for v in c.min(axis=0) - res / 2]
            row["bbox_max"] = [round(float(v), 4) for v in c.max(axis=0) + res / 2]
            where = f"{row['volume']:.4g} {u}3 at part XYZ {row['bbox_min']} to {row['bbox_max']}"
        more = (f". {row['inside_volume']:.4g} {u}3 more of stock lies in that envelope DEEPER than a thread of this "
                f"tool reaches ({row['ring']}): it is not thread form, is not waived and counts as leftover"
                if scope == "form" and nd else "")
        if scope == "tool":
            # nothing of it is swept: no leftover is waived and the job fails, declared or not
            row["fail"] = (
                f"{row['label']}: NOT SIMULATED AT ALL ({tl.type or tl.kind} with no form the checks know: a "
                f"dovetail, back-chamfer or double-angle cutter needs its angle (taper_angle, or '60deg' in the "
                f"name), a lollipop a flute_length of at least its ball radius). The checks see neither what it "
                f"cuts nor its plunge, gouge, neck and shank, so this FAILS whatever is declared for it"
                + (f" (verified_by: {text})" if text else "")
                + (f"; the {where} left where it runs counts as leftover" if nv else "")
                + ". Every cutter of the crib has a form the checks sweep: take the crib row as it is "
                  "(shop/crib.json), or give this row its real form")
            tail = "; NOTHING is waived for a tool no check sweeps, and the job fails (see the failure)"
        elif text and nv and can:
            waive[cand[ring]] = True
            tail = (f"; leftover waived inside the envelope of its cutting moves ({', '.join(row['setups'])}), "
                    f"capped to the ring a thread can fill ({row['ring']}): "
                    f"{where}. Stock left outside that ring and every gouge are judged as always{more}")
        elif text and not crib_ok:
            tail = (f"; NOTHING IS WAIVED: {crib_why}. A waiver is sized by the tool's diameter and flute length, so "
                    f"only a crib tool with the crib's own numbers gets one (shop/crib.json gives the row)"
                    + (f". The {where} left inside the envelope of its cutting moves counts as leftover" if nv else "")
                    + more)
        elif text:
            tail = ("; no leftover found inside the envelope of its cutting moves"
                    + ("" if li is not None else " (no part model: nothing compared)") + more)
        else:
            tail = (f" (declare tools.json verified_by for T{t}: how the first part is checked where it cuts, e.g. "
                    f"a gauge or a measurement; job_extra.json tools.{t}.verified_by). "
                    + (f"Until then the {where} left inside the envelope of its cutting moves counts as leftover"
                       if nv else "Nothing is waived for it") + more)
        if scope == "part":
            tail = (" (nothing is waived for it)" if text else
                    f" (declare tools.json verified_by for T{t}: how the first part is checked there; "
                    f"job_extra.json tools.{t}.verified_by)")
        row["line"] = f"{row['label']}: {what}, verified by: {text or NOT_DECLARED}{tail}"
        rows.append(row)
    return rows, waive


def finish(job, records, final, warns: list, fails: list | None = None) -> list:
    """The rows of a voxel run (from its final comparison, else without one) with their lines added to `warns`,
    and the failure of every tool no check sweeps added to `fails`."""
    rows = (final or {}).get("not_simulated")
    if rows is None:
        class _G:           # no part model: no grid is needed for rows without leftover
            res = 1.0
        rows, _ = judge(job, _G, records)
    warns.extend(r["line"] for r in rows)
    if fails is not None:
        fails.extend(r["fail"] for r in rows if r.get("fail"))
    return rows


def sheet_lines(report: dict) -> list[str]:
    """Setup-sheet lines for the rows of a report (checks.run): 'first part: check <verified_by>'."""
    rows = report.get("not_simulated") or (report.get("voxel") or {}).get("not_simulated") or []
    u = report.get("units", "")
    L = []
    for r in rows:
        if r.get("declared"):
            L.append(f"- first part: check {r['verified_by']} ({r['label']}: {r['what']} by the checks"
                     + (f"; {r['volume']:.4g} {u}3 of stock they still show at part XYZ {r['bbox_min']} to "
                        f"{r['bbox_max']} is taken as cut by it" if r.get("waived") else "") + ")")
        else:
            L.append(f"- first part: {r['label']}: {r['what']} by the checks, and NO check of its cut is declared "
                     f"(tools.json verified_by)")
    return L
