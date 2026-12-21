"""fixture: a fixture plate as its OWN PROGRAM cuts it, against the holding record and the stock that goes on it.

A setup held on a plate (job.json setups[i].holding.fixture, all in that setup's work coordinates) names the
program that cuts the plate ("program": "O1003"). That program is hand-written or a job of its own: the checks of
the part never read it, and the holding picture judges the stock against the reliefs, pins and screws the record
DECLARES, not against what the program cuts. This check reads the program (the hand job under
<checks job>/hand/, written by `the job` from job_extra hand_programs), simulates it on the Z-map and compares:

- the plate top: the level with the most area against fixture.top_z (the part lies there);
- the stock as the setups before leave it, seen from below (exact along the tool axis where a setup along that
  axis cut it), against the plate as cut: stock that stands in plate metal FAILS with place, area and depth. The
  plate is taken at its lowest height within one cell, so side clearance under one cell is not judged; where
  the stock is lower than the plate only inside that one cell, the place is named as a warning;
- every pin of the record: a hole of the plate's program on that centre (to POS_TOL), the tool that finishes it
  against the pin's diameter, and the hole of the part's own program at that place (the holes of the setups
  before, carried into this setup's coordinates), or the stock open there by its heights. A hole of a program is a
  straight plunge, or arcs of one tool around one centre that add up to a full turn (a circled bore: its size is
  twice the arc radius plus the tool). A plunge is the plate's hole only where the plate has metal and only when
  the tool's full diameter goes below the face the part lies on: a feed down to the face, a drill point or a
  plunge beside the plate is no hole. A tapped hole is not a pin's hole; two things of the record on one hole
  fail; a pin or screw standing in a milled opening wider than itself fails; an opening of its size that no tool
  plunges or circles on the centre is NOT CHECKED (known to one cell);
- every screw: a hole of the plate's program on its centre, a tap or thread mill in it (none: NOT CHECKED), the
  stock open there, and the part's hole against the thread (without a tap: against the drill of the plate's hole,
  the least the thread can be);
- every declared relief: how much of it the program cuts to its floor.

What cannot be compared is a NOT CHECKED line (report "fixture" not_checked, carried in report "not_checked"):
no program named, a named program that is not among the job's hand programs, a plate program in another work
offset, stock that is not carried. Nothing here reads a model of the plate: the program is the only source.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np
from scipy import ndimage

from . import stock_sim, zmap
from .job import Setup, load_job

POS_TOL_INCH = 0.0005        # two posted coordinates further apart than this are two places (programs carry 4 decimals)
PIN_FIT_INCH = 0.0015        # the tool that finishes a pin hole against the pin's diameter [judgment: press and slip
#                              fits of a dowel lie within .001 of its size; a drill or mill of another size is not its hole]
PIN_LOOSE_INCH = 0.002       # the part's hole over the pin by more than this does not locate [judgment, same basis]
PROUD_INCH = 0.001           # levels closer than this are one plane (checks.scrap SEAT_PROUD_INCH)
PIN_BEARING_D = 2.0          # a dowel bears on twice its diameter in each part (Machinery's Handbook 32, p. 1903,
#                              "Dowel pins in assemblies"); a plate hole shorter than that is named, not failed
PIN_HELD_D = 1.0             # a plate hole that holds the pin over less than its own diameter FAILS [judgment: under
#                              one diameter the pin is held by little more than its lead chamfer and leans under the part]
TAP_RE = re.compile(r"(^|[^a-z])tap($|[^a-z])|thread", re.I)
RELIEF_SHARE = 0.9           # a declared relief cut to its floor over less than this share is named [judgment: the
#                              corner radii of the cutter stay in a box]


def _num(s) -> int | None:
    d = re.sub(r"\D", "", str(s or ""))
    return int(d) if d else None


def find_program(job_root, name) -> tuple[Path | None, str]:
    """(directory of the hand job that is program `name`, "") or (None, why). Matched by number against the
    entry's "program", the O-number at the head of its NC file, then the digits of its file or dir name."""
    root = Path(job_root) / "hand"
    try:
        idx = json.loads((root / "index.json").read_text())
    except (OSError, ValueError):
        return None, "the job has no hand programs (job_extra hand_programs)"
    want = _num(name)
    if want is None:
        return None, f"holding fixture program {name!r} carries no program number"
    seen = []
    for e in idx if isinstance(idx, list) else []:
        d = root / str(e.get("dir") or "")
        nums = [_num(e.get("program"))]
        try:
            nc = next(iter(sorted(d.glob("*.nc"))), None)
            head = nc.read_text(errors="replace").splitlines()[:6] if nc else []
            nums += [_num(m.group(1)) for ln in head for m in [re.match(r"\s*[O:]0*(\d+)", ln)] if m]
        except OSError:
            pass
        nums += [_num(Path(str(e.get("file") or "")).stem), _num(e.get("dir"))]
        seen.append(str(e.get("file") or e.get("dir") or "?").rsplit("/", 1)[-1])
        if want in [n for n in nums if n is not None] and (d / "job.json").exists():
            return d, ""
    return None, f"program {name} is not among the job's hand programs ({', '.join(seen) or 'none'})"


def _tip_height(job, tl) -> float:
    """How far the full diameter of a tool is above its tip: the point of a drill, the radius of a ball or bull
    nose; 0 for a flat end."""
    try:
        k, a, b = tl.profile(job.drill_model)
        r = float(tl.diameter) / 2.0
    except Exception:
        return 0.0
    return float(a) if k in (1, 2) else max(r - float(b), 0.0) * float(a) if k == 3 else 0.0


def _plunges(job, setup, to=None) -> list[dict]:
    """Feed moves straight down the tool axis of one setup: [{x, y, z, zfull, tool, dia, kind, how, file, line}] in
    that setup's work coordinates, or carried by `to` (a function of WCS points). z is the tip, zfull the lowest
    height the tool's full diameter reaches (in the setup's own Z)."""
    from .intended import setup_moves
    out = []
    for m in setup_moves(job, setup):
        a, b = m.start, m.end
        if m.kind != "feed" or any(math.isnan(v) for v in a + b):
            continue
        if abs(a[0] - b[0]) > 1e-9 or abs(a[1] - b[1]) > 1e-9 or b[2] >= a[2] - 1e-9:
            continue
        tl = job.tools.get(m.tool)
        p = np.asarray(b, float) if to is None else np.asarray(to(np.asarray([b], float))[0], float)
        out.append({"x": float(p[0]), "y": float(p[1]), "z": float(p[2]), "zfull": float(b[2]) + _tip_height(job, tl),
                    "tool": m.tool, "how": "plunged",
                    "dia": float(getattr(tl, "diameter", 0.0) or 0.0), "kind": str(getattr(tl, "kind", "") or ""),
                    "file": Path(m.file).name, "line": int(m.line)})
    return out


def _bores(job, setup, to=None) -> list[dict]:
    """Holes a tool circles out in one setup: arcs of one tool in the plane of the table around one centre at one
    radius that add up to a full turn or more (circle or helix). Rows like _plunges; "dia" is the hole: twice the
    arc radius plus the tool's diameter (for a thread mill the thread it leaves), "how" is "circled"."""
    from .intended import setup_moves
    acc: dict = {}
    for m in setup_moves(job, setup):
        if m.kind != "arc" or m.plane != 17 or m.center is None or any(math.isnan(v) for v in tuple(m.start) + tuple(m.end)):
            continue
        s, e, c = m.start, m.end, m.center
        r = math.hypot(s[0] - c[0], s[1] - c[1])
        a0, a1 = math.atan2(s[1] - c[1], s[0] - c[0]), math.atan2(e[1] - c[1], e[0] - c[0])
        sweep = (a0 - a1) if m.cw else (a1 - a0)
        if sweep <= 1e-9:
            sweep += 2 * math.pi
        q = acc.setdefault((m.tool, round(c[0], 4), round(c[1], 4), round(r, 4)),
                           {"sweep": 0.0, "z": math.inf, "line": int(m.line), "file": Path(m.file).name})
        q["sweep"] += sweep
        q["z"] = min(q["z"], float(s[2]), float(e[2]))
    out = []
    for (tool, cx, cy, r), q in acc.items():
        if q["sweep"] < 2 * math.pi - 1e-3:
            continue
        tl = job.tools.get(tool)
        d = float(getattr(tl, "diameter", 0.0) or 0.0)
        w = np.asarray([cx, cy, q["z"]], float)
        p = w if to is None else np.asarray(to(np.asarray([w], float))[0], float)
        out.append({"x": float(p[0]), "y": float(p[1]), "z": float(p[2]), "zfull": q["z"] + _tip_height(job, tl),
                    "tool": tool, "how": "circled", "dia": 2 * r + d, "kind": str(getattr(tl, "kind", "") or ""),
                    "file": q["file"], "line": q["line"]})
    return out


def _near(rows, x, y, r):
    return sorted((math.hypot(p["x"] - x, p["y"] - y), k) for k, p in enumerate(rows)
                  if math.hypot(p["x"] - x, p["y"] - y) <= r)


def plate_as_cut(hand_dir, res) -> dict:
    """The plate after its program: {"job", "setup", "grid", "H" (top heights on the grid, AIR where there is no
    plate), "was" (where the plate's stock had metal before the program), "plunges" (its plunges and the bores it
    circles)}. Z-map only, at `res`."""
    hjob = load_job(hand_dir)
    hs = hjob.setups[0]
    from .intended import setup_moves
    col = stock_sim.ColumnStock(hjob, res)
    lo, hi = hjob.stock_box_wcs(hs)
    m = hjob.sim["margin"]
    g = zmap.Grid(lo[0] - m, lo[1] - m, hi[0] + m, hi[1] + m, res)
    H0, far0, _ = col.start(hs, g)
    with np.errstate(invalid="ignore"):
        was = (H0 > zmap.AIR * 0.5) & (H0 > far0 + 1e-9)
    stock_sim.simulate_setup(hjob, hs, setup_moves(hjob, hs), res=res, column=col)
    H, far, _ = col.start(hs, g)
    with np.errstate(invalid="ignore"):
        H = np.where((H > zmap.AIR * 0.5) & (H > far + 1e-9), H, zmap.AIR)
    return {"job": hjob, "setup": hs, "grid": g, "H": H, "was": was, "plunges": _plunges(hjob, hs) + _bores(hjob, hs)}


def _underside(job, column, setup, g: zmap.Grid):
    """(U, known) on grid g of the setup's WCS: Z of the lowest face of the carried stock per cell (inf: none) and
    whether that height is exact (not only known to one cell)."""
    Q = np.eye(4)
    Q[:3, :3] = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])
    vs = Setup(name=f"{setup.name} from below", nc_files=[], matrix=Q @ setup.matrix)
    lo, hi = job.stock_box_wcs(vs)
    m = job.sim["margin"]
    g2 = zmap.Grid(lo[0] - m, lo[1] - m, hi[0] + m, hi[1] + m, g.res)
    H, far, quant = column.start(vs, g2)
    with np.errstate(invalid="ignore"):
        mat = (H > zmap.AIR * 0.5) & (H > far + 1e-9)
    xs, ys = g.centers()
    ii = np.floor((xs - g2.x0) / g.res).astype(int)
    jj = np.floor((-ys - g2.y0) / g.res).astype(int)
    okx, oky = (ii >= 0) & (ii < g2.nx), (jj >= 0) & (jj < g2.ny)
    U = np.full((len(ys), len(xs)), np.inf)
    known = np.ones(U.shape, bool)
    sub = np.ix_(np.nonzero(oky)[0], np.nonzero(okx)[0])
    src = np.ix_(jj[oky], ii[okx])
    U[sub] = np.where(mat[src], -H[src], np.inf)
    known[sub] = ~quant[src]
    return U, known


def _pin(q, top):
    if isinstance(q, dict):
        at = q.get("at") or [None, None]
        d = float(q.get("dia"))
        return float(at[0]), float(at[1]), d, float(q.get("top_z", top + d)), str(q.get("kind") or "")
    return float(q[0]), float(q[1]), float(q[2]), float(q[3]) if len(q) > 3 else top + float(q[2]), ""


def row(job, setup, si, column, why_not: str = "") -> dict | None:
    """The fixture plate of setup number si (0-based) against its program: None when the setup has no plate."""
    h = setup.holding or {}
    fx = h.get("fixture") if isinstance(h.get("fixture"), dict) else None
    if fx is None:
        return None
    f = 1.0 if job.units == "inch" else 25.4
    u, n4 = job.units, (lambda v: f"{0.0 if abs(v) < 5e-5 else v:.4f}")
    out = {"setup": setup.name, "program": fx.get("program"), "failures": [], "warnings": [], "lines": [], "sheet": [],
           "not_checked": [], "pins_judged": False, "screws_judged": False}
    head = f"{setup.name}, fixture plate"
    if not fx.get("program"):
        out["not_checked"].append(
            f"{head}: WHAT THE PLATE'S PROGRAM CUTS WAS NOT CHECKED against its pins, screws and reliefs or against "
            f"the stock: the holding names no program for the plate. Give it (job_extra hand_programs, and holding "
            f"fixture \"program\": \"O....\")")
        return out
    d, why = find_program(job.root, fx["program"])
    if d is None:
        out["not_checked"].append(f"{head}: PROGRAM {fx['program']} WAS NOT CHECKED against the holding record or "
                                  f"the stock: {why}. Add it under job_extra hand_programs")
        return out
    if column is None or why_not:
        out["not_checked"].append(f"{head}: program {fx['program']} WAS NOT CHECKED against the stock that goes on it: "
                                  f"{why_not or 'the simulation did not run'}")
        return out
    res, thr = float(column.res), (PROUD_INCH + 1e-5) * f      # levels up to PROUD apart are one plane, with room for the sum
    try:
        P = plate_as_cut(d, res)
    except Exception as exc:
        out["failures"].append(f"CHECK DID NOT RUN: {head}: program {fx['program']} could not be simulated "
                               f"({type(exc).__name__}: {exc})")
        return out
    hjob, hs, g, H = P["job"], P["setup"], P["grid"], P["H"]
    lo_p, hi_p = hjob.stock_box_wcs(hs)
    if hjob.units != job.units or not np.allclose(hs.matrix, np.eye(4), atol=1e-9) or len(hjob.setups) != 1:
        out["not_checked"].append(f"{head}: program {fx['program']} WAS NOT CHECKED: its job is not one setup in the "
                                  f"units and axes of '{setup.name}'")
        return out
    if str(hs.wcs).upper() != str(setup.wcs).upper():
        out["not_checked"].append(
            f"{head}: program {fx['program']} WAS NOT CHECKED against the part: it runs in {hs.wcs}, '{setup.name}' in "
            f"{setup.wcs}, and nothing in the job ties the two zeros. Cut the plate in the work offset the part runs in")
        return out
    prog = f"{fx['program']} ({P['plunges'][0]['file'] if P['plunges'] else Path(hs.nc_files[0]).name})"
    xs, ys = g.centers()
    X, Y = np.meshgrid(xs, ys)
    plate = H > zmap.AIR * 0.5
    top = float(fx.get("top_z", 0.0))
    a2 = res * res
    # ---- the plate top
    box = fx.get("box") if isinstance(fx.get("box"), list) and len(fx.get("box")) == 4 else None
    inb = plate if box is None else plate & (X >= box[0]) & (X <= box[1]) & (Y >= box[2]) & (Y <= box[3])
    if not inb.any():
        out["failures"].append(f"{head}: program {prog} leaves no plate inside the box the holding gives "
                               f"(fixture box {box})")
        return out
    from .scrap import _plane, HEIGHT_EPS_INCH
    _, level = _plane(H[inb], HEIGHT_EPS_INCH * f)
    if abs(level - top) > thr:
        out["failures"].append(
            f"{head}: program {prog} leaves the plate top at Z{n4(level)} (the level with the most area); the holding "
            f"says the part lies at fixture top_z Z{n4(top)}. Everything '{setup.name}' cuts is off by "
            f"{abs(level - top):.4f} {u}: face the plate to Z{n4(top)} or give the height it is left at")
    # ---- the stock as loaded against the plate as cut
    U, known = _underside(job, column, setup, g)
    Pz = np.where(plate, H, -1e30)
    Pmin = ndimage.minimum_filter(Pz, size=3, mode="nearest")
    has = np.isfinite(U)
    inter = has & known & (U < Pmin - thr)
    edge = has & known & (U < Pz - thr) & ~inter
    hang = has & (U < top - thr) & plate
    if inter.any():
        lab, n = ndimage.label(inter, structure=np.ones((3, 3), bool))
        cnt = np.bincount(lab.ravel())[1:]
        iy, ix = np.nonzero(lab == int(cnt.argmax()) + 1)
        deep = Pmin - U
        k = int(np.argmax(deep[iy, ix]))
        out["failures"].append(
            f"{head}: THE STOCK STANDS IN PLATE METAL as program {prog} cuts the plate: {float(inter.sum()) * a2:.4g} "
            f"{u}2 in {n} place(s), up to {float(deep[inter].max()):.4f} {u}. Biggest at WCS X {xs[ix.min()] - res / 2:.4g}.."
            f"{xs[ix.max()] + res / 2:.4g} Y {ys[iy.min()] - res / 2:.4g}..{ys[iy.max()] + res / 2:.4g}: the stock the earlier "
            f"setups leave reaches down to Z{n4(float(U[iy[k], ix[k]]))} there, the plate is cut to "
            f"Z{n4(float(Pmin[iy[k], ix[k]]))}. The part does not seat: cut the relief there in the plate's program, "
            f"or deeper, or change what hangs there")
    elif hang.any():
        gap = np.where(hang, U - Pz, np.inf)
        j, i = np.unravel_index(int(np.argmin(gap)), gap.shape)
        out["lines"].append(
            f"{head}: {float(hang.sum()) * a2:.4g} {u}2 of the stock hangs below the plate top (down to "
            f"Z{n4(float(U[hang].min()))}) and lies in room program {prog} cuts: least {float(gap[j, i]):.4f} {u} under "
            f"it, at WCS X{n4(float(xs[i]))} Y{n4(float(ys[j]))}"
            + (f"; {int((hang & ~known).sum())} cell(s) of it are known to one cell only" if (hang & ~known).any() else ""))
    else:
        out["lines"].append(f"{head}: nothing of the stock reaches below the plate top Z{n4(top)}")
    if edge.any():
        iy, ix = np.nonzero(edge)
        out["warnings"].append(
            f"{head}: the stock is lower than the plate as cut within one cell ({res:g} {u}) of a wall of a relief, "
            f"{int(edge.sum())} cell(s), first at WCS X{n4(float(xs[ix[0]]))} Y{n4(float(ys[iy[0]]))}: side clearance "
            f"under one cell is NOT judged. Check that the relief is wider than what hangs in it")
    # ---- declared reliefs against what the program cuts
    declared = np.zeros(H.shape, bool)
    for k, q in enumerate(fx.get("reliefs") or [], 1):
        try:
            if "box" in q:
                b = [float(v) for v in q["box"]]
                reg, z0 = (X >= b[0]) & (X <= b[1]) & (Y >= b[2]) & (Y <= b[3]), min(b[4], b[5])
                where = f"X {b[0]:g}..{b[1]:g} Y {b[2]:g}..{b[3]:g}"
            else:
                c = [float(v) for v in q["cyl"]]
                reg, z0 = (X - c[0]) ** 2 + (Y - c[1]) ** 2 <= c[2] ** 2, min(c[3], c[4])
                where = f"X{c[0]:g} Y{c[1]:g} D{2 * c[2]:g}"
        except (TypeError, ValueError, IndexError, KeyError):
            continue
        declared |= reg
        reg &= plate | (Pz < -1e29)
        if not reg.any():
            continue
        cut = reg & (Pz <= z0 + thr)
        share = float(cut.sum()) / float(reg.sum())
        if share < RELIEF_SHARE:
            out["warnings"].append(
                f"{head}: relief {k} of the holding record ({where}, floor Z{n4(z0)}) is cut to that depth by program "
                f"{prog} over {share:.0%} of it (shallowest Z{n4(float(Pz[reg].max()))}): the record and the program "
                f"do not show the same plate")
    # ---- pins and screws: the plate's holes, the part's holes
    pl, was = P["plunges"], P["was"]
    tol = POS_TOL_INCH * f
    holes = [r for r in pl if r["zfull"] < top - thr]       # the full diameter goes below the face the part lies on
    earlier = []
    for s in job.setups[:si]:
        if abs(abs(float(s.matrix[2, :3] @ setup.matrix[2, :3])) - 1.0) > 1e-6:
            continue
        Rm, t = s.matrix[:3, :3], s.matrix[:3, 3]
        to = (lambda w, Rm=Rm, t=t: setup.to_wcs((w - t) @ Rm))
        earlier += [dict(r, setup=s.name) for r in _plunges(job, s, to=to) + _bores(job, s, to=to)]
    used: dict = {}

    def plate_hole(x, y, what, reach):
        """Rows of the plate's holes on this centre sorted by line; [] when the hole there could not be judged
        (said as NOT CHECKED); None when there is none (said as a failure)."""
        j, i = int(math.floor((y - g.y0) / res)), int(math.floor((x - g.x0) / res))
        if not (0 <= j < g.ny and 0 <= i < g.nx and was[j, i]):
            out["failures"].append(
                f"{head}: {what} is at X{n4(x)} Y{n4(y)} in the holding record: the plate program {prog} cuts has NO "
                f"METAL there (its stock is X {lo_p[0]:g}..{hi_p[0]:g} Y {lo_p[1]:g}..{hi_p[1]:g}). The record or the "
                f"plate's stock is wrong")
            return None
        on = [holes[k] for _, k in _near(holes, x, y, tol)]
        if on:
            key = (round(on[0]["x"], 4), round(on[0]["y"], 4))
            if key in used:
                out["failures"].append(
                    f"{head}: {what} and {used[key]} of the holding record are both at X{n4(x)} Y{n4(y)}, on ONE hole of "
                    f"program {prog} ({on[0]['file']}:{on[0]['line']}). One of the two is in the wrong place")
                return None
            used[key] = what
            return sorted(on, key=lambda r: r["line"])
        near = _near(holes, x, y, reach)
        if near:
            dd, k = near[0]
            out["failures"].append(
                f"{head}: {what} is at X{n4(x)} Y{n4(y)} in the holding record; program {prog} puts its hole at "
                f"X{n4(holes[k]['x'])} Y{n4(holes[k]['y'])} ({holes[k]['file']}:{holes[k]['line']}), {dd:.4f} {u} away. "
                f"One of the two is wrong")
            return None
        flat = [pl[k] for _, k in _near(pl, x, y, tol)]
        if flat:
            s = min(flat, key=lambda r: r["zfull"])
            out["failures"].append(
                f"{head}: program {prog} cuts NO HOLE for {what} at X{n4(x)} Y{n4(y)} (holding record): T{s['tool']} "
                f"goes down on that centre to Z{n4(s['z'])} ({s['file']}:{s['line']}), its full diameter to "
                f"Z{n4(s['zfull'])}, and the face the part lies on is Z{n4(top)}")
            return None
        if Pz[j, i] < top - thr:
            lab, _ = ndimage.label((Pz < top - thr) & was)
            iy, ix = np.nonzero(lab == lab[j, i])
            ex, ey = (int(ix.max()) - int(ix.min()) + 1) * res, (int(iy.max()) - int(iy.min()) + 1) * res
            if max(ex, ey) > reach + 2 * res:
                out["failures"].append(
                    f"{head}: {what} at X{n4(x)} Y{n4(y)} (holding record) stands in an opening program {prog} cuts "
                    f"{ex:.3f} x {ey:.3f} {u} wide (a relief, a pocket or a lower face), with no hole of the program on "
                    f"that centre: nothing in the plate holds it there")
                return None
            out["not_checked"].append(
                f"{head}: THE PLATE'S HOLE FOR {what} at X{n4(x)} Y{n4(y)} WAS NOT CHECKED: no tool of program {prog} "
                f"plunges or circles on that centre, so the place and size of the opening there are known to one cell "
                f"({res:g} {u}) only. Drill, ream or circle the hole on its centre")
            return []
        out["failures"].append(f"{head}: program {prog} cuts NO HOLE for {what} at X{n4(x)} Y{n4(y)} (holding record)")
        return None

    def stock_open(x, y, r, z_to):
        """True when the stock has no metal below z_to within r of (x, y)."""
        m = ((X - x) ** 2 + (Y - y) ** 2 <= max(r - res, 0.5 * res) ** 2)
        if not m.any():
            m = np.zeros(H.shape, bool)
            m[min(max(int((y - g.y0) / res), 0), g.ny - 1), min(max(int((x - g.x0) / res), 0), g.nx - 1)] = True
        return bool((U[m] >= z_to - thr).all()), float(U[m].min())

    pins, unjudged = [], 0
    for q in fx.get("pins") or []:
        try:
            pins.append(_pin(q, top))
        except (TypeError, ValueError, IndexError):
            out["not_checked"].append(f"{head}: a pin of the holding record does not read ({q!r}): NOT CHECKED")
    for x, y, dia, ptop, kind in pins:
        what = f"the D{dia:g} {kind + ' ' if kind else ''}pin"
        on = plate_hole(x, y, what, dia)
        unjudged += on == []
        tapped = [r for r in on or [] if TAP_RE.search(r["kind"])]
        if tapped:
            out["failures"].append(
                f"{head}: the plate's hole for {what} at X{n4(x)} Y{n4(y)} is threaded by T{tapped[0]['tool']} "
                f"({tapped[0]['kind']}, {tapped[0]['file']}:{tapped[0]['line']}): a tapped hole is a screw's, it locates "
                f"no pin. The record or the program is wrong")
        elif on:
            last = max(on, key=lambda r: (r["dia"], r["line"]))
            if abs(last["dia"] - dia) > PIN_FIT_INCH * f:
                out["failures"].append(
                    f"{head}: the plate's hole for {what} at X{n4(x)} Y{n4(y)} is finished by T{last['tool']} "
                    + (f"circling it to D{last['dia']:.4g}" if last["how"] == "circled" else f"D{last['dia']:g}")
                    + f" ({last['kind'] or 'tool'}, {last['file']}:{last['line']}): not the pin's size")
            else:
                deep = top - min(r["zfull"] for r in on if abs(r["dia"] - dia) <= PIN_FIT_INCH * f)
                if deep < PIN_BEARING_D * dia - thr:
                    short = deep < PIN_HELD_D * dia - thr
                    out["failures" if short else "warnings"].append(
                        f"{head}: the plate's hole for {what} at X{n4(x)} Y{n4(y)} holds the pin over {deep:.3f} {u} "
                        f"below the plate top (T{last['tool']}, {last['file']}:{last['line']}, full diameter to "
                        f"Z{n4(top - deep)}): under " + (f"its own diameter: TOO SHALLOW TO HOLD A PIN; the handbook asks "
                                                        if short else "")
                        + f"{PIN_BEARING_D:g} x its diameter = {PIN_BEARING_D * dia:.3f} (Machinery's Handbook p. 1903: a "
                          f"dowel bears on twice its diameter in each part)")
        # the part's own hole
        ne = _near(earlier, x, y, max(dia, 2 * res))
        opened, low = stock_open(x, y, dia / 2, ptop)
        if ne and ne[0][0] <= tol:
            big = max((earlier[k] for dd, k in ne if dd <= tol), key=lambda r: r["dia"])
            if big["dia"] < dia - POS_TOL_INCH * f and not opened:
                out["failures"].append(
                    f"{head}: {what} at X{n4(x)} Y{n4(y)} goes into a hole the part's program makes with T{big['tool']} "
                    f"D{big['dia']:g} ({big['setup']}, {big['file']}:{big['line']}): too small for the pin")
            elif big["dia"] > dia + PIN_LOOSE_INCH * f:
                out["warnings"].append(
                    f"{head}: {what} at X{n4(x)} Y{n4(y)} sits in a D{big['dia']:g} hole of the part "
                    f"({big['setup']}, {big['file']}:{big['line']}): {big['dia'] - dia:.4f} {u} over the pin does not locate")
        elif ne:
            dd, k = ne[0]
            e = earlier[k]
            out["failures"].append(
                f"{head}: {what} is at X{n4(x)} Y{n4(y)}; the part's hole for it is at X{n4(e['x'])} Y{n4(e['y'])} in "
                f"the coordinates of '{setup.name}' ({e['setup']}, {e['file']}:{e['line']}), {dd:.4f} {u} away. The part "
                f"does not go on the pin, or goes on out of place")
        elif not opened:
            out["failures"].append(
                f"{head}: {what} at X{n4(x)} Y{n4(y)} stands to Z{n4(ptop)}; the stock the earlier setups leave has "
                f"metal there down to Z{n4(low)}: NO HOLE FOR THE PIN in the part's programs")
        else:
            out["warnings"].append(f"{head}: the stock is open over {what} at X{n4(x)} Y{n4(y)}, but no hole is drilled "
                                   f"on that centre by the part's programs: its place is known to one cell ({res:g} {u}) only")
    out["pins_judged"] = bool(pins) and not unjudged
    screws = [q for q in fx.get("screws") or [] if isinstance(q, (list, tuple)) and len(q) >= 2]
    unjudged_s = 0
    for q in screws:
        x, y = float(q[0]), float(q[1])
        hd = float(q[2]) if len(q) > 2 else 4 * res
        on = plate_hole(x, y, "the screw", hd)
        unjudged_s += on == []
        thread, said = None, ""
        if on:
            taps = [r for r in on if TAP_RE.search(r["kind"])]
            if taps:
                thread = max(r["dia"] for r in taps)
                said = f"thread D{thread:g}"
            else:
                thread = max(r["dia"] for r in on)      # the hole a thread is cut in is smaller than the thread
                said = f"at least D{thread:g}, the hole program {prog} makes for it"
                out["not_checked"].append(
                    f"{head}: WHETHER THE SCREW HOLE at X{n4(x)} Y{n4(y)} HAS A THREAD WAS NOT CHECKED: no tap or thread "
                    f"mill of program {prog} goes into it (tools there: "
                    f"{', '.join(sorted({'T%d' % r['tool'] for r in on}))}), and the size of the screw is not known "
                    f"from it. Tap or thread-mill the hole in the plate's program")
        m = (X - x) ** 2 + (Y - y) ** 2 <= (0.75 * res) ** 2
        if m.any() and np.isfinite(U[m]).all():
            out["failures"].append(
                f"{head}: the screw at X{n4(x)} Y{n4(y)} has stock over its hole with NO HOLE through it (metal down to "
                f"Z{n4(float(U[m].min()))}): the part's programs drill nothing there")
        ne = _near(earlier, x, y, hd)
        if ne and thread is not None:
            dd, k = ne[0]
            e = max((earlier[kk] for d2, kk in ne if d2 <= dd + tol), key=lambda r: r["dia"])
            if dd + thread / 2 > e["dia"] / 2 + 1e-9:
                out["failures"].append(
                    f"{head}: the screw at X{n4(x)} Y{n4(y)} ({said}) does not go through the part's hole "
                    f"D{e['dia']:g} at X{n4(e['x'])} Y{n4(e['y'])} ({e['setup']}, {e['file']}:{e['line']}): the two "
                    f"centres are {dd:.4f} {u} apart")
    out["screws_judged"] = bool(screws) and not unjudged_s
    if not out["failures"]:
        out["sheet"].append(
            f"- {head}: program {prog} was compared with the holding record and with the stock that goes on it: "
            f"{len(pins)} pin(s) and {len(screws)} screw(s) on the centres of both programs, plate top Z{n4(level)}, "
            f"nothing of the stock in plate metal" + (f"; {len(out['warnings'])} thing(s) to look at in the report"
                                                       if out["warnings"] else "")
            + (f"; {len(out['not_checked'])} thing(s) of it NOT CHECKED (head of this sheet)" if out["not_checked"] else "")
            + f". Not judged: side clearance under {res:g} {u}, burrs and chips in the reliefs")
    return out


def report(job, rows: list) -> dict | None:
    rows = [r for r in rows if r]
    if not rows:
        return None
    rep = {"status": "pass", "failures": [], "warnings": [], "lines": [], "sheet": [], "not_checked": [], "plates": rows,
           "units": job.units}
    for r in rows:
        for k in ("failures", "warnings", "lines", "sheet", "not_checked"):
            rep[k] += r[k]
    rep["status"] = "fail" if rep["failures"] else "not_checked" if rep["not_checked"] else "pass"
    return rep


def markdown_lines(rep: dict | None) -> list[str]:
    if not rep:
        return []
    L = [f"## Fixture plate against its program, the holding record and the stock: {rep['status'].upper().replace('_', ' ')}"]
    L += [f"- FAIL: {x}" for x in rep["failures"]] + [f"- NOT CHECKED: {x}" for x in rep["not_checked"]]
    L += [f"- {x}" for x in rep["lines"]] + [f"- warning: {x}" for x in rep["warnings"]]
    return L + [""]
