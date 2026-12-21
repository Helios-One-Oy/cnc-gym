"""intended: cuts the programmer meant that the CAD model does not show.

A cut below the part surface (stock_sim gouge cell, voxel_sim gouge voxel) becomes an "intended, not in the
model" warning only when BOTH hold, otherwise it stays a gouge:

1. tool evidence: the tool that cut it is the kind of tool that makes that cut, and
2. geometry: the cut point lies inside a bounded envelope tied to a modelled feature.

Rules (limits in job units; defaults below, job.json "intended" may declare others up to HARD_MAX_INCH; a
declared value that is not a finite number >= 0 fails the job, and every limit loosened by job.json is shown
at the top of the report, by hole where it is declared by hole):

hole_chamfer is one number for every hole, or a map by hole or by thread:
  "hole_chamfer": {"default": 0.015, "H05": 0.03, "1/4-18 NPT": 0.025}
Hole names are the ids of `python -m checks.features part.step` (H01, H02 ...); a thread key applies to every
hole a tap or thread mill of this job cuts that thread in ("1/4-20", "M6x1", "1/4-18 NPT" or "1/4 NPT"). The
hole's own entry wins over its thread's, and that over "default". Every value is checked and capped like the
single number. A key that fits no hole and no thread of the job is not applied and is noted.

- edge_break: a chamfer mill / spot drill / countersink / center drill cut inside the wedge of a modelled
  sharp convex edge. With d1, d2 the depths below the two faces of the edge, the cut point must have
  d1 + d2 <= edge_break * sin(angle between the face normals), i.e. it lies inside a chamfer of leg
  `edge_break` on that edge. Deeper, wider or away from an edge = gouge.
- hole_chamfer: the same tools, tool axis along the hole, at the mouth of a modelled hole: in the ring from
  the modelled mouth radius out to r_ref + hole_chamfer, inside the cone that opens from that outer radius, no
  steeper than 40 deg half angle (so a 90 deg tool is bounded by its own cone). Inside the mouth radius the
  model shows air or a floor / step of the hole: a cut there is never a chamfer. r_ref is the modelled mouth
  radius, or the thread major radius when a tap or thread mill of this job cuts a thread in that hole (holes
  modelled at tap-drill size): the tool must feed at least half its major diameter into the hole (or right
  through a thinner part), and a thread mill must orbit so that its teeth reach at least half way from the
  modelled wall to the major radius. A tool dipped into the mouth is not a thread. The limit is measured
  from that reference, not from the modelled hole: 0.015 on a 1/4-18 NPT port drilled 7/16 allows a chamfer
  to D0.570 (pipe OD 0.540 + 2 x 0.015). Major diameter: from the tool's thread name; a pipe thread (tap or
  thread mill) takes the pipe OD of its size [threads.PIPE_OD_IN, ASME B1.20.1], and an NPT
  thread mill, whose name carries only the pitch ("18 TPI NPT"), takes the size of that pitch whose tap-drill
  band holds the modelled hole (18 TPI: D0.4375 is 1/4, D0.578 is 3/8). Any other thread mill without a
  thread name: modelled hole + 1.0825 P (the UN / M thread height, both sides).
- drill_point: the drill of the hole (0.9 to 1.0 x the modelled segment diameter), tool axis along the hole,
  below the modelled floor of a segment at least half its diameter deep (a shallower flat recess is not a
  drilled hole): inside min(drill, hole) radius, no deeper than the drill-point cone (118 deg or flatter) plus
  drill_point_margin. Only below a blind bottom (flat or cone), or below the step of a tap-drilled segment
  onto a smaller bore (never a plain counterbore seat), and only when the model shows at least
  max(drill_point_floor, 0.2 x drill diameter) of material left under the deepest allowed point (rays cast
  through the part mesh). A point that would break out or leave a thin skin is not waived.

- tap_drill_depth: the same drill, below the same kind of floor, in a hole a TAP of this job cuts (the first
  cylinder of the hole, of tap-drill size for that tap: major - 1.35 P to major - 0.3 P, pipe taps from
  major - 2.2 P). A blind thread needs the tap drill deeper than the tap: full thread + the tap's chamfer + chip
  room, and models are often drawn at a tap-drill depth that leaves no room for that. The
  full diameter may then go down to the deepest point the tap itself feeds to in that hole (from the NC) +
  TAP_CHIP_ROOM_PITCHES (2) pitches; below that the same point cone. What stops it is THE METAL UNDER THE
  HOLE, not the modelled floor: the point must leave max(drill_point_floor, 0.2 x drill diameter) to the far
  face or the next void (rays through the part mesh), and where the tap's full need would leave less, the
  room ends where exactly that much stays (`tap_room`): a drill that stops there is the tap drill, one that
  goes on is a gouge. A model whose hole is drawn to the depth of the thread callout (no drill depth of its
  own) therefore gets the room its tap needs when there is metal below, and none of it when there is not.
  The tap depth comes from the program under test, so it is credited no deeper than what a tap needs to cut
  full thread down to the modelled floor: TAP_PAST_FLOOR_PITCHES (6) below it = the longest chamfer of a plug
  tap, 5 pitches, + "about one pitch over the depth"; the full diameter is never more
  than TAP_ROOM_MAX_PITCHES (8) pitches below the modelled floor. A thread deeper than the modelled hole is
  a change to the part: model the hole at the depth it is drilled. No tap in the hole, a thread mill, a tap
  that only dips into the mouth, a deeper drill than tap tip + 2 P: no extra depth (drill_point alone
  applies). job.json "intended": {"tap_drill_room": false} switches it off.

A connected gouge region is waived only when every cell / voxel of it is waived, so a real gouge that touches
an edge break is not hidden. Nothing here reads drawings or answer keys: threads come from the taps in the NC.

Also here: `prepare_job`, which gives adjustable boring heads their dialled diameter (the modelled bore the
boring cycle runs in) when tools.json carries the unmodified crib row (diameter = minimum bore). The diameter
is taken from the model only when it is unambiguous: one bore size within the head's range along all boring
strokes of that bar. Anything else (two sizes, a stroke that runs on from one size into another, no modelled
bore on the axis) fails until tools.json states `set_diameter`.
"""
from __future__ import annotations

import math
import re

import numpy as np

from . import stock_sim
from .job import Job, unit_factor

try:
    from numba import njit
except ImportError:  # pragma: no cover
    def njit(*a, **k):
        if a and callable(a[0]):
            return a[0]
        return lambda f: f

RULES = {1: "edge_break", 2: "hole_chamfer", 3: "drill_point", 4: "tap_drill_depth", 5: "negative_stock", 6: "mark",
         7: "past_model"}
# past_model (rule 7): job.json "past_model" (checks.notcut.parse_past): a cut inside a declared box, no deeper in the
# part than the declared depth, which a toleranced drawing callout allows. Any tool; never outside the box or deeper.
# negative_stock: an operation that says in operations.json that it leaves NEGATIVE stock (stock_to_leave or
# axial_stock_to_leave below zero: a groove, slot or bore cut to the middle of a one-sided tolerance on a model
# drawn at the limit, shop practice tolerances "Programming to a tolerance band") may cut that much past the model.
# - Direction: the radial value covers a cut past a surface beside the tool (a wall), the axial value a cut past
#   a surface under or over it (a floor). A removed voxel is covered when the model surface passes within the
#   radial value across the tool axis and within the axial value along it (`within_declared`); walls are
#   resolved to the voxel size like every wall in the voxel check. The Z-map measures along the tool axis only,
#   so it takes the axial value alone, exactly.
# - Amount: the declared value + NEG_STOCK_SLACK_INCH, not + the gouge tolerance. Where an ARC move cut, the voxel
#   check adds the chord error of its own arcs (sim.arc_tolerance, `Intent.neg_arc`): it follows an arc in chords,
#   which on a wall that bulges toward the tool run that much deeper than the arc does. A true .004 round a boss
#   read .0047 and failed (a test part).
# - Grid: the voxel check sees a wall only at voxel centres, one cell apart, and its depths are +-res/2: it cannot
#   tell a cut at the declared figure from one a cell deeper, and whether a deeper cut fails depends on where the
#   grid falls. So a radial declaration is MEASURED, off the grid, on the tool's own edge
#   (voxel_sim._declared_walls): a point of that edge deeper in the part than the declared figure + the gouge
#   tolerance is a gouge; deeper than declared + the slack above is a warning with the figure. Where that measure
#   ran, the voxel centres judge direction and section only (their amount: declared + the gouge tolerance, the
#   measure's own limit). The axial figure stays exact on the Z-map. `Intent.neg_measure` holds what was
#   measured; `describe` says it.
# - Lines: the declared nc.first_line .. last_line must lie inside ONE operation of the NC as the NC itself
#   marks it (a comment line after a blank line, which must carry the operation's name; a program without such
#   comments: one tool change block). A range that is not that operation's own waives nothing and is said.
# A cut deeper than declared, in the other direction, by another operation, and a declaration above
# NEG_STOCK_MAX_INCH stay gouges.
NEG_STOCK_MAX_INCH = 0.005        # ASSUMED hard limit: the middle of a .010 band; more is a different model
NEG_STOCK_SLACK_INCH = 0.0005     # the facet error of the model mesh (sim mesh_tolerance default), nothing more


def _nc_name(text) -> str:
    return re.sub(r"[^A-Z0-9]", "", str(text or "").upper())


def _own_section(root, fname, first, last, name):
    """None when NC lines first..last of `fname` lie inside one operation of the program as the program marks
    it, and that operation is `name`; else the reason they do not."""
    from pathlib import Path
    from .segments import segment_nc
    path = Path(root) / fname
    try:
        text = path.read_text(errors="replace").splitlines()
        segs = segment_nc(path)
    except OSError:
        return f"{fname} cannot be read"
    if not segs:
        return f"{fname} has no operation comment and no tool change to tell its operations apart"
    named = any(re.fullmatch(r"\([^)]*\)", text[s["first_line"] - 1].strip()) for s in segs)
    hit = [s for s in segs if s["first_line"] <= first and last <= s["last_line"]]
    if last < first or not hit:
        return (f"lines {first}-{last} of {fname} are not inside one operation of the program (its operations "
                f"start at lines {', '.join(str(s['first_line']) for s in segs[:12])})")
    a, b = _nc_name(hit[0]["name"]), _nc_name(name)
    if named and not (a and b and (a == b or a.startswith(b) or b.startswith(a))):
        return (f"lines {first}-{last} of {fname} are the operation the program calls ({hit[0]['name']}), not "
                f"this one")
    return None


def negative_stock_ops(job: Job):
    """([{id, name, setup, file, first, last, allow, radial, axial, radial_allow, axial_allow}], notes) from
    JOB/operations.json: the operations that declare negative stock to leave, with the over-cut they may make
    across (radial_allow) and along (axial_allow) the tool axis in job units. An operation whose declared NC
    lines are not its own section of the program is left out, with a note."""
    import json
    from pathlib import Path
    try:
        J = json.loads((Path(job.root) / "operations.json").read_text())
    except (OSError, ValueError):
        return [], []
    f = unit_factor("mm" if str(J.get("units", job.units)).lower().startswith("m") else "inch", job.units)
    cap = NEG_STOCK_MAX_INCH * unit_factor("inch", job.units)
    out, notes = [], []
    for o in J.get("operations") or []:
        nc = o.get("nc") or {}
        vals = [o.get(k) for k in ("stock_to_leave", "axial_stock_to_leave")]
        vals = [float(v) * f if isinstance(v, (int, float)) and not isinstance(v, bool) else 0.0 for v in vals]
        allow = max(-vals[0], -vals[1], 0.0)
        if allow <= 0 or not nc.get("file") or nc.get("first_line") is None:
            continue
        who = f"{o.get('id') or ''} {o.get('name') or ''}".strip()
        if allow > cap + 1e-9:
            notes.append(f"{who} declares {-allow:g} {job.units} stock to leave: more than the {cap:g} this check "
                         f"accepts as a declared cut past the model. A gouge by it is reported as a gouge (model "
                         f"the part at the size cut; soft jaws: a wall with more clearance than that belongs in "
                         f"the jaw model, soft_jaws \"relief\": [{{\"walls\": [x0, x1, y0, y1, z0, z1], \"clear\": "
                         f"C}}] in the part job, then the job again)")
            continue
        fname = Path(nc["file"]).name
        first, last = int(nc["first_line"]), int(nc.get("last_line") or nc["first_line"])
        why = _own_section(job.root, fname, first, last, o.get("name"))
        if why:
            notes.append(f"{who} declares {-allow:g} {job.units} stock to leave, but {why}: its negative stock "
                         f"waives nothing. A gouge by it is reported as a gouge (operations.json nc lines must be "
                         f"the operation's own section of the posted program)")
            continue
        out.append({"id": o.get("id"), "name": o.get("name"), "setup": o.get("setup"), "file": fname,
                    "first": first, "last": last, "allow": allow, "radial": vals[0], "axial": vals[1],
                    "radial_allow": max(-vals[0], 0.0), "axial_allow": max(-vals[1], 0.0)})
    return out, notes


# mark (rule 6): a mark the drawing asks for and the model does not carry (a part number, a line of text traced
# with an engraver). To the checks it is a cut below the part surface. job.json "marks" declares it:
#   "marks": [{"setup": "OP2 back", "op": "Mark", "depth": 0.008, "box": [0.5, 0.7, 1.5, 0.8],
#              "what": "part number, drawing note 4"}]
# - Section: `op` is the name of ONE operation of that setup's program as the program marks it (a comment line after
#   a blank line). Only cuts by lines of that operation are judged as the mark.
# - Place: `box` = [x0, y0, x1, y1], the rectangle the tool centre stays in while it traces the mark, in the work
#   coordinates of that setup (the numbers of the program). A cut by the operation farther outside it than half
#   the tool's own trace stays a gouge. Without a box the declaration waives nothing and FAILS.
# - A line, not an area: the operation's feed moves in the box, each as wide as the tool cuts at the declared depth
#   (mark_trace_width), may nowhere cover the face wider than MARK_TRACE_WIDE of those traces. Passes laid side by
#   side lower the face: that is a cut the model must show, whatever the operation is called, and it FAILS.
# - Tool: an engraver, chamfer mill, spot drill or center drill (a cone), or a ball. A flat or bull-nose end mill
#   cutting below the surface is a pocket, not a mark, and stays a gouge.
# - Depth: up to the declared depth + NEG_STOCK_SLACK_INCH below the modelled face, along the tool axis. Deeper
#   stays a gouge. The declared depth itself is judged against MARK_DEPTH ({"min", "max", "source"}:
#   the depth of a readable mark with its source): over its max the declaration waives nothing and FAILS; under its
#   min is a warning. With no MARK_DEPTH (None: no source could be opened) the depth is NOT CHECKED against a
#   readable depth, said as such, and the mark is accepted up to ENGRAVE_DEPTH_MAX (the deepest cut
#   the engraving chart gives a chip load for).
# - A declaration that does not read, names no operation of the program, or names one cut by another kind of tool
#   FAILS the job: a waiver that waives nothing must not look like one that does.
# Never covered: a mark that cuts through a wall or an edge (those cells are judged by the other rules or stay a
# gouge with the rest of their connected region).


def _mark_tool(tool, drill_model="cone") -> bool:
    return tool is not None and (tool_role(tool, drill_model) == "chamfer" or str(tool.kind or "") == "ball")


MARK_TRACE_WIDE = 2.0   # a mark's lines cover the face nowhere wider than this many of the tool's own traces
#                         [judgment: geometry, not a shop number. Two strokes of width w that meet at any angle hold
#                         a circle of at most 2 w / (1 + sin(half the angle)) < 2 w where they join; passes laid
#                         side by side closer than the trace hold one as wide as the whole patch]


def mark_trace_width(tool, depth: float) -> float:
    """How wide a mark tool cuts at the face when its tip is `depth` below it: the chord of a ball, the cone of an
    engraver, chamfer mill or spot drill from its tip flat; never more than the tool."""
    D = float(tool.diameter)
    d = max(float(depth), 0.0)
    if str(tool.kind or "") == "ball":
        return D if d >= D / 2.0 else 2.0 * math.sqrt(d * (D - d))
    half = math.radians(min(max(float(tool.point_angle or 90.0), 20.0), 170.0) / 2.0)
    return min(D, float(tool.tip_diameter or 0.0) + 2.0 * d * math.tan(half))


def mark_trace(moves, box, width: float, arc_tol: float) -> dict:
    """The feed moves of a mark's operation as lines on the face. {"length": the XY length traced inside `box`,
    "outside": the XY length traced outside it, "widest": the diameter of the largest circle the traces, each
    `width` wide, cover whole (one line: `width`; two that cross: under 2 x; passes side by side: the patch)}.
    Rasterised on cells of width / 8 (coarser for a path so long that the raster would pass 16 million cells: the
    widest is then over-read by up to two cells, said by "cell")."""
    from scipy import ndimage
    from .gcode import arc_points
    x0, y0, x1, y1 = box
    segs = []
    for m in moves:
        pts = np.asarray([m.start] + list(arc_points(m, arc_tol)) if m.kind == "arc" else [m.start, m.end], float)[:, :2]
        if len(pts) >= 2 and np.isfinite(pts).all():
            segs.append(pts)
    inside = outside = 0.0
    P = []
    for pts in segs:
        for a, b in zip(pts[:-1], pts[1:]):
            L = float(np.hypot(*(b - a)))
            if L < 1e-9:
                continue
            n = max(2, int(math.ceil(L / (width / 16.0))) + 1)
            q = a + (b - a) * np.linspace(0.0, 1.0, n)[:, None]
            inb = (q[:, 0] >= x0 - 1e-9) & (q[:, 0] <= x1 + 1e-9) & (q[:, 1] >= y0 - 1e-9) & (q[:, 1] <= y1 + 1e-9)
            inside += L * float(inb.mean())
            outside += L * float(1.0 - inb.mean())
            if inb.any():
                P.append(q[inb])
    out = {"length": inside, "outside": outside, "widest": 0.0, "cell": 0.0}
    if not P:
        return out
    P = np.vstack(P)
    lo, hi = P.min(axis=0) - width, P.max(axis=0) + width
    cell = width / 8.0
    while ((hi - lo) / cell + 1).prod() > 16e6:
        cell *= 1.5
    path = np.zeros(tuple(np.ceil((hi - lo) / cell).astype(int) + 1), bool)
    ij = np.floor((P - lo) / cell).astype(int)
    path[ij[:, 0], ij[:, 1]] = True
    covered = ndimage.distance_transform_edt(~path) * cell <= width / 2.0
    out["widest"] = float(ndimage.distance_transform_edt(covered).max() * cell * 2.0)
    out["cell"] = cell
    return out


ENGRAVE_DEPTH_MAX_INCH = 0.020


def mark_depth_limits(units: str):
    """(min, max, source, sourced) in job units: MARK_DEPTH when it is there, else (0,
    ENGRAVE_DEPTH_MAX, words, False)."""
    f = unit_factor("inch", units)
    cap = ENGRAVE_DEPTH_MAX_INCH
    return 0.0, cap * f, "ENGRAVE_DEPTH_MAX: the deepest engraving cut the checker accepts as a mark", False


def mark_ops(job: Job):
    """(marks, report) from job.json "marks". marks: [{index, setup, op, what, depth, allow, file, first, last,
    tools}] for the declarations that stand; report: {"status", "failures", "warnings", "lines", "sheet",
    "not_checked", "declared"} (None when the job declares none)."""
    import json
    from pathlib import Path
    from .segments import segment_nc
    try:
        raw = json.loads((Path(job.root) / "job.json").read_text()).get("marks")
    except (OSError, ValueError):
        raw = None
    if raw is None:
        return [], None
    u = job.units
    rep = {"status": "pass", "failures": [], "warnings": [], "lines": [], "sheet": [], "not_checked": [], "declared": 0}
    if not isinstance(raw, list):
        rep["failures"].append('job.json marks does not read: a list of {"setup", "op", "depth", "what"} is expected')
        rep["status"] = "fail"
        return [], rep
    lo, hi, src, sourced = mark_depth_limits(u)
    slack = NEG_STOCK_SLACK_INCH * unit_factor("inch", u)
    out = []
    rep["declared"] = len(raw)
    for i, e in enumerate(raw):
        who = f"job.json marks[{i}]"
        if not isinstance(e, dict) or not all(isinstance(e.get(k), str) and e.get(k).strip() for k in ("setup", "op", "what")) \
                or isinstance(e.get("depth"), bool) or not isinstance(e.get("depth"), (int, float)) or not e["depth"] > 0:
            rep["failures"].append(f'{who} does not read: it needs "setup" (a setup of the job), "op" (the operation as '
                                   f'the program names it), "depth" (more than 0, {u}), "box" ([x0, y0, x1, y1]: where '
                                   f'the tool centre traces it, in that setup\'s work coordinates) and "what" (what the '
                                   f'mark is and which drawing note asks for it). It waives nothing')
            continue
        who += f" ({e['what'].strip()})"
        depth = float(e["depth"])
        box = e.get("box")
        if not (isinstance(box, (list, tuple)) and len(box) == 4
                and all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in box)
                and box[2] >= box[0] and box[3] >= box[1]):
            rep["failures"].append(
                f'{who}: no place is declared for it ("box" = {box!r}). A mark is accepted in one place only: "box": '
                f'[x0, y0, x1, y1], the rectangle the tool centre stays in while it traces the mark, in the work '
                f'coordinates of setup {e["setup"]!r} ({u}; x0 <= x1, y0 <= y1). It waives nothing: without it every cut '
                f'of the operation below the part surface would pass as the mark')
            continue
        box = [float(v) for v in box]
        st = next((x for x in job.setups if x.name == e["setup"]), None)
        if st is None:
            rep["failures"].append(f"{who}: no setup is called {e['setup']!r} (setups: "
                                   f"{', '.join(x.name for x in job.setups)}). It waives nothing")
            continue
        hits, names = [], []
        for f in st.nc_files:
            try:
                segs = segment_nc(f)
            except OSError:
                segs = []
            names += [x["name"] for x in segs]
            want = _nc_name(e["op"])
            hits += [x for x in segs if want and _nc_name(x["name"]) == want]
        if len(hits) != 1:
            rep["failures"].append(
                f"{who}: " + (f"{len(hits)} operations" if hits else "no operation") + f" of '{st.name}' "
                f"{'are' if hits else 'is'} called {e['op']!r} in the program (its operations: "
                f"{', '.join(names[:14])}{', ...' if len(names) > 14 else ''}). A mark is one operation with a name "
                f"of its own. It waives nothing")
            continue
        seg = hits[0]
        cuts = [m for m in setup_moves(job, st) if Path(m.file).name == seg["file"]
                and seg["first_line"] <= m.line <= seg["last_line"] and m.kind in ("feed", "arc") and m.tool]
        tools = sorted({m.tool for m in cuts})
        wrong = [t for t in tools if not _mark_tool(job.tools.get(t), job.drill_model)]
        where = f"{seg['file']}:{seg['first_line']}-{seg['last_line']}"
        if not tools or wrong:
            rep["failures"].append(
                f"{who}: operation {e['op']!r} ({where}) " + ("has no cutting move" if not tools else
                "is cut by " + ", ".join(f"T{t} ({getattr(job.tools.get(t), 'kind', 'not in the tool table')})" for t in wrong))
                + ". A mark is traced with an engraver, a chamfer mill, a spot or center drill, or a ball end mill: "
                  "a cut by another tool below the part surface is judged as a gouge. It waives nothing")
            continue
        if depth > hi + 1e-9:
            rep["failures"].append(
                f"{who}: declared {depth:g} {u} deep, more than {hi:g}, the deepest a mark is accepted ({src}). It "
                f"waives nothing: a cut that deep is a feature, and belongs in the model")
            continue
        # a line, not an area: the traces of the operation in the box, each as wide as its tool cuts at the depth
        # accepted, against the widest patch they cover whole
        width = max(mark_trace_width(job.tools[t], depth + slack) for t in tools)
        tr = mark_trace(cuts, box, width, float(job.sim.get("arc_tolerance") or 0.001 * unit_factor("inch", u)))
        place = f"X{box[0]:g} to {box[2]:g}, Y{box[1]:g} to {box[3]:g} of {st.name}"
        if tr["length"] <= 0:
            rep["failures"].append(
                f"{who}: operation {e['op']!r} ({where}) traces nothing inside its box ({place}): its feed moves run "
                f"over {tr['outside']:.3f} {u} outside it. The box is where the tool centre traces the mark, in the "
                f"work coordinates of the program. It waives nothing")
            continue
        if tr["widest"] > MARK_TRACE_WIDE * width + 2.0 * tr["cell"]:
            rep["failures"].append(
                f"{who}: operation {e['op']!r} ({where}) covers the face {tr['widest']:.3f} {u} wide in its box, "
                f"{tr['widest'] / width:.1f} x the {width:.3f} its tool cuts at {depth + slack:g} deep (a mark's lines "
                f"stay under {MARK_TRACE_WIDE:g} x, where two strokes meet). Passes side by side lower the face: that is "
                f"a cut the model must show, not a mark. It waives nothing")
            continue
        if sourced and depth < lo - 1e-9:
            rep["warnings"].append(f"{who}: declared {depth:g} {u} deep, under {lo:g}, the least for a readable mark "
                                   f"({src}): check on the first part that it reads after the finish")
        if not sourced:
            rep["not_checked"].append(
                f"{who}: WHETHER A MARK {depth:g} {u} DEEP IS READABLE WAS NOT CHECKED: the checks hold no sourced depth "
                f"for a readable mark (the cutting data MARK_DEPTH is not set). It was accepted as a mark because it is "
                f"no deeper than {hi:g} ({src}). Give the depth the drawing note or the finish asks for on the sheet")
        tl = ", ".join(f"T{t}" for t in tools)
        rep["lines"].append(f"mark '{e['what'].strip()}': operation {e['op']!r} of {st.name} ({where}), {tl}, declared "
                            f"{depth:g} {u} deep in {place}: {tr['length']:.3f} {u} of line traced there, "
                            f"{width:.3f} wide at the most. A cut by it up to {depth + slack:g} below the modelled "
                            f"face in that box is the mark; deeper, or outside the box, is a gouge")
        out.append({"index": i, "setup": st.name, "op": seg["name"], "what": e["what"].strip(), "depth": depth,
                    "allow": depth + slack, "file": seg["file"], "first": seg["first_line"], "last": seg["last_line"],
                    "tools": tools, "box": box, "pad": width / 2.0 + slack, "length": tr["length"],
                    "matrix": np.asarray(st.matrix, float)})
    rep["status"] = "fail" if rep["failures"] else "not_checked" if rep["not_checked"] else "pass"
    return out, rep


def within_declared(dist, pts, axis, radial, axial, slack):
    """True per cut point when the model surface passes through the cylinder about the point with radius
    `radial` across the tool axis and half height `axial` along it: the material a tool cutting that much past
    the model, in those directions, can take. `dist` is the unsigned distance to the model. The cylinder is
    probed on a grid finer than `slack` (first its axis and its disc, then the rest), so a surface inside the
    cylinder is always found and nothing farther than `slack` outside it is."""
    pts = np.asarray(pts, float).reshape(-1, 3)
    ok = np.zeros(len(pts), bool)
    if not len(pts) or (radial <= 0 and axial <= 0):
        return ok
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    u = np.cross(a, [1.0, 0.0, 0.0] if abs(a[0]) < 0.9 else [0.0, 1.0, 0.0])
    u /= np.linalg.norm(u)
    v = np.cross(a, u)
    step = 0.8 * slack
    zs = np.linspace(-axial, axial, 2 * int(math.ceil(axial / step)) + 1) if axial > 0 else np.zeros(1)
    n = int(math.ceil(radial / step)) if radial > 0 else 0
    g = np.arange(-n, n + 1) * (radial / n if n else 0.0)
    gx, gy = np.meshgrid(g, g)
    keep = gx ** 2 + gy ** 2 <= radial ** 2 * (1 + 1e-9)
    disc = gx[keep][:, None] * u + gy[keep][:, None] * v if n else np.zeros((1, 3))
    seg = zs[:, None] * a

    def probe(idx, off):
        for i in range(0, len(idx), max(1, 2_000_000 // len(off))):
            j = idx[i:i + max(1, 2_000_000 // len(off))]
            d = dist((pts[j][:, None, :] + off[None, :, :]).reshape(-1, 3)).reshape(len(j), len(off))
            ok[j] |= d.min(axis=1) <= slack

    probe(np.arange(len(pts)), seg)
    if n:
        probe(np.nonzero(~ok)[0], disc)
        if axial > 0:
            probe(np.nonzero(~ok)[0], (disc[:, None, :] + seg[None, :, :]).reshape(-1, 3))
    return ok


CHAMFER_KINDS = ("chamfer", "chamfer_mill", "countersink", "counter_sink", "spot", "spot_drill", "center",
                 "center_drill")
BORING_KINDS = ("boring", "boring_bar")

DEFAULTS_INCH = {
    "edge_break": 0.015,          # largest chamfer leg on a modelled sharp edge
    "hole_chamfer": 0.015,        # largest radial chamfer beyond the hole (or thread major) radius at a mouth
    "drill_point_margin": 0.005,  # full-diameter overshoot below the modelled floor
    "drill_point_floor": 0.04,    # material that must remain under the drill point (also >= 0.2 x drill D)
}
# job.json cannot exceed these. The agent-programmed jobs checked so far declare at most edge_break 0.015,
# hole_chamfer 0.025 (beyond the NPT major diameter) and drill_point_margin 0.020, and all pass at those values.
HARD_MAX_INCH = {"edge_break": 0.03, "hole_chamfer": 0.03, "drill_point_margin": 0.02}
HARD_MIN_INCH = {"drill_point_floor": 0.02}
LOOSER_IS = {"edge_break": 1, "hole_chamfer": 1, "drill_point_margin": 1, "drill_point_floor": -1}
MIN_CHAMFER_HALF_DEG = 40.0       # hole-chamfer envelope is never steeper than this half angle
MIN_DRILL_HALF_DEG = 59.0         # drill-point envelope is never more pointed than 118 deg
DRILL_FIT_INCH = 0.004            # a drill may be this much over the modelled segment diameter
DRILL_MATCH = 0.9                 # ... and at least this fraction of it: only the hole's own drill leaves its point
DRILL_MIN_ASPECT = 0.5            # a segment shallower than this x its diameter is a flat recess, not a drilled hole
THREAD_MIN_DEPTH = 0.5            # x major diameter a tap / thread mill must feed into the hole to count as a thread
THREAD_MILL_REACH = 0.5           # thread-mill teeth must reach this fraction of the way from the wall to the major
AXIS_COS = 0.9995                 # tool axis parallel to the hole axis
CONE_SHORT_INCH = 0.002           # a drill that leaves a modelled bottom cone less short than this is not listed
CONE_ANGLE_DEG = 1.0              # ... nor one whose point angle is this close to the modelled cone's
# Blind threads:
TAP_CHIP_ROOM_PITCHES = 2.0       # full-diameter tap-drill depth allowed below the deepest point the tap feeds to
TAP_CHAMFER_MAX_PITCHES = 5.0     # the longest chamfer of a plug tap; a taper tap is no blind-hole tap
TAP_MARGIN_PITCHES = 1.0          # the thread's margin: "about one pitch over the depth"
# The tap tip is credited at most this far below the MODELLED floor: what a tap needs to cut full thread down to
# that floor, when the model draws the hole to the depth of the thread callout. What stops the drill inside that
# is the metal under the hole (tap_room), not the modelled floor.
TAP_PAST_FLOOR_PITCHES = TAP_CHAMFER_MAX_PITCHES + TAP_MARGIN_PITCHES
TAP_ROOM_MAX_PITCHES = TAP_PAST_FLOOR_PITCHES + TAP_CHIP_ROOM_PITCHES   # so the full diameter at most 8 P below it
TAP_DRILL_BAND_PITCHES = (0.3, 1.35, 2.2)   # tap-drill size: major - 1.35 P .. major - 0.3 P (pipe taps: - 2.2 P)
BOOL_KEYS = ("drill_point", "tap_drill_room")
_HOLE_CACHE: dict = {}


# ------------------------------------------------------------------------------------------------ helpers
def chamfer_key(text) -> str:
    """Normal form of a hole_chamfer map key: 'h5' -> 'H05', '1/4-20 UNC' -> '1/4-20', '1/4 npt' -> '1/4NPT'."""
    t = re.sub(r"\s+", "", str(text)).upper()
    m = re.fullmatch(r"H0*(\d+)", t)
    if m:
        return f"H{int(m.group(1)):02d}"
    return re.sub(r"(UNC|UNF|UNEF|UNS|UN)$", "", t)


def thread_keys(name: str) -> set:
    """The map keys a thread name answers to: '1/4-18 NPT' -> {'1/4-18NPT', '1/4NPT'}, 'M6x1' -> {'M6X1', 'M6'}."""
    k = chamfer_key(name)
    out = {k}
    m = re.fullmatch(r"(.+?)-[\d.]+(NPTF?)", k)
    if m:
        out |= {m.group(1) + m.group(2), m.group(1) + "NPT", k.replace("NPTF", "NPT")}
    m = re.fullmatch(r"(M[\d.]+)X[\d.]+", k)
    if m:
        out.add(m.group(1))
    return out


def _config(job: Job):
    """(cfg, src, notes, errors): the limits in job units, where each came from, notes for the report and
    errors that fail the job. A declared value must be a finite number >= 0 (`drill_point` a boolean); 0 or
    false switches edge_break / hole_chamfer off and makes drill_point_margin strict, but drill_point_floor
    cannot be switched off. An invalid value keeps the default and is an error, so a typo or a NaN can never
    loosen a rule. Values past the hard limits are clamped and noted. hole_chamfer may be a map (module
    docstring): cfg["hole_chamfer"] is then its "default" entry and cfg["hole_chamfer_by"] holds
    {normal key: (value, key as written)}; each entry is checked and capped the same way."""
    f = unit_factor("inch", job.units)
    u = job.units
    cfg = {k: v * f for k, v in DEFAULTS_INCH.items()}
    default = dict(cfg)
    for k in BOOL_KEYS:
        cfg[k] = True
    src = {k: "default" for k in cfg}
    notes, errors = [], []
    by = {}

    def value(k, v, label):
        """The declared limit `v` for rule k in job units, checked and capped; None (and an error) when invalid."""
        hi, lo = HARD_MAX_INCH.get(k), HARD_MIN_INCH.get(k)
        if v is False or v is None:
            x = 0.0
        elif isinstance(v, (bool, str)):
            x = math.nan                                  # true / "0.02": not a number
        else:
            try:
                x = float(v)
            except (TypeError, ValueError):
                x = math.nan
        if not math.isfinite(x) or x < 0 or (lo is not None and x <= 0):
            errors.append(f"job.json intended.{label} = {v!r} is not a valid limit (a finite number "
                          f"{'above 0' if lo is not None else '>= 0'} in {u}): the default {default[k]:g} {u} is "
                          f"used and the job fails until it is fixed")
            return None
        if hi is not None and x > hi * f:
            notes.append(f"job.json intended.{label} = {x:g} is above the hard limit {hi * f:g} {u}: "
                         f"{hi * f:g} used")
            x = hi * f
        if lo is not None and x < lo * f:
            notes.append(f"job.json intended.{label} = {x:g} is below the hard minimum {lo * f:g} {u}: "
                         f"{lo * f:g} used")
            x = lo * f
        return x

    for k, v in (job.intended or {}).items():
        if k not in cfg:
            notes.append(f"job.json intended.{k}: unknown key, ignored")
            continue
        if k in BOOL_KEYS:
            if isinstance(v, bool):
                cfg[k], src[k] = v, "job.json"
            else:
                errors.append(f"job.json intended.{k} = {v!r} is not true or false: the rule stays on and "
                              f"the job fails until it is fixed")
            continue
        if k == "hole_chamfer" and isinstance(v, dict):
            for name, vv in v.items():
                x = value(k, vv, f"hole_chamfer[{name!r}]")
                if x is None:
                    continue
                if chamfer_key(name) == "DEFAULT":
                    cfg[k], src[k] = x, "job.json"
                else:
                    by[chamfer_key(name)] = (x, str(name))
            continue
        x = value(k, v, k)
        if x is not None:
            cfg[k], src[k] = x, "job.json"
    for k, sign in LOOSER_IS.items():
        if sign * (cfg[k] - default[k]) > 1e-9 * max(default[k], 1.0):
            word = "RAISED" if sign > 0 else "LOWERED"
            notes.append(f"limit {word} by job.json: intended.{k} = {cfg[k]:g} {u} (default {default[k]:g})")
    for key, (x, name) in by.items():
        if x - default["hole_chamfer"] > 1e-9:
            notes.append(f"limit RAISED by job.json: intended.hole_chamfer[{name!r}] = {x:g} {u} "
                         f"(default {default['hole_chamfer']:g})")
    cfg["hole_chamfer_by"] = by
    return cfg, src, notes, errors


def declared_limits(job: Job) -> dict:
    """The intended-cut limits of a job for the head of the report: value, default, hard limit and source per
    limit, with `loosened` listing the ones job.json made more permissive than the default and
    `loosened_detail` one sentence for each: the limit, the hole or thread it is declared for, from what to
    what and by how much. With one hole_chamfer for every hole, the holes whose waived chamfer is larger than
    the default are named (known once the simulation has run: job._intent)."""
    cfg, src, notes, errors = _config(job)
    f = unit_factor("inch", job.units)
    u = job.units
    it = job.__dict__.get("_intent")
    rows, loosened, detail = [], [], []
    for k, d in DEFAULTS_INCH.items():
        hard = HARD_MAX_INCH.get(k, HARD_MIN_INCH.get(k))
        sign = LOOSER_IS[k]
        state = "default"
        if src[k] == "job.json":
            delta = sign * (cfg[k] - d * f)
            tiny = 1e-9 * max(d * f, 1.0)
            state = "off" if cfg[k] == 0 and k in ("edge_break", "hole_chamfer") else \
                "loosened" if delta > tiny else "tightened" if delta < -tiny else "declared = default"
        if state == "loosened":
            loosened.append(k)
            line = f"{k} {d * f:g} -> {cfg[k]:g} {u} ({cfg[k] - d * f:+.4g})"
            if k == "hole_chamfer":
                over = it.chamfers_over(d * f, own=False) if it is not None else []
                line += " on every hole" + (" without its own entry" if cfg["hole_chamfer_by"] else "")
                line += ("; cut past the default: " + ", ".join(over)) if over else \
                    "; no hole is cut past the default" if it is not None else ""
            detail.append(line)
        rows.append({"limit": k, "value": round(cfg[k], 6), "default": round(d * f, 6),
                     "hard_limit": round(hard * f, 6), "hard_limit_is": "max" if k in HARD_MAX_INCH else "min",
                     "source": src[k], "state": state})
        if k != "hole_chamfer":
            continue
        for key, (x, name) in cfg["hole_chamfer_by"].items():
            delta = x - d * f
            st = "off" if x == 0 else "loosened" if delta > 1e-9 else "tightened" if delta < -1e-9 else \
                "declared = default"
            where = it.chamfer_key_holes(key) if it is not None else []
            label = f"hole_chamfer {name}"
            if st == "loosened":
                loosened.append(label)
                detail.append(f"{label}" + (f" ({'; '.join(where)})" if where else "")
                              + f" {d * f:g} -> {x:g} {u} ({delta:+.4g})")
            rows.append({"limit": label, "value": round(x, 6), "default": round(d * f, 6),
                         "hard_limit": round(hard * f, 6), "hard_limit_is": "max", "source": "job.json",
                         "state": st, "key": key, "holes": where})
    for k in BOOL_KEYS:
        rows.append({"limit": k, "value": cfg[k], "default": True, "hard_limit": None,
                     "hard_limit_is": None, "source": src[k],
                     "state": "default" if src[k] == "default" else "declared = default" if cfg[k] else "off"})
    if it is not None:
        notes = notes + [n for n in it.key_notes if n not in notes]
    return {"units": job.units, "rows": rows, "loosened": loosened, "loosened_detail": detail, "notes": notes,
            "errors": errors, "programmer_note": str(getattr(job, "intended_note", "") or "")}


def tool_role(tool, drill_model="cone"):
    """'chamfer' (edge breaks, hole chamfers), 'edge' (edge breaks only: corner-rounding and back-chamfer
    cutters), 'drill' (drill points) or None: what a tool may be waived for.
    A round of radius r lies inside the chamfer wedge of leg r, so a corner-rounding cutter that rounds a modelled
    sharp edge is waived by the edge-break rule up to `edge_break`; a larger round has to be in the model."""
    if tool is None:
        return None
    if tool.undercut_form == "dovetail" and re.search(r"back[- ]?chamfer", tool.name or "", re.I):
        return "edge"
    if tool.sim_mode != "normal":
        return None
    k = tool.kind
    if tool.profile(drill_model)[0] == 5:
        return "edge"
    if k in CHAMFER_KINDS and tool.profile(drill_model)[0] == 3:
        return "chamfer"
    if k == "drill" and tool.profile(drill_model)[0] == 3:
        return "drill"
    return None


def _npt_size(name, pitch_in, hole_d_in):
    """NPT size ('1/4-18 NPT') cut by a thread mill named only by its pitch ('18 TPI NPT ... for 1/4, 3/8 NPT'):
    the size of that pitch whose tap-drill band (TAP_DRILL_BAND_PITCHES, pipe: pipe OD - 2.2 P to - 0.3 P) holds
    the modelled hole. None: not an NPT / NPTF tool, no pitch, or no size of that pitch fits the hole."""
    from . import threads as HT
    if not pitch_in or "NPT" not in str(name or "").upper():
        return None
    lo_k, _, pipe_k = TAP_DRILL_BAND_PITCHES
    fits = []
    for size, od in HT.PIPE_OD_IN.items():
        tpi = (HT.NPT_BASIC.get(size) or {}).get("tpi")
        if not tpi or abs(1.0 / tpi - pitch_in) > 0.02 * pitch_in:
            continue
        if od - pipe_k * pitch_in - 0.003 <= hole_d_in <= od - lo_k * pitch_in + 0.003:
            drill = (HT.PIPE_TAP_DRILLS.get(size) or (None, od))[1]
            fits.append((abs(hole_d_in - drill), size))
    return min(fits)[1] if fits else None


def model_holes(job: Job):
    """(holes in job units, note). Holes come from the STEP B-rep (checks.features.find_holes)."""
    p = job.part_path
    if p is None:
        return [], "no part model"
    if p.suffix.lower() not in (".step", ".stp"):
        return [], "hole rules need a STEP model (mesh part: only edge breaks are recognised)"
    key = (str(p), p.stat().st_mtime_ns)
    if key not in _HOLE_CACHE:
        try:
            from . import holes as features
            holes, _ = features.find_holes(features.Part(p))
            _HOLE_CACHE[key] = (holes, "")
        except Exception as exc:  # the checker must not die on an odd B-rep
            _HOLE_CACHE[key] = ([], f"hole recognition failed ({type(exc).__name__}: {exc}): hole rules off")
    holes, note = _HOLE_CACHE[key]
    f = unit_factor(job.part_units, job.units)
    out = []
    for h in holes:
        st = []
        for s in h["stack"]:
            if s["type"] == "cyl":
                st.append({"type": "cyl", "r": s["d"] * f / 2, "from": s["from"] * f, "to": s["to"] * f})
            else:
                st.append({"type": "cone", "r_near": s["d_near"] * f / 2, "r_far": s["d_far"] * f / 2,
                           "from": s["from"] * f, "to": s["to"] * f})
        out.append({"entry": np.asarray(h["entry_point"], float) * f, "exit": np.asarray(h["exit_point"], float) * f,
                    "out": np.asarray(h["entry_dir"], float), "kind": h["kind"], "exits_into": h.get("exits_into"),
                    "stack": st})
    return out, note


def setup_moves(job: Job, setup):
    """Parsed moves of one setup (cached on the job object)."""
    cache = job.__dict__.setdefault("_moves_cache", {})
    if setup.name not in cache:
        from .gcode import Interpreter
        lo, hi = job.stock_box_wcs(setup)
        home_z = float(hi[2] + job.machine["home_z_above_stock"])
        moves = []
        for f in setup.nc_files:
            moves.extend(Interpreter(job.units, home_z).run_file(f).program().moves)
        cache[setup.name] = moves
    return cache[setup.name]


def _to_part(setup, pts):
    R, t = setup.matrix[:3, :3], setup.matrix[:3, 3]
    return (np.asarray(pts, float) - t) @ R


def _axial_feeds(job: Job, pred):
    """Feed moves straight down the tool axis by tools matching pred: rows (tool, top (3,), tip (3,), axis (3,),
    file, line), points and axis in the part frame (axis = tip -> spindle)."""
    out = []
    for s in job.setups:
        axis = s.matrix[2, :3].copy()
        for m in setup_moves(job, s):
            tl = job.tools.get(m.tool)
            if tl is None or m.kind != "feed" or not pred(tl):
                continue
            a, b = m.start, m.end
            if any(math.isnan(v) for v in a + b):
                continue
            if abs(a[0] - b[0]) > 1e-9 or abs(a[1] - b[1]) > 1e-9 or b[2] >= a[2] - 1e-9:
                continue
            pa, pb = _to_part(s, [a, b])
            out.append((m.tool, pa, pb, axis, m.file, m.line))
    return out


def _holes_on_axis(holes, top, tip, axis, lat_tol):
    """[(hole index, s_top, s_tip)] for every hole whose axis the axial move top -> tip runs on and whose depth
    range the stroke enters. s is the depth along the hole from its entry (negative = outside, above it)."""
    out = []
    for i, h in enumerate(holes):
        if abs(float(np.dot(axis, h["out"]))) < AXIS_COS:
            continue
        v = tip - h["entry"]
        s = -float(np.dot(v, h["out"]))
        if float(np.linalg.norm(v + s * h["out"])) > lat_tol:
            continue
        depth = max(x["to"] for x in h["stack"])
        s_top = -float(np.dot(top - h["entry"], h["out"]))
        if max(s, s_top) < -1e-9 or min(s, s_top) > depth + 1e-9:
            continue                                   # the stroke never enters this hole
        out.append((i, s_top, s))
    return out


# ------------------------------------------------------------------------------------------- boring bars
def prepare_job(job: Job) -> None:
    """Checks the declared limits (an invalid one is an error) and sets up adjustable boring heads.

    Boring heads listed as the unmodified crib row (diameter = minimum bore, no set diameter): the operator
    dials them to the bore, so they are simulated at the modelled bore their boring cycle runs in. That is only
    done when the model leaves no choice: every boring stroke of the bar runs through exactly one bore size
    within the head's range (wider sections below the first, smallest bore the stroke enters are air: a ring
    groove in the bore). Two sizes (two bores, or one stroke that runs on from a counterbore into a smaller
    bore: is that an overshoot into the shoulder, or the bore below being cut?), no modelled bore on the axis,
    or a bore outside the range are errors: tools.json must state `set_diameter`, and the bar is then simulated
    at that size, so a shoulder it runs into shows as a gouge. Notes go to job.notes ({severity, message})."""
    if job.prepared:
        return
    job.prepared = True
    for e in _config(job)[3]:
        job.notes.append({"severity": "error", "message": e})
    for n, t in sorted(job.tools.items()):
        # a tool row that cannot be the cutter the checks sweep (corner-rounding cutter with no radius)
        if getattr(t, "geometry_error", ""):
            job.notes.append({"severity": "error", "message":
                              f"T{n} {t.crib_code or t.name or t.type}: {t.geometry_error}. Fix the row "
                              f"(tools.json / the crib) before this job can pass"})
    bars = {n: t for n, t in job.tools.items() if t.kind in BORING_KINDS and t.max_bore > 0}
    if not bars:
        return
    u = job.units
    eps = 0.0005 * unit_factor("inch", u)
    feeds = _axial_feeds(job, lambda t: t.kind in BORING_KINDS and t.max_bore > 0)
    holes, note = model_holes(job) if feeds else ([], "")
    for n, t in sorted(bars.items()):
        mine = [f for f in feeds if f[0] == n]
        if not mine:
            continue
        if t.set_diameter > 0:
            d = t.set_diameter
            if d < t.min_bore - eps or d > t.max_bore + eps:
                job.notes.append({"severity": "error", "message":
                                  f"boring bar T{n}: set diameter {d:.4f} {u} ({t.set_from}) is outside its bore "
                                  f"range {t.min_bore:g}-{t.max_bore:g}"})
            else:
                job.notes.append({"severity": "info", "message":
                                  f"boring bar T{n}: simulated at its set diameter {d:.4f} {u} ({t.set_from}); crib "
                                  f"range {t.min_bore:g}-{t.max_bore:g}, reach {t.axial_reach:g}, bar body needs a "
                                  f"{2 * t.bar_body_radius:g} pre-bore"})
            continue
        found, nowhere = {}, []          # bore diameter -> (file, line, how the stroke meets it)
        for _, top, tip, axis, file, line in mine:
            hits = _holes_on_axis(holes, top, tip, axis, lat_tol=2 * eps + 0.002 * unit_factor("inch", u))
            segs = []                    # (distance from the start of the stroke, bore diameter)
            for i, s_top, s_tip in hits:
                lo, hi = min(s_top, s_tip), max(s_top, s_tip)
                for seg in holes[i]["stack"]:
                    # every cylinder the insert travels in for more than 0.005 in (10 eps)
                    a, b = max(lo, seg["from"]), min(hi, seg["to"])
                    if seg["type"] == "cyl" and b - a > 10 * eps:
                        segs.append((min(abs(a - s_top), abs(b - s_top)), round(2 * seg["r"], 5)))
            if not segs:
                nowhere.append((file, line))
                continue
            # The first bore the stroke enters is also the smallest on its way: that is the bore being bored, and
            # the wider sections further down (a ring groove in the bore, a relief) are air at that setting.
            # A stroke that runs on from a wider bore into a smaller one stays ambiguous (overshoot into the
            # shoulder, or the bore below being cut?) and needs set_diameter.
            sizes = {d for _, d in segs}
            if min(segs)[1] == min(sizes):
                sizes = {min(sizes)}
            for d in sizes:
                found.setdefault(d, (file, line))
        state = "; state set_diameter in tools.json (the job fails until then)"
        if nowhere:
            file, line = nowhere[0]
            job.notes.append({"severity": "error", "message":
                              f"boring bar T{n}: no modelled bore on the axis of its boring stroke at {file}:{line}"
                              + (f" ({note})" if note else "") + f": the dialled diameter cannot be taken from "
                              f"the model, simulated at its minimum bore {t.diameter:g} {u}" + state})
            continue
        ok = sorted(d for d in found if t.min_bore - eps <= d <= t.max_bore + eps)
        if not ok:
            d = min(found)
            file, line = found[d]
            job.notes.append({"severity": "error", "message":
                              f"boring bar T{n} (bore range {t.min_bore:g}-{t.max_bore:g} {u}) cannot be set to "
                              f"the modelled bore {d:.4f} at {file}:{line}"})
            continue
        if len(ok) > 1:
            where = ", ".join(f"D{d:.4f} at {found[d][0]}:{found[d][1]}" for d in ok)
            job.notes.append({"severity": "error", "message":
                              f"boring bar T{n} runs in modelled bores of {len(ok)} sizes within its range "
                              f"({where}): one setting cannot cut them all, and a stroke that runs from one size "
                              f"into the next hits the shoulder if the bar is set to the larger one. The dialled "
                              f"diameter is not taken from the model" + state})
            continue
        d = ok[0]
        file, line = found[d]
        if not t.min_bore:
            t.min_bore = t.diameter
        t.diameter = d
        t.set_diameter = d
        t.set_from = f"modelled bore at {file}:{line}"
        job.notes.append({"severity": "info", "message":
                          f"boring bar T{n}: simulated at the modelled bore {d:.4f} {u} ({file}:{line}); crib "
                          f"range {t.min_bore:g}-{t.max_bore:g}, reach {t.axial_reach:g}, bar body needs a "
                          f"{2 * t.bar_body_radius:g} pre-bore"})


# ------------------------------------------------------------------------------------------- edge wedge
@njit(cache=True)
def _edge_wedge(pts, E0, T, L, N1, N2, S, limit, slack, o, cell, dims, starts, items, out):
    """out[q] = index of a sharp edge whose chamfer wedge (leg `limit`) contains point q, else -1."""
    nxc, nyc, nzc = dims[0], dims[1], dims[2]
    for q in range(pts.shape[0]):
        px, py, pz = pts[q, 0], pts[q, 1], pts[q, 2]
        a = int(math.floor((px - o[0]) / cell))
        b = int(math.floor((py - o[1]) / cell))
        c = int(math.floor((pz - o[2]) / cell))
        if a < 0 or b < 0 or c < 0 or a >= nxc or b >= nyc or c >= nzc:
            continue
        f = (a * nyc + b) * nzc + c
        for r in range(starts[f], starts[f + 1]):
            m = items[r]
            vx, vy, vz = px - E0[m, 0], py - E0[m, 1], pz - E0[m, 2]
            t = vx * T[m, 0] + vy * T[m, 1] + vz * T[m, 2]
            if t < -limit or t > L[m] + limit:
                continue
            d1 = -(vx * N1[m, 0] + vy * N1[m, 1] + vz * N1[m, 2])
            if d1 < -slack:
                continue
            d2 = -(vx * N2[m, 0] + vy * N2[m, 1] + vz * N2[m, 2])
            if d2 < -slack:
                continue
            if d1 + d2 <= limit * S[m] + slack:
                out[q] = m
                break


@njit(cache=True)
def _ray_hits(orig, d, tris, out, cap):
    """Distances t > 0 where the ray orig + t d crosses the mesh (Moller-Trumbore), unsorted. Returns the count."""
    n = 0
    for m in range(tris.shape[0]):
        ax, ay, az = tris[m, 0, 0], tris[m, 0, 1], tris[m, 0, 2]
        e1x, e1y, e1z = tris[m, 1, 0] - ax, tris[m, 1, 1] - ay, tris[m, 1, 2] - az
        e2x, e2y, e2z = tris[m, 2, 0] - ax, tris[m, 2, 1] - ay, tris[m, 2, 2] - az
        px = d[1] * e2z - d[2] * e2y
        py = d[2] * e2x - d[0] * e2z
        pz = d[0] * e2y - d[1] * e2x
        det = e1x * px + e1y * py + e1z * pz
        if abs(det) < 1e-18:
            continue
        inv = 1.0 / det
        tx, ty, tz = orig[0] - ax, orig[1] - ay, orig[2] - az
        u = (tx * px + ty * py + tz * pz) * inv
        if u < 0.0 or u > 1.0:
            continue
        qx = ty * e1z - tz * e1y
        qy = tz * e1x - tx * e1z
        qz = tx * e1y - ty * e1x
        v = (d[0] * qx + d[1] * qy + d[2] * qz) * inv
        if v < 0.0 or u + v > 1.0:
            continue
        t = (e2x * qx + e2y * qy + e2z * qz) * inv
        if t > 0.0:
            if n < cap:
                out[n] = t
            n += 1
    return n


# ------------------------------------------------------------------------------------------------ Intent
class Intent:
    """The modelled features of one job that can justify a cut the model does not show. Build with for_job()."""

    def __init__(self, job: Job):
        from . import voxel_sim
        self.job = job
        self.u = job.units
        self.f_in = unit_factor("inch", job.units)
        self.cfg, self.src, self.notes, self.errors = _config(job)
        self.neg_ops, neg_notes = negative_stock_ops(job)
        self.notes = list(self.notes) + neg_notes
        self.slack = float(job.tol["gouge"])
        self.neg_slack = NEG_STOCK_SLACK_INCH * self.f_in
        # the chord error of the simulated arcs, never more than brings the slack up to the gouge tolerance
        self.neg_arc = max(min(float(job.sim["arc_tolerance"]), float(job.tol["gouge"]) - self.neg_slack), 0.0)
        self.neg_measure = {}    # neg_ops index -> what voxel_sim._declared_walls measured on the tool's edge (text)
        self.marks, self.marks_rep = mark_ops(job)       # job.json "marks": declared marks the model does not carry
        self.tris = stock_sim.part_triangles(job)
        # job.json "past_model": boxes a cut may go past the model in, up to their depth; a box over
        # notcut.BOX_SHARE_MAX of the part's bounding box is refused (past_refused) and waives nothing
        from . import notcut as _notcut
        self.past, self.past_refused = [], {}
        P = list(getattr(job, "past_model", None) or [])
        if P and self.tris is not None:
            pts = np.asarray(self.tris, float).reshape(-1, 3)
            pvol = float(np.prod(pts.max(axis=0) - pts.min(axis=0)))
            for k, e in enumerate(P):
                share = float(np.prod(e["max"] - e["min"])) / pvol if pvol > 0 else 1.0
                if share > _notcut.BOX_SHARE_MAX + 1e-9:
                    self.past_refused[k] = (f"the box is REFUSED: it is {100 * share:.3g}% of the part's bounding box in "
                                            f"volume (at most {100 * _notcut.BOX_SHARE_MAX:g}%). It waives nothing")
        self.past_ok = [k for k in range(len(P)) if k not in self.past_refused] if self.tris is not None else []
        self.past = P
        self.mouths, self.floors = [], []
        self.tap_reach = {}      # hole index -> (deepest tap feed depth from the entry, pitch, label)
        self.thread_name = {}    # hole index -> thread name of the tap / thread mill that cuts it
        self.by = self.cfg.get("hole_chamfer_by") or {}
        self.key_used = {}       # hole_chamfer map key -> hole ids it was applied to
        self.key_notes = []
        self.holes = []
        self._remaining = {}
        self.n_edges = 0
        if self.tris is None:
            return
        tris = np.ascontiguousarray(self.tris, dtype=np.float64)
        # ---- sharp convex edges with the outward normals of their two faces
        if self.cfg["edge_break"] > 0:
            size = max(float(np.ptp(tris.reshape(-1, 3), axis=0).max()), 1e-9)
            edges, _, n1, n2 = voxel_sim.sharp_convex_edges(
                tris, voxel_sim.VOXEL_DEFAULTS_INCH["sharp_edge_deg"], weld=1e-7 * max(size, 1.0),
                return_normals=True)
            if len(edges):
                lim = self.cfg["edge_break"]
                e0 = edges[:, 0]
                tv = edges[:, 1] - e0
                ln = np.linalg.norm(tv, axis=1)
                ok = ln > 1e-12
                e0, tv, ln, n1, n2, edges = e0[ok], tv[ok], ln[ok], n1[ok], n2[ok], edges[ok]
                self.E0 = np.ascontiguousarray(e0)
                self.T = np.ascontiguousarray(tv / ln[:, None])
                self.L = np.ascontiguousarray(ln)
                self.N1, self.N2 = np.ascontiguousarray(n1), np.ascontiguousarray(n2)
                self.S = np.ascontiguousarray(np.linalg.norm(np.cross(n1, n2), axis=1))
                pad = 1.5 * (lim + self.slack)
                lo = edges.min(axis=1) - pad
                hi = edges.max(axis=1) + pad
                self.cell = max(4 * lim, size / 96.0)
                self.o = lo.min(axis=0) - self.cell
                self.dims = (np.ceil((hi.max(axis=0) - self.o) / self.cell).astype(np.int64) + 2)
                z3, z1, dummy = np.zeros((len(lo), 3)), np.zeros(len(lo)), np.zeros(1, np.int64)
                counts = voxel_sim._bucket(lo, hi, z3, z1, False, self.o, self.cell, self.dims, True, dummy, dummy)
                self.starts = np.zeros(len(counts) + 1, np.int64)
                np.cumsum(counts, out=self.starts[1:])
                self.items = np.zeros(int(self.starts[-1]), np.int64)
                voxel_sim._bucket(lo, hi, z3, z1, False, self.o, self.cell, self.dims, False, self.starts, self.items)
                self.n_edges = len(e0)
        # ---- hole mouths and floors, thread evidence from the NC
        self.holes, note = model_holes(job)
        if note:
            self.notes.append(note)
        if self.holes and (self.cfg["hole_chamfer"] > 0 or self.cfg["drill_point"] or self.by):
            self._hole_features()
        for key, (x, name) in self.by.items():
            if key not in self.key_used:
                self.key_notes.append(
                    f"job.json intended.hole_chamfer[{name!r}] fits no hole (H01 to H{len(self.holes):02d}: "
                    f"python -m checks.features part.step) and no thread a tap or thread mill of this job cuts: "
                    f"not applied")
        self.notes += self.key_notes

    def chamfer_limit(self, i: int):
        """(limit, key as written or None) for the mouths of hole i: the hole's own entry, else its thread's,
        else the default."""
        hid = f"H{i + 1:02d}"
        keys = [hid] + sorted(thread_keys(self.thread_name[i])) if i in self.thread_name else [hid]
        for k in keys:
            if k in self.by:
                self.key_used.setdefault(k, [])
                if hid not in self.key_used[k]:
                    self.key_used[k].append(hid)
                return self.by[k][0], self.by[k][1]
        return self.cfg["hole_chamfer"], None

    def chamfer_key_holes(self, key: str) -> list:
        """The holes a hole_chamfer map key is applied to, as the report names them."""
        out = []
        for hid in self.key_used.get(key, []):
            m = next((m for m in self.mouths if m["hole"] == hid), None)
            out.append(m["name"] if m else hid)
        return out

    def chamfers_over(self, default: float, own: bool = True) -> list:
        """Mouths whose waived chamfer reaches past `default` beyond its reference radius, as
        'H05 by about 0.008' (to one cell of the simulation). own=False: only mouths on the default limit."""
        out = []
        for m in self.mouths:
            over = m.get("reach", 0.0) - default
            if over > self.slack and (own or m["key"] is None):
                out.append(f"{m['hole']}{' far mouth' if m['far'] else ''} by about {over:.3f}")
        return out

    def negative_stock(self, files, lines):
        """(radial allow, axial allow, op index) per cut point from the NC file name and line that cut it: the
        over-cut its operation declares across and along the tool axis (0, 0, -1 when it declares none)."""
        files, lines = np.asarray(files), np.asarray(lines, np.int64)
        rad, axl, idx = np.zeros(len(lines)), np.zeros(len(lines)), np.full(len(lines), -1, np.int32)
        for k, o in enumerate(self.neg_ops):
            m = (files == o["file"]) & (lines >= o["first"]) & (lines <= o["last"]) & (idx < 0)
            rad[m], axl[m], idx[m] = o["radial_allow"], o["axial_allow"], k
        return rad, axl, idx

    def mark_at(self, files, lines, tools, pts):
        """(depth allowed below the modelled face, mark index, inside its box) per cut point `pts` (part frame) from
        the NC file name and line that cut it and its tool: a declared mark's own operation, cut by a tool a mark
        is traced with (0, -1, False otherwise). Inside: within the declared box of the mark's setup, grown by half
        the tool's trace; a cut of the operation outside it is never the mark."""
        files, lines, tools = np.asarray(files), np.asarray(lines, np.int64), np.asarray(tools, np.int64)
        pts = np.asarray(pts, float).reshape(-1, 3)
        dep, idx, inb = np.zeros(len(lines)), np.full(len(lines), -1, np.int32), np.zeros(len(lines), bool)
        for k, o in enumerate(self.marks):
            m = (files == o["file"]) & (lines >= o["first"]) & (lines <= o["last"]) & np.isin(tools, o["tools"]) & (idx < 0)
            dep[m], idx[m] = o["allow"], k
            inb[m] = self.mark_inside(k, pts[m])
        return dep, idx, inb

    def past_at(self, pts):
        """(depth allowed past the model, past_model index) per part-frame point: the deepest accepted box that holds
        it (0, -1 outside every box)."""
        pts = np.asarray(pts, float).reshape(-1, 3)
        dep, idx = np.zeros(len(pts)), np.full(len(pts), -1, np.int32)
        for k in self.past_ok:
            e = self.past[k]
            m = ((pts >= e["min"]) & (pts <= e["max"])).all(axis=1) & (e["depth"] > dep)
            dep[m], idx[m] = e["depth"], k
        return dep, idx

    def mark_inside(self, k: int, pts) -> np.ndarray:
        """Whether part-frame points lie in the box of declared mark k (work coordinates of its setup), grown by
        half the trace of its tool."""
        o = self.marks[k]
        M = o["matrix"]
        w = np.asarray(pts, float).reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]
        x0, y0, x1, y1 = o["box"]
        p = o["pad"]
        return (w[:, 0] >= x0 - p) & (w[:, 0] <= x1 + p) & (w[:, 1] >= y0 - p) & (w[:, 1] <= y1 + p)

    def feature_hole(self, rule: int, feat: int):
        """Hole id (H05) of a waived region's feature; None for edge breaks."""
        if rule == 2 and 0 <= feat < len(self.mouths):
            return self.mouths[feat]["hole"]
        if rule == 7 and 0 <= feat < len(self.past):
            return f"past_model[{feat}]"
        if rule in (3, 4) and 0 <= feat < len(self.floors):
            return f"H{self.floors[feat]['hole'] + 1:02d}"
        return None

    # ---- features
    def _thread_evidence(self):
        """{hole index: (major radius, label, s_min, s_max)} for holes a tap / thread mill of this job cuts a
        thread in. s_min..s_max is the stretch of the hole axis (depth from the entry) the thread tool travelled:
        a mouth gets the thread's major diameter only when the tool passed through that mouth.

        A thread is cut only when the tool's feed moves go at least THREAD_MIN_DEPTH x the major diameter into
        the hole from the mouth the spindle is on (or right through a thinner part). Taps run on the axis; a
        thread mill counts only with the moves on which its teeth reach THREAD_MILL_REACH of the way from the
        modelled wall to the major radius (a plunge on the axis or an orbit in air cuts no thread). A tool
        dipped into the mouth, and a tap in a coaxial hole on the opposite face, are not evidence."""
        from . import threads as HT
        ev, span, cut = {}, {}, {}
        f = self.f_in
        tol = 0.003 * f
        for k, s in enumerate(self.job.setups):
            axis = s.matrix[2, :3]
            for m in setup_moves(self.job, s):
                tl = self.job.tools.get(m.tool)
                if tl is None or tl.sim_mode != "thread":
                    continue
                if any(math.isnan(v) for v in m.start + m.end):
                    continue
                top, tip = _to_part(s, [m.start, m.end])
                for i, h in enumerate(self.holes):
                    c = float(np.dot(axis, h["out"]))
                    if abs(c) < AXIS_COS:
                        continue
                    st0 = h["stack"][0]
                    r0 = st0["r"] if st0["type"] == "cyl" else st0["r_far"]
                    v = tip - h["entry"]
                    sdep = -float(np.dot(v, h["out"]))
                    lat = float(np.linalg.norm(v + sdep * h["out"]))
                    is_tap = tl.kind != "thread_mill"
                    if lat > (tol if is_tap else r0):
                        continue
                    v0 = top - h["entry"]
                    s0 = -float(np.dot(v0, h["out"]))
                    lat0 = float(np.linalg.norm(v0 + s0 * h["out"]))
                    if lat0 > (tol if is_tap else r0):
                        continue
                    lo, hi = min(s0, sdep), max(s0, sdep)
                    a, b = span.get(i, (math.inf, -math.inf))
                    span[i] = (min(a, lo), max(b, hi))
                    if m.kind == "rapid":
                        continue
                    key = (i, k, m.tool)
                    if key not in cut:
                        th = HT.parse_thread(tl.name or "")
                        major, label = None, ""
                        if th is not None:
                            mj = th.get("major_in") or HT.PIPE_OD_IN.get(th.get("name"))
                            if mj:
                                major, label = mj * f, th["name"]
                        if major is None and is_tap:
                            major, label = tl.diameter, f"tap D{tl.diameter:g}"
                        pipe = bool(th is not None and th.get("kind") == "npt")
                        if major is None:
                            pt = tl.thread_pitch()
                            size = _npt_size(tl.name, pt / f if pt else None, 2 * r0 / f)
                            if size:
                                # an NPT thread mill is named by its pitch only: the size comes from the hole
                                major, label, pipe = HT.PIPE_OD_IN[size] * f, size, True
                            elif pt:
                                major, label = 2 * r0 + 1.0825 * pt, f"thread mill pitch {pt:g}"
                        if major is None or not (2 * r0 - tol <= major <= 3.2 * r0):
                            major = None                 # not a tap-drill size hole for that thread
                        cut[key] = {"major": major, "label": label, "lo": math.inf, "hi": -math.inf,
                                    "sgn": 1 if c > 0 else -1, "at": (m.file, m.line), "r0": r0,
                                    "tap": is_tap, "pitch": tl.thread_pitch(), "pipe": pipe}
                    ck = cut[key]
                    if ck["major"] is None:
                        continue
                    if not is_tap:
                        # thread mill: only moves inside the hole on which the teeth cut well into the wall
                        reach = max(lat, lat0) + tl.radius
                        if lo < 0 or reach < r0 + THREAD_MILL_REACH * (ck["major"] / 2 - r0) - 1e-9:
                            continue
                    ck["lo"], ck["hi"] = min(ck["lo"], lo), max(ck["hi"], hi)
        for (i, k, tool), ck in cut.items():                 # in program order
            if i in ev or ck["major"] is None or ck["hi"] < ck["lo"]:
                continue
            h = self.holes[i]
            depth = max(x["to"] for x in h["stack"])
            through = h["kind"] == "through"
            if ck["sgn"] > 0:                                # spindle on the entry side
                into = min(ck["hi"], depth)
            elif through:                                    # tool came in through the far mouth
                into = depth - max(ck["lo"], 0.0)
            else:
                continue                                     # blind hole reached from below: another hole
            if into < THREAD_MIN_DEPTH * ck["major"] - 1e-9 and not (through and into >= depth - tol):
                continue                                     # a dip into the mouth is not a thread
            ev[i] = (ck["major"] / 2, f"{ck['label']} (T{tool} {ck['at'][0]}:{ck['at'][1]})")
            self.thread_name[i] = ck["label"]
            # tap-drill room: only a tap fed in from the entry side, in a hole of tap-drill size for its thread
            pt = ck["pitch"]
            if ck["tap"] and ck["sgn"] > 0 and pt and pt > 0:
                lo_k, hi_k, pipe_k = TAP_DRILL_BAND_PITCHES
                under = ck["major"] - 2 * ck["r0"]
                if lo_k * pt - tol <= under <= (pipe_k if ck["pipe"] else hi_k) * pt + tol:
                    self.tap_reach[i] = (float(ck["hi"]), float(pt), f"{ck['label']} T{tool}")
        return {i: v + span.get(i, (math.inf, -math.inf)) for i, v in ev.items()}

    def _hole_features(self):
        ev = self._thread_evidence()
        u = self.u
        for i, h in enumerate(self.holes):
            st = h["stack"]
            first, lastel = st[0], st[-1]
            r0 = first["r"] if first["type"] == "cyl" else first["r_near"]
            where = "[" + ", ".join(f"{v:.4f}" for v in h["entry"]) + "]"
            thr = ev.get(i)
            tol = 0.003 * self.f_in
            depth = max(x["to"] for x in st)
            t_in = thr if thr and thr[2] <= tol else None            # the thread tool came through the entry
            hid = f"H{i + 1:02d}"
            lim, key = self.chamfer_limit(i)
            if lim > 0:
                def allowed(r_ref, r_hole, lim=lim, key=key):
                    what = "thread major" if r_ref > r_hole + 1e-12 else "modelled hole"
                    return (f"; chamfer allowed to D{2 * (r_ref + lim):.4f} {u} = D{2 * r_ref:.4f} ({what}) + "
                            f"2 x {lim:g}" + (f" (job.json hole_chamfer {key})" if key else ""))
                r_ref = max(r0, t_in[0]) if t_in else r0
                self.mouths.append({
                    "P": h["entry"], "out": h["out"], "r": r0, "r_allow": r_ref + lim, "r_ref": r_ref,
                    "lim": lim, "key": key, "hole": hid, "far": False,
                    "name": f"{hid} D{2 * r0:.4f}" + (f" {self.thread_name[i]}" if t_in and i in self.thread_name else "")
                            + f" at {where}",
                    "desc": f"mouth of the D{2 * r0:.4f} hole {hid} at {where}"
                            + (f", tapped {t_in[1]}: major D{2 * t_in[0]:.4f}" if t_in else "")
                            + allowed(r_ref, r0)})
                if h["kind"] == "through":
                    r1 = lastel["r"] if lastel["type"] == "cyl" else lastel["r_far"]
                    w2 = "[" + ", ".join(f"{v:.4f}" for v in h["exit"]) + "]"
                    # the thread runs out of the far mouth only when the tool went through it, in a bore of
                    # tap-drill size for that thread
                    t_out = thr if thr and thr[3] >= depth - tol and 2 * r1 - tol <= 2 * thr[0] <= 3.2 * r1 else None
                    r_ref = max(r1, t_out[0]) if t_out else r1
                    self.mouths.append({
                        "P": h["exit"], "out": -h["out"], "r": r1, "r_allow": r_ref + lim, "r_ref": r_ref,
                        "lim": lim, "key": key, "hole": hid, "far": True,
                        "name": f"{hid} D{2 * r1:.4f} far mouth at {w2}",
                        "desc": f"far mouth of the D{2 * r1:.4f} hole {hid} at {w2}"
                                + (f", tapped through {t_out[1]}: major D{2 * t_out[0]:.4f}" if t_out else "")
                                + allowed(r_ref, r1)})
            if not self.cfg["drill_point"]:
                continue
            for k, seg in enumerate(st):
                if seg["type"] != "cyl":
                    continue
                nxt = st[k + 1] if k + 1 < len(st) else None
                state, why, r_in = None, "", 0.0
                if nxt is None:
                    if h["kind"] == "blind":
                        state = "blind"
                    else:
                        why = "the hole is through there (no floor)"
                elif nxt["type"] == "cone" and nxt["r_far"] < nxt["r_near"] and k + 2 >= len(st) \
                        and h["kind"] == "blind":
                    state = "blind"
                elif nxt["type"] == "cyl" and nxt["r"] < seg["r"]:
                    tapped = t_in is not None and all(x["type"] == "cone" for x in st[:k])
                    if tapped:
                        state, r_in = "tap-drill step", nxt["r"]
                    else:
                        why = (f"the D{2 * seg['r']:.4f} segment ends on a step to D{2 * nxt['r']:.4f} and no tap "
                               f"of this job cuts it: a counterbore seat gets no drill-point allowance")
                else:
                    why = "the segment does not end on a floor"
                # the tap-drilled segment of a tapped hole (first cylinder, thread tool through the entry)
                tap = self.tap_reach.get(i) if (state and t_in is not None
                                                and all(x["type"] == "cone" for x in st[:k])) else None
                self.floors.append({
                    "F": h["entry"] - h["out"] * seg["to"], "out": h["out"], "r": seg["r"], "r_in": r_in,
                    "len": seg["to"] - seg["from"], "state": state, "why": why, "hole": i,
                    "depth": seg["to"], "tap": tap,
                    "cone": ((nxt["to"], nxt["r_near"], nxt["r_far"]) if nxt is not None and nxt["type"] == "cone"
                             and state == "blind" and nxt["to"] > nxt["from"] else None),
                    "desc": f"floor of the D{2 * seg['r']:.4f} x {seg['to']:.4f} deep hole at {where}"
                            + (f" ({state})" if state else "")})

    def tap_margin(self, fl) -> float:
        """Full-diameter depth the TAP asks for below floor fl: down to the deepest point the tap feeds to
        (credited at most TAP_PAST_FLOOR_PITCHES below the modelled floor) + TAP_CHIP_ROOM_PITCHES pitches, so at
        most TAP_ROOM_MAX_PITCHES pitches below the modelled floor. 0 when the rule is off, the hole has no tap,
        or the tap needs no more room. What the drill is allowed is `tap_room`: this, held to the metal."""
        tap = fl.get("tap")
        if not tap or not self.cfg.get("tap_drill_room", True) or not self.cfg["drill_point"]:
            return 0.0
        s_tap, pitch, _ = tap
        return max(min(s_tap + TAP_CHIP_ROOM_PITCHES * pitch, fl["depth"] + TAP_ROOM_MAX_PITCHES * pitch)
                   - fl["depth"], 0.0)

    def tap_room(self, fl_i: int, tl=None) -> tuple[float, dict | None]:
        """(room, held): the tap-drill room of floor fl_i for drill tl = what the tap asks for (tap_margin), held
        to what the metal under the hole allows. Where the point at the tap's full need would leave less than
        max(drill_point_floor, 0.2 x D) to the far face or the next void, the room ends where exactly that much
        stays. held is None when the tap's need fits, else {"want", "need", "left"} (left: what the full need
        would leave; <= 0 is a breakout); room 0.0 when the metal leaves nothing of it."""
        fl = self.floors[fl_i]
        tm = self.tap_margin(fl)
        if tm <= 0 or tl is None or fl["state"] is None:
            return tm, None
        r_env = min(tl.radius, fl["r"])
        cot = 1.0 / math.tan(self._half(tl, MIN_DRILL_HALF_DEG))
        need = max(self.cfg["drill_point_floor"], 0.2 * tl.diameter)
        left = self.remaining_under(fl_i, r_env, cot, tm)
        if left >= need:
            return tm, None
        held = {"want": tm, "need": need, "left": left}
        room = tm - (need - left) - 2e-6 * max(self.f_in, 1.0)
        if room <= self.cfg["drill_point_margin"] + 1e-9 or self.remaining_under(fl_i, r_env, cot, room) < need:
            return 0.0, held
        return room, held

    def cones_short(self) -> list[dict]:
        """Blind holes whose bottom is modelled as a cone, drilled with a drill of another point angle that leaves
        that cone short. A flatter drill (135 deg in a hole modelled with a 118 deg cone) that takes the full
        diameter to its modelled depth stops short of the cone's tip; sent to the tip it would take the full
        diameter deeper than the model (a gouge, and the drill_point rule's business). The metal left is a thin
        shell that the leftover comparison mostly does not show, so it is listed here with the figures (depths
        along the hole from its entry) for the report and the sheet. Nothing is failed or waived by this."""
        if not self.floors or self.tris is None:
            return []
        thr, dm = CONE_SHORT_INCH * self.f_in, self.job.drill_model
        lat = 0.003 * self.f_in
        best = {}                                   # (floor, tool) -> the deepest stroke
        cones = [(k, fl) for k, fl in enumerate(self.floors) if fl.get("cone")]
        if not cones:
            return []
        for tool, top, tip, axis, file, line in _axial_feeds(self.job, lambda t: tool_role(t, dm) == "drill"):
            tl = self.job.tools[tool]
            for i, _, s in _holes_on_axis(self.holes, top, tip, axis, lat):
                for k, fl in cones:
                    if fl["hole"] != i or not (DRILL_MATCH * fl["r"] <= tl.radius <= fl["r"] + DRILL_FIT_INCH * self.f_in / 2 + 1e-9):
                        continue
                    if (k, tool) not in best or s > best[(k, tool)][0]:
                        best[(k, tool)] = (s, file, line)
        out = []
        for (k, tool), (s, file, line) in sorted(best.items()):
            fl, tl = self.floors[k], self.job.tools[tool]
            to, r_near, r_far = fl["cone"]
            model_deg = 2 * math.degrees(math.atan2(r_near - r_far, to - fl["depth"]))
            tool_deg = min(tl.point_angle, 179.0)
            full = s - tl.radius / math.tan(math.radians(tool_deg / 2.0))     # where the drill's full diameter ends
            tip_short, full_short = to - s, fl["depth"] - full
            if abs(tool_deg - model_deg) < CONE_ANGLE_DEG or max(tip_short, full_short) < thr:
                continue
            out.append({"hole": f"H{fl['hole'] + 1:02d}", "tool": tool, "file": str(file).rsplit("/", 1)[-1], "line": line,
                        "diameter": round(2 * fl["r"], 5), "tool_point_deg": round(tool_deg, 2),
                        "model_cone_deg": round(model_deg, 2), "tip_depth": round(s, 5), "model_tip_depth": round(to, 5),
                        "full_diameter_depth": round(full, 5), "model_full_diameter_depth": round(fl["depth"], 5),
                        "tip_short": round(tip_short, 5), "full_diameter_short": round(full_short, 5)})
        return out

    def remaining_under(self, fi: int, r_env: float, cot: float, margin: float | None = None) -> float:
        """Smallest thickness of model material left under the deepest allowed drill-point surface of floor fi
        (rays along the drilling direction; inf when the envelope lies in modelled air everywhere). margin: the
        full-diameter overshoot the surface is drawn for (default drill_point_margin)."""
        margin = self.cfg["drill_point_margin"] if margin is None else margin
        key = (fi, round(r_env, 6), round(cot, 6), round(margin, 6))
        if key in self._remaining:
            return self._remaining[key]
        fl = self.floors[fi]
        d = -np.asarray(fl["out"], float)
        ref = np.array([1.0, 0, 0]) if abs(d[0]) < 0.9 else np.array([0, 1.0, 0])
        e1 = np.cross(d, ref)
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(d, e1)
        tris = np.ascontiguousarray(self.tris, dtype=np.float64)
        buf = np.zeros(256)
        lo = max(fl["r_in"], 0.0)
        fracs = (0.03, 0.25, 0.5, 0.75, 0.97)
        worst = math.inf
        eps = 1e-6 * max(self.f_in, 1.0)
        for fr in fracs:
            r = lo + (r_env - lo) * fr
            allowed = margin + (r_env - r) * cot
            for j in range(12):
                ang = 2 * math.pi * (j + 0.37) / 12
                o = fl["F"] + r * (math.cos(ang) * e1 + math.sin(ang) * e2)
                n = _ray_hits(np.ascontiguousarray(o), np.ascontiguousarray(d), tris, buf, len(buf))
                ts = np.sort(buf[:min(n, len(buf))])
                ts = ts[np.r_[True, np.diff(ts) > eps]] if len(ts) else ts
                ts = ts[ts > eps]
                # first stretch of model material below the floor plane: [a, b]
                if len(ts) % 2 == 1:
                    a, b = 0.0, float(ts[0])             # the floor itself is material
                elif len(ts) >= 2:
                    a, b = float(ts[0]), float(ts[1])    # modelled void first (cone bottom, cross hole)
                else:
                    continue                             # nothing below at this radius
                if a >= allowed:
                    continue                 # the allowed point stays in the modelled void: nothing to gouge
                worst = min(worst, b - allowed)          # <= 0: the point leaves the part (breakout)
        self._remaining[key] = worst
        return worst

    # ---- classification
    def classify(self, pts, tool_no, axis):
        """pts (N, 3) part frame, job units; tool_no (N,) tool number that cut each point; axis (3,) the tool
        axis (tip -> spindle) in the part frame. Returns (rule (N,) int8, 0 = not waived; feature (N,) int32:
        index into self.mouths / self.floors for hole rules, edge index for edge breaks)."""
        pts = np.ascontiguousarray(pts, dtype=np.float64).reshape(-1, 3)
        tool_no = np.asarray(tool_no).reshape(-1)
        axis = np.asarray(axis, float)
        rule = np.zeros(len(pts), np.int8)
        feat = np.full(len(pts), -1, np.int32)
        if self.tris is None or len(pts) == 0:
            return rule, feat
        for t in np.unique(tool_no):
            tl = self.job.tools.get(int(t))
            role = tool_role(tl, self.job.drill_model)
            if role is None:
                continue
            sel = np.nonzero(tool_no == t)[0]
            if role in ("chamfer", "edge"):
                if role == "chamfer":
                    self._hole_chamfer(pts, sel, tl, axis, rule, feat)
                rest = sel[rule[sel] == 0]
                if len(rest) and self.n_edges:
                    out = np.full(len(rest), -1, np.int64)
                    _edge_wedge(np.ascontiguousarray(pts[rest]), self.E0, self.T, self.L, self.N1, self.N2, self.S,
                                float(self.cfg["edge_break"]), self.slack, self.o, self.cell, self.dims,
                                self.starts, self.items, out)
                    hit = out >= 0
                    rule[rest[hit]] = 1
                    feat[rest[hit]] = out[hit]
            else:
                self._drill_point(pts, sel, tl, axis, rule, feat)
        return rule, feat

    def _half(self, tl, floor_deg):
        return math.radians(max(min(tl.point_angle, 179.0) / 2.0, floor_deg))

    def _hole_chamfer(self, pts, sel, tl, axis, rule, feat):
        tan = math.tan(self._half(tl, MIN_CHAMFER_HALF_DEG))
        sl = self.slack
        for i, mth in enumerate(self.mouths):
            if float(np.dot(axis, mth["out"])) < AXIS_COS:
                continue
            todo = sel[rule[sel] == 0]
            if not len(todo):
                return
            v = pts[todo] - mth["P"]
            s = -(v @ mth["out"])
            r = np.linalg.norm(v + s[:, None] * mth["out"], axis=1)
            # the ring between the modelled mouth and the allowed radius, under the cone from the allowed radius.
            # Inside the mouth radius the model has air or a floor / step of the hole (a recess floor, a
            # spotface seat): cutting that is not a chamfer of this mouth.
            ok = (s >= -sl) & (r >= mth["r"] - sl) & (r <= mth["r_allow"] + sl) \
                & (s <= (mth["r_allow"] - r) / tan + sl)
            rule[todo[ok]] = 2
            feat[todo[ok]] = i
            if ok.any():
                mth["reach"] = max(mth.get("reach", 0.0), float(r[ok].max()) - mth["r_ref"])

    def _drill_ok(self, fl_i, tl, margin: float | None = None):
        """(ok, r_env, cot, reason) for drill tl below floor fl_i, with the full-diameter overshoot `margin`
        (default drill_point_margin; the tap-drill room of a tapped hole is tested at its own, deeper margin)."""
        fl = self.floors[fl_i]
        if fl["state"] is None:
            return False, 0.0, 0.0, fl["why"]
        if tl.radius > fl["r"] + DRILL_FIT_INCH * self.f_in / 2 + 1e-9:
            return False, 0.0, 0.0, (f"T{tl.number} D{tl.diameter:g} is larger than the modelled "
                                     f"D{2 * fl['r']:.4f} segment")
        if tl.radius < DRILL_MATCH * fl["r"]:
            return False, 0.0, 0.0, (f"T{tl.number} D{tl.diameter:g} is not the drill of the modelled "
                                     f"D{2 * fl['r']:.4f} segment (under {DRILL_MATCH:g} x its diameter): only the "
                                     f"drill that makes a hole leaves its point below the floor")
        if fl["len"] < DRILL_MIN_ASPECT * 2 * fl["r"] - 1e-9:
            return False, 0.0, 0.0, (f"the D{2 * fl['r']:.4f} segment is only {fl['len']:.4f} {self.u} deep (under "
                                     f"{DRILL_MIN_ASPECT:g} x its diameter): a flat recess, not a drilled hole, gets "
                                     f"no drill-point allowance")
        r_env = min(tl.radius, fl["r"])
        cot = 1.0 / math.tan(self._half(tl, MIN_DRILL_HALF_DEG))
        need = max(self.cfg["drill_point_floor"], 0.2 * tl.diameter)
        left = self.remaining_under(fl_i, r_env, cot, margin)
        if left <= 0:
            return False, r_env, cot, (f"the drill point comes out of the part there (breakout by "
                                       f"{-left:.4f} {self.u})")
        if left < need:
            return False, r_env, cot, (f"only {left:.4f} {self.u} of material is left under the drill point "
                                       f"(needs {need:.4f}): thin floor")
        return True, r_env, cot, f"{'no breakout' if math.isinf(left) else f'{left:.4f} {self.u} left'} under the point"

    def _drill_point(self, pts, sel, tl, axis, rule, feat):
        sl = self.slack
        base = self.cfg["drill_point_margin"]
        for i, fl in enumerate(self.floors):
            if float(np.dot(axis, fl["out"])) < AXIS_COS:
                continue
            todo = sel[rule[sel] == 0]
            if not len(todo):
                return
            v = pts[todo] - fl["F"]
            s = -(v @ fl["out"])
            r = np.linalg.norm(v + s[:, None] * fl["out"], axis=1)
            r_try = min(tl.radius, fl["r"])
            # tier 1: the drill point (rule 3). Tier 2, only in a hole a tap of this job cuts: the tap-drill
            # depth a blind thread needs (rule 4), with its own breakout / thin-floor test at that deeper point.
            tiers = [(base, 3)]
            tm = self.tap_margin(fl)
            if tm > base + 1e-9 and ((s >= -sl) & (r <= r_try + sl) & (s <= tm + r_try + sl)).any():
                tm = self.tap_room(i, tl)[0]         # the tap's need, held to the metal under the hole
                if tm > base + 1e-9:
                    tiers.append((tm, 4))
            first = None
            free = np.ones(len(todo), bool)
            for margin, code in tiers:
                near = free & (s >= -sl) & (r <= r_try + sl) & (s <= margin + r_try + sl)
                if not near.any():
                    continue
                ok, r_env, cot, _ = self._drill_ok(i, tl, margin)
                if not ok:
                    continue
                hit = free & (s >= -sl) & (r <= r_env + sl) & (s <= margin + np.maximum(r_env - r, 0.0) * cot + sl)
                rule[todo[hit]] = code
                feat[todo[hit]] = i
                free &= ~hit
                if code == 3:
                    first = hit
                elif hit.any() and first is not None:
                    rule[todo[first]] = 4            # one row per hole in the report: the whole cut is the tap drill

    # ---- reporting
    def describe(self, rule: int, feat: int, tool_no: int | None = None) -> str:
        u = self.u
        if rule == 7 and 0 <= feat < len(self.past):
            e = self.past[feat]
            return (f"cut past the model inside drawing callout {e['callout']} {e['drawing']} (job.json past_model: "
                    f"{e['what']}): up to {e['depth']:g} {u} past the model in part box {e['min'].round(4).tolist()} to "
                    f"{e['max'].round(4).tolist()}; deeper, or outside the box, is a gouge")
        if rule == 6 and 0 <= feat < len(self.marks):
            o = self.marks[feat]
            b = o["box"]
            return (f"declared mark '{o['what']}' (job.json marks: operation '{o['op']}', {o['depth']:g} {u} deep, in "
                    f"X{b[0]:g} to {b[2]:g}, Y{b[1]:g} to {b[3]:g} of {o['setup']}): cut up to that depth + "
                    f"{self.neg_slack:g} below the modelled face in that box on its own section of the program "
                    f"{o['file']}:{o['first']}-{o['last']}. The model does not carry it: the inspector reads it against "
                    f"the drawing note")
        if rule == 5 and 0 <= feat < len(self.neg_ops):
            o = self.neg_ops[feat]
            parts = [f"{w} {o[k]:g} past a {face}" for w, k, face in
                     (("radial", "radial_allow", "wall"), ("axial", "axial_allow", "floor")) if o[k] > 0]
            arc = (f" (+ {self.neg_arc:g} where an arc move cut a wall: the simulation follows an arc in chords)"
                   if o["radial_allow"] > 0 and self.neg_arc > 0 else "")
            how = self.neg_measure.get(feat)
            return (f"negative stock to leave of {o['id']} {o['name']} (operations.json: radial {o['radial']:g}, "
                    f"axial {o['axial']:g} {u}): cut up to {' and '.join(parts)} of the model, each direction "
                    f"within its own figure + {self.neg_slack:g} mesh error{arc}, on its own section of the program "
                    f"{o['file']}:{o['first']}-{o['last']}. " + (how + " " if how else "")
                    + "The drawing tolerance must cover it: give the size aimed at on the sheet")
        if rule == 1:
            return (f"edge break on a modelled sharp edge, leg <= {self.cfg['edge_break']:g} {u} "
                    f"({self.src['edge_break']})")
        if rule == 2 and 0 <= feat < len(self.mouths):
            m = self.mouths[feat]
            return (f"hole chamfer, {m['desc']} ("
                    + ("its own limit" if m["key"] else f"{self.src['hole_chamfer']} hole_chamfer") + ")")
        if rule == 3 and 0 <= feat < len(self.floors):
            tl = self.job.tools.get(int(tool_no)) if tool_no is not None else None
            tail = self._drill_ok(feat, tl)[3] if tl is not None else ""
            return (f"drill point below the {self.floors[feat]['desc']}: cone + "
                    f"{self.cfg['drill_point_margin']:g} {u} margin" + (f", {tail}" if tail else ""))
        if rule == 4 and 0 <= feat < len(self.floors):
            fl = self.floors[feat]
            tl = self.job.tools.get(int(tool_no)) if tool_no is not None else None
            want = self.tap_margin(fl)
            tm, held = self.tap_room(feat, tl) if tl is not None else (want, None)
            tail = self._drill_ok(feat, tl, tm)[3] if tl is not None else ""
            s_tap, pitch, label = fl["tap"] or (0.0, 0.0, "")
            capped = s_tap + TAP_CHIP_ROOM_PITCHES * pitch > fl["depth"] + TAP_ROOM_MAX_PITCHES * pitch + 1e-9
            return (f"tap-drill depth below the {fl['desc']}: full diameter allowed {tm:.4f} {u} past the modelled "
                    f"floor"
                    + (f", held there by the metal under the hole ({held['need']:.4f} must stay under the drill "
                       f"point); the tap asks for {want:.4f}" if held else "")
                    + f" = the tap tip ({label}, fed to {s_tap:.4f} deep) + {TAP_CHIP_ROOM_PITCHES:g} pitches "
                    f"({TAP_CHIP_ROOM_PITCHES * pitch:.4f}) of chip room"
                    + (f", capped at {TAP_ROOM_MAX_PITCHES:g} pitches below the floor (the tap is credited "
                       f"{TAP_PAST_FLOOR_PITCHES:g} pitches past the modelled depth, not the {s_tap:.4f} the "
                       f"program feeds it to)" if capped else "")
                    + ", then the point cone" + (f"; {tail}" if tail else ""))
        return RULES.get(int(rule), "?")

    def explain(self, pt, tool_no, axis, mark: int = -1, deep: float | None = None) -> str:
        """Why the cut at pt (part frame) by tool_no is not waived: one sentence for the report. mark: index of the
        declared mark whose operation cut it (-1: none), deep: how far below the modelled face."""
        if self.past_ok:
            dep, k = self.past_at(pt)
            if k[0] >= 0:
                e = self.past[int(k[0])]
                return (f"inside the box declared past_model ({e['what']}, callout {e['callout']})"
                        + (f", {deep:.4f} {self.u} past the model" if deep is not None else "")
                        + f": deeper than the declared {e['depth']:g}")
        if 0 <= int(mark) < len(self.marks):
            o = self.marks[int(mark)]
            if not self.mark_inside(int(mark), pt)[0]:
                b = o["box"]
                return (f"cut by the operation of the declared mark '{o['what']}', outside the box declared for it "
                        f"(job.json marks: X{b[0]:g} to {b[2]:g}, Y{b[1]:g} to {b[3]:g} of {o['setup']}, the tool "
                        f"centre's): a mark is accepted in its own place only. Keep the operation's cuts in the box, or "
                        f"declare the box the drawing note asks for")
            return (f"cut by the operation of the declared mark '{o['what']}' (job.json marks: {o['depth']:g} {self.u} deep)"
                    + (f", {deep:.4f} below the modelled face" if deep is not None else "")
                    + f": deeper than declared + {self.neg_slack:g}. Cut the mark to the depth declared, or declare the "
                      f"depth the drawing note asks for")
        tl = self.job.tools.get(int(tool_no)) if tool_no else None
        if tl is None:
            return "the tool that cut it is unknown (in-process stock or trace buffer)"
        role = tool_role(tl, self.job.drill_model)
        u = self.u
        pt = np.asarray(pt, float)
        axis = np.asarray(axis, float)
        if role is None:
            return (f"cut by T{tl.number} ({tl.kind}): only chamfer / spot / countersink tools make edge breaks "
                    f"and hole chamfers, and only drills make drill points")
        if role == "drill":
            best = None
            for i, fl in enumerate(self.floors):
                if float(np.dot(axis, fl["out"])) < AXIS_COS:
                    continue
                v = pt - fl["F"]
                s = -float(v @ fl["out"])
                r = float(np.linalg.norm(v + s * fl["out"]))
                if s < -self.slack or r > fl["r"] + 2 * self.slack + DRILL_FIT_INCH * self.f_in:
                    continue
                if best is None or abs(s) < best[1]:
                    best = (i, abs(s), s, r)
            if best is None:
                return (f"T{tl.number} drill cut where the model has no hole floor on its axis (drill points are "
                        f"waived only below a modelled blind floor)")
            i, _, s, r = best
            fl = self.floors[i]
            tm, held = self.tap_room(i, tl)
            margin = max(self.cfg["drill_point_margin"], tm)
            ok, r_env, cot, why = self._drill_ok(i, tl, margin)
            if not ok:
                return f"T{tl.number} drill below the {fl['desc']}: {why}"
            lim = margin + max(r_env - r, 0.0) * cot
            if fl.get("tap") and self.cfg.get("tap_drill_room", True):
                s_tap, pitch, label = fl["tap"]
                room = (f"; tap-drill room in this hole: the tap ({label}) feeds to {s_tap:.4f} deep, + "
                        f"{TAP_CHIP_ROOM_PITCHES:g} pitches = {s_tap + TAP_CHIP_ROOM_PITCHES * pitch:.4f} full "
                        f"diameter, at most {TAP_ROOM_MAX_PITCHES:g} pitches ({TAP_ROOM_MAX_PITCHES * pitch:.4f}) "
                        f"below the modelled floor at {fl['depth']:.4f}"
                        + (f" (the tap is credited {TAP_PAST_FLOOR_PITCHES:g} pitches past the modelled depth, "
                           f"what full thread down to that floor takes: a plug chamfer of at most "
                           f"{TAP_CHAMFER_MAX_PITCHES:g} pitches + {TAP_MARGIN_PITCHES:g}. A program "
                           f"that taps {s_tap - fl['depth']:.4f} past it does not earn the drill more; a thread "
                           f"deeper than the modelled hole is a change to the part: model the hole at the depth "
                           f"it is drilled)"
                           if s_tap > fl["depth"] + TAP_PAST_FLOOR_PITCHES * pitch + 1e-9 else ""))
                if held:
                    room += (f". The metal under the hole stops it at {fl['depth'] + tm:.4f}: at the tap's full "
                             f"need "
                             + (f"the drill point comes out of the part there (breakout by {-held['left']:.4f} "
                                f"{u})" if held["left"] <= 0 else
                                f"only {held['left']:.4f} {u} of material is left under the drill point (needs "
                                f"{held['need']:.4f}): thin floor")
                             + (f", and {held['need']:.4f} must stay" if held["left"] <= 0 else ""))
            elif fl["state"]:
                room = ("; no tap of this job cuts this hole from its entry, so it gets no tap-drill room "
                        "(a thread mill needs none)")
            else:
                room = ""
            return (f"T{tl.number} drill is {s:.4f} {u} below the {fl['desc']} at radius {r:.4f}: "
                    f"deeper than its point cone + margin ({lim:.4f})" + room)
        # chamfer-type tool (role "edge": edge breaks only, no hole mouths)
        best_m = None
        for mth in (self.mouths if role == "chamfer" else []):
            if float(np.dot(axis, mth["out"])) < AXIS_COS:
                continue
            v = pt - mth["P"]
            s = -float(v @ mth["out"])
            r = float(np.linalg.norm(v + s * mth["out"]))
            if r <= mth["r_allow"] + 4 * mth["lim"] and -self.slack <= s <= 4 * mth["r_allow"]:
                if best_m is None or r - mth["r_allow"] < best_m[0]:
                    best_m = (r - mth["r_allow"], s, r, mth)
        best_e = None
        if self.n_edges:
            v = pt - self.E0
            t = np.einsum("ij,ij->i", v, self.T)
            d1 = -np.einsum("ij,ij->i", v, self.N1)
            d2 = -np.einsum("ij,ij->i", v, self.N2)
            lim = self.cfg["edge_break"]
            cand = (t >= -lim) & (t <= self.L + lim) & (d1 >= -self.slack) & (d2 >= -self.slack)
            if cand.any():
                leg = (d1 + d2) / np.maximum(self.S, 1e-9)
                k = int(np.argmin(np.where(cand, leg, np.inf)))
                best_e = float(leg[k])
        parts = []
        if best_e is not None and best_e < 20 * max(self.cfg["edge_break"], self.slack):
            parts.append(f"it is a {best_e:.4f} {u} leg on the nearest sharp edge (limit "
                         f"{self.cfg['edge_break']:g})")
        if best_m is not None:
            _, s, r, mth = best_m
            if r < mth["r"] - self.slack:
                parts.append(f"at radius {r:.4f}, {s:.4f} deep it is inside the {mth['desc']}: a floor or step of "
                             f"the hole, not its rim (a chamfer is waived only outside the modelled mouth radius)")
            else:
                parts.append(f"at radius {r:.4f}, {s:.4f} deep it is outside the chamfer cone of the {mth['desc']}")
        if not parts:
            return (f"T{tl.number} ({tl.kind}) cut a face with no modelled sharp edge or hole mouth within reach")
        return f"T{tl.number} ({tl.kind}): " + "; ".join(parts)

    def limits(self) -> dict:
        d = declared_limits(self.job)
        cfg = {k: v for k, v in self.cfg.items() if k != "hole_chamfer_by"}
        cfg["hole_chamfer_by"] = {name: round(x, 6) for x, name in self.by.values()}
        return {"units": self.u, **{k: (round(v, 6) if isinstance(v, float) else v) for k, v in cfg.items()},
                "source": dict(self.src), "default": {r["limit"]: r["default"] for r in d["rows"]},
                "loosened": d["loosened"], "sharp_edges": int(self.n_edges), "hole_mouths": len(self.mouths),
                "hole_floors": len(self.floors), "notes": list(self.notes), "errors": list(self.errors)}


def for_job(job: Job) -> Intent:
    it = job.__dict__.get("_intent")
    if it is None:
        it = Intent(job)
        job.__dict__["_intent"] = it
    return it
