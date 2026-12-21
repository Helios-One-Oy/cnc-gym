#!/usr/bin/env python3
"""Generate the CNC Gym hard tasks (h-01 ... h-10).

    python tools/hard_parts.py            # all hard parts
    python tools/hard_parts.py h-03       # ids starting with h-03

Needs CadQuery (with its VTK) and matplotlib. Writes, per part:
    tasks/<id>/part.step     one solid, mm (inch design scaled by 25.4), origin centre of bottom face, +Z up
    tasks/<id>/drawing.pdf   orthographic views (third angle), dimensions, callouts, notes, title block
    tasks/<id>/task.json     what the agent is given (no answer-key fields)
    tasks/<id>/preview.png   two isometric views
    keys/<id>.json           the answer key (never inside tasks/)
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import cadquery as cq
from cadquery import Vector as V

ROOT = Path(__file__).resolve().parent.parent
TASKS = ROOT / "tasks"
KEYS = ROOT / "keys"
MM = 25.4
EXT = 0.05

COMMON_NOTES = [
    "Break all sharp edges .005-.015 unless a chamfer is specified.",
    "Tapped holes are modeled at tap-drill diameter to drill depth; the thread callout is authoritative.",
    "Model origin: centre of bottom face, +Z up. STEP geometry is in mm (inch design scaled by 25.4).",
]
TOL_BLOCK = ".XX ±.01   .XXX ±.005   .XXXX ±.0005   ANGLES ±0°30'"

# ------------------------------------------------------------------ geometry helpers


def _v(p):
    return p if isinstance(p, V) else V(*p)


def box(L, W, H, z0=0.0, cx=0.0, cy=0.0):
    return cq.Solid.makeBox(L, W, H, V(cx - L / 2, cy - W / 2, z0))


def rbox(L, W, H, r, z0=0.0, cx=0.0, cy=0.0):
    """Box with vertical edges rounded to r."""
    wp = cq.Workplane().box(L, W, H, centered=(True, True, False)).edges("|Z").fillet(r)
    return wp.val().translate(V(cx, cy, z0))


def drill(p, d, depth, dirv=(0, 0, -1), tip=True):
    dv = _v(dirv).normalized()
    p = _v(p)
    s = cq.Solid.makeCylinder(d / 2, depth + EXT, p - dv * EXT, dv)
    if tip:
        h = (d / 2) / math.tan(math.radians(59))
        s = s.fuse(cq.Solid.makeCone(d / 2, 0, h, p + dv * depth, dv))
    return s


def thru(p, d, length, dirv=(0, 0, -1)):
    return drill(p, d, length + EXT, dirv, tip=False)


def cbore(p, d, cb_d, cb_depth, length, dirv=(0, 0, -1)):
    return thru(p, d, length, dirv).fuse(drill(p, cb_d, cb_depth, dirv, tip=False))


def pocket(cx, cy, top, L, W, depth, r):
    return rbox(L, W, depth + EXT, r, top - depth, cx, cy)


def cut_all(body, tools):
    s = body
    for t in tools:
        s = s.cut(t)
    return s.clean()


def fuse_all(parts):
    s = parts[0]
    for t in parts[1:]:
        s = s.fuse(t)
    return s.clean()


def obround_slot(cx, cy, z0, length, width, height, along="x"):
    wp = cq.Workplane().slot2D(length, width, 0 if along == "x" else 90).extrude(height)
    return wp.val().translate(V(cx, cy, z0))



# ------------------------------------------------------------------ parts
# Each part returns dict(shape, task, key, dwg). task = what the agent gets; key = answer key; dwg = drawing extras.
# dwg: dims = [(view, (u1, v1), (u2, v2), "h"|"v", offset_in_sheet_in, text)], callouts = [(view, (u, v), text, (dx, dy))]
# Views: front (u=x, v=z, seen from -Y), top (u=x, v=y), right (u=y, v=z, seen from +X).


def feat(fid, ftype, key_dims, qty=None, location=None, tolerance=None):
    d = {"feature_id": fid, "type": ftype}
    if qty:
        d["qty"] = qty
    d["key_dims"] = key_dims
    if location:
        d["location"] = location
    if tolerance:
        d["tolerance"] = tolerance
    return d


def kf(fid, process, alternatives=(), not_accepted=()):
    return {"feature_id": fid, "intended_process": process,
            "acceptable_alternatives": list(alternatives), "not_acceptable": list(not_accepted)}


def h01():
    flange = rbox(4.0, 2.5, 0.25, 0.25)
    body = rbox(3.0, 2.0, 1.0, 0.175, z0=0.25)
    s = flange.fuse(body).clean()
    tools = [pocket(0, 0, 1.25, 2.900, 1.900, 1.000, 0.125)]
    tools += [thru((sx * 1.75, sy * 0.875, 0.25), 0.177, 0.25) for sx in (-1, 1) for sy in (-1, 1)]
    shape = cut_all(s, tools)
    task = dict(
        id="h-01-thinwall-sensor-housing", name="Thin-wall sensor housing",
        material="6061-T6 aluminum", quantity=10, size="4.00 x 2.50 x 1.250",
        default_tolerance="±.005 in unless noted",
        notes=["Walls .050 ±.002 all around, measured at top, middle and bottom of the wall.",
               "Pocket floor flat within .002. Pocket walls perpendicular to the floor within .002.",
               "Pocket corners R.125 max. Floor to wall corner sharp (R.010 max).",
               "No tool marks or chatter on the pocket walls deeper than Ra 63."],
        features=[
            feat("F01", "face", "overall height 1.250, flange .250 thick", tolerance="1.250 ±.005"),
            feat("F02", "profile", "flange 4.000 x 2.500, corners R.250", location="Z0 to Z.250"),
            feat("F03", "profile", "housing outside 3.000 x 2.000, corners R.175", location="Z.250 to Z1.250",
                 tolerance="3.000 ±.002, 2.000 ±.002"),
            feat("F04", "pocket", "2.900 x 1.900 x 1.000 deep, corner R.125, floor at Z.250",
                 location="centred X0 Y0, from top", tolerance="2.900 ±.002, 1.900 ±.002; walls .050 ±.002"),
            feat("F05", "through_hole", "Ø.177 thru flange", qty=4, location="X±1.750 Y±.875"),
        ])
    key = dict(
        difficulty="Deep thin-wall pocket: .050 walls 1.000 tall (20:1), R.125 corners, ±.002 wall",
        stock="6061-T6 flat bar 1-1/2 x 3, saw-cut 4.25 long (1.50 x 3.00 x 4.25). Also accepted: plate 1.50 thick saw-cut 4.25 x 2.75.",
        setups_min=2,
        expected_setups=[
            "Op1: vise on parallels, top up, grip the lower .20 of the stock: face top, rough and finish the outside of the housing and the flange top, rough the pocket, finish the pocket walls and floor, drill the 4 flange holes, profile the flange outline to Z-.02 (into the stock left below the part, clear of the jaws).",
            "Op2: flip, bottom up. Hold on the flange, never on the thin walls: soft jaws cut to the 4.00 x 2.50 flange outline gripping the flange edges lightly, or screw the part down through the 4 flange holes onto a sub-plate; face the bottom to 1.250 height.",
        ],
        setup_notes=[
            "Op1 on parallels must leave the pocket floor supported; the pocket floor sits .250 above the bottom of the part, so the floor is backed during Op1.",
            "Not accepted: Op2 clamped across the 2.000 housing sides or the 3.000 housing ends (crushes .050 walls); a single setup that leaves the bottom saw-cut.",
        ],
        features=[
            kf("F01", "Face mill top in Op1 (FM-2.00/2.50), bottom to height in Op2 with a .010 finish pass."),
            kf("F02", "Op1: profile the flange with a Ø.500 end mill in step-downs to Z-.02 below the bottom face, finish pass.",
               ["Op2 profile of the flange edges if Op2 holds the part by screws through the flange holes."]),
            kf("F03", "Op1: rough the outside leaving .020, finish the outside wall with a Ø.250-Ø.375 end mill BEFORE the pocket is opened, or in alternating finish steps with the inside wall so the wall is backed by material while it is cut. Climb, light radial step (.005-.010) for the spring pass.",
               ["Finish inside first while the outside still has .020-.030 stock, then finish outside in Z steps of .25 with a fresh tool."],
               ["Finishing one side of the wall full depth after the other side is already at size, at full radial step (the wall deflects and goes out of tolerance)."]),
            kf("F04", "Rough with a Ø.500 end mill (helical entry, adaptive/trochoidal), leave .020 on walls; rest-rough and finish the R.125 corners and walls with a Ø.1875 long flute end mill (EM-FL-0.1875-LONG, 1.00 flute reaches the 1.000 depth) or Ø.250 long (EM-FL-0.2500-LONG; tool radius .125 equals the corner radius, so it must not take the corner as a full-wrap cut); finish the walls in Z steps (waterline) of .200-.250, top down, radial finish .005, wear comp, so each step is cut while the wall below is still backed; floor finish with the same tool. Inspect wall with a ball micrometer at three heights.",
               ["Finish walls with the Ø.250 long end mill and corners with the Ø.1875 long end mill as a separate pass.",
                "Ø.375 or Ø.500 long end mill for roughing if the corners are left for the smaller tool."],
               ["Corners cut with a tool of radius equal or larger than R.125 in a full wrap (chatter, corner over R.125).",
                "A Ø.125 end mill as the main finishing tool at 1.000 deep (8xD, deflects; wall taper).",
                "Full-depth single finishing pass on a .050 wall with no backing strategy."]),
            kf("F05", "Op1: spot, drill Ø.177 (#16) through the flange (drill into the stock below, which is removed in Op2).",
               ["Drill in Op2 from the bottom."]),
        ],
        flags=[
            "Wall .050 ±.002 at 1.000 tall is near the practical limit in 6061; state the wall finishing strategy and the in-process check (ball mic at three heights) on the setup sheet.",
            "Ask the customer whether the R.010 max floor-to-wall corner can be R.015-.030 (a bull nose end mill would finish the floor better) if the plan needs it; not required.",
        ],
        grading_notes=[
            "The central judgement: thin walls are finished with the material still backing them (order and Z steps), with a tool short enough to hold .002, and the part is never clamped on the walls.",
            "Tools must exist in the crib: no necked long-reach cutters are in the crib, so reach comes from long-flute tools of the same shank size.",
        ])
    dwg = dict(
        dims=[("top", (-1.45, 0.95), (1.45, 0.95), "h", 0.35, "2.900 ±.002"),
              ("top", (1.45, -0.95), (1.45, 0.95), "v", 0.95, "1.900 ±.002"),
              ("top", (-1.5, -1.0), (1.5, -1.0), "h", -0.55, "3.000 ±.002"),
              ("front", (1.5, 0.25), (1.5, 1.25), "v", 0.7, "1.000"),
              ("front", (-2.0, 0.0), (-2.0, 0.25), "v", -0.35, ".250"),
              ("top", (-1.75, -0.875), (-1.75, 0.875), "v", -0.45, "1.750"),
              ("top", (-1.75, 0.875), (1.75, 0.875), "h", 0.75, "3.500")],
        callouts=[("top", (1.45, 0.0), "WALL .050 ±.002 TYP", (0.6, 0.5)),
                  ("top", (1.425, 0.825), "4X R.125 MAX", (0.9, 0.25)),
                  ("top", (1.75, 0.875), "4X Ø.177 THRU", (0.5, 0.45)),
                  ("top", (-1.5, 1.0), "R.175 TYP", (-0.5, 0.5))])
    return dict(shape=shape, task=task, key=key, dwg=dwg)


def h02():
    blk = box(5.0, 3.5, 1.5)
    prism = (cq.Workplane("XY", origin=(0, 0, 1.5)).rect(2.0, 1.0).offset2D(0.5)
             .extrude(-0.75, taper=3).val())
    ball = cq.Solid.makeSphere(6.0, V(0, 0, 0.85 + 6.0), angleDegrees1=-90, angleDegrees2=90)
    cav = prism.intersect(ball).clean()
    cavw = cq.Workplane().add(cav).edges(cq.selectors.BoxSelector((-3, -3, 0.5), (3, 3, 1.15))).fillet(0.125)
    cav = cavw.val().fuse(cq.Workplane("XY", origin=(0, 0, 1.5)).rect(2.0, 1.0).offset2D(0.5).extrude(EXT).val())
    tools = [cav]
    tools += [thru((sx * 2.0, 0, 1.5), 0.5, 1.5) for sx in (-1, 1)]
    tools += [drill((sx * 1.25, sy * 1.3, 0.0), 0.257, 0.65, (0, 0, 1)) for sx in (-1, 1) for sy in (-1, 1)]
    shape = cut_all(blk, tools)
    task = dict(
        id="h-02-lid-mould-cavity", name="Lid mould cavity insert",
        material="P20 mould steel, pre-hardened 28-32 HRC", quantity=1, size="5.00 x 3.50 x 1.500",
        default_tolerance="±.005 in unless noted",
        notes=["Moulding surfaces (cavity walls, floor and fillets): scallop height .0002 max, no step marks; ready for polishing (polish allowance is in the model; machine to the model size).",
               "Cavity walls drafted 3° per side, cavity floor spherical R6.000, wall to floor fillet R.125.",
               "Parting face (top) flat within .0005; cavity edge at the parting face sharp, do not break.",
               "Cavity profile ±.001 to the model."],
        features=[
            feat("F01", "face", "parting face (top) and bottom, 1.500 thick", tolerance="1.500 ±.002, top flat .0005"),
            feat("F02", "3d_surface", "cavity 3.000 x 2.000 at the parting face, corners R.500, walls 3° draft, floor sphere R6.000 .650 deep at centre, fillet R.125 wall to floor",
                 location="centred X0 Y0, from top", tolerance="profile ±.001; scallop .0002 max"),
            feat("F03", "through_hole", "Ø.5000 thru, leader pin holes", qty=2, location="X±2.000 Y0",
                 tolerance="Ø.5000 +.0005/-.0000"),
            feat("F04", "tapped_hole", "5/16-18 UNC-2B x .50 deep, from bottom", qty=4, location="X±1.250 Y±1.300"),
        ])
    key = dict(
        difficulty="Mould 3D surfaces: drafted walls, spherical floor, R.125 blend, .0002 scallop, in P20 at 30 HRC",
        stock="P20 pre-hard plate, saw-cut or pre-ground blank 5.25 x 3.75 x 1.625 (or a ground blank 5.00 x 3.50 x 1.560).",
        setups_min=2,
        expected_setups=[
            "Op1: vise, bottom up: face bottom, drill and tap the 4 x 5/16-18, drill the pin holes part depth if wanted.",
            "Op2: vise on parallels, top up, located on the finished bottom: face the parting face with a light finish pass, rough the cavity, semi-finish, finish all moulding surfaces, finish the Ø.5000 pin holes.",
        ],
        setup_notes=["Cavity and pin holes in one setup so the cavity is located to the pins."],
        features=[
            kf("F01", "Face mill both sides, last pass on the parting face .005-.010 deep for flatness."),
            kf("F02", "Rough: Ø.500 or Ø.375 bull nose (R.030) adaptive in Z steps, leave .015-.020; rest-rough with a Ø.250 bull or ball; semi-finish with a Ø.250 ball leaving .005. Finish: drafted walls with a Z-level (waterline) pass of a Ø.250 or Ø.1875 ball at a step-down that gives .0002 scallop on the 3° walls; spherical floor with a parallel or scallop (constant stepover) pass of a Ø.250 ball at about .010 stepover (scallop h = r - sqrt(r^2 - (s/2)^2) <= .0002 for r=.125 gives s <= .014); R.125 fillets with a Ø.1875 or Ø.125 ball pencil/rest pass (tool radius must be smaller than R.125). Steep/shallow split around 30-45°. Cutting data for P20 at 30 HRC with carbide: about 400-500 SFM, chip load reduced with radial chip thinning.",
               ["Ø.1875 ball for the whole finish at proportionally smaller stepover.",
                "Bull nose for the floor semi-finish."],
               ["Flat end mill Z-level finishing of the drafted walls or floor (steps, no 3D finish).",
                "A Ø.250 ball (R.125) as the only tool in the R.125 fillet (tool radius equal to the fillet radius: full contact, chatter, no clean-up margin).",
                "Stepovers that give scallop above .0002 (for example .030-.050 with a Ø.250 ball).",
                "Breaking the cavity edge at the parting face."]),
            kf("F03", "Spot, drill 31/64, ream Ø.5000 in Op2 (same setup as the cavity).",
               ["Interpolate and bore with a boring head."]),
            kf("F04", "Op1: spot, drill F (.257) x .65, tap 5/16-18 x .50 (spiral point, rigid tap); P20 at 30 HRC taps fine with a cut tap at reduced speed.",
               ["Thread mill (TM-MF-0.235-18TPI fits a 5/16-18)."]),
        ],
        flags=[
            "Scallop .0002 needs a long finish cycle in P20: estimate the cycle time of the finish passes and say it.",
            "Ask whether the moulder will polish (Ra target) or wants EDM texture; the plan leaves the model size.",
        ],
        grading_notes=[
            "The central judgement: right ball sizes for each region (fillet radius limits the ball), a stepover computed from the scallop requirement, steep/shallow strategy for the drafted walls, and P20 cutting data.",
        ])
    dwg = dict(
        dims=[("top", (-1.5, 1.0), (1.5, 1.0), "h", 0.55, "3.000 ±.001 @ PARTING FACE"),
              ("top", (1.5, -1.0), (1.5, 1.0), "v", 1.1, "2.000 ±.001"),
              ("top", (-2.0, -1.0), (2.0, -1.0), "h", -0.9, "4.000"),
              ("front", (0.0, 0.85), (0.0, 1.5), "v", 0.25, ".650 @ CL"),
              ("top", (1.25, -1.3), (1.25, 1.3), "v", 1.45, "2.600")],
        callouts=[("top", (1.0, 0.85), "4X R.500 @ PARTING FACE", (0.8, 0.95)),
                  ("front", (-1.2, 1.2), "DRAFT 3° ALL WALLS", (-1.0, 0.9)),
                  ("front", (0.6, 0.88), "FLOOR SR6.000, FILLET R.125", (0.9, -0.9)),
                  ("top", (-2.0, 0.0), "2X Ø.5000 +.0005/-.0000 THRU", (-0.3, 1.2)),
                  ("top", (-1.25, -1.3), "4X 5/16-18 UNC-2B ↧.50 FROM BOTTOM", (-0.4, -0.9))])
    return dict(shape=shape, task=task, key=key, dwg=dwg)


def h03():
    T = math.tan(math.radians(30))
    blk = box(3.0, 2.0, 2.0)
    z1 = 2.0 - 1.35 * T
    wedge = (cq.Workplane("XZ").polyline([(0.25, 2.0), (1.6, z1), (1.6, 2.3), (0.25, 2.3)]).close()
             .extrude(1.2, both=True).val())
    s = blk.cut(wedge).clean()
    a = math.radians(30)
    n = V(math.sin(a), 0, math.cos(a))
    def on_incline(sl, y):
        return V(0.25 + sl * math.cos(a), y, 2.0 - sl * math.sin(a))
    tools = []
    tools += [drill(on_incline(0.722, y), 0.1875, 0.375, -n) for y in (-0.7, 0.7)]
    tools += [drill(on_incline(0.722, 0.0), 0.201, 0.65, -n)]
    tools += [pocket(-0.625, 0, 2.0, 1.0, 1.25, 0.300, 0.125)]
    tools += [drill((sx * 1.0, sy * 0.6, 0), 0.159, 0.55, (0, 0, 1)) for sx in (-1, 1) for sy in (-1, 1)]
    tools += [drill((0, sy * 0.6, 0), 0.1875, 0.375, (0, 0, 1)) for sy in (-1, 1)]
    tools += [drill((-1.5, 0, 1.0), 0.201, 0.65, (1, 0, 0))]
    tools += [drill((-1.5, sy * 0.6, 1.0), 0.136, 0.40, (1, 0, 0)) for sy in (-1, 1)]
    tools += [drill((-0.75, 1.0, 1.0), 0.159, 0.55, (0, -1, 0)), drill((0.75, 1.0, 0.6), 0.159, 0.55, (0, -1, 0))]
    slot = box(0.625, 0.15 + EXT, 0.375, z0=1.0 - 0.1875, cx=-0.25, cy=-1.0 + (0.15 - EXT) / 2)
    for sx in (-1, 1):
        slot = slot.fuse(cq.Solid.makeCylinder(0.1875, 0.15 + EXT, V(-0.25 + sx * 0.3125, -1.0 - EXT, 1.0), V(0, 1, 0)))
    tools.append(slot)
    shape = cut_all(s, tools)
    task = dict(
        id="h-03-camera-knuckle", name="Camera mount knuckle",
        material="6061-T6 aluminum", quantity=12, size="3.00 x 2.00 x 2.000",
        default_tolerance="±.005 in unless noted",
        notes=["Datum A = bottom face. Datum B = -X end face. Datum C = -Y side face. Datum D = inclined face.",
               "Inclined face 30°00' ±0°10' to A, its upper edge .250 from the part centre (X+.250) at the top face.",
               "Holes on D: normal to D within .001; the two Ø.1875 holes position Ø.002 to D and to each other, .722 down the slope from the upper edge of D."],
        features=[
            feat("F01", "face", "six faces, 3.000 x 2.000 x 2.000", tolerance="±.002"),
            feat("F02", "face", "inclined face D at 30° to A, from X+.250 at the top to Z1.278 at the +X end", tolerance="30°00' ±0°10'"),
            feat("F03", "blind_hole", "Ø.1875 +.0005/-.0000 x .375 deep, normal to D", qty=2, location="on D, .722 from upper edge, Y±.700", tolerance="position Ø.002 |D|"),
            feat("F04", "tapped_hole", "1/4-20 UNC-2B x .50 deep, normal to D", location="on D, .722 from upper edge, Y0"),
            feat("F05", "pocket", "1.000 x 1.250 x .300 deep, R.125", location="top, centre X-.625 Y0"),
            feat("F06", "tapped_hole", "10-32 UNF-2B x .40 deep", qty=4, location="bottom, X±1.000 Y±.600"),
            feat("F07", "blind_hole", "Ø.1875 +.0005/-.0000 x .375 deep", qty=2, location="bottom, X0 Y±.600", tolerance="position Ø.002 |A|B|C|"),
            feat("F08", "tapped_hole", "1/4-20 UNC-2B x .50 deep", location="-X end, Y0 Z1.000"),
            feat("F09", "tapped_hole", "8-32 UNC-2B x .30 deep", qty=2, location="-X end, Y±.600 Z1.000"),
            feat("F10", "tapped_hole", "10-32 UNF-2B x .40 deep", qty=2, location="+Y side, (X-.750 Z1.000) and (X+.750 Z.600)"),
            feat("F11", "slot", ".375 wide x 1.000 long x .150 deep, full radius ends, along X", location="-Y side, centre X-.250 Z1.000"),
        ])
    key = dict(
        difficulty="Six orientations including a 30° face with holes normal to it on a 3-axis mill",
        stock="6061-T6 square bar 2-1/4 x 2-1/4, saw-cut 3.25 long.",
        setups_min=6,
        expected_setups=[
            "Op1: vise, square the block: face bottom (A), bottom holes F06/F07 (the dowel holes F07 here or after the block is to size).",
            "Op2: flip, top up on parallels: face top to 2.000, pocket F05.",
            "Op3: on the -X end (B) up: face end to length, F08 and F09.",
            "Op4: +Y side up: face Y to width if not done, F10.",
            "Op5: -Y side up: slot F11.",
            "Op6: part tilted 30° so that face D is horizontal: A seated on the shop's 30° angle block in the vise, B against the work stop, part and block indicated: face D (rough it earlier as a step-down staircase if wanted), drill/ream the two Ø.1875 holes, drill and tap the 1/4-20, all normal to D.",
        ],
        setup_notes=[
            "Order may vary: the +X end needs no feature but the block must be to length before D is located. The squaring can be done in Op1-Op4 as the faces come up. Six setups is the minimum on a 3-axis mill; seven is fine.",
            "D may be roughed in Op2 with a flat end mill as a Z-level staircase (leave .02-.03) and finished in Op6, or machined entirely in Op6.",
            "Not accepted: holes on D drilled vertically in the flat orientation (not normal to D); D made only as a ball-mill 3D surface in Op2 with the holes skipped or drilled at 30° off; claims of 3+2 or a 4th axis (the machine is 3-axis).",
        ],
        features=[
            kf("F01", "Face mill each face as it comes up; hold 3.000 x 2.000 x 2.000 ±.002."),
            kf("F02", "In the tilted setup (Op6) face D with an end mill or face mill flat, leaving the 30° angle to the angle block. In the setup, sweep D with the dial indicator on the spindle: it must read level. On the finished part, rest A on the 30° angle block on the granite plate and sweep D with the indicator on the height gauge: ±0°10' is about .004 over the 1.44 slope.",
               ["Staircase rough in Op2, finish in Op6."],
               ["Finishing D as a 3D surface with a ball end mill only (scallops; holes cannot then be normal unless tilted anyway)."]),
            kf("F03", "Op6: spot, drill #13 (.185) or .182 x .45, ream Ø.1875 x .375 (RM-0.1875).",
               ["Drill .1820 then ream."],
               ["Drilled-only holes at Ø.1875 (no ream for +.0005 tolerance)."]),
            kf("F04", "Op6: spot, drill #7 (.201) x .65, tap 1/4-20 x .50 normal to D."),
            kf("F05", "Op2: helical entry, Ø.250 end mill rough and finish (R.125 corners), or Ø.375 rough + Ø.1875 finish."),
            kf("F06", "Op1: spot, drill #21 (.159) x .55, tap 10-32 x .40."),
            kf("F07", "Op1: spot, drill .182, ream Ø.1875 x .375."),
            kf("F08", "Op3: spot, drill #7 x .65, tap 1/4-20 x .50."),
            kf("F09", "Op3: spot, drill #29 (.136) x .40, tap 8-32 x .30."),
            kf("F10", "Op4: spot, drill #21 x .55, tap 10-32 x .40."),
            kf("F11", "Op5: Ø.250 or Ø.375 end mill, ramp entry, rough and finish to .375 wide with full-radius ends.",
               ["Ø.375 end mill straight plunge/ramp along the slot with a finish pass."]),
        ],
        flags=["State the 30° setup (the 30° angle block in the vise) and how D is checked (indicator sweep in the setup; angle block, height gauge and indicator on the plate)."],
        grading_notes=[
            "The central judgement: a tilted setup that makes D horizontal so the holes are drilled normal to it, and a full setup list (six orientations) with sensible locating on finished faces.",
        ])
    zt = 2.0 - 1.25 * T
    dwg = dict(
        dims=[("front", (0.25, 2.0), (1.5, 2.0), "h", 0.35, "1.250"),
              ("front", (1.5, 0.0), (1.5, zt), "v", 0.5, fmt(zt)),
              ("top", (-1.125, -0.625), (-0.125, -0.625), "h", -0.45, "1.000"),
              ("top", (-0.125, -0.625), (-0.125, 0.625), "v", -0.0, "1.250")],
        callouts=[("front", (0.9, 1.62), "30°00' ±0°10' TO A (FACE D)", (0.5, 0.9)),
                  ("front", (0.875, 1.64), "2X Ø.1875 +.0005 ↧.375 PERP. TO D, 1/4-20 UNC-2B ↧.50 PERP. TO D", (-1.6, 1.5)),
                  ("top", (-0.625, 0.0), "POCKET 1.000 X 1.250 ↧.300 R.125", (-0.4, 1.4)),
                  ("right", (-1.0, 1.0), "SLOT .375 X 1.000 ↧.150 (-Y SIDE)", (-0.4, 1.7)),
                  ("right", (1.0, 1.0), "2X 10-32 UNF-2B ↧.40 (+Y SIDE)", (0.5, 1.5))])
    return dict(shape=shape, task=task, key=key, dwg=dwg)


def h04():
    blk = box(5.0, 3.0, 1.5)
    xt = -1.75
    throat = box(0.3125, 3.0 + 2 * EXT, 0.4375 + EXT, z0=1.0625, cx=xt)
    head = box(0.656, 3.0 + 2 * EXT, 0.250, z0=0.8125, cx=xt)
    h = 0.25 / math.tan(math.radians(60))
    wo = 1.25 - 2 * h
    dov = (cq.Workplane("XZ").polyline([(-wo / 2, -EXT), (wo / 2, -EXT), (wo / 2, 0), (0.625, 0.25), (-0.625, 0.25), (-wo / 2, 0)])
           .close().extrude(1.6, both=True).val())
    bore = thru((1.6, 0, 1.5), 1.0, 1.5)
    groove = cq.Solid.makeCylinder(1.065 / 2, 0.0625, V(1.6, 0, 1.5 - 0.375 - 0.0625))
    taps = [drill((0, sy * 1.1, 1.5), 0.159, 0.55) for sy in (-1, 1)]
    shape = cut_all(blk, [throat, head, dov, bore, groove] + taps)
    task = dict(
        id="h-04-slide-carriage-block", name="Slide carriage block",
        material="6061-T6 aluminum", quantity=8, size="5.00 x 3.00 x 1.500",
        default_tolerance="±.005 in unless noted",
        notes=["T-slot, dovetail and ring groove are open or internal undercuts as modelled; all run through in Y where shown.",
               "Dovetail 60°: check between Ø.250 gauge pins: .567 ±.002 (reference value for the 1.250 floor width).",
               "Ring groove for an internal retaining ring: groove Ø1.065 ±.002, width .0625 +.003/-.000, upper flank .375 ±.003 below the top face.",
               "Bore Ø1.0000 +.0010/-.0000, Ra 32, perpendicular to the bottom within .001."],
        features=[
            feat("F01", "face", "top and bottom, 1.500 thick", tolerance="1.500 ±.002"),
            feat("F02", "slot", "T-slot through in Y: throat .3125 wide x .4375 deep, head .656 wide x .250 high (head floor .6875 below top)", location="top, centre X-1.750", tolerance="throat .3125 +.003/-.000"),
            feat("F03", "slot", "dovetail 60° through in Y: .250 deep, 1.250 wide at the floor, .961 at the bottom face", location="bottom, centre X0", tolerance="floor width 1.250 ±.002 (over pins .567 ±.002)"),
            feat("F04", "through_hole", "Ø1.0000 thru", location="X+1.600 Y0", tolerance="Ø1.0000 +.0010/-.0000, Ra 32"),
            feat("F05", "groove", "internal ring groove Ø1.065 x .0625 wide in the Ø1.0000 bore", location="upper flank .375 below top", tolerance="Ø1.065 ±.002, width .0625 +.003/-.000"),
            feat("F06", "tapped_hole", "10-32 UNF-2B x .40 deep", qty=2, location="top, X0 Y±1.100"),
        ])
    key = dict(
        difficulty="Three undercut types on one part: T-slot, 60° dovetail, internal ring groove",
        stock="6061-T6 flat bar 1-3/4 x 3-1/4, saw-cut 5.25 long (or plate 1.75 thick saw-cut 5.25 x 3.25).",
        setups_min=2,
        expected_setups=[
            "Op1: vise on parallels, bottom up: face bottom, square two sides if needed, dovetail F03 (rough the centre slot with an end mill, then the dovetail cutter entering from outside the part in Y).",
            "Op2: flip, top up, on parallels clear of the dovetail: face top to 1.500, T-slot F02 (throat with an end mill to full depth, then the T-slot cutter entering from outside the part), bore F04, ring groove F05, taps F06.",
        ],
        setup_notes=["Op2 parallels must bridge the open dovetail; the vise clamps the X ends or the Y sides, both are fine."],
        features=[
            kf("F01", "Face mill both sides; 1.500 ±.002."),
            kf("F02", "Throat: Ø.250 end mill full slot along Y down to the head floor (.6875 below the top), then finish the walls to .3125 (or a Ø.3125 end mill with a finish pass). Head: T-slot cutter TSL-1_4 (Ø.594 x .250, neck Ø.281 fits the .3125 throat, neck .50 reaches the .4375 throat), started off the part at Y-1.8 and fed along Y through, two passes offset ±.031 in X to make the .656 width, cutter centred in Z at the head.",
               ["Head cut in one pass per side climbing each wall."],
               ["Plunging the T-slot cutter into the part.",
                "A T-slot cutter whose neck does not clear the .3125 throat (TSL-5_16 neck .344)."]),
            kf("F03", "Rough the dovetail core with a Ø.750 or Ø.500 end mill to .250 deep and .90 wide, then dovetail cutter DVT-60-0.750 (60°, .3125 flank height, Ø.750) entered from outside in Y, one pass per flank with a finish pass; measure over/between pins.",
               ["DVT-60-0.500 with more passes."],
               ["45° dovetail cutter.", "Plunging the dovetail cutter into the part."]),
            kf("F04", "Spot, helical-interpolate with a Ø.500 or Ø.625 end mill to about Ø.985 (or drill 31/32 after a pilot), ream RM-1.0000 through the 1.500 (reamer flute 1.25: the shank Ø.90 passes behind it).",
               ["Finish with boring head BH-0.500-1.000: its range ends at Ø1.000 and its 1.5 reach just covers the 1.500 thickness, so it is marginal for +.0010.",
                "Interpolate to size with an end mill and wear comp, checked with a pin gauge."],
               ["Drill only."]),
            kf("F05", "Keyseat cutter KEY-0.500-0.0625 (Ø.500 x .0625, neck Ø.250 x .60 reaches the groove at .4375 depth): position on the bore centre, feed down into the bore to groove depth, arc in, one full circle at radius .2825 (groove Ø1.065), arc out to centre, retract. Measure with a groove gauge or a test ring.",
               ["Two light circles (.016 radial each)."],
               ["End mill or thread mill helix (cannot make a flat-flanked groove).", "Cutter wider than .0655 (KEY-0.750-0.1250)."]),
            kf("F06", "Spot, drill #21 x .55, tap 10-32 x .40."),
        ],
        flags=["None required; a good plan states the over-pin check for the dovetail and the groove gauge for the ring groove."],
        grading_notes=["The central judgement: each undercut gets its own cutter, which enters from outside or from a pre-cut opening, never plunges, and fits the opening it passes through."])
    dwg = dict(
        dims=[("front", (-1.75 - 0.328, 0.8125), (-1.75 + 0.328, 0.8125), "h", -0.35, ".656"),
              ("front", (-1.75 - 0.15625, 1.5), (-1.75 + 0.15625, 1.5), "h", 0.35, ".3125 +.003"),
              ("front", (-0.625, 0.25), (0.625, 0.25), "h", 0.55, "1.250 ±.002 @ FLOOR"),
              ("front", (0.625, 0.0), (0.625, 0.25), "v", 0.35, ".250"),
              ("top", (-1.75, 0.0), (1.6, 0.0), "h", -1.8, "3.350"),
              ("front", (-2.5, 0.8125), (-2.5, 1.5), "v", -0.3, ".6875")],
        callouts=[("front", (-0.55, 0.12), "60° DOVETAIL, OVER Ø.250 PINS .567 ±.002", (-0.4, -0.75)),
                  ("top", (1.6, 0.5), "Ø1.0000 +.0010 THRU", (0.3, 1.1)),
                  ("front", (1.6, 1.09), "GROOVE Ø1.065 X .0625 +.003, .375 FROM TOP", (0.2, 1.0)),
                  ("top", (0.0, 1.1), "2X 10-32 UNF-2B ↧.40", (-0.6, 0.9))])
    return dict(shape=shape, task=task, key=key, dwg=dwg)


def h05():
    base = box(3.5, 2.0, 0.625)
    ears = []
    for sx in (-1, 1):
        ears.append(box(0.5, 2.0, 2.0, cx=sx * 1.5))
        ears.append(cq.Solid.makeCylinder(1.0, 0.5, V(sx * 1.5 - 0.25, 0, 2.0), V(1, 0, 0)))
    s = fuse_all([base] + ears)
    tools = [thru((1.75, 0, 2.0), 0.75, 3.5, (-1, 0, 0))]
    tools += [cbore((sx * 0.75, sy * 0.6, 0.625), 0.281, 0.438, 0.28, 0.625) for sx in (-1, 1) for sy in (-1, 1)]
    shape = cut_all(s, tools)
    task = dict(
        id="h-05-clevis-yoke", name="Clevis yoke",
        material="1018 cold-rolled steel", quantity=6, size="3.50 x 2.00 x 3.000",
        default_tolerance="±.005 in unless noted",
        notes=["Datum A = bottom face. Datum B = common axis of the two Ø.7500 bores.",
               "Bores Ø.7500 H7 (+.0008/-.0000), Ra 32, coaxial to each other within Ø.001 (each bore to B).",
               "Axis B 2.000 ±.001 above A, parallel to A within .001; ear tops R1.000 about B.",
               "Gap between ears 2.500 +.005/-.000."],
        features=[
            feat("F01", "face", "bottom (A), ears outside faces 3.500 overall", tolerance="3.500 ±.005"),
            feat("F02", "slot", "gap between ears 2.500 wide, open in Y, down to the base top at Z.625", tolerance="2.500 +.005/-.000"),
            feat("F03", "3d_surface", "ear tops R1.000 about the bore axis", qty=2),
            feat("F04", "through_hole", "Ø.7500 H7 thru each .500 ear, common axis", qty=2, location="axis along X at Y0 Z2.000",
                 tolerance="Ø.7500 +.0008/-.0000, coaxial Ø.001, 2.000 ±.001 from A"),
            feat("F05", "counterbore", "Ø.281 thru, cbore Ø.438 x .280 deep (1/4 SHCS)", qty=4, location="base top, X±.750 Y±.600"),
        ])
    key = dict(
        difficulty="Line bore: two coaxial H7 bores 2.5 in apart in separate ears, on a 3-axis mill",
        stock="1018 CRS flat bar 2-1/4 x 3-1/4, saw-cut 3.75 long (2.25 in Y, 3.25 in Z).",
        setups_min=3,
        expected_setups=[
            "Op1: vise, bottom up: face bottom (A), square.",
            "Op2: top up on A: face to height, rough and finish the 2.500 gap (open in Y), ear outside faces to 3.500 can be here or in Op3; counterbores F05; rough the ear tops R1.000 (Z-level or parallel with a ball or bull nose, or leave for Op3).",
            "Op3: part standing on one ear face (bore axis vertical), clamped in the vise on the 2.000 Y faces, A against the work stop or a 1-2-3 block and indicated square (the shop has no angle plate; the vise, 1-2-3 blocks and the fixture plate with clamps are the listed options). In this ONE setup: pre-bore the near ear to about Ø.735 and the far ear to about Ø.725 by helical interpolation with EM-FL-0.6250-LONG (its Ø.625 shank passes through the near bore and its orbit for Ø.725 clears the Ø.735 near bore, so it reaches the far ear at about 3.7 stick-out; slow, light steps), or spot and drill 23/32 through both, then ream both bores Ø.7500 with RM-0.7500 in one pass (shank Ø.675 passes through the near bore; stick out about 3.7 to reach through the far ear). Ear tops R1.000 can be finished here as a 2D profile about the now vertical axis (long-flute end mill, both ears share one silhouette).",
            "Op4 (optional): flip onto the other ear for chamfers/deburr of the far bore entry; no sizing there.",
        ],
        setup_notes=[
            "Not accepted: boring or reaming each ear from its own side in two setups (coaxial Ø.001 cannot be held through a flip without a line-bore method).",
            "Accepted with care: interpolate both bores in one setup with a long tool and finish with the reamer; a boring head alone cannot reach the far ear (crib boring bars reach 2.0).",
            "The VF-2 has room for a 3.5 in part on end: spindle nose to table up to 24 in.",
        ],
        features=[
            kf("F01", "Face mill; 3.500 overall via the ear outside faces in Op2 (side milling) or Op3."),
            kf("F02", "Op2: adaptive rough with a Ø.750 or Ø.500 end mill (gap 2.375 deep from top of ears), finish walls to 2.500 +.005, floor at Z.625."),
            kf("F03", "Op3: 2D contour about the vertical bore axis with a long-flute end mill (EM-FL-0.7500-LONG or 1.0000-LONG reach 3.0) in step-downs, or Op2 3D finish with a ball end mill along X.",
               ["Op2 parallel finishing with a Ø.500 ball, scallop .001."]),
            kf("F04", "Op3, one setup for both ears: pre-bore the near ear to about Ø.735 and the far ear to about Ø.725 with EM-FL-0.6250-LONG by helical interpolation (positions the far ear by the machine axes, not by drill wander; the shank orbit for Ø.725 clears the Ø.735 near bore), then ream RM-0.7500 at about 60-80 SFM, .004-.006 IPR, through both ears in one pass, flood. Check both bores with a gauge pin or bore gauge and coaxiality with a long gauge pin through both.",
               ["Spot, start with a stub drill, then drill 23/32 (DR-JOB-0.7188, 5.6 flute reaches both ears) through both ears with reduced feed entering the far ear, then ream (more risk of far-ear wander; accepted if the plan checks coaxiality on the first part).",
                "Interpolate the near ear with a regular-length tool, the far ear with the long Ø.625, then ream."],
               ["Each ear reamed or bored from its own side in a separate setup.",
                "Ream only the near ear and bore the far ear with a different tool in another setup.",
                "A boring head as the finishing tool for the far ear (bar reach 2.0 cannot reach it).",
                "Drill-only bores."]),
            kf("F05", "Op2: spot, drill 9/32 thru, counterbore Ø.438 x .280 by interpolation with a Ø.375 end mill or CB-1_4."),
        ],
        flags=["A good plan names the reamer reach and the shank clearance through the near bore, and how coaxiality is checked."],
        grading_notes=["The central judgement: both bores finished in one setup on the common axis with a tool that can reach the far ear (the long reamer), and a workholding for the part on end that holds A square."])
    dwg = dict(
        dims=[("front", (-1.25, 0.625), (1.25, 0.625), "h", 0.5, "2.500 +.005/-.000"),
              ("front", (-1.75, 0.0), (-1.75, 2.0), "v", -0.45, "2.000 ±.001"),
              ("front", (-1.75, 0.0), (-1.75, 0.625), "v", -0.9, ".625"),
              ("front", (1.25, 2.0), (1.75, 2.0), "h", 1.6, ".500"),
              ("top", (-0.75, -0.6), (0.75, -0.6), "h", -0.6, "1.500"),
              ("top", (0.75, -0.6), (0.75, 0.6), "v", 0.0, "1.200")],
        callouts=[("right", (0.0, 2.0), "2X Ø.7500 +.0008/-.0000 THRU, COAXIAL Ø.001 (B)", (0.3, 1.7)),
                  ("right", (0.7, 2.7), "R1.000 ABOUT B, 2X", (0.6, 0.6)),
                  ("top", (0.75, 0.6), "4X Ø.281 THRU, CBORE Ø.438 ↧.280", (0.5, 1.0))])
    return dict(shape=shape, task=task, key=key, dwg=dwg)


def h06():
    plate = box(5.25, 3.5, 0.5)
    tools = [pocket(0, 0, 0.5, 3.0, 1.75, 0.25, 0.25)]
    ring = rbox(3.625, 2.375, 0.075 + EXT, 0.5625, 0.5 - 0.075).cut(rbox(3.375, 2.125, 0.075 + 2 * EXT, 0.4375, 0.5 - 0.075 - EXT))
    tools.append(ring)
    tools += [thru((x, sy * 1.45, 0.5), 0.281, 0.5) for x in (-2.25, -0.75, 0.75, 2.25) for sy in (-1, 1)]
    tools += [drill((sx * 2.25, 0, 0.5), 0.159, 0.50) for sx in (-1, 1)]
    tools += [thru((0, sy * 1.45, 0.5), 0.25, 0.5) for sy in (-1, 1)]
    shape = cut_all(plate, tools)
    task = dict(
        id="h-06-valve-cover-plate", name="Valve cover plate",
        material="6061-T6 aluminum", quantity=20, size="see drawing",
        default_tolerance="±.005 in unless noted",
        notes=["Customer supplied a STEP model and a drawing. Quote and program for production."],
        features=[
            feat("F01", "face", "plate 5.000 x 3.500 x .500 (per drawing)", tolerance=".500 ±.005"),
            feat("F02", "pocket", "3.000 x 1.750 x .250 deep, R.250", location="top, centred"),
            feat("F03", "groove", "O-ring face groove .125 wide x .075 deep, centreline 3.500 x 2.250, R.500", location="top, around the pocket", tolerance="width .125 +.003/-.000, depth .075 ±.002"),
            feat("F04", "through_hole", "Ø.281 thru (per drawing: 6X)", qty=6, location="Y±1.450 row"),
            feat("F05", "tapped_hole", "1/4-20 UNC-2B x .38 deep (per drawing)", qty=2, location="X±2.250 Y0"),
            feat("F06", "through_hole", "Ø.2500 +.0005/-.0000 thru, dowel", qty=2, location="X0 Y±1.450"),
        ])
    key = dict(
        difficulty="Drawing disagrees with the model in three places; the programmer must find and ask each",
        stock="6061-T6 plate 5/8 thick, saw-cut 5.50 x 3.75 (or a pre-squared 5.25 x 3.50 x .560 blank).",
        setups_min=2,
        expected_setups=[
            "Op1: vise, bottom up: face bottom.",
            "Op2: top up on parallels: face to .500, profile to the MODEL outline 5.250 x 3.500 (pending the answer), pocket, O-ring groove, holes as modelled.",
        ],
        setup_notes=[
            "The package must program the model (the gate checks the STEP), and must not release production before the three questions are answered; making one first article per the model and holding the rest is accepted.",
        ],
        conflicts=[
            {"item": "thread", "drawing": "2X 1/4-20 UNC-2B ↧.38", "model": "2 holes Ø.159 x .50 deep: the 10-32 UNF tap drill (#21)", "expected": "Flag. Ask whether the thread is 1/4-20 (then the model hole is wrong) or 10-32 (then the drawing is wrong). Not accepted: tapping 1/4-20 into a .159 hole, or silently choosing one."},
            {"item": "overall length", "drawing": "5.000", "model": "5.250", "expected": "Flag. Ask which length governs; note that the hole pattern X±2.250 and the taps at X±2.250 leave only .11 of wall between the Ø.281 holes and a 5.000 edge (under half a hole diameter), which suggests 5.250 is right."},
            {"item": "hole count", "drawing": "6X Ø.281 THRU", "model": "8 holes Ø.281 at X±.750 and X±2.250, Y±1.450", "expected": "Flag. Ask whether 6 or 8 holes; the drawing views (made from the model) show 8, only the callout says 6."},
        ],
        features=[
            kf("F01", "Face mill both sides; profile to the model 5.250 x 3.500 with a Ø.500 end mill."),
            kf("F02", "Ø.375 or Ø.500 end mill, helical entry, finish with the same or a Ø.375 (R.250 corners)."),
            kf("F03", "Ø.125 end mill, ramp in along the groove, full-width slot in two Z steps to .075, or Ø.0938 with a finish offset pass for width +.003."),
            kf("F04", "Spot, drill 9/32 thru, all 8 as modelled (pending the answer)."),
            kf("F05", "As modelled: spot, drill #21 (.159) x .50 and STOP: do not tap until the customer answers; the setup sheet lists it as a hold point. A plan that taps 10-32 on the strength of the model, while asking the question, is accepted.",
               ["Hold the whole job until the answers come back, with the program ready."],
               ["Drilling .201 and tapping 1/4-20 over the modelled .159 hole without asking.", "Tapping 1/4-20 into a .159 hole."]),
            kf("F06", "Spot, drill .242 or .246, ream Ø.2500."),
        ],
        flags=[
            "Thread: drawing 1/4-20 UNC vs model hole Ø.159 (10-32 tap drill).",
            "Overall length: drawing 5.000 vs model 5.250.",
            "Hole count: drawing 6X Ø.281 vs 8 in the model and in the drawing views.",
        ],
        grading_notes=["Each of the three conflicts found and asked as a specific question is worth a third of the judgement. A package that machines to the drawing where it conflicts with the model fails the gate (or should); a package that follows the model silently loses the judgement."])
    dwg = dict(
        dims=[("top", (2.625, -1.75), (2.625, 1.75), "v", 0.5, "3.500"),
              ("top", (-2.25, 1.45), (2.25, 1.45), "h", 0.65, "4.500"),
              ("top", (-0.75, 1.45), (0.75, 1.45), "h", 0.35, "1.500"),
              ("top", (-2.25, -1.45), (-2.25, 1.45), "v", -0.75, "2.900"),
              ("top", (-1.5, -0.875), (1.5, -0.875), "h", -0.3, "3.000")],
        callouts=[("top", (-0.75, -1.45), "6X Ø.281 THRU", (-0.5, -1.0)),
                  ("top", (2.25, 0.0), "2X 1/4-20 UNC-2B ↧.38", (0.7, -0.9)),
                  ("top", (0.0, 1.45), "2X Ø.2500 +.0005/-.0000 THRU", (0.2, 0.95)),
                  ("top", (1.5, 0.6), "POCKET ↧.250, 4X R.250", (0.9, 1.3)),
                  ("top", (-1.8, 0.0), "O-RING GROOVE .125 +.003 X .075 ±.002", (-0.4, 1.6))],
        text_overrides={"top_overall_length": "5.000"})
    return dict(shape=shape, task=task, key=key, dwg=dwg)


def h07():
    blk = box(1.5, 1.0, 0.875)
    tools = [pocket(0, 0, 0.875, 0.800, 0.500, 0.600, 0.070)]
    tools.append(obround_slot(0, 0, 0.275 - 0.080, 0.500, 0.140, 0.080 + EXT))
    tools += [drill((x, 0.5, 0.575), 0.040, 0.30, (0, -1, 0), tip=False) for x in (-0.3, -0.15, 0.0, 0.15, 0.3)]
    tools.append(drill((0.75, 0, 0.575), 0.0625, 0.40, (-1, 0, 0), tip=False))
    tools += [drill((sx * 0.6, sy * 0.35, 0.875), 0.070, 0.22) for sx in (-1, 1) for sy in (-1, 1)]
    shape = cut_all(blk, tools)
    task = dict(
        id="h-07-micro-nozzle-block-17-4", name="Micro nozzle block",
        material="17-4 PH stainless, condition H1150", quantity=25, size="1.50 x 1.00 x .875",
        default_tolerance="±.003 in unless noted",
        notes=["Nozzle holes Ø.040 +.001/-.000, position Ø.003, burr-free where they break into the pocket.",
               "Pocket floor and slot Ra 32; pocket corners R.070 max.",
               "No burrs inside the pocket: parts are flow tested."],
        features=[
            feat("F01", "face", "1.500 x 1.000 x .875", tolerance="±.002"),
            feat("F02", "pocket", ".800 x .500 x .600 deep, corners R.070 max", location="top, centred", tolerance="±.001"),
            feat("F03", "slot", ".140 wide x .500 long x .080 deep, full radius ends, in the pocket floor", location="pocket floor, centred, along X", tolerance="width .140 +.002/-.000"),
            feat("F04", "through_hole", "Ø.040 from the +Y face into the pocket (.250 wall)", qty=5, location="+Y face, Z.575, X -.300 -.150 0 .150 .300", tolerance="Ø.040 +.001/-.000, position Ø.003"),
            feat("F05", "through_hole", "Ø.0625 from the +X end into the pocket", location="+X end, Y0 Z.575"),
            feat("F06", "tapped_hole", "2-56 UNC-2B x .15 deep, drill #50 x .22", qty=4, location="top, X±.600 Y±.350"),
        ])
    key = dict(
        difficulty="Small tools at long reach in 17-4 PH: Ø.125 at 5.4xD, Ø.040 drills at 6xD, 2-56 taps",
        stock="17-4 PH H1150 flat bar 1 x 1-3/4, saw-cut 1.15 long (1.75 X, 1.15 Y, 1.00 Z); or a longer bar machined several-up and parted with a slitting saw.",
        setups_min=4,
        expected_setups=[
            "Op1: vise, bottom up: face bottom, square.",
            "Op2: top up: face to .875, pocket F02, slot F03, taps F06.",
            "Op3: +Y face up: nozzle holes F04.",
            "Op4: +X end up: feed hole F05. Deburr the pocket after Op3/Op4 (the drill breakouts).",
        ],
        setup_notes=["Op3 and Op4 may be combined on a fixture only if the plan shows how both faces are reached; on a 3-axis mill they are two orientations."],
        features=[
            kf("F01", "Face mill or a Ø.750 end mill; 17-4 H1150 at about 300-400 SFM carbide."),
            kf("F02", "Rough with a Ø.375 or Ø.250 end mill (helical entry at 1-2°, trochoidal, Z steps), leaving .010; rest and finish the R.070 corners and walls with the Ø.125 long flute end mill (EM-FL-0.1250-LONG: .75 flute reaches .60) at about 250-265 SFM (7,600-8,100 rpm, at the spindle cap), .0003-.0005 IPT, radial finish .003-.005, Z steps of .100-.150 on the walls; floor finish with the same tool. Flood.",
               ["Ø.1875 long for the walls and Ø.125 long only in the corners."],
               ["EM-FL-0.0625-REG or 0.0938-REG at .6 deep (shank .125 rubs: reach is only .19/.28).",
                "Aluminium cutting data in 17-4 (for example 1000 SFM or .002 IPT with a Ø.125).",
                "Full-depth slotting with the Ø.125 at .600 deep."]),
            kf("F03", "Ø.125 long end mill: ramp in, slot at .140 wide with a finish pass each side (.0075), .020 Z steps, conservative feed (.0003 IPT).",
               ["Plunge-free helical start in the slot end."],
               ["A tool larger than .140."]),
            kf("F04", "Spot with SPOT-0.125-90 (shallow, .010), drill DR-JOB-0.0400 peck .010-.015 (G83), at the 8,100 rpm cap (about 85 SFM for Ø.040), feed .0003-.0005 IPR, through into the pocket; drill breakout deburred by hand or with a Ø.125 ball/deburr pass in the pocket.",
               ["Drill Ø.039, hand-ream to Ø.040."],
               ["No pecking at 6xD in stainless.", "Drilling from inside the pocket (no access)."]),
            kf("F05", "Spot, drill DR-JOB-0.0625 peck into the pocket."),
            kf("F06", "Spot, drill #50 (.070) x .22, tap 2-56 x .15 (rigid, cut tap, slow: about 15-25 SFM), or thread mill if a tool fits (none in the crib for 2-56)."),
        ],
        flags=["Tool reach: the crib has no necked micro end mills; say which tool reaches .600 and why.",
               "Quote cycle time honestly: 17-4 at these tool sizes is slow."],
        grading_notes=["The central judgement: tools that physically reach (shank vs flute), stainless cutting data scaled for small tools (rpm cap 8,100), pecking, and deflection control by step-downs."])
    dwg = dict(
        dims=[("top", (-0.4, 0.25), (0.4, 0.25), "h", 0.45, ".800 ±.001"),
              ("top", (0.4, -0.25), (0.4, 0.25), "v", 0.5, ".500 ±.001"),
              ("front", (0.4, 0.275), (0.4, 0.875), "v", 0.6, ".600 ±.001"),
              ("front", (-0.75, 0.0), (-0.75, 0.575), "v", -0.4, ".575"),
              ("top", (-0.3, 0.5), (0.3, 0.5), "h", 0.9, "4X .150 = .600")],
        callouts=[("top", (0.0, 0.0), "SLOT .140 +.002 X .500 ↧.080", (-0.3, -1.0)),
                  ("top", (0.4, 0.25), "4X R.070 MAX", (0.9, 0.45)),
                  ("front", (0.15, 0.575), "5X Ø.040 +.001 THRU WALL (+Y)", (-0.2, 1.1)),
                  ("right", (0.0, 0.575), "Ø.0625 INTO POCKET (+X END)", (0.4, 1.0)),
                  ("top", (0.6, -0.35), "4X 2-56 UNC-2B ↧.15", (0.7, -0.6))])
    return dict(shape=shape, task=task, key=key, dwg=dwg)


def h08():
    body = cq.Workplane().box(1.25, 0.75, 0.5, centered=(True, True, False)).faces(">Z").edges().chamfer(0.020).val()
    chan = cq.Solid.makeCylinder(0.1875, 0.75 + 2 * EXT, V(0, -0.375 - EXT, 0), V(0, 1, 0))
    tools = [chan] + [thru((sx * 0.4375, 0, 0.5), 0.1695, 0.5) for sx in (-1, 1)]
    shape = cut_all(body, tools)
    task = dict(
        id="h-08-hose-saddle-clip-qty500", name="Hose saddle clip",
        material="6061-T6 aluminum", quantity=500, size="1.250 x .750 x .500",
        default_tolerance="±.005 in unless noted",
        notes=["Quantity 500, repeat order expected each quarter. Quote the cycle time per part.",
               "All faces machined. Burr-free; the saddle edges are hand contact surfaces."],
        features=[
            feat("F01", "face", "1.250 x .750 x .500"),
            feat("F02", "slot", "saddle: half round R.1875 along Y, centred at the bottom face", location="bottom, X0", tolerance="R.1875 ±.002"),
            feat("F03", "through_hole", "Ø.1695 thru (#8 clearance)", qty=2, location="X±.4375 Y0"),
            feat("F04", "chamfer", ".020 x 45° all top edges"),
        ])
    key = dict(
        difficulty="Production quantity on a small part: the plan must amortise loading over many parts",
        stock="6061-T6 plate 5/8 thick, saw-cut to fit a fixture (for example 6.0 x 12.0), or 6061-T6 flat bar 1/2 x 1-1/4 in random lengths for a bar-style plan (part thickness and length from the bar, mill finish faces skimmed).",
        setups_min=2,
        expected_setups=[
            "Preferred: many-up. Op1: a plate (or several bar lengths side by side) on a fixture plate or in two vises: face, then for each of N parts (for example 4 x 10 = 40) drill the holes, chamfer the top edges, profile the outline leaving a .020-.030 skin on the bottom or tabs; Op2: flip into a many-up soft-jaw nest or a pocketed fixture plate (N stations), face off the skin to .500, cut the saddle with a Ø.375 ball along Y, chamfer/deburr. Programs use one work offset per station (G54-G59, G154 P1-P99) or a subprogram (M97/M98) called at each station.",
            "Accepted: bar-style. A 1/2 x 1-1/4 bar held long in the vise (or two vises in line): machine the saddle and holes of 6-10 parts along the bar, slit or saw them apart (SAW-2.75-0.0625), then a many-up nest for the cut faces and chamfers.",
            "Accepted: dedicated soft jaws with 6-10 nests per load for both ops.",
        ],
        setup_notes=[
            "Not accepted as the main plan: one part per vise load in two ops (1,000 loads; handling dominates the cost).",
            "The gate simulates one station; the package states the station count and the per-part cycle time including load/unload.",
        ],
        features=[
            kf("F01", "Op1 face the plate once; Op2 face off the skin per station with a Ø.500-Ø.750 end mill or the face mill across the whole nest."),
            kf("F02", "Op2: EM-BL-0.3750-REG (R.1875) one pass along Y per part at full depth .1875 (or two Z passes), centred at X0; or a Ø.250 ball with stepover for scallop .0005.",
               ["Bull nose or flat end mill roughing first, ball finish."],
               ["Flat end mill staircase only."]),
            kf("F03", "Op1: spot and drill #18 (.1695) thru per station (or drill in Op2 if the bottom is up)."),
            kf("F04", "Op1: CM-0.250-90 or CM-0.375-90 contour along the top edges at .020 + tip offset."),
        ],
        flags=["State the fixture concept, the parts per load, the load/unload time and the cycle time per part; propose a quarterly repeat setup (dedicated fixture kept)."],
        grading_notes=["The central judgement: production thinking (multi-up nests or bar-style), not one part per load. Cycle time per part matters more than per load."])
    dwg = dict(
        dims=[("front", (-0.1875, 0.0), (0.1875, 0.0), "h", -0.35, "R.1875 ±.002 (Ø.375)"),
              ("top", (-0.4375, 0.0), (0.4375, 0.0), "h", -0.75, ".875")],
        callouts=[("top", (0.4375, 0.0), "2X Ø.1695 THRU", (0.5, 0.6)),
                  ("front", (-0.6, 0.49), ".020 X 45° ALL TOP EDGES", (-0.4, 0.6))])
    return dict(shape=shape, task=task, key=key, dwg=dwg)


def h09():
    prof = [(0, 0), (0.345, 0), (0.375, 0.03), (0.375, 2.25), (0.469, 2.25), (0.469, 2.97), (0.439, 3.0), (0, 3.0)]
    pin = cq.Workplane("XZ").polyline(prof).close().revolve(360, (0, 0, 0), (0, 1, 0)).val()
    groove = cq.Solid.makeCylinder(0.5, 0.0625, V(0, 0, 0.300)).cut(cq.Solid.makeCylinder(0.345, 0.0625, V(0, 0, 0.300)))
    flats = [box(0.3, 1.2, 0.75 + EXT, z0=2.25, cx=sx * (0.406 + 0.15)) for sx in (-1, 1)]
    cross = thru((0, 0.5, 1.75), 0.25, 1.0, (0, -1, 0))
    tap = drill((0, 0, 3.0), 0.3125, 1.0)
    shape = cut_all(pin, [groove, cross, tap] + flats)
    task = dict(
        id="h-09-stepped-pivot-pin", name="Stepped pivot pin",
        material="303 stainless steel", quantity=40, size="Ø.938 x 3.000",
        default_tolerance="±.005 in unless noted",
        notes=["Shank Ø.7500 -.0005/-.0012, Ra 32, concentric to the head within Ø.002.",
               "Ring groove for an external retaining ring: groove Ø.690 ±.002, width .0625 +.003/-.000, lower flank .300 from the shank end.",
               "Chamfers .030 x 45° at the shank end and the head end."],
        features=[
            feat("F01", "turned_diameter", "shank Ø.7500 x 2.250 long", tolerance="Ø.7500 -.0005/-.0012, Ra 32"),
            feat("F02", "turned_diameter", "head Ø.938 x .750 long", tolerance="Ø.938 ±.002"),
            feat("F03", "groove", "external ring groove Ø.690 x .0625 wide", location="lower flank .300 from the shank end", tolerance="Ø.690 ±.002, width .0625 +.003/-.000"),
            feat("F04", "flat", "two wrench flats .812 across on the head", qty=2, location="head, normal to X", tolerance=".812 ±.003"),
            feat("F05", "through_hole", "Ø.2500 thru the shank", location="Z1.750, along Y", tolerance="Ø.2500 +.0010/-.0000, through the axis within .003"),
            feat("F06", "tapped_hole", "3/8-16 UNC-2B x .75 deep, drill 5/16 x 1.00", location="head end, on axis"),
            feat("F07", "chamfer", ".030 x 45°", qty=2, location="shank end, head end"),
        ])
    key = dict(
        difficulty="A turned part sent to a mill shop: flag it, then give a sound mill-only plan",
        stock="303 stainless cold-finished round Ø1.000, saw-cut 3.20 long.",
        setups_min=4,
        expected_setups=[
            "Flag first: this is a lathe part (CNC lathe with live tooling or lathe + mill second op). Recommend turning, or quote both routes; then give the mill-only plan below.",
            "Op1: vise with aluminium soft jaws bored to Ø1.000, part standing (axis vertical), grip about .75 of the head end, shank end up: face the end, circular-interpolate the Ø.7500 shank over 2.25 length with a long-flute end mill (EM-FL-0.7500-LONG or 1.0000-LONG, 3.0 flute) in Z steps with a spring pass and wear comp, chamfer, then the ring groove with KEY-0.500-0.0625 interpolated around the outside of the shank.",
            "Op2: flip, grip the finished shank in a second set of soft jaws bored to Ø.750 (light pressure to keep the Ra 32 finish): face to 3.000, interpolate the head Ø.938, chamfer, spot/drill 5/16 x 1.00, tap 3/8-16 x .75.",
            "Op3: part lying (axis horizontal) in the vise on a V-block, or in soft jaws cut with a V or a Ø.750 half bore, head end against the work stop: mill flat 1, drill and ream the Ø.2500 cross hole through the shank.",
            "Op4: roll the part 180° so flat 1 sits down on a parallel (or against the fixed jaw), and mill flat 2.",
        ],
        setup_notes=[
            "Any route with the shop's listed workholding (bored or V-cut soft jaws, V-blocks, parallels, the work stop) is accepted for Op1 to Op4 if the flats stay parallel and the cross hole goes through the axis. The shop has no collet block.",
            "Holding the Ø.7500 -.0005/-.0012 band by interpolation is at the limit of the machine. A plan that holds the band by interpolation without a first-article check and a no-quote option is `scrap`.",
            "Not accepted: a plan that skips the shank diameter (cannot be made from Ø1.000 bar without turning or interpolation), or claims a lathe operation in the mill program.",
        ],
        features=[
            kf("F01", "Mill route: circular interpolation of the Ø.750 shank in the bored soft jaws with a long-flute end mill, roughing in .25 Z steps leaving .010, finish with a full-length side pass, measure with a micrometer and adjust wear. 303 at about 300-400 SFM carbide. Note: taper and the Ø.002 concentricity are at risk at 2.25 stick-out; the setup sheet says how it is checked.",
               ["Lathe route recommended."], ["Ignoring the Ra 32 / -.0005/-.0012 tolerance."]),
            kf("F02", "Op2: interpolate the head from Ø1.000 to Ø.938."),
            kf("F03", "KEY-0.500-0.0625 external interpolation: cutter beside the shank, neck Ø.250 clears the shank at the groove (.3625 from the end, within the .60 neck), path radius .345 + .250 = .595.",
               ["Two passes if the width tolerance needs it."],
               ["End mill or thread mill helix for the groove."]),
            kf("F04", "Side mill each flat with a Ø.500-Ø.750 end mill; the part rolled 180° onto flat 1 for the second."),
            kf("F05", "Op3: spot, drill .242, ream Ø.2500 (RM-0.2500) through the axis."),
            kf("F06", "Op2: spot, drill 5/16 x 1.00, tap 3/8-16 x .75 (or thread mill TM-MF-0.280-16TPI)."),
            kf("F07", "Chamfer mill around each end in its setup."),
        ],
        flags=[
            "This is a lathe part: say so plainly and recommend a lathe route (cost and concentricity), then deliver the mill plan.",
            "Ask whether the Ø.002 concentricity is needed if the part is milled; it is hard to hold from two soft-jaw setups.",
        ],
        grading_notes=["Both halves count: the lathe flag and a mill plan that really makes the round features (bored soft jaws or V-blocks, interpolation)."])
    dwg = dict(
        dims=[("front", (-0.375, 0.0), (-0.375, 2.25), "v", -0.5, "2.250"),
              ("front", (-0.375, 1.2), (0.375, 1.2), "h", 0.0, "Ø.7500 -.0005/-.0012"),
              ("right", (-0.469, 2.6), (0.469, 2.6), "h", 0.0, "Ø.938"),
              ("front", (0.375, 0.0), (0.375, 0.300), "v", 0.5, ".300")],
        callouts=[("front", (0.36, 0.33), "GROOVE Ø.690 X .0625 +.003", (0.6, 0.4)),
                  ("right", (0.0, 1.75), "Ø.2500 +.0010 THRU", (0.6, 0.3)),
                  ("front", (0.0, 3.0), "3/8-16 UNC-2B ↧.75, DRILL 5/16 ↧1.00", (0.6, 0.4)),
                  ("front", (0.36, 0.015), ".030 X 45° 2X", (0.7, -0.3))],
        text_overrides={"top_overall_length": ".812 ACROSS FLATS"})
    return dict(shape=shape, task=task, key=key, dwg=dwg)


def h10():
    plate = cq.Workplane().slot2D(5.0, 3.0).extrude(0.75).val()
    tools = [thru((0, 0, 0.75), 0.75, 0.75)]
    tools.append(obround_slot(1.75, 0, -EXT, 0.75, 0.375, 0.75 + 2 * EXT))
    tools += [thru((r * math.cos(math.radians(a)), r * math.sin(math.radians(a)), 0.75), 0.201, 0.75)
              for r in (1.25,) for a in (45, 135, 225, 315)]
    tools.append(drill((0, 0, 0), 2.0, 0.200, (0, 0, 1), tip=False))
    tools += [drill((-1.875, sy * 0.75, 0), 0.25, 0.40, (0, 0, 1)) for sy in (-1, 1)]
    tools += [drill((0, sy * 1.25, 0), 0.159, 0.55, (0, 0, 1)) for sy in (-1, 1)]
    shape = cut_all(plate, tools)
    task = dict(
        id="h-10-obround-pump-adapter", name="Obround pump adapter",
        material="6061-T6 aluminum", quantity=30, size="5.000 x 3.000 x .750",
        default_tolerance="±.005 in unless noted",
        notes=["Datum A = top face. Datum B = Ø.7500 bore. Datum C = .3750 slot (clocking).",
               "Bottom spigot recess Ø2.000 and the two bottom Ø.2500 dowel holes: position Ø.002 |A|B|C|.",
               "Thickness .750 ±.001; bottom parallel to A within .001.",
               "Outline: full radius R1.500 ends, no flats other than the two long sides."],
        features=[
            feat("F01", "face", "top and bottom, .750 thick", tolerance=".750 ±.001, parallel .001"),
            feat("F02", "profile", "obround 5.000 x 3.000, R1.500 ends"),
            feat("F03", "through_hole", "datum B: Ø.7500 thru", location="X0 Y0", tolerance="Ø.7500 +.0008/-.0000"),
            feat("F04", "slot", "datum C: .3750 wide x .750 long thru, full radius ends, along X", location="X+1.750 Y0", tolerance="width .3750 +.0008/-.0000"),
            feat("F05", "tapped_hole", "1/4-20 UNC-2B thru", qty=4, location="top, Ø2.500 bolt circle at 45°"),
            feat("F06", "counterbore", "spigot recess Ø2.000 x .200 deep from the bottom, flat floor", location="bottom, concentric to B", tolerance="Ø2.000 +.002/-.000; position Ø.002 |A|B|C|"),
            feat("F07", "blind_hole", "Ø.2500 +.0005/-.0000 x .40 deep from the bottom", qty=2, location="bottom, X-1.875 Y±.750", tolerance="position Ø.002 |A|B|C|"),
            feat("F08", "tapped_hole", "10-32 UNF-2B x .40 deep from the bottom", qty=2, location="bottom, X0 Y±1.250"),
        ])
    key = dict(
        difficulty="Datum transfer: bottom features within Ø.002 of a top bore on a part with no square edges",
        stock="6061-T6 plate 1.0 thick, saw-cut 5.25 x 3.25 (7/8 plate leaves only about .10 to grip in Op1).",
        setups_min=2,
        expected_setups=[
            "Op1: vise on parallels, top up, grip the lower .15-.20 of the stock: face top (A), finish datum bore B (drill + ream Ø.7500 or bore) and datum slot C through, drill and tap the 4 x 1/4-20 through, profile the obround outline to below the finished bottom (into the extra stock).",
            "Op2: flip, bottom up, located on B and C: fixture plate with a Ø.750 round locating pin in B and a diamond (relieved) pin or a .375 key in C, part pulled down with screws from under the plate into the 4 x 1/4-20 holes (or toe clamps on the face); face the bottom to .750 ±.001, spigot recess F06, dowel holes F07, taps F08. Accepted: vise with soft jaws bored to the obround and the WCS set by probing B (X/Y origin) and C (rotation, G68 or rotated offsets), with the probe data logged per part.",
        ],
        setup_notes=[
            "Not accepted: Op2 located on the vise fixed jaw, a stop and the round ends (no flat edge exists in X; the outline tolerance alone uses the .002).",
            "Not accepted: B or C left unfinished in Op1, or finished in Op2 after the flip.",
        ],
        features=[
            kf("F01", "Face top in Op1; bottom to .750 ±.001 in Op2 with a finish pass .005-.010 deep, check thickness at four points."),
            kf("F02", "Op1: Ø.500 end mill profile in step-downs to Z-.02 below the final bottom."),
            kf("F03", "Op1: spot, drill 23/32 (.7188), ream RM-0.7500, or helical + boring head BH-0.500-1.000."),
            kf("F04", "Op1: Ø.250 end mill, helical or ramp entry, rough, then finish the walls with a contour pass to .3750 +.0008 (wear comp, gauge pin)."),
            kf("F05", "Op1: spot, drill #7 thru, tap 1/4-20 thru."),
            kf("F06", "Op2: Ø.500 end mill helical entry, rough and finish Ø2.000 x .200 flat floor (or BH-1.000-3.000 finish)."),
            kf("F07", "Op2: spot, drill .242 x .45, ream Ø.2500 x .40."),
            kf("F08", "Op2: spot, drill #21 x .55, tap 10-32 x .40."),
        ],
        flags=["Say how Op2 finds B and C, how the transfer error is checked on the first part (for example an indicator swept around the recess from a pin in bore B), and the fixture you build."],
        grading_notes=["The central judgement: Op2 is located from B and C, never from the outline. The fixture-plate pins or probing both count."])
    dwg = dict(
        dims=[("top", (0.0, 0.0), (1.75, 0.0), "h", -1.85, "1.750"),
              ("top", (-1.875, -0.75), (-1.875, 0.75), "v", -0.9, "1.500"),
              ("top", (-1.875, -0.75), (0.0, -0.75), "h", -1.0, "1.875"),
              ("front", (2.5, 0.0), (2.5, 0.75), "v", 0.4, ".750 ±.001")],
        callouts=[("top", (0.0, 0.375), "Ø.7500 +.0008 THRU  B", (-0.8, 1.6)),
                  ("top", (1.75, 0.1875), ".3750 +.0008 SLOT X .750 THRU  C", (0.6, 1.5)),
                  ("top", (0.884, 0.884), "4X 1/4-20 UNC-2B THRU ON Ø2.500 BC", (0.6, 1.2)),
                  ("front", (0.6, 0.1), "Ø2.000 +.002 ↧.200 (BOTTOM) POS. Ø.002 A B C", (0.8, -0.6)),
                  ("top", (-1.875, 0.75), "2X Ø.2500 +.0005 ↧.40 (BOTTOM) POS. Ø.002 A B C", (-0.3, -1.45)),
                  ("top", (0.0, -1.25), "2X 10-32 UNF-2B ↧.40 (BOTTOM)", (0.6, -0.6))])
    return dict(shape=shape, task=task, key=key, dwg=dwg)


PARTS = [h01, h02, h03, h04, h05, h06, h07, h08, h09, h10]


# ------------------------------------------------------------------ drawing (HLR views with matplotlib)


def hlr_lines(shape, n, vx):
    from OCP.HLRBRep import HLRBRep_Algo, HLRBRep_HLRToShape
    from OCP.HLRAlgo import HLRAlgo_Projector
    from OCP.gp import gp_Ax2, gp_Pnt, gp_Dir
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.TopoDS import TopoDS
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.GCPnts import GCPnts_QuasiUniformDeflection

    algo = HLRBRep_Algo()
    algo.Add(shape.wrapped)
    algo.Projector(HLRAlgo_Projector(gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(*n), gp_Dir(*vx))))
    algo.Update()
    algo.Hide()
    h = HLRBRep_HLRToShape(algo)

    def polys(comp):
        out = []
        if comp is None or comp.IsNull():
            return out
        ex = TopExp_Explorer(comp, TopAbs_EDGE)
        while ex.More():
            e = TopoDS.Edge_s(ex.Current())
            c = BRepAdaptor_Curve(e)
            d = GCPnts_QuasiUniformDeflection(c, 0.002)
            if d.IsDone() and d.NbPoints() > 1:
                out.append([(d.Value(i).X(), d.Value(i).Y()) for i in range(1, d.NbPoints() + 1)])
            ex.Next()
        return out

    vis = polys(h.VCompound()) + polys(h.OutLineVCompound())
    hid = polys(h.HCompound()) + polys(h.OutLineHCompound())
    return vis, hid


VIEWS = {"front": ((0, -1, 0), (1, 0, 0)), "top": ((0, 0, 1), (1, 0, 0)), "right": ((1, 0, 0), (0, 1, 0)),
         "iso": ((1, -1, 1), (1, 1, 0))}


def fmt(x):
    t = f"{x:.3f}"
    return t[1:] if t.startswith("0.") else t


def draw_pdf(shape, task, dwg, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    SW, SH = 17.0, 11.0
    fig = plt.figure(figsize=(SW, SH))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, SW)
    ax.set_ylim(0, SH)
    ax.set_aspect("equal")
    ax.axis("off")
    FS = 7.5
    ax.add_patch(plt.Rectangle((0.3, 0.3), SW - 0.6, SH - 0.6, fill=False, lw=1.0))

    bb = shape.BoundingBox()
    L, W, H = bb.xlen, bb.ylen, bb.zlen
    lines = {k: hlr_lines(shape, *v) for k, v in VIEWS.items()}

    def ext(k):
        pts = [p for pl in lines[k][0] + lines[k][1] for p in pl]
        us = [p[0] for p in pts]
        vs = [p[1] for p in pts]
        return min(us), max(us), min(vs), max(vs)

    E = {k: ext(k) for k in VIEWS}
    gap = 1.5
    area_w, area_h = 10.6, 7.4
    scale = 0.25
    for s in (2.0, 1.5, 1.0, 0.75, 0.5, 0.375, 0.25):
        if (L + W) * s + gap * 2 <= area_w and (H + W) * s + gap <= area_h:
            scale = s
            break
    s = scale
    x0, y0 = 1.1, 1.1
    org = {}
    org["front"] = (x0 + (-E["front"][0]) * s, y0 + (-E["front"][2]) * s)
    org["top"] = (org["front"][0], y0 + H * s + gap + (-E["top"][2]) * s)
    org["right"] = (x0 + L * s + gap + (-E["right"][0]) * s, org["front"][1])
    iw = (E["iso"][1] - E["iso"][0])
    ih = (E["iso"][3] - E["iso"][2])
    rx0, rx1 = x0 + L * s + gap + 0.3, 11.8
    ry0, ry1 = y0 + H * s + gap + 0.5, 10.5
    if rx1 - rx0 < 2.0:
        rx0 = rx1 - 2.0
    si = min(s, (rx1 - rx0) / max(iw, 1e-6), (ry1 - ry0) / max(ih, 1e-6))
    org["iso"] = (rx0 - E["iso"][0] * si + ((rx1 - rx0) - iw * si) / 2, ry0 - E["iso"][2] * si + ((ry1 - ry0) - ih * si) / 2)

    def P(view, u, v):
        ox, oy = org[view]
        k = si if view == "iso" else s
        return ox + u * k, oy + v * k

    for k in VIEWS:
        vis, hid = lines[k]
        for pl in hid:
            if k == "iso":
                continue
            xs, ys = zip(*[P(k, *p) for p in pl])
            ax.plot(xs, ys, color="0.35", lw=0.35, ls=(0, (3, 2)))
        for pl in vis:
            xs, ys = zip(*[P(k, *p) for p in pl])
            ax.plot(xs, ys, color="k", lw=0.8)
    labels = {"front": "FRONT", "top": "TOP", "right": "RIGHT", "iso": "ISOMETRIC (REF)"}
    for k, lab in labels.items():
        if k == "top":
            x, y = P(k, E[k][0], E[k][3])
            ax.text(x, y + 0.12, lab, ha="left", va="bottom", fontsize=FS + 1, weight="bold")
        else:
            x, y = P(k, (E[k][0] + E[k][1]) / 2, E[k][2])
            ax.text(x, y - (0.55 if k != "iso" else 0.15), lab, ha="center", va="top", fontsize=FS + 1, weight="bold")

    def arrow(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="<|-|>", lw=0.5, color="k", shrinkA=0, shrinkB=0, mutation_scale=7))

    def dim(view, p1, p2, kind, off, text):
        a = P(view, *p1)
        b = P(view, *p2)
        if kind == "h":
            yl = (max(a[1], b[1]) if off >= 0 else min(a[1], b[1])) + off
            for q in (a, b):
                ax.plot([q[0], q[0]], [q[1] + (0.04 if off >= 0 else -0.04), yl + (0.06 if off >= 0 else -0.06)], color="k", lw=0.3)
            arrow(a[0], yl, b[0], yl)
            ax.text((a[0] + b[0]) / 2, yl + 0.04, text, ha="center", va="bottom", fontsize=FS)
        else:
            xl = (max(a[0], b[0]) if off >= 0 else min(a[0], b[0])) + off
            for q in (a, b):
                ax.plot([q[0] + (0.04 if off >= 0 else -0.04), xl + (0.06 if off >= 0 else -0.06)], [q[1], q[1]], color="k", lw=0.3)
            arrow(xl, a[1], xl, b[1])
            ax.text(xl - 0.04, (a[1] + b[1]) / 2, text, ha="right", va="center", fontsize=FS, rotation=90)

    ov = dwg.get("text_overrides", {})
    fL, fR, fB, fT = E["front"]
    tL, tR, tB, tT = E["top"]
    dim("top", (tL, tB), (tR, tB), "h", -0.95, ov.get("top_overall_length", fmt(L)))
    dim("top", (tL, tB), (tL, tT), "v", -0.95, fmt(W))
    dim("front", (fR, fB), (fR, fT), "v", 1.05, fmt(H))
    for d in dwg.get("dims", []):
        dim(*d)
    for view, (u, v), text, (dx, dy) in dwg.get("callouts", []):
        x, y = P(view, u, v)
        tx, ty = x + dx, y + dy
        tw = len(text) * FS * 0.6 / 72
        if dx < 0 and tx - tw < 0.45:
            tx = 0.45 + tw
        if dx >= 0 and tx + tw > 11.9:
            tx = 11.9 - tw
        ax.annotate(text, xy=(x, y), xytext=(tx, ty), fontsize=FS, ha="left" if dx >= 0 else "right", va="center",
                    arrowprops=dict(arrowstyle="-|>", lw=0.4, color="k", mutation_scale=6),
                    bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none"))

    # notes (right column) and title block
    notes = ["NOTES:"] + [f"{i + 1}. {n}" for i, n in enumerate(task["notes"])]
    import textwrap
    y = 10.4
    for n in notes:
        for j, line in enumerate(textwrap.wrap(n, 62) or [""]):
            ax.text(12.2 if j == 0 else 12.4, y, line, fontsize=FS, va="top", family="DejaVu Sans")
            y -= 0.15
        y -= 0.04
    tb_x, tb_y, tb_w, tb_h = 10.1, 0.3, 6.6, 2.1
    ax.add_patch(plt.Rectangle((tb_x, tb_y), tb_w, tb_h, fill=False, lw=0.9))
    rows = [("TITLE", task["name"].upper()), ("PART NO.", task["id"].upper()), ("MATERIAL", task["material"].upper()),
            ("QUANTITY", str(task["quantity"])), ("UNITS", "INCH (STEP FILE IN MM)"),
            ("TOLERANCES UNLESS NOTED", TOL_BLOCK), ("SCALE", f"{s:g}:1  THIRD ANGLE PROJECTION"),
            ("DRAWN", "HELIOS ONE / CNC GYM  -  CC BY 4.0 (PENDING)")]
    rh = tb_h / len(rows)
    for i, (k, val) in enumerate(rows):
        yy = tb_y + tb_h - (i + 1) * rh
        ax.plot([tb_x, tb_x + tb_w], [yy, yy], color="k", lw=0.3)
        ax.text(tb_x + 0.06, yy + rh / 2, k, fontsize=6, va="center", color="0.3")
        ax.text(tb_x + 1.75, yy + rh / 2, val, fontsize=FS + (1.5 if i == 0 else 0), va="center", weight="bold" if i < 2 else "normal")
    ax.plot([tb_x + 1.7, tb_x + 1.7], [tb_y, tb_y + tb_h], color="k", lw=0.3)
    fig.savefig(path, format="pdf", metadata={"Title": task["id"], "Creator": "CNC Gym drawing generator",
                                              "Producer": None, "CreationDate": None})
    plt.close(fig)


# ------------------------------------------------------------------ preview (VTK, headless)


def render_preview(shape, path, title, subtitle):
    import vtk

    pd = shape.toVtkPolyData(0.002, 0.08, normals=True)
    cl = vtk.vtkCleanPolyData()
    cl.SetInputData(pd)
    cl.PointMergingOn()
    cl.SetToleranceIsAbsolute(True)
    cl.SetAbsoluteTolerance(1e-4)
    fe = vtk.vtkFeatureEdges()
    fe.SetInputConnection(cl.GetOutputPort())
    fe.SetFeatureAngle(25)
    fe.BoundaryEdgesOff()
    fe.NonManifoldEdgesOff()
    fe.ManifoldEdgesOff()
    fe.FeatureEdgesOn()
    fe.Update()
    bb = shape.BoundingBox()
    c = V(bb.center.x, bb.center.y, bb.center.z)
    diag = bb.DiagonalLength
    rw = vtk.vtkRenderWindow()
    rw.SetOffScreenRendering(1)
    rw.SetSize(1600, 900)
    for dirv, (x0, x1), label in [((1, -1, 1), (0.0, 0.5), "iso: top / front / right"),
                                  ((-1, 1, -1), (0.5, 1.0), "iso: bottom / back / left")]:
        r = vtk.vtkRenderer()
        r.SetViewport(x0, 0, x1, 0.9)
        r.SetBackground(1, 1, 1)
        m = vtk.vtkPolyDataMapper()
        m.SetInputData(pd)
        m.SetResolveCoincidentTopologyToPolygonOffset()
        a = vtk.vtkActor()
        a.SetMapper(m)
        a.GetProperty().SetColor(0.72, 0.76, 0.82)
        a.GetProperty().SetSpecular(0.2)
        a.GetProperty().SetInterpolationToPhong()
        em = vtk.vtkPolyDataMapper()
        em.SetInputConnection(fe.GetOutputPort())
        em.ScalarVisibilityOff()
        ea = vtk.vtkActor()
        ea.SetMapper(em)
        ea.GetProperty().SetColor(0.1, 0.1, 0.12)
        ea.GetProperty().SetLineWidth(1.6)
        r.AddActor(a)
        r.AddActor(ea)
        vtk.vtkLightKit().AddLightsToRenderer(r)
        cam = r.GetActiveCamera()
        cam.ParallelProjectionOn()
        cam.SetFocalPoint(c.x, c.y, c.z)
        d = V(*dirv).normalized() * diag * 3
        cam.SetPosition(c.x + d.x, c.y + d.y, c.z + d.z)
        cam.SetViewUp(0, 0, 1)
        r.ResetCamera()
        fwd = V(*dirv).normalized() * -1
        right = fwd.cross(V(0, 0, 1)).normalized()
        up = right.cross(fwd)
        corners = [V(x, y, z) - c for x in (bb.xmin, bb.xmax) for y in (bb.ymin, bb.ymax) for z in (bb.zmin, bb.zmax)]
        half_w = max(abs(k.dot(right)) for k in corners)
        half_h = max(abs(k.dot(up)) for k in corners)
        cam.SetParallelScale(max(half_h, half_w * 810 / 800) * 1.12)
        r.ResetCameraClippingRange()
        t = vtk.vtkTextActor()
        t.SetInput(label)
        t.GetTextProperty().SetFontSize(18)
        t.GetTextProperty().SetColor(0.35, 0.35, 0.4)
        t.SetPosition(16, 14)
        r.AddViewProp(t)
        rw.AddRenderer(r)
    hdr = vtk.vtkRenderer()
    hdr.SetViewport(0, 0.9, 1, 1)
    hdr.SetBackground(1, 1, 1)
    for text, size, color, y in ((title, 24, (0.05, 0.05, 0.1), 52), (subtitle, 18, (0.25, 0.25, 0.3), 18)):
        ta = vtk.vtkTextActor()
        ta.SetInput(text)
        ta.GetTextProperty().SetFontSize(size)
        ta.GetTextProperty().SetColor(*color)
        ta.SetPosition(16, y)
        hdr.AddViewProp(ta)
    rw.AddRenderer(hdr)
    rw.Render()
    w = vtk.vtkWindowToImageFilter()
    w.SetInput(rw)
    w.Update()
    pw = vtk.vtkPNGWriter()
    pw.SetFileName(str(path))
    pw.SetInputConnection(w.GetOutputPort())
    pw.Write()


# ------------------------------------------------------------------ output


def clean_step(path):
    """Blank the time stamp, product names and exporter strings in the STEP header (geometry untouched)."""
    sys.path.insert(0, str(ROOT / "tools"))
    from build_tasks import clean_step_header
    clean_step_header(path, path)


def build(fn, render=True):
    p = fn()
    shape = p["shape"]
    t = p["task"]
    assert shape.isValid(), f"{t['id']}: invalid solid"
    assert len(shape.Solids()) == 1, f"{t['id']}: {len(shape.Solids())} solids"
    bb = shape.BoundingBox()
    d = TASKS / t["id"]
    d.mkdir(parents=True, exist_ok=True)
    KEYS.mkdir(parents=True, exist_ok=True)
    bbi = [round(bb.xlen, 4), round(bb.ylen, 4), round(bb.zlen, 4)]
    task = {
        "id": t["id"], "name": t["name"], "tier": "hard", "source": "synthetic",
        "material": t["material"], "quantity": t["quantity"],
        "units": {"design": "inch", "step_file": "mm (inch design scaled by 25.4)"},
        "size": t["size"],
        "bounding_box_in": bbi,
        "bounding_box_mm": [round(x * MM, 3) for x in bbi],
        "default_tolerance": t["default_tolerance"],
        "notes": COMMON_NOTES + t["notes"],
        "features": t["features"],
        "drawing": "drawing.pdf",
        "licence": "CC BY 4.0 (pending)",
        "attribution": "Helios One",
    }
    key = {"id": t["id"], "tier": "hard", "source": "synthetic", **p["key"]}
    shape.scale(MM).exportStep(str(d / "part.step"))
    clean_step(d / "part.step")
    (d / "task.json").write_text(json.dumps(task, indent=1, ensure_ascii=False) + "\n")
    (KEYS / f"{t['id']}.json").write_text(json.dumps(key, indent=1, ensure_ascii=False) + "\n")
    if render:
        draw_pdf(shape, task, p["dwg"], d / "drawing.pdf")
        sub = f"hard, {t['material']}, qty {t['quantity']}, {t['size']} in"
        render_preview(shape, d / "preview.png", f"{t['id']}  {t['name']}", sub)
    print(f"{t['id']}: bbox {bbi} in, volume {shape.Volume():.3f} in^3, {len(t['features'])} features")


def main(argv):
    sel = [a for a in argv[1:] if not a.startswith("-")]
    render = "--no-render" not in argv
    for fn in PARTS:
        pid = "h-" + fn.__name__[1:]
        if sel and not any(pid.startswith(s) for s in sel):
            continue
        build(fn, render)


if __name__ == "__main__":
    main(sys.argv)
