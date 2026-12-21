"""Job folder loading: job.json, tools json, units and per-setup transforms.

All geometry inside the checks is expressed in the job's units ("inch" or "mm").
See checks/README.md for the job.json format.
"""
from __future__ import annotations

import json
import re
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

MM_PER_INCH = 25.4


def unit_factor(src: str, dst: str) -> float:
    """Multiply a length in `src` units by this to get `dst` units."""
    src, dst = _norm_unit(src), _norm_unit(dst)
    if src == dst:
        return 1.0
    return 1.0 / MM_PER_INCH if src == "mm" else MM_PER_INCH


def _norm_unit(u: str) -> str:
    u = u.lower().strip()
    if u in ("in", "inch", "inches"):
        return "inch"
    if u in ("mm", "millimeter", "millimeters", "metric"):
        return "mm"
    raise ValueError(f"unknown unit {u!r}")


# Haas VF-2 defaults, in inches (converted when the job is metric).
MACHINE_DEFAULTS_INCH = {
    "name": "Haas VF-2",
    "max_feed": 650.0,       # cutting feed, per min
    "max_rapid": 1000.0,     # rapid traverse, per min (used for cycle time)
    "max_rpm": 8100.0,
    "home_z_above_stock": 5.0,  # where G28/G53 Z0 is assumed to put the tool tip
}

TOLERANCE_DEFAULTS_INCH = {
    "gouge": 0.002,            # removed below the part surface by more than this = gouge
    "leftover": 0.005,         # material above the part surface by more than this = leftover
    "leftover_area_pct_max": 0.5,  # fail if leftover covers more than this % of the part area ...
    "leftover_max": 0.02,          # ... or any leftover region is taller than this
    "leftover_min_region_cells": 9,  # ... and at least this many grid cells
    "rapid_contact": 0.0005,   # a rapid removing more than this = rapid through stock
    "holder_clearance": 0.0,   # holder must stay this far above material
    "rapid_clearance": 0.039,  # lint: clearance plane = stock top (in WCS) + this (1.0 mm: the metric retract
    #                            convention; .040 flagged 1.0 mm retract planes by 15 um)
    "rapid_side_per_depth": 0.02,  # a rapid that runs down beside stock another tool left (a wall of a cavity, the
    #                            raw side of the blank) needs rapid_clearance sideways + this much per unit of depth
    #                            it runs below the top of that stock [judgment: a rapid is not a cut, so nothing
    #                            proves the wall is where the program put it; a review called .056 beside
    #                            a 2.03 descent crash exposure and .1 the figure to post, and passed .035 over a
    #                            floor: .039 + .02 x 2.03 = .080 lies between the two]
    "neck_clearance": 0.010,   # voxel check: the neck / shank of an undercut cutter (keyseat, T-slot, dovetail)
    #                            closer than this beside a wall is a warning (ASSUMED figure, no book source; the
    #                            voxel grid cannot tell rubbing from a few thousandths of room)
}

SIM_DEFAULTS_INCH = {
    "resolution": 0.01,
    "margin": 0.75,            # grid margin around the stock footprint
    "edge_band_cells": 1,      # gouge/leftover ignore steps narrower than this (vertical walls)
    "arc_tolerance": 0.001,    # chord error when linearizing arcs
    "mesh_tolerance": 0.0005,  # STEP tessellation linear deflection
    "search_tolerance": 0.00002,  # golden-section stop for ball/bull/cone moves with Z change
}

LINT_DEFAULTS = {
    "rapid_below_clearance": "warning",  # Fusion keeps the tool down with G0 in cleared areas; stock_sim still errors on a rapid into material
    "coolant": "warning",
    "below_min_z": "warning",
}


UNDERCUT_DISC = ("slot", "slot_mill", "keyseat", "keyseat_cutter", "woodruff", "t_slot", "tslot", "t_slot_mill",
                 "slitting_saw", "saw")          # a disc on a neck: cuts over its width only
UNDERCUT_DOVETAIL = ("dovetail", "dovetail_mill")  # an inverted cone on a neck
UNDERCUT_LOLLIPOP = ("lollipop", "lollipop_mill")  # a sphere on a neck
# corner-rounding end mills (Fusion "radius mill"): `diameter` is the PILOT, the flat tip below the arc (Fusion's
# and the crib's DC, what Fusion offsets a contour by), `corner_radius` the radius they leave on the edge; the arc
# flares out to diameter + 2 x corner_radius (the body) one corner_radius above the tip
CORNER_ROUND = ("corner_round", "corner_rounding", "corner_rounding_end_mill", "corner_rounding_mill", "radius_mill")
_DOUBLE_ANGLE_RE = re.compile(r"double[- ]angle", re.I)
THREAD_MILL_ALIASES = {"thread_mill", "threadmill", "thread_milling", "thread_mill_single_profile",
                       "single_profile_thread_mill", "multi_form_thread_mill"}
HOLDER_CYLINDERS = 8  # holder/shank profile is simplified to at most this many stacked cylinders


@dataclass
class Tool:
    number: int
    type: str = "flat"          # flat | ball | bull | drill | spot | chamfer | tap | thread_mill | reamer |
                                # boring | face | counterbore | slot | lollipop | dovetail | slitting_saw
    diameter: float = 0.5
    corner_radius: float = 0.0
    flute_length: float = 1.0
    stickout: float = 2.0       # tip to holder face (Fusion LB)
    holder_diameter: float = 1.75
    holder_length: float = 2.0
    holder_segments: list | None = None  # [(height, lower_d, upper_d)] bottom-up from the holder face
    shank_diameter: float = 0.0          # 0 = same as diameter
    shoulder_length: float = 0.0         # where the shank starts above the tip (0 = flute_length)
    point_angle: float = 118.0  # drills / spot / chamfer / countersink (included angle)
    tip_diameter: float = 0.0   # chamfer mills / countersinks: small diameter at the tip
    name: str = ""
    pitch: float = 0.0          # taps / thread mills (job units); 0 = from the name ('20 TPI', 'M8x1.25')
    units: str = "inch"         # job units of the lengths above (set by load_tools)
    # adjustable boring heads (crib rows: DC = the minimum bore, 'bore range a-b' in the description)
    min_bore: float = 0.0       # smallest bore the bar enters (0 = unknown); from crib_min_bore / the description
    max_bore: float = 0.0       # largest bore the head can be set to (0 = unknown)
    set_diameter: float = 0.0   # the size the operator dials (0 = not stated: taken from the modelled bore)
    set_from: str = ""          # where the simulated diameter came from (report note)
    # the non-cutting body between the cutting part and the holder (crib: geometry shoulder-diameter, shaft.segments)
    neck_diameter: float = 0.0  # reduced body straight above the cutting part (0 = none stated)
    neck_length: float = 0.0    # how long it is at that diameter (0 = up to shoulder_length / not stated)
    shaft_segments: list | None = None  # [(height, lower_d, upper_d)] stacked upward from shoulder_length (or the
    #                                     flutes): neck, taper, shank of keyseat / T-slot / dovetail cutters
    taper_angle: float = 0.0    # dovetail cutters: flank angle from the tool axis in degrees (Fusion TA = 90 - the
    #                             dovetail angle); 0 = from the name ('60deg'), else the cutter is not simulated.
    #                             Back-chamfer cutters: the same (45). Double-angle cutters: half the included angle
    #                             of the V tooth (each flank from the plane across the axis)
    crib_code: str = ""         # crib product id (tools.json crib_code): named in the report lines
    lead_diameter: float = 0.0  # face mills with a lead angle (Fusion DCX): the diameter the inserts reach at the
                                # top of the lead; `diameter` (DC) is the flat they face with, `taper_angle` the
                                # lead from the tool axis (45 for a 45 deg face mill)
    verified_by: str = ""       # how the first part is checked where the simulations do not sweep this tool or a
    #                             part of its form (checks.forms): tools.json verified_by; goes to the setup sheet
    # corner-rounding cutters say their two diameters by name (their rows carry no tip_diameter: see corner_round_row)
    pilot_diameter: float = 0.0  # the flat tip the path runs on (= diameter)
    body_diameter: float = 0.0   # where the arc ends, one corner_radius above the tip (= diameter + 2 x corner_radius)

    @property
    def radius(self) -> float:
        return self.diameter / 2.0

    @property
    def kind(self) -> str:
        k = self.type.lower().strip().replace(" ", "_").replace("-", "_")
        if k in THREAD_MILL_ALIASES or ("thread" in k and "mill" in k):
            return "thread_mill"       # thread mills are never taps (they orbit the bore)
        return k

    @property
    def sim_mode(self) -> str:
        """normal: remove material with the full profile; thread: taps/thread mills remove with 0.75 x radius
        (below any tap drill) and any removal is reported; skip: undercut tools a Z-map cannot represent (the
        3D voxel check sweeps those that have an `undercut_form`)."""
        k = self.kind
        if k in ("tap", "thread_mill", "tap_right_hand", "tap_left_hand"):
            return "thread"
        if k in UNDERCUT_DISC or k in UNDERCUT_DOVETAIL or k in UNDERCUT_LOLLIPOP or k == "double_angle":
            return "skip"
        return "normal"

    @property
    def is_double_angle(self) -> bool:
        """A double-angle shank cutter (V tooth, widest at mid height): its own type, or what Fusion and the crib
        list as a "dovetail mill" with 'double-angle' in the name."""
        k = self.kind
        return k == "double_angle" or (k in UNDERCUT_DOVETAIL and bool(_DOUBLE_ANGLE_RE.search(self.name or "")))

    @property
    def double_angle_root_radius(self) -> float:
        """Radius where the two flanks of a double-angle cutter end (top and bottom of the tooth): each flank
        rises tan(taper_angle) per unit of radius from there to the cutting diameter at mid height."""
        ta = math.tan(math.radians(self.taper_angle)) if 0.0 < self.taper_angle < 89.0 else 0.0
        return self.radius - self.flute_length / 2.0 / ta if ta > 0 else -1.0

    @property
    def corner_round_tip_radius(self) -> float:
        """Corner-rounding cutters: radius of the flat tip (pilot) below the arc = `diameter` / 2."""
        return self.radius

    @property
    def corner_round_large_radius(self) -> float:
        """Corner-rounding cutters: radius where the arc ends, one corner_radius above the tip."""
        return self.radius + max(self.corner_radius, 0.0)

    @property
    def geometry_error(self) -> str:
        """Why this tool's stated geometry cannot be what the checks sweep ("" = fine). Corner-rounding cutters:
        no radius. (Fusion's derived "tip-diameter" = DC - 2 RE is negative for many radius mills, its own
        samples included: it is not this cutter's tip and is not read for it.)"""
        if self.kind not in CORNER_ROUND:
            return ""
        if self.corner_radius <= 0:
            return (f"corner-rounding cutter with no corner_radius: it is swept as a flat end mill of its "
                    f"diameter {self.diameter:g} {self.units}")
        return ""

    @property
    def undercut_form(self) -> str | None:
        """What the 3D voxel check sweeps for an undercut cutter, whose head cuts only over its own height
        (flute_length) while neck and shank must stay clear:
        "disc": keyseat / Woodruff / T-slot cutters and slitting saws (a disc of the cutting diameter);
        "dovetail": a dovetail cutter with a known flank angle (a cone that narrows upward from the tip); a
        back-chamfer cutter is the same form at 45 deg (taper_angle);
        "lollipop": a sphere of the cutting diameter on a neck (flute_length = how high the sphere cuts; it must
        reach at least the centre of the ball);
        "double_angle": two cones base to base (V tooth): widest at half the flute length, each flank at
        taper_angle from the plane across the axis;
        None: not an undercut cutter, or a form that is not simulated (a dovetail, back-chamfer or double-angle
        cutter whose angle is not stated, a lollipop shorter than its ball radius)."""
        k = self.kind
        if k in UNDERCUT_DISC:
            return "disc" if self.radius > 0 and self.flute_length > 0 else None
        if k in UNDERCUT_LOLLIPOP:
            return "lollipop" if self.radius > 0 and self.flute_length >= self.radius - 1e-9 else None
        if self.is_double_angle:
            ok = self.radius > 0 and self.flute_length > 0 and self.double_angle_root_radius >= -1e-9
            return "double_angle" if ok else None
        if k in UNDERCUT_DOVETAIL and 0.0 < self.flank_angle < 89.0 and self.dovetail_top_radius > 0:
            return "dovetail"
        return None

    @property
    def flank_angle(self) -> float:
        """Dovetail cutters: flank angle from the tool axis in degrees (0 = not known). `taper_angle`, else the
        dovetail angle in the name ('60deg carbide dovetail cutter', crib code DVT-60-...): 90 - that."""
        if self.kind not in UNDERCUT_DOVETAIL or self.is_double_angle:
            return 0.0              # a double-angle cutter is not a dovetail cone (its taper_angle is the V's)
        if self.taper_angle and self.taper_angle > 0:
            return float(self.taper_angle)
        t = self.name or ""
        if re.search(r"double[- ]angle|back[- ]?chamfer|deburr", t, re.I):
            return 0.0              # '90deg' in the name of a back-chamfer cutter is not a dovetail angle
        m = re.search(r"(\d+(?:\.\d+)?)\s*(?:deg|°)", t, re.I) or re.search(r"\bDVT-(\d+(?:\.\d+)?)-", t)
        if m and 20.0 <= float(m.group(1)) <= 80.0:
            return 90.0 - float(m.group(1))
        return 0.0

    @property
    def dovetail_top_radius(self) -> float:
        """Radius of a dovetail cutter at the top of its flank (flute_length above the tip): the cone narrows
        upward from the cutting diameter by tan(flank angle) per unit height."""
        return self.radius - self.flute_length * math.tan(math.radians(self.flank_angle))

    def thread_pitch(self, units: str | None = None) -> float | None:
        """Thread pitch in the tool's length units: the pitch field, else parsed from the name."""
        units = units or self.units
        if self.pitch and self.pitch > 0:
            return self.pitch
        t = (self.name or "").upper()
        m = re.search(r"(\d+(?:\.\d+)?)\s*TPI", t) or re.search(r"\d[\d/#.]*-(\d+(?:\.\d+)?)(?:\b|\s|UN|NPT)", t)
        if m and 4 <= float(m.group(1)) <= 100:
            return (1.0 if units == "inch" else 25.4) / float(m.group(1))
        m = re.search(r"M\d+(?:\.\d+)?\s*[X×]\s*(\d+(?:\.\d+)?)", t)
        if m and 0.2 <= float(m.group(1)) <= 6:
            return float(m.group(1)) / (25.4 if units == "inch" else 1.0)
        return None

    @property
    def sim_radius(self) -> float:
        """Radius the simulations sweep. Taps: 0.75 x radius (inside the tap drill; any removal = no pre-hole).
        Thread mills are NOT taps: they orbit the bore, so their core is 0.75 x the tooth-root radius
        (radius - 5H/8 of a 60° thread, H = 0.866 P; pitch from the tool, else root = 0.7 x radius).
        Undercut cutters: 0 here (the Z-map does not sweep them); the voxel check sweeps `undercut_form`."""
        mode = self.sim_mode
        if mode == "thread" and self.kind == "thread_mill":
            r = self.radius
            p = self.thread_pitch()
            h = min(0.541266 * p, 0.45 * r) if p else 0.3 * r
            return 0.75 * (r - h)
        if mode == "normal" and self.lead_slope > 0:
            return self.lead_diameter / 2.0       # a face mill with a lead is swept out to its outer diameter
        if mode == "normal" and self.kind in CORNER_ROUND and self.corner_radius > 0:
            return self.corner_round_large_radius  # swept out to where the arc ends (pilot + corner radius)
        return {"normal": self.radius, "thread": 0.75 * self.radius, "skip": 0.0}[mode]

    @property
    def lead_slope(self) -> float:
        """Face mills with a lead angle: rise of the cutting edge per unit of radius between `diameter` (the flat)
        and `lead_diameter` (1.0 for a 45 deg lead); 0 when the row states no lead."""
        if self.kind in ("face", "face_mill") and self.lead_diameter > self.diameter + 1e-9 \
                and 0.0 < self.taper_angle < 89.0:
            return 1.0 / math.tan(math.radians(self.taper_angle))
        return 0.0

    @property
    def sim_flute_length(self) -> float:
        """Height above which removal counts as 'beyond the flute length'. Single-form thread mills have a
        short tooth on a neck narrower than their core path: only the core matters, so the whole reach."""
        if self.kind == "thread_mill":
            return max(self.stickout, self.flute_length)
        return self.flute_length

    @property
    def single_point_bore(self) -> bool:
        """A single-point boring bar: one insert at the tip of a bar that is relieved behind it (shank smaller
        than the cutting diameter). Its `flute_length` is the insert height, but on a pure axial feed the insert
        passes the whole bore, so the bar bores to its full reach (`axial_reach`). Sideways moves keep the insert
        height as the limit, and the bar body must find a pre-bore (stock_sim `boring_bar_in_solid`)."""
        return self.kind in ("boring", "boring_bar") and 0 < self.shank_diameter < self.diameter - 1e-9

    @property
    def relieved_reamer(self) -> bool:
        """A reamer whose body above the flutes is smaller than its cutting diameter (crib: SFDM below DC). On a
        pure axial feed its flutes pass the whole hole and the body follows them down with room all round, so
        the depth limit is the reach, not the flute length (a line bore through two walls, a hole deeper than
        the flutes). A reamer with no shank stated, or a shank as large as the flutes, keeps the flute limit."""
        return self.kind in ("reamer", "machine_reamer") and 0 < self.body_radius < self.radius - 1e-9

    @property
    def axial_reach(self) -> float:
        """Depth limit on a pure axial feed: the reach (stickout) for single-point boring bars and for reamers
        with a body smaller than the flutes, else the flutes."""
        if self.single_point_bore or self.relieved_reamer:
            return max(self.stickout, self.flute_length)
        return self.sim_flute_length

    def body_sections(self):
        """[(offset above the tip, radius, label)] of the non-cutting body between the cutting part and the
        holder, bottom-up: neck, taper (taken at its larger end), shank. From `shaft_segments` (stacked upward
        from shoulder_length, else from the flutes) and the shank above them; else from `neck_diameter` (from
        the flutes up to shoulder_length, or for neck_length) and the shank above it; else the shank alone,
        starting at shoulder_length (0 = at the flutes). Empty when nothing is stated.
        Undercut cutters, whose head cuts over its own height only: a neck is believed only with its length; a
        neck diameter without a length, or no neck at all, takes the shank diameter down to the head (the worst
        credible body); with no shank either there is nothing to check (`undercut_body` says so: a FAIL)."""
        out = []
        z0 = self.flute_length
        shank = self.shank_diameter / 2.0
        if self.undercut_form is not None and self.undercut_body[0] == "assumed":
            return [(z0, shank, "shank")]
        if self.shaft_segments:
            z = max(self.shoulder_length or z0, z0) if self.undercut_form is None else z0
            for h, dl, du in self.shaft_segments:
                r = max(dl, du) / 2.0
                if r > 0 and h > 0 and not (out and abs(out[-1][1] - r) < 1e-9):
                    out.append((z, r, "neck" if not out or (shank > 0 and r < shank - 1e-9) else "shank"))
                z += h
            if shank > 0 and z < self.stickout - 1e-9 and (not out or abs(out[-1][1] - shank) > 1e-9):
                out.append((z, shank, "shank"))
        elif self.neck_diameter > 0:
            out.append((z0, self.neck_diameter / 2.0, "neck"))
            top = z0 + self.neck_length if self.neck_length > 0 else max(self.shoulder_length, z0)
            r = shank if shank > 0 else self.radius
            if top > z0 + 1e-9 and top < self.stickout - 1e-9 and abs(r - out[0][1]) > 1e-9:
                out.append((top, r, "shank"))
        elif shank > 0:
            out.append((max(self.shoulder_length or z0, z0) if self.undercut_form is None else z0, shank, "shank"))
        return out

    @property
    def undercut_body(self) -> tuple[str, str]:
        """For an undercut cutter the voxel check sweeps: (how, what) the checks take as the body above the head.
        how: "stated" (neck with its length, or shaft segments), "assumed" (no neck length: the shank diameter is
        taken from the head up), "missing" (no neck, shaft or shank: nothing above the head is checked), "" (not
        such a cutter). `what` is the sentence the report prints, so it never claims a sweep that did not happen."""
        if self.undercut_form is None:
            return "", ""
        z0, shank, neck = self.flute_length, self.shank_diameter, self.neck_diameter
        if self.shaft_segments:
            return "stated", f"neck and shank from its {len(self.shaft_segments)} shaft segment(s)"
        if neck > 0 and (self.neck_length > 0 or self.shoulder_length > z0 + 1e-9):
            top = self.neck_length if self.neck_length > 0 else self.shoulder_length - z0
            above = f"shank {shank:g}" if shank > 0 else f"the cutting diameter {self.diameter:g} (no shank stated)"
            return "stated", f"neck {neck:g} for {top:g} above the head, then {above}"
        if shank > 0 and neck > 0 and shank > neck + 1e-9:
            return "assumed", (f"neck {neck:g} stated WITHOUT its length, so the shank diameter {shank:g} is taken "
                               f"from the head up (the worst credible body)")
        if shank > 0 and neck <= 0:
            return "assumed", (f"NO neck stated, so the shank diameter {shank:g} is taken from the head up (the "
                               f"worst credible body)")
        if neck > 0 and shank > 0:
            return "stated", f"body {neck:g} from the head up (neck and shank the same)"
        return "missing", ("no shank diameter and no neck length (neck_diameter + neck_length, shaft_segments or "
                           "shank_diameter)")

    @property
    def body_radius(self) -> float:
        """Radius of the body straight above the cutting part (0 = not stated: taken as the cutting radius)."""
        b = self.body_sections()
        return b[0][1] if b else 0.0

    @property
    def bar_body_radius(self) -> float:
        """Radius around the spindle axis that must already be open when a single-point boring bar feeds in:
        the minimum bore of the bar when known, else the bar shank itself. 0 = not a single-point bar."""
        if not self.single_point_bore:
            return 0.0
        d = self.min_bore if 0 < self.min_bore <= self.diameter + 1e-9 else self.shank_diameter
        return d / 2.0

    def profile(self, drill_model: str = "cone"):
        """(kind, a, b) for the simulation kernel.
        kind 0 flat, 1 ball, 2 bull (a = corner radius), 3 cone (a = 1/tan(half angle), b = tip radius),
        5 corner-rounding (a = the radius it leaves, b = radius of the flat tip below the arc = diameter / 2;
        the kernel's R is `sim_radius` = b + a)."""
        t = self.kind
        r = self.radius
        if self.sim_mode != "normal":
            return 0, 0.0, 0.0
        if t in CORNER_ROUND:
            if self.corner_radius <= 0:
                return 0, 0.0, 0.0
            return 5, float(self.corner_radius), float(self.corner_round_tip_radius)
        if self.lead_slope > 0:
            return 3, self.lead_slope, r          # flat of `diameter`, then the lead out to lead_diameter
        if t in ("ball", "ball_end_mill"):
            return 1, r, 0.0
        if t in ("bull", "bullnose", "bull_nose", "torus", "bull_nose_end_mill") or (
                t in ("flat", "flat_end_mill", "face", "face_mill") and self.corner_radius > 0):
            rc = min(max(self.corner_radius, 0.0), r)
            if rc <= 0:
                return 0, 0.0, 0.0
            if rc >= r - 1e-9:
                return 1, r, 0.0
            return 2, rc, 0.0
        if t in ("drill", "spot", "spot_drill", "center", "center_drill", "chamfer", "chamfer_mill",
                 "countersink", "counter_sink") and not (t == "drill" and drill_model == "flat"):
            half = math.radians(max(min(self.point_angle, 179.0), 1.0) / 2.0)
            return 3, 1.0 / math.tan(half), min(self.tip_diameter / 2.0, r)
        return 0, 0.0, 0.0

    def assembly(self):
        """[(offset above tip, radius, label)] cylinders that must stay out of the material: the body sections
        that do not follow the cutting part through its own cut, then the holder.
        - undercut cutters (keyseat, T-slot, dovetail): every body section, neck first: the head cuts over its
          own height only, so whatever stands above it beside the neck or the shank is hit;
        - other tools: the sections wider than the body straight above the flutes (the shank above the neck of
          a long-reach end mill, a shank larger than the cutter). The body straight above the flutes is swept
          with the cut, and material it meets is reported as `beyond_flute_length`."""
        out = []
        under = self.undercut_form is not None
        body = self.body_sections() if under or self.sim_mode == "normal" else []
        if under:
            out += body
        elif body:
            first = min(body[0][1], self.radius)
            out += [b for b in body if b[1] > first + 1e-9]
        elif self.shank_diameter > self.diameter + 1e-9:
            out.append((self.shoulder_length or self.flute_length, self.shank_diameter / 2.0, "shank"))
        out = out[:3]
        bands = []
        if self.holder_segments:
            z = self.stickout
            for h, dl, du in self.holder_segments:
                bands.append([z, z + h, max(dl, du) / 2.0])
                z += h
        elif self.holder_diameter > 0:
            bands.append([self.stickout, self.stickout + self.holder_length, self.holder_diameter / 2.0])
        # merge equal neighbours, then the shortest neighbours (conservative: keep the max radius)
        merged = []
        for b in bands:
            if merged and abs(merged[-1][2] - b[2]) < 1e-9:
                merged[-1][1] = b[1]
            else:
                merged.append(list(b))
        limit = HOLDER_CYLINDERS - len(out)
        while len(merged) > limit:
            i = min(range(len(merged) - 1), key=lambda k: merged[k + 1][1] - merged[k][0])
            a, b = merged[i], merged.pop(i + 1)
            a[1], a[2] = b[1], max(a[2], b[2])
        out += [(b[0], b[2], "holder") for b in merged]
        return out


def corner_round_row(kw: dict) -> dict:
    """A corner-rounding cutter's row says its two diameters under names nobody can misread: `pilot_diameter` (the
    flat tip the path runs on, = diameter) and `body_diameter` (where the arc ends, = diameter + 2 x corner_radius).
    `tip_diameter` goes: for this type it held Fusion's derived DC - 2 RE, which is no diameter of the tool (.124 for
    a cutter with a .312 pilot, negative for most), and a reader took it for the pilot. Rows of other types are left
    as they are. Lengths stay in the row's own units."""
    if str(kw.get("type") or "").lower().strip().replace(" ", "_").replace("-", "_") not in CORNER_ROUND \
            and str(kw.get("fusion_type") or "").lower() != "radius mill":
        return kw
    kw.pop("tip_diameter", None)
    dc = kw.get("diameter")
    if isinstance(dc, (int, float)) and not isinstance(dc, bool):
        re_ = kw.get("corner_radius") if isinstance(kw.get("corner_radius"), (int, float)) else 0.0
        kw["pilot_diameter"] = round(float(dc), 5)
        kw["body_diameter"] = round(float(dc) + 2.0 * max(float(re_), 0.0), 5)
    return kw


FUSION_TYPES = {
    "flat end mill": "flat", "ball end mill": "ball", "bull nose end mill": "bull", "face mill": "face",
    "drill": "drill", "spot drill": "spot", "center drill": "center", "counter sink": "countersink",
    "chamfer mill": "chamfer", "tap right hand": "tap", "tap left hand": "tap", "thread mill": "thread_mill",
    "reamer": "reamer", "counter bore": "counterbore", "boring bar": "boring", "slot mill": "slot",
    "lollipop mill": "lollipop", "dovetail mill": "dovetail", "radius mill": "corner_round",
    "tapered mill": "chamfer",
    "engrave": "chamfer",
}


def _from_fusion(t: dict) -> tuple[dict, str]:
    """Raw Fusion tool JSON (geometry / holder / post-process) or an exported tool list rows -> Tool kwargs."""
    if "geometry" in t:
        g, h, pp = t["geometry"], t.get("holder") or {}, t.get("post-process") or {}
        unit = "mm" if str(t.get("unit", "inches")).startswith("milli") else "inch"
        hunit = "mm" if str(h.get("unit", t.get("unit", "inches"))).startswith("milli") else "inch"
        hf = unit_factor(hunit, unit)
        segs = [(s["height"] * hf, s["lower-diameter"] * hf, s["upper-diameter"] * hf) for s in h.get("segments", [])]
        typ = t.get("type", "flat end mill")
        num = pp.get("number", t.get("number"))
        kw = {"diameter": g.get("DC"), "corner_radius": g.get("RE"), "flute_length": g.get("LCF"),
              "stickout": g.get("LB"), "shank_diameter": g.get("SFDM"), "shoulder_length": g.get("shoulder-length"),
              "tip_diameter": g.get("tip-diameter"), "holder_segments": segs or None, "name": t.get("description", ""),
              "pitch": g.get("TP")}                 # Fusion TP: thread pitch of taps / thread mills
        angle_sig, angle_ta = g.get("SIG"), g.get("TA")
        # the body above the cutting part (the crib: shaft.segments stacked upward from
        # shoulder-length; with no shaft, shoulder-diameter below DC is a neck from the flutes up to shoulder-length)
        shaft = [(s["height"], s["lower-diameter"], s["upper-diameter"]) for s in (t.get("shaft") or {}).get("segments") or []]
        sd, dc, lcf, sl = g.get("shoulder-diameter"), g.get("DC"), g.get("LCF"), g.get("shoulder-length")
        if shaft:
            kw["shaft_segments"] = shaft
            if abs(shaft[0][1] - shaft[0][2]) < 1e-9:
                kw["neck_diameter"], kw["neck_length"] = shaft[0][1], shaft[0][0]
        elif sd and dc and lcf is not None and sl and sd < dc - 1e-6 and sl > lcf + 1e-6:
            kw["neck_diameter"], kw["neck_length"] = sd, sl - lcf
    else:  # an exported tool list: *_in keys, inches
        unit = "inch"
        typ = t.get("type", "flat end mill")
        num = t.get("number")
        segs = [(s["height"], s["lower-diameter"], s["upper-diameter"]) for s in (t.get("holder_segments") or [])]
        kw = {"diameter": t.get("diameter_in"), "corner_radius": t.get("corner_radius_in"),
              "flute_length": t.get("flute_length_in"), "stickout": t.get("stickout_in"),
              "shank_diameter": t.get("shank_diameter_in"), "tip_diameter": t.get("tip_diameter_in"),
              "holder_segments": segs or None, "name": t.get("description") or "", "pitch": t.get("pitch_in")}
        angle_sig, angle_ta = t.get("tip_angle_deg"), None
    kind = FUSION_TYPES.get(str(typ).lower(), str(typ).lower())
    if kind in ("chamfer",) and angle_ta:
        kw["point_angle"] = 2 * angle_ta          # Fusion TA is the half (taper) angle
    elif angle_sig:
        kw["point_angle"] = angle_sig
    if kind == "chamfer" and "point_angle" not in kw:
        kw["point_angle"] = 90.0
    if kind == "dovetail" and angle_ta:
        # Fusion TA of a dovetail mill: flank from the axis (a back-chamfer cutter: 45). Double-angle cutters
        # (also "dovetail mill" in the crib): half the included angle of the V (Tool.undercut_form)
        kw["taper_angle"] = angle_ta
    if kind == "face" and angle_ta and "geometry" in t and (t["geometry"].get("DCX") or 0) > (kw.get("diameter") or 0):
        # a face mill with a lead (45 deg): the inserts cut out to DCX at the top of the lead
        kw["lead_diameter"], kw["taper_angle"] = t["geometry"]["DCX"], angle_ta
    if kind in ("thread_mill", "tap"):
        for k in ("shaft_segments", "neck_diameter", "neck_length"):
            kw.pop(k, None)                       # thread tools are swept by their core (sim_radius)
    kw = {k: v for k, v in kw.items() if v is not None}
    kw["type"] = kind
    kw["number"] = num
    corner_round_row(kw)
    if not kw.get("holder_segments"):
        kw["holder_diameter"] = 0.0  # no holder in Fusion: holder collisions cannot be checked
    return kw, unit


LENGTH_KEYS = ("diameter", "corner_radius", "flute_length", "stickout", "holder_diameter", "holder_length",
               "tip_diameter", "shank_diameter", "shoulder_length", "min_bore", "max_bore", "set_diameter",
               "neck_diameter", "neck_length", "lead_diameter", "pilot_diameter", "body_diameter")
_BORE_RANGE_RE = re.compile(r"bore range\s*(\d*\.\d+|\d+)\s*-\s*(\d*\.\d+|\d+)", re.I)


def _boring_fields(kw: dict, f_inch: float) -> None:
    """Adjustable boring heads: min / max bore from `min_bore` (`crib_min_bore`) / `max_bore` or the crib
    description ('bore range .600-1.000', inches; values of 20 or more are mm), and the dialled `set_diameter`.
    `kw` lengths are already in job units; `f_inch` converts inches to job units."""
    if str(kw.get("type", "")).lower().replace(" ", "_") not in ("boring", "boring_bar"):
        return
    m = _BORE_RANGE_RE.search(str(kw.get("name") or kw.get("description") or ""))
    if m:
        a, b = float(m.group(1)), float(m.group(2))
        k = f_inch if b < 20 else f_inch / MM_PER_INCH
        kw.setdefault("min_bore", a * k)
        kw.setdefault("max_bore", b * k)
    d = float(kw.get("diameter") or 0.0)
    if kw.get("set_diameter"):
        kw.setdefault("min_bore", d)                  # the row still carries the crib DC = minimum bore
        kw["diameter"] = float(kw["set_diameter"])
        kw["set_from"] = "tools.json set_diameter"
    elif kw.get("min_bore") and d > float(kw["min_bore"]) + 1e-9:
        kw["set_diameter"] = d                        # the row's diameter is already the dialled size
        kw["set_from"] = "tools.json diameter"


def load_tools(path: Path, job_units: str) -> dict[int, Tool]:
    """Native tools.json ({"units", "tools": [...]}), a list from an exported tool list, or raw Fusion tool
    JSON (a list, or a library export with "data")."""
    data = json.loads(Path(path).read_text())
    rows = data.get("tools", data.get("data")) if isinstance(data, dict) else data
    file_units = data.get("units", job_units) if isinstance(data, dict) else job_units
    tools = {}
    for t in rows:
        if "geometry" in t or any(k.endswith("_in") for k in t):
            kw, u = _from_fusion(t)
        else:
            kw, u = dict(t), file_units
        f = unit_factor(u, job_units)
        if kw.get("number") is None:
            continue
        num = int(kw.pop("number"))
        for k in LENGTH_KEYS:
            if kw.get(k) is not None:
                kw[k] = float(kw[k]) * f
        if kw.get("holder_segments"):
            segs = []
            for seg in kw["holder_segments"]:
                if isinstance(seg, dict):
                    d = seg.get("diameter")
                    h, dl, du = seg["height"], seg.get("lower-diameter", d), seg.get("upper-diameter", d)
                else:
                    h, dl, du = seg
                segs.append((float(h) * f, float(dl) * f, float(du) * f))
            kw["holder_segments"] = segs
        if kw.get("shaft_segments"):
            segs = []
            for seg in kw["shaft_segments"]:
                if isinstance(seg, dict):
                    d = seg.get("diameter")
                    h, dl, du = seg["height"], seg.get("lower-diameter", d), seg.get("upper-diameter", d)
                else:
                    h, dl, du = seg
                segs.append((float(h) * f, float(dl) * f, float(du) * f))
            kw["shaft_segments"] = segs
        if not kw.get("name") and kw.get("description"):
            kw["name"] = str(kw["description"])
        if not kw.get("name") and kw.get("crib_code"):
            kw["name"] = str(kw["crib_code"])
        if str(kw.get("fusion_type") or "").lower() == "radius mill" and str(kw.get("type") or "").lower() == "flat":
            kw["type"] = "corner_round"           # rows written before the checks swept corner-rounding cutters
        for k in ("pilot_diameter", "body_diameter"):
            kw.pop(k, None)                       # always from diameter and corner_radius, never a second source
        corner_round_row(kw)                      # also a row written before: its tip_diameter is not read
        for k in ("crib_code", "verified_by"):
            if kw.get(k) is not None:
                kw[k] = str(kw[k]).strip()
        if kw.get("pitch") is not None:
            kw["pitch"] = float(kw["pitch"]) * f
        kw["units"] = job_units
        if kw.get("crib_min_bore") is not None and kw.get("min_bore") is None:
            kw["min_bore"] = float(kw["crib_min_bore"]) * f
        _boring_fields(kw, unit_factor("inch", job_units))
        known = {k: v for k, v in kw.items() if k in Tool.__dataclass_fields__}
        tools[num] = Tool(number=num, **known)
    return tools


def rotation_matrix(rot_deg) -> np.ndarray:
    """Extrinsic rotations about X, then Y, then Z (degrees)."""
    rx, ry, rz = (math.radians(a) for a in rot_deg)
    cx, sx, cy, sy, cz, sz = math.cos(rx), math.sin(rx), math.cos(ry), math.sin(ry), math.cos(rz), math.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    M = Rz @ Ry @ Rx
    M[np.abs(M) < 1e-12] = 0.0
    return M


@dataclass
class Setup:
    name: str
    nc_files: list[Path]
    matrix: np.ndarray            # 4x4, part/model coords (job units) -> this setup's WCS
    wcs: str = "G54"
    expect_finish: bool | None = None  # leftover in this setup's view fails (default: single-setup jobs)
    leftover_floor_z: float | None = None  # WCS Z below which material outside the part may stay
    min_tool_z: float | None = None        # WCS Z the tool tip must not go below (parallels, vise)
    initial_stock: str | None = None       # "part": start this setup from the finished part (side setups)
    # In-process stock from an exact upstream simulation (an upstream simulation may write these):
    inprocess_stock: Path | None = None    # .npz {vertices (part coords, job units), faces}: stock at setup start
    stock_boxes: list | None = None        # [[file, line, [lo xyz], [hi xyz]], ...] WCS (job units): the in-process
    #                                        stock box before the op that starts at file:line (faced surfaces, ...)
    voxel_stock: Path | None = None        # set by checks.run, not read from job.json: npz of the stock at the start
    #                                        of this setup from the 3D voxel simulation (stock_sim.voxel_heights)
    holding: dict | None = None            # how the setup is held (WCS, job units), for checks.scrap.seat_faces:
    #                                        seat_z, parallels, parallel_y, stop, soft_jaws, fixture, jaw_height,
    #                                        stop_size. None: not said (the seat is still judged, the jaw faces not)

    def stock_box_at(self, file: str, line: int):
        """In-process stock box (lo, hi) in WCS before NC file:line, or None when not known."""
        best = None
        for f, ln, lo, hi in self.stock_boxes or []:
            if f == file and ln <= line and (best is None or ln >= best[0]):
                best = (ln, lo, hi)
        if best is None:
            return None
        return np.asarray(best[1], float), np.asarray(best[2], float)

    def to_wcs(self, pts: np.ndarray) -> np.ndarray:
        pts = np.asarray(pts, dtype=float)
        return pts @ self.matrix[:3, :3].T + self.matrix[:3, 3]


@dataclass
class Job:
    root: Path
    units: str
    part_path: Path | None
    part_units: str
    stock_min: np.ndarray         # part coords
    stock_max: np.ndarray
    tools: dict[int, Tool]
    setups: list[Setup]
    machine: dict = field(default_factory=dict)
    tol: dict = field(default_factory=dict)
    sim: dict = field(default_factory=dict)
    lint: dict = field(default_factory=dict)
    drill_model: str = "cone"
    intended: dict = field(default_factory=dict)   # job.json "intended": declared cuts the model does not show
    intended_note: str = ""                        # job.json "intended_note": the programmer's reason, shown in the report
    notes: list = field(default_factory=list)      # preparation notes (boring bar set diameters, ...)
    prepared: bool = False
    # job.json "stock": {"air": [{"min": .., "max": ..}]}: boxes of the stock box that hold no material (the opening
    # between two soft-jaw blanks). Each must reach a face of the stock box; part coords, clipped to the box.
    stock_air: list = field(default_factory=list)
    # job.json "scrap": blank that is not the part and is not machined away (a frame the outline cut frees, an
    # offcut a saw takes). Validated entries of checks.scrap.parse; judged in the final 3D comparison.
    scrap: list = field(default_factory=list)
    # job.json "not_cut": boxes (part coords) where a modelled cut is deliberately not made. Validated entries of
    # checks.notcut.parse; leftover wholly inside a box is waived in the final 3D comparison and reported.
    not_cut: list = field(default_factory=list)
    # job.json "left_on_face": thin slabs (part coords) on one face each, with that face's own leftover limit
    # (checks.notcut.parse_left): a one-sided drawing limit without loosening tolerances.leftover for the part.
    left_on_face: list = field(default_factory=list)
    # job.json "past_model": boxes (part coords) where a cut goes past the model inside a toleranced drawing callout
    # (checks.notcut.parse_past); gouge in a box, no deeper than declared, is waived (checks.intended rule 7).
    past_model: list = field(default_factory=list)
    # job.json "blank": the blank the sheet allows (`blank_boxes`: smallest, nominal and largest box), None when
    # none is declared or it could not be read (`blank_errors` then says why; checks.run.blank_report fails it)
    blank: dict | None = None
    blank_errors: list = field(default_factory=list)
    blank_declared: bool = False

    def stock_corners(self) -> np.ndarray:
        lo, hi = self.stock_min, self.stock_max
        return np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])

    def stock_box_wcs(self, setup: Setup):
        """Axis-aligned stock box in the setup WCS (exact for 90-degree rotations)."""
        c = setup.to_wcs(self.stock_corners())
        return c.min(axis=0), c.max(axis=0)


LENGTH_TOL = {"gouge", "leftover", "leftover_max", "rapid_contact", "holder_clearance", "rapid_clearance",
              "neck_clearance"}
LENGTH_SIM = {"resolution", "margin", "arc_tolerance", "mesh_tolerance", "search_tolerance"}
LENGTH_MACHINE = {"max_feed", "max_rapid", "home_z_above_stock"}


def _scaled(defaults_inch: dict, units: str, overrides: dict | None, length_keys) -> dict:
    f = unit_factor("inch", units)
    out = {k: (v * f if k in length_keys else v) for k, v in defaults_inch.items()}
    out.update(overrides or {})
    return out


def _setup_matrix(s: dict, units_factor: float) -> np.ndarray:
    M = np.eye(4)
    if "matrix" in s:
        M = np.array(s["matrix"], dtype=float).reshape(4, 4)
        M[:3, 3] *= units_factor
        return M
    M[:3, :3] = rotation_matrix(s.get("rotation_deg", [0, 0, 0]))
    M[:3, 3] = np.array(s.get("translation", [0, 0, 0]), dtype=float) * units_factor
    return M


def start_stock_sha(job_dir: Path | str, n: int) -> str:
    """sha256 of everything the stock at the start of setup index n (from 0) was made from: job.json with "setups"
    cut to the setups up to and including n (the blank, the units, every earlier setup's placement and holding,
    this setup's own placement), the stock file when "stock" is a path, the tool rows, and the bytes of every NC
    file of the setups before n, in order. `checks run` writes it into check_out/start_stock_<n+1>.npz as
    "job_sha"; a reader that gets another value knows the file is stale, whatever changed (contract S1). A file
    that cannot be read counts as "?": two unreadable states are never told apart as fresh."""
    import hashlib
    root = Path(job_dir)
    h = hashlib.sha256()

    def canon(path: Path) -> bytes:
        try:
            raw = path.read_bytes()
        except OSError:
            return b"?"
        try:
            return json.dumps(json.loads(raw), sort_keys=True, separators=(",", ":")).encode()
        except ValueError:
            return raw
    try:
        data = json.loads((root / "job.json").read_text())
    except (OSError, ValueError):
        return hashlib.sha256(b"?").hexdigest()
    setups = data.get("setups") if isinstance(data.get("setups"), list) else []
    h.update(json.dumps({**data, "setups": setups[:n + 1]}, sort_keys=True, separators=(",", ":"), default=str).encode())
    if isinstance(data.get("stock"), str):
        h.update(b"|stock|" + canon(root / data["stock"]))
    h.update(b"|tools|" + canon(root / str(data.get("tools") or "tools.json")))
    for s in setups[:n]:
        nc = (s or {}).get("nc", []) if isinstance(s, dict) else []
        for f in ([nc] if isinstance(nc, str) else nc):
            try:
                h.update(b"|nc|" + (root / f).read_bytes())
            except OSError:
                h.update(b"|nc|?")
    return h.hexdigest()


def load_job(root: Path | str) -> Job:
    root = Path(root)
    data = json.loads((root / "job.json").read_text())
    units = _norm_unit(data.get("units", "inch"))
    lf = 1.0  # lengths in job.json are in job units

    part = data.get("part")
    part_path = (root / part) if part else None
    part_units = data.get("part_units")
    if part_units is None:
        # OCCT converts STEP files to millimetres on import.
        part_units = "mm" if part_path and part_path.suffix.lower() in (".step", ".stp") else units
    tools = load_tools(root / data.get("tools", "tools.json"), units) if (root / data.get("tools", "tools.json")).exists() else {}

    st = data["stock"]
    if isinstance(st, str):  # path to a json file (e.g. an exported stock box output)
        st = json.loads((root / st).read_text())
    if "stockXLow" in st:  # an exported stock box: inches
        f = unit_factor("inch", units)
        st = {"min": [st["stockXLow"] * f, st["stockYLow"] * f, st["stockZLow"] * f],
              "max": [st["stockXHigh"] * f, st["stockYHigh"] * f, st["stockZHigh"] * f]}
    if "min" in st:
        smin, smax = np.array(st["min"], float), np.array(st["max"], float)
    else:  # size + origin (min corner) in part coords
        smin = np.array(st.get("origin", [0, 0, 0]), float)
        smax = smin + np.array(st["size"], float)
    stock_air = []
    for a in (st.get("air") or []) if isinstance(st, dict) else []:
        lo_a = np.maximum(np.array(a["min"], float), smin)
        hi_a = np.minimum(np.array(a["max"], float), smax)
        if (hi_a - lo_a <= 0).any():
            continue                                  # outside the stock box: nothing to take away
        eps = 1e-6 * float(np.abs(smax - smin).max())
        if not ((lo_a <= smin + eps) | (hi_a >= smax - eps)).any():
            raise ValueError(f"stock.air box {a} lies inside the stock box on every side: an air box must reach a "
                             f"face of the stock box (a closed void cannot be loaded stock)")
        stock_air.append((lo_a, hi_a))
    from . import scrap as _scrap                     # job.json "scrap": ValueError on a malformed declaration
    scrap = _scrap.parse(data.get("scrap"), units, smin, smax)
    from . import notcut as _notcut                   # job.json "not_cut": ValueError on a malformed declaration
    not_cut = _notcut.parse(data.get("not_cut"), units)
    left_on_face = _notcut.parse_left(data.get("left_on_face"), units)
    past_model = _notcut.parse_past(data.get("past_model"), units,
                                    data.get("callouts") if isinstance(data.get("callouts"), dict) else None)

    setups = []
    for i, s in enumerate(data["setups"]):
        nc = s.get("nc", [])
        nc = [nc] if isinstance(nc, str) else nc
        setups.append(Setup(
            name=s.get("name", f"setup{i + 1}"),
            nc_files=[root / p for p in nc],
            matrix=_setup_matrix(s, lf),
            wcs=s.get("wcs", "G54"),
            expect_finish=s.get("expect_finish"),
            leftover_floor_z=s.get("leftover_floor_z"),
            min_tool_z=s.get("min_tool_z"),
            initial_stock=s.get("initial_stock"),
            inprocess_stock=(root / s["inprocess_stock"]) if s.get("inprocess_stock") else None,
            stock_boxes=s.get("stock_boxes"),
            holding=dict(s["holding"]) if isinstance(s.get("holding"), dict) else None,
        ))

    length_tol, length_sim = LENGTH_TOL, LENGTH_SIM
    try:                                              # job.json "blank": never raises, what is wrong is reported
        _bl = _blank({**data, "stock": {"min": smin.tolist(), "max": smax.tolist()}})
    except Exception as exc:
        _bl = (None, [f"blank = {data.get('blank')!r} could not be read ({type(exc).__name__}: {exc})"])
    machine = _scaled(MACHINE_DEFAULTS_INCH, units, data.get("machine"), LENGTH_MACHINE)
    return Job(
        root=root, units=units, part_path=part_path, part_units=_norm_unit(part_units),
        stock_min=smin, stock_max=smax, tools=tools, setups=setups, machine=machine,
        tol=_scaled(TOLERANCE_DEFAULTS_INCH, units, data.get("tolerances"), length_tol),
        sim=_scaled(SIM_DEFAULTS_INCH, units, data.get("sim"), length_sim),
        lint={**LINT_DEFAULTS, **(data.get("lint") or {})},
        drill_model=data.get("drill_model", "cone"),
        intended=dict(data.get("intended") or {}) if isinstance(data.get("intended"), dict) else {},
        intended_note=str(data.get("intended_note") or ""),
        stock_air=stock_air,
        scrap=scrap,
        not_cut=not_cut,
        left_on_face=left_on_face,
        past_model=past_model,
        blank=_bl[0], blank_errors=_bl[1], blank_declared=data.get("blank") is not None,
    )


# ---- the blank the sheet allows: job.json "blank" (job_extra.json "blank") ---------------------------------
# The CAM stock is one box. The blank that reaches the vise is not: a sawn length is off by the saw's tolerance and
# plate or bar arrives inside its mill tolerance. A rapid or an entry placed "just outside" the nominal blank is
# inside a larger one, and a face with little clean-up stays black on a smaller one. `blank_boxes` gives the three
# boxes (smallest, nominal, largest) the checks judge: checks.run.blank_report, checks.stock_sim.BlankWatch.
#
# Size tolerance [minus, plus] per face kind, INCHES. The public checker keeps only the two shop figures (a sawn
# blank, a pre-squared blank); for plate, bar and extrusion a declaration must give "tol" with a "source".
BLANK_KINDS = ("sawn", "plate", "bar", "extrusion", "machined", "hot_rolled")
BLANK_KEYS = ("size", "faces", "tol", "located", "source", "material")
BLANK_LOCATED = ("min", "max", "centre")
BLANK_SAWN = (0.030, 0.030)        # length and width as sawn, plan +/-.030
BLANK_MACHINED = (0.005, 0.005)    # six faces milled, sizes +/-.005
# The least that must be left on a face of the SMALLEST blank for the cut to clean it up, inches (.02 on a raw face,
# .010 on a face the supplier milled).
BLANK_CLEAN_UP = {"sawn": 0.02, "plate": 0.02, "bar": 0.02, "extrusion": 0.02, "hot_rolled": 0.02, "machined": 0.010}
_AL_WORDS = re.compile(r"alu|\b(?:1100|2011|2024|3003|5052|5083|5086|6061|6063|6082|7050|7075)\b", re.I)
_ST_WORDS = re.compile(r"stainless|\b(?:303|304|316|410|416|420|440c?|17-4|15-5)", re.I)
_CS_WORDS = re.compile(r"steel|\b(?:a36|10[0-9]{2}|11[0-9]{2}|12l14|1215|41[0-9]{2}|43[0-9]{2}|8620)\b", re.I)


def blank_material(text) -> str | None:
    """'aluminium' or 'steel' (carbon and alloy steel) from a material's words, None when the tolerance table of
    shop practice has no rows for it (stainless, brass, plastics, cast plate) or nothing is said."""
    t = str(text or "")
    if _ST_WORDS.search(t) or re.search(r"cast|mic-?6|tooling plate", t, re.I):
        return None
    if _AL_WORDS.search(t):
        return "aluminium"
    if _CS_WORDS.search(t):
        return "steel"
    return None


def _upto(rows, v, inclusive=True):
    """Value of the first row whose limit holds v (rows sorted by limit), None beyond the table."""
    for r in rows:
        if v < r[0] - 1e-9 or (inclusive and v <= r[0] + 1e-9):
            return r[1] if len(r) == 2 else r[1:]
    return None


def blank_table(kind: str, size_in: float, material: str | None, bar_in: tuple = ()) -> tuple | None:
    """(minus, plus, source) in INCHES for one axis of a blank whose two faces arrive as `kind`; None when the
    checker has no figure for it (the declaration must then give "tol" with a "source")."""
    if kind == "sawn":
        return (*BLANK_SAWN, "sawn: +/-.030")
    if kind == "machined":
        return (*BLANK_MACHINED, "pre-squared blank: +/-.005")
    return None


def _f(v: float) -> str:
    """A length for a message: no trailing zeros, no -0."""
    s = f"{v:.4f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def blank_boxes(job_json: dict) -> dict | None:
    """The three boxes of the blank the sheet allows (contract C3), from job.json "blank" and "stock".

    None when no blank is declared, and when the declaration cannot be read (`blank_errors` says why and
    checks.run fails the job with BLANK NOT READ). Else, in part coordinates and job units:
      {"smallest": {"min": [x, y, z], "max": [...]}, "nominal": {...}, "largest": {...},
       "tol": {"x": [minus, plus], ...},        signed, on the SIZE along that axis, as used
       "table": {"x": [minus, plus] | None},    what shop practice gives for that kind (None: no row)
       "narrower": ["z", ...],                  axes whose declared "tol" is closer than the table
       "faces": {"x": "sawn", ...}, "located": {"x": "min" | "max" | "centre" | None}, "size": [...],
       "sources": {"x": "<where the tolerance used comes from>"}, "table_sources": {"x": "<row of shop 8 / 18>"},
       "source": "<the declaration's own words>", "material": ..., "units": ..., "limits": {"smallest": [sizes],
       "largest": [sizes]},
       "stock": {"min", "max"}, "lines": [words, one per axis, then the limits], "sheet_line": "<the operator's
       Blank line>"}
    Where the nominal box lies: on each axis the "located" face of the STOCK box stays put (min: the nominal box
    starts at the stock box's min face; max: it ends at its max face; centre or not said: centred in it). A
    larger or smaller blank moves the other face by the whole tolerance; "centre" moves both by half; an axis that
    is NOT located moves both faces by the whole tolerance (the worst case either way, so its largest box is two
    tolerances larger than any real blank)."""
    return _blank(job_json)[0]


def blank_errors(job_json: dict) -> list[str]:
    """What of job.json "blank" could not be read, one line each ([] when it reads or none is declared)."""
    return _blank(job_json)[1]


def _blank(job_json: dict):
    b = (job_json or {}).get("blank")
    if b is None:
        return None, []
    units = _norm_unit((job_json or {}).get("units", "inch"))
    k = unit_factor("inch", units)
    err = []
    if not isinstance(b, dict):
        return None, [f"blank = {b!r} is not an object with size, faces"]
    for key in b:
        if key not in BLANK_KEYS:
            err.append(f"blank.{key} is not a key the checks know ({', '.join(BLANK_KEYS)})")
    size = b.get("size")
    ok = isinstance(size, (list, tuple)) and len(size) == 3 and all(
        isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0 for v in size)
    if not ok:
        err.append(f"blank.size = {size!r} is not three positive numbers (X, Y, Z of the stock box, {units})")
    faces = b.get("faces")
    if not isinstance(faces, dict):
        err.append(f"blank.faces = {faces!r} is not an object (x, y, z: {' | '.join(BLANK_KINDS)})")
        faces = {}
    for a in faces:
        if a not in ("x", "y", "z"):
            err.append(f"blank.faces.{a} is not an axis (x, y, z)")
    for a in "xyz":
        if a not in faces:
            err.append(f"blank.faces.{a} is missing: say how the two {a.upper()} faces arrive ({' | '.join(BLANK_KINDS)})")
        elif faces[a] not in BLANK_KINDS:
            err.append(f"blank.faces.{a} = {faces[a]!r} is not a face kind ({' | '.join(BLANK_KINDS)})")
    tol_in = b.get("tol") or {}
    if not isinstance(tol_in, dict):
        err.append(f"blank.tol = {tol_in!r} is not an object (per axis [minus, plus])")
        tol_in = {}
    for a, v in tol_in.items():
        good = isinstance(v, (list, tuple)) and len(v) == 2 and all(
            isinstance(x, (int, float)) and not isinstance(x, bool) for x in v) and v[0] <= 0 <= v[1]
        if a not in ("x", "y", "z") or not good:
            err.append(f"blank.tol.{a} = {v!r} is not [minus, plus] of an axis x, y, z (minus <= 0 <= plus)")
    loc = b.get("located") or {}
    if not isinstance(loc, dict):
        err.append(f"blank.located = {loc!r} is not an object (per axis {' | '.join(BLANK_LOCATED)})")
        loc = {}
    for a, v in loc.items():
        if a not in ("x", "y", "z") or v not in BLANK_LOCATED + ("center",):
            err.append(f"blank.located.{a} = {v!r} is not {' | '.join(BLANK_LOCATED)} of an axis x, y, z")
    for key in ("source", "material"):
        if key in b and not isinstance(b[key], str):
            err.append(f"blank.{key} = {b[key]!r} is not words")
    st = (job_json or {}).get("stock")
    try:
        if "min" in st:
            smin, smax = [float(v) for v in st["min"]], [float(v) for v in st["max"]]
        else:
            smin = [float(v) for v in st.get("origin", [0, 0, 0])]
            smax = [o + float(v) for o, v in zip(smin, st["size"])]
    except Exception:
        err.append("the stock box of job.json is not min / max or origin / size: the blank cannot be placed")
        smin = smax = None
    if err and (not ok or smin is None or any(faces.get(a) not in BLANK_KINDS for a in "xyz")
                or any(e.startswith(("blank.tol", "blank.located")) for e in err)):
        return None, err
    mat_words = b.get("material") if isinstance(b.get("material"), str) else job_json.get("material")
    material = blank_material(mat_words)
    bar_in = tuple(float(size[i]) / k for i, a in enumerate("xyz") if faces[a] in ("bar", "hot_rolled"))
    out = {"smallest": {"min": [0.0] * 3, "max": [0.0] * 3}, "nominal": {"min": [0.0] * 3, "max": [0.0] * 3},
           "largest": {"min": [0.0] * 3, "max": [0.0] * 3}, "tol": {}, "table": {}, "narrower": [], "sources": {},
           "table_sources": {},
           "faces": {a: faces[a] for a in "xyz"}, "located": {}, "size": [float(v) for v in size],
           "source": str(b.get("source") or "").strip(), "material": material, "material_words": mat_words,
           "units": units, "stock": {"min": smin, "max": smax}, "lines": []}
    for i, a in enumerate("xyz"):
        n = float(size[i])
        tab = blank_table(faces[a], n / k, material, bar_in)
        table = [-tab[0] * k, tab[1] * k] if tab else None
        out["table_sources"][a] = tab[2] if tab else None
        if a in tol_in:
            minus, plus = float(tol_in[a][0]), float(tol_in[a][1])
            close = bool(table and (minus > table[0] + 1e-9 or plus < table[1] - 1e-9))
            if close:
                out["narrower"].append(a)
            # a limit as wide as the material arrives needs no source; a closer one, or one with no row, does
            src = "declared (blank.tol)" + (
                f": {out['source']}" if out["source"] else
                f", no closer than the table ({_f(table[0])} / +{_f(table[1])})" if table and not close else
                ", NO SOURCE GIVEN")
        elif table:
            minus, plus, src = table[0], table[1], tab[2]
        else:
            err.append(f"blank.faces.{a} = {faces[a]!r} at {_f(n)} {units}"
                       + (f" in {mat_words}" if mat_words else "")
                       + f": shop practice has no tolerance row for it. Give blank.tol.{a} [minus, plus] and "
                         f"blank.source (the mill's or the supplier's figure)")
            return None, err
        where = "centre" if loc.get(a) == "center" else loc.get(a)
        lo_s, hi_s = smin[i], smax[i]
        if where == "min":
            lo, hi = lo_s, lo_s + n
            big, small = (lo, hi + plus), (lo, hi + minus)
        elif where == "max":
            lo, hi = hi_s - n, hi_s
            big, small = (lo - plus, hi), (lo - minus, hi)
        else:
            mid = (lo_s + hi_s) / 2
            lo, hi = mid - n / 2, mid + n / 2
            if where == "centre":
                big, small = (lo - plus / 2, hi + plus / 2), (lo - minus / 2, hi + minus / 2)
            else:
                big, small = (lo - plus, hi + plus), (lo - minus, hi + minus)
        for name, (p, q) in (("nominal", (lo, hi)), ("largest", big), ("smallest", small)):
            out[name]["min"][i], out[name]["max"][i] = round(p, 6), round(q, 6)
        out["tol"][a], out["table"][a], out["sources"][a], out["located"][a] = [minus, plus], table, src, where
        stays = {"min": f"the -{a.upper()} face stays put", "max": f"the +{a.upper()} face stays put",
                 "centre": "zero in the middle, both faces move by half"}.get(
            where, "NOT LOCATED: both faces taken to move by the whole tolerance")
        out["lines"].append(f"{a.upper()} {_f(n)} {units}, {faces[a]}: {_f(n + minus)} to {_f(n + plus)} "
                            f"({_f(minus)} / +{_f(plus)}; {src}); {stays}")
    sm, la = [out["size"][i] + out["tol"][a][0] for i, a in enumerate("xyz")], \
        [out["size"][i] + out["tol"][a][1] for i, a in enumerate("xyz")]
    out["limits"] = {"smallest": [round(v, 6) for v in sm], "largest": [round(v, 6) for v in la]}
    out["sheet_line"] = blank_sheet_line(out)
    out["errors"] = err
    return out, err


def blank_sheet_line(boxes: dict | None) -> str | None:
    """The operator's Blank line from `blank_boxes` (or from job.json itself): the size to saw or order, how each
    pair of faces arrives, and the limits a blank must be inside to be loaded. None when no blank is declared."""
    if boxes is not None and "limits" not in boxes:
        boxes = blank_boxes(boxes)
    if not boxes:
        return None
    u, n = boxes["units"], boxes["size"]
    lim = boxes["limits"]
    parts = []
    for i, a in enumerate("xyz"):
        parts.append(f"{a.upper()} {_f(lim['smallest'][i])} to {_f(lim['largest'][i])} ({boxes['faces'][a].replace('_', '-')})")
    sawn = [a.upper() for a in "xyz" if boxes["faces"][a] == "sawn"]
    return (f"Blank {' x '.join(_f(v) for v in n)} {u} nominal"
            + (f" (saw {' and '.join(sawn)})" if sawn else "")
            + f". Load only a blank inside {', '.join(parts)}; outside that do not load it.")
