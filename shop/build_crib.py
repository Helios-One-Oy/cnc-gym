"""Build shop/crib.json: the tool crib of the CNC Gym shop.

The crib is our own list of standard catalogue sizes. Lengths are typical catalogue lengths, interpolated
between a few anchor sizes per series, so they are realistic but not any one maker's figures.
Every row carries what the gate's simulation needs: type, diameter, flute length, overall length, shank,
corner radius, point angle, flutes, material and a default holder.

    python shop/build_crib.py        # rewrites shop/crib.json
"""
from __future__ import annotations

import json
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
MM = 25.4


def interp(table, x):
    """Piecewise linear in a sorted [(x, y...)] table, clamped at the ends."""
    if x <= table[0][0]:
        return table[0][1:]
    for a, b in zip(table, table[1:]):
        if x <= b[0]:
            t = (x - a[0]) / (b[0] - a[0])
            return tuple(ya + t * (yb - ya) for ya, yb in zip(a[1:], b[1:]))
    return table[-1][1:]


def frac(x: float) -> str:
    f = Fraction(x).limit_denominator(64)
    if f.denominator == 1:
        return str(f.numerator)
    if f > 1:
        w = f.numerator // f.denominator
        r = f - w
        return f"{w}-{r.numerator}/{r.denominator}"
    return f"{f.numerator}/{f.denominator}"


def r4(x):
    return round(float(x), 4)


def r3(x):
    return round(float(x), 3)


# ------------------------------------------------------------------------------------------------ holders
# Generic CT40 holders. segments: [height, lower diameter, upper diameter] stacked up from the holder nose
# (the face the tool sticks out of) to the gauge line; the flange sits above the gauge line and is listed too.
HOLDERS = [
    {"id": "CT40-ER16-2.75", "description": "CT40 ER16 collet chuck, 2.75 in gauge length, tools up to 3/8 in / 10 mm shank",
     "units": "inch", "max_shank": 0.394, "gauge_length": 2.75,
     "segments": [[1.25, 1.10, 1.10], [1.50, 1.10, 1.75], [0.62, 2.50, 2.50]]},
    {"id": "CT40-ER32-2.75", "description": "CT40 ER32 collet chuck, 2.75 in gauge length, tools up to 3/4 in / 20 mm shank",
     "units": "inch", "max_shank": 0.787, "gauge_length": 2.75,
     "segments": [[1.00, 1.97, 1.97], [1.75, 1.97, 1.97], [0.62, 2.50, 2.50]]},
    {"id": "CT40-EM-1.00", "description": "CT40 side-lock end mill holder for 1 in shank, 2.5 in gauge length",
     "units": "inch", "max_shank": 1.0, "gauge_length": 2.5,
     "segments": [[2.50, 1.75, 1.75], [0.62, 2.50, 2.50]]},
    {"id": "CT40-SHELL-0.75", "description": "CT40 shell mill arbor, 3/4 in pilot, 1.75 in gauge length",
     "units": "inch", "max_shank": None, "gauge_length": 1.75,
     "segments": [[1.75, 1.75, 1.75], [0.62, 2.50, 2.50]]},
    {"id": "CT40-SHELL-1.00", "description": "CT40 shell mill arbor, 1 in pilot, 1.75 in gauge length",
     "units": "inch", "max_shank": None, "gauge_length": 1.75,
     "segments": [[1.75, 2.25, 2.25], [0.62, 2.50, 2.50]]},
    {"id": "CT40-DRILL-CHUCK-0.50", "description": "CT40 keyless drill chuck, 0 to 1/2 in, 3.75 in gauge length",
     "units": "inch", "max_shank": 0.5, "gauge_length": 3.75,
     "segments": [[2.25, 1.65, 1.65], [1.50, 1.65, 1.65], [0.62, 2.50, 2.50]]},
    {"id": "CT40-TAP-ER20", "description": "CT40 rigid tapping holder, ER20 tap collet, 3.0 in gauge length",
     "units": "inch", "max_shank": 0.512, "gauge_length": 3.0,
     "segments": [[1.40, 1.34, 1.34], [1.60, 1.34, 1.75], [0.62, 2.50, 2.50]]},
    {"id": "CT40-BORING-HEAD-2.0", "description": "CT40 boring head body 2 in diameter, 1/2 in bar bore, 4.0 in gauge length",
     "units": "inch", "max_shank": 0.5, "gauge_length": 4.0,
     "segments": [[2.00, 2.00, 2.00], [2.00, 1.75, 1.75], [0.62, 2.50, 2.50]]},
    {"id": "CT40-SAW-ARBOR-1.00", "description": "CT40 slitting saw arbor, 1 in bore saws, 1.5 in flange, 3.0 in gauge length",
     "units": "inch", "max_shank": None, "gauge_length": 3.0,
     "segments": [[3.00, 1.50, 1.50], [0.62, 2.50, 2.50]]},
]


def holder_for(shank_in: float) -> str:
    if shank_in <= 0.394 + 1e-6:
        return "CT40-ER16-2.75"
    if shank_in <= 0.787 + 1e-6:
        return "CT40-ER32-2.75"
    return "CT40-EM-1.00"


ROWS = []


def add(**kw):
    kw.setdefault("units", "inch")
    for k in ("diameter", "flute_length", "overall_length", "shank_diameter", "corner_radius", "tip_diameter",
              "neck_diameter", "neck_length", "pitch", "min_bore", "max_bore"):
        if k in kw and kw[k] is not None:
            kw[k] = r4(kw[k])
    if "holder" not in kw:
        sh = kw.get("shank_diameter") or kw["diameter"]
        kw["holder"] = holder_for(sh / MM if kw["units"] == "mm" else sh)
    ROWS.append(kw)


# ------------------------------------------------------------------------------------------- end mills, inch
# D: [(series, flute length, overall length)]
EM_IN = {
    0.0625: [("reg", 0.1875, 1.5)], 0.09375: [("reg", 0.28, 1.5)],
    0.125: [("reg", 0.5, 1.5), ("long", 0.75, 2.5)], 0.1875: [("reg", 0.625, 2.0), ("long", 1.0, 2.5)],
    0.21875: [("reg", 0.625, 2.5)],
    0.25: [("stub", 0.375, 2.0), ("reg", 0.75, 2.5), ("long", 1.25, 4.0)],
    0.3125: [("reg", 0.8125, 2.5), ("long", 1.25, 4.0)], 0.375: [("reg", 1.0, 2.5), ("long", 1.75, 4.0)], 0.4375: [("reg", 1.0, 2.75)],
    0.5: [("stub", 0.625, 3.0), ("reg", 1.25, 3.0), ("long", 2.0, 4.0)],
    0.625: [("reg", 1.25, 3.5), ("long", 2.25, 5.0)], 0.75: [("reg", 1.5, 4.0), ("long", 3.0, 6.0)],
    1.0: [("reg", 1.5, 4.0), ("long", 3.0, 6.0)],
}
for d, series in EM_IN.items():
    shank = max(d, 0.125)
    for s, loc, oal in series:
        fl = 3 if d <= 0.5 else 4
        add(id=f"EM-FL-{d:.4f}-{s.upper()}", type="flat", description=f"{frac(d)} in {fl} flute flat end mill, {s} length, carbide",
            diameter=d, flute_length=loc, overall_length=oal, shank_diameter=shank, corner_radius=0.0, flutes=fl,
            material="carbide")
        if s == "reg":
            add(id=f"EM-BL-{d:.4f}-REG", type="ball", description=f"{frac(d)} in 2 flute ball end mill, carbide",
                diameter=d, flute_length=loc, overall_length=oal, shank_diameter=shank, corner_radius=d / 2, flutes=2,
                material="carbide")
            for rc in (0.015, 0.03, 0.06):
                if 0.25 <= d and rc <= d / 8 + 1e-9:
                    add(id=f"EM-BN-{d:.4f}-R{rc:.3f}", type="bull",
                        description=f"{frac(d)} in 4 flute corner radius end mill R{rc:.3f}, carbide",
                        diameter=d, flute_length=loc, overall_length=oal, shank_diameter=shank, corner_radius=rc,
                        flutes=4, material="carbide")
# roughers (HSS-Co, 3 flute) for bigger stock removal
for d, loc, oal in ((0.5, 1.25, 3.25), (0.75, 1.625, 3.875), (1.0, 2.0, 4.5)):
    add(id=f"EM-RG-{d:.4f}", type="flat", description=f"{frac(d)} in 3 flute roughing end mill (chipbreaker), cobalt",
        diameter=d, flute_length=loc, overall_length=oal, shank_diameter=d, corner_radius=0.0, flutes=3, material="hss-co")

# ------------------------------------------------------------------------------------------- end mills, metric
EM_MM = {2: (6, 50), 3: (8, 50), 4: (11, 50), 5: (13, 50), 6: (13, 57), 8: (19, 63), 10: (22, 72), 12: (26, 83),
         16: (32, 92), 20: (38, 104)}
for d, (loc, oal) in EM_MM.items():
    shank = max(d, 3) if d < 6 else d
    add(id=f"EM-FL-{d}MM", type="flat", description=f"{d} mm 3 flute flat end mill, carbide", units="mm", diameter=d,
        flute_length=loc, overall_length=oal, shank_diameter=6 if d < 6 else shank, corner_radius=0.0, flutes=3,
        material="carbide")
    add(id=f"EM-BL-{d}MM", type="ball", description=f"{d} mm 2 flute ball end mill, carbide", units="mm", diameter=d,
        flute_length=loc, overall_length=oal, shank_diameter=6 if d < 6 else shank, corner_radius=d / 2, flutes=2,
        material="carbide")
    if d >= 6:
        for rc in (0.5, 1.0):
            add(id=f"EM-BN-{d}MM-R{rc:g}", type="bull", description=f"{d} mm 4 flute corner radius end mill R{rc:g}, carbide",
                units="mm", diameter=d, flute_length=loc, overall_length=oal, shank_diameter=shank, corner_radius=rc,
                flutes=4, material="carbide")

# ------------------------------------------------------------------------------------------- face mills
for d, z, arbor, oal in ((2.0, 4, "CT40-SHELL-0.75", 1.75), (2.5, 5, "CT40-SHELL-0.75", 1.75), (3.0, 6, "CT40-SHELL-1.00", 2.0)):
    add(id=f"FM-{d:.2f}-90", type="face", description=f"{d:g} in 90 degree indexable face mill, {z} inserts, R0.031",
        diameter=d, flute_length=0.35, overall_length=oal, shank_diameter=d * 0.8, corner_radius=0.031, flutes=z,
        material="carbide inserts", holder=arbor, stickout_fixed=oal)
# 45 degree lead face mills (SEKT 1204 style inserts, 0.236 in max depth of cut): `diameter` is the flat the
# inserts face with, `lead_diameter` the diameter they reach at the top of the lead, `taper_angle` the lead from
# the tool axis
for d, z, arbor, oal in ((2.0, 4, "CT40-SHELL-0.75", 1.75), (2.5, 5, "CT40-SHELL-0.75", 1.75), (3.0, 6, "CT40-SHELL-1.00", 2.0)):
    ap = 0.236
    add(id=f"FM-{d:.2f}-45", type="face", description=f"{d:g} in 45 degree indexable face mill, {z} inserts, "
        f"{ap:g} in max depth of cut, {d + 2 * ap:g} in over the inserts",
        diameter=d, lead_diameter=r4(d + 2 * ap), taper_angle=45, flute_length=ap, overall_length=oal,
        shank_diameter=d * 0.8, corner_radius=0.0, flutes=z, material="carbide inserts", holder=arbor, stickout_fixed=oal)

# ------------------------------------------------------------------------------------------- spot drills
for d, (loc, oal) in {0.125: (0.25, 1.5), 0.1875: (0.375, 2.0), 0.25: (0.5, 2.5), 0.375: (0.75, 2.5), 0.5: (0.875, 3.0),
                      0.75: (1.0, 4.0)}.items():
    for ang in (90, 120):
        if ang == 120 and d not in (0.25, 0.375, 0.5):
            continue
        add(id=f"SPOT-{d:.3f}-{ang}", type="spot", description=f"{frac(d)} in {ang} degree spot drill, carbide",
            diameter=d, flute_length=loc, overall_length=oal, shank_diameter=d, point_angle=ang, tip_diameter=0.0,
            flutes=2, material="carbide")
for d, (loc, oal) in {6: (12, 50), 10: (20, 63), 12: (24, 75)}.items():
    add(id=f"SPOT-{d}MM-90", type="spot", description=f"{d} mm 90 degree spot drill, carbide", units="mm", diameter=d,
        flute_length=loc, overall_length=oal, shank_diameter=d, point_angle=90, tip_diameter=0.0, flutes=2,
        material="carbide")

# ------------------------------------------------------------------------------------------- drills
JOBBER_IN = [(0.0400, 0.50, 1.375), (0.0625, 0.875, 1.875), (0.125, 1.625, 2.75), (0.1875, 2.3125, 3.5),
             (0.25, 2.75, 4.0), (0.3125, 3.1875, 4.5), (0.375, 3.625, 5.0), (0.4375, 3.875, 5.5), (0.5, 4.5, 6.0),
             (0.625, 4.875, 6.75), (0.75, 5.875, 7.875), (1.0, 6.5, 9.0)]
STUB_IN = [(0.0400, 0.25, 1.0), (0.0625, 0.3125, 1.25), (0.125, 0.625, 1.625), (0.1875, 0.875, 2.0), (0.25, 1.0625, 2.3125),
           (0.375, 1.3125, 2.75), (0.5, 1.625, 3.25), (0.625, 1.875, 3.625), (0.75, 2.125, 4.0)]
JOBBER_MM = [(1.0, 12, 34), (2.0, 24, 49), (3.0, 33, 61), (4.0, 43, 75), (5.0, 52, 86), (6.0, 57, 93), (8.0, 75, 117),
             (10.0, 87, 133), (12.0, 101, 151), (16.0, 120, 178), (20.0, 140, 205)]
STUB_MM = [(1.0, 6, 26), (2.0, 12, 38), (3.0, 16, 46), (4.0, 22, 55), (5.0, 26, 62), (6.0, 28, 66), (8.0, 37, 79),
           (10.0, 43, 89), (12.0, 51, 102), (16.0, 58, 115), (20.0, 66, 131)]

NUMBER = [.2280, .2210, .2130, .2090, .2055, .2040, .2010, .1990, .1960, .1935, .1910, .1890, .1850, .1820, .1800,
          .1770, .1730, .1695, .1660, .1610, .1590, .1570, .1540, .1520, .1495, .1470, .1440, .1405, .1360, .1285,
          .1200, .1160, .1130, .1110, .1100, .1065, .1040, .1015, .0995, .0980, .0960, .0935, .0890, .0860, .0820,
          .0810, .0785, .0760, .0730, .0700, .0670, .0635, .0595, .0550, .0520, .0465, .0430, .0420, .0410, .0400]
LETTER = dict(zip("ABCDEFGHIJKLMNOPQRSTUVWXYZ",
                  [.234, .238, .242, .246, .250, .257, .261, .266, .272, .277, .281, .290, .295, .302, .316, .323,
                   .332, .339, .348, .358, .368, .377, .386, .397, .404, .413]))


_DRILLED = set()


def drill_rows(name, d, units="inch"):
    key = (units, round(d, 4))
    if key in _DRILLED:
        return                                # the same size under another name (letter E = 1/4 in)
    _DRILLED.add(key)
    jt, st = (JOBBER_IN, STUB_IN) if units == "inch" else (JOBBER_MM, STUB_MM)
    loc, oal = interp(jt, d)
    tag = f"{d:.4f}" if units == "inch" else f"{d:g}MM"
    add(id=f"DR-JOB-{tag}", type="drill", description=f"{name} jobber drill, 135 degree split point, cobalt", units=units,
        diameter=d, flute_length=loc, overall_length=oal, shank_diameter=d, point_angle=135, flutes=2, material="hss-co")
    small, big = (0.0595, 0.75) if units == "inch" else (1.5, 20)
    if small - 1e-9 <= d <= big + 1e-9:
        loc, oal = interp(st, d)
        add(id=f"DR-STB-{tag}", type="drill", description=f"{name} stub drill, 140 degree point, carbide", units=units,
            diameter=d, flute_length=loc, overall_length=oal, shank_diameter=d, point_angle=140, flutes=2,
            material="carbide")


for k in range(4, 65):                       # 1/16 to 1 in by 64ths
    d = k / 64
    if d > 0.5 + 1e-9 and k % 2:
        continue                              # over 1/2 in: 32nds only
    drill_rows(f"{frac(d)} in", d)
for i, d in enumerate(NUMBER, 1):
    drill_rows(f"#{i} ({d:.4f} in)", d)
for L, d in LETTER.items():
    drill_rows(f"letter {L} ({d:.3f} in)", d)
mm_sizes = [x / 10 for x in range(10, 131)] + [13.5, 14, 14.5, 15, 15.5, 16, 17, 17.5, 18, 19, 20]
for d in sorted(set(round(x, 1) for x in mm_sizes)):
    drill_rows(f"{d:g} mm", d, units="mm")

# Silver and Deming (reduced 1/2 in shank) drills, 9/16 to 1-1/2 in by 1/16
for k in range(9, 25):
    d = k / 16
    add(id=f"DR-SD-{d:.4f}", type="drill", description=f"{frac(d)} in Silver and Deming drill, 1/2 in shank, 118 degree, HSS",
        diameter=d, flute_length=3.0, overall_length=6.0, shank_diameter=0.5, point_angle=118, flutes=2, material="hss")

# ------------------------------------------------------------------------------------------- taps
UNC = {"#2-56": 0.086, "#4-40": 0.112, "#6-32": 0.138, "#8-32": 0.164, "#10-24": 0.190, "1/4-20": 0.25,
       "5/16-18": 0.3125, "3/8-16": 0.375, "7/16-14": 0.4375, "1/2-13": 0.5, "5/8-11": 0.625, "3/4-10": 0.75}
UNF = {"#4-48": 0.112, "#6-40": 0.138, "#8-36": 0.164, "#10-32": 0.190, "1/4-28": 0.25, "5/16-24": 0.3125,
       "3/8-24": 0.375, "1/2-20": 0.5}
TAP_IN = [(0.086, 0.5, 1.75, 0.141), (0.112, 0.5625, 1.875, 0.141), (0.19, 0.875, 2.375, 0.194), (0.25, 1.0, 2.5, 0.255), (0.375, 1.25, 2.94, 0.381),
          (0.5, 1.66, 3.375, 0.367), (0.75, 2.0, 4.25, 0.59)]
for series, table in (("UNC", UNC), ("UNF", UNF)):
    for name, d in table.items():
        tpi = float(name.split("-")[1])
        loc, oal, shank = interp(TAP_IN, d)
        for style, desc, ch in (("SF", "spiral flute (blind holes), bottoming chamfer 2 threads", 2),
                                ("SP", "spiral point (through holes), plug chamfer 4 threads", 4)):
            add(id=f"TAP-{name.replace('/', '_')}-{series}-{style}", type="tap",
                description=f"{name} {series} {desc}, HSS-E", thread=f"{name} {series}", pitch=1 / tpi,
                diameter=d, flute_length=loc, overall_length=oal, shank_diameter=shank, chamfer_threads=ch,
                flutes=3, material="hss-e", holder="CT40-TAP-ER20")
METRIC = {"M2x0.4": 2, "M2.5x0.45": 2.5, "M3x0.5": 3, "M4x0.7": 4, "M5x0.8": 5, "M6x1": 6, "M8x1.25": 8, "M8x1": 8,
          "M10x1.5": 10, "M10x1.25": 10, "M12x1.75": 12, "M12x1.5": 12, "M16x2": 16}
TAP_MM = [(2, 8, 45, 2.8), (3, 9, 56, 3.5), (5, 13, 70, 6), (6, 15, 80, 6), (8, 18, 90, 6), (10, 20, 100, 7),
          (12, 23, 110, 9), (16, 25, 110, 12)]
for name, d in METRIC.items():
    p = float(name.split("x")[1])
    loc, oal, shank = interp(TAP_MM, d)
    for style, desc, ch in (("SF", "spiral flute (blind holes), bottoming chamfer 2 threads", 2),
                            ("SP", "spiral point (through holes), plug chamfer 4 threads", 4)):
        add(id=f"TAP-{name}-{style}", type="tap", description=f"{name} metric {desc}, HSS-E", thread=name, pitch=p,
            units="mm", diameter=d, flute_length=loc, overall_length=oal, shank_diameter=shank, chamfer_threads=ch,
            flutes=3, material="hss-e", holder="CT40-TAP-ER20")
NPT = {"1/16-27": 0.3125, "1/8-27": 0.405, "1/4-18": 0.540, "3/8-18": 0.675, "1/2-14": 0.840, "3/4-14": 1.050}
for name, od in NPT.items():
    tpi = float(name.split("-")[1])
    add(id=f"TAP-{name.replace('/', '_')}-NPT", type="tap", description=f"{name} NPT taper pipe tap, HSS-E",
        thread=f"{name} NPT", pitch=1 / tpi, diameter=od, flute_length=0.69 if od < 0.6 else 1.06,
        overall_length=2.125 if od < 0.45 else (2.44 if od < 0.6 else 3.25), shank_diameter=min(od, 0.5) * 0.9 + 0.05,
        chamfer_threads=2.5, flutes=4, material="hss-e", holder="CT40-TAP-ER20" if od < 0.6 else "CT40-ER32-2.75")

# ------------------------------------------------------------------------------------------- thread mills
for d, loc, oal, shank in ((0.18, 0.40, 2.5, 0.25), (0.245, 0.55, 2.5, 0.25), (0.37, 0.85, 3.0, 0.375),
                           (0.49, 1.10, 3.5, 0.5)):
    add(id=f"TM-SP-{d:.3f}", type="thread_mill",
        description=f"{d:.3f} in single-profile 60 degree thread mill, any pitch from its range, carbide "
                    "(give pitch and thread in tools.json)",
        diameter=d, flute_length=0.06, overall_length=oal, shank_diameter=shank, neck_diameter=d * 0.65,
        neck_length=loc, flutes=3, material="carbide", pitch=None)
for name, d, tpi, loc in (("#10-32 / 1/4-28", 0.145, 32, 0.40), ("1/4-20", 0.18, 20, 0.55), ("5/16-18", 0.235, 18, 0.70),
                          ("3/8-16", 0.28, 16, 0.85), ("1/2-13", 0.37, 13, 1.10), ("NPT 1/4, 3/8", 0.37, 18, 0.80)):
    add(id=f"TM-MF-{d:.3f}-{tpi}TPI", type="thread_mill", description=f"{d:.3f} in multi-form thread mill {tpi} TPI ({name}), carbide",
        diameter=d, flute_length=loc, overall_length=3.0, shank_diameter=max(0.25, round(d + 0.07, 3)), pitch=1 / tpi,
        flutes=4, material="carbide")

# ------------------------------------------------------------------------------------------- reamers
REAM_IN = [(0.125, 0.875, 3.5), (0.25, 1.25, 6.0), (0.5, 2.0, 8.0), (0.75, 2.25, 9.5), (1.0, 2.5, 10.5)]
for k in range(2, 17):
    d = k / 16
    loc, oal = interp(REAM_IN, d)
    add(id=f"RM-{d:.4f}", type="reamer", description=f"{frac(d)} in chucking reamer, straight flute, carbide tipped",
        diameter=d, flute_length=min(loc, 1.25), overall_length=min(oal, 6.0), shank_diameter=d * 0.9 if d > 0.25 else d,
        flutes=6, material="carbide", point_angle=90)
for d in (0.1245, 0.1255, 0.1870, 0.1880, 0.2495, 0.2505, 0.3120, 0.3130, 0.3745, 0.3755, 0.4995, 0.5005):
    loc, oal = interp(REAM_IN, d)
    add(id=f"RM-{d:.4f}", type="reamer", description=f"{d:.4f} in dowel pin chucking reamer, carbide",
        diameter=d, flute_length=min(loc, 1.25), overall_length=min(oal, 6.0), shank_diameter=d * 0.9 if d > 0.25 else d,
        flutes=6, material="carbide", point_angle=90)
for d in (3, 4, 5, 6, 8, 10, 12, 16):
    add(id=f"RM-{d}MM-H7", type="reamer", description=f"{d} mm H7 machine reamer, carbide", units="mm", diameter=d,
        flute_length=min(8 + 1.5 * d, 30), overall_length=min(60 + 5 * d, 150), shank_diameter=d * 0.9 if d > 6 else d,
        flutes=6, material="carbide", point_angle=90)

# ------------------------------------------------------------------------------------------- chamfer mills, countersinks
for d, tip, oal in ((0.25, 0.015, 2.0), (0.375, 0.0188, 2.5), (0.5, 0.025, 2.5), (0.75, 0.035, 3.0)):
    add(id=f"CM-{d:.3f}-90", type="chamfer", description=f"{frac(d)} in 90 degree chamfer mill, 4 flute, carbide",
        diameter=d, tip_diameter=tip, point_angle=90, flute_length=d / 2, overall_length=oal, shank_diameter=d, flutes=4,
        material="carbide")
for d in (0.25, 0.5):
    add(id=f"CM-{d:.3f}-60", type="chamfer", description=f"{frac(d)} in 60 degree chamfer mill, carbide", diameter=d,
        tip_diameter=0.02, point_angle=60, flute_length=d * 0.866, overall_length=2.5, shank_diameter=d, flutes=4,
        material="carbide")
for ang in (82, 90, 100):
    for d in (0.25, 0.375, 0.5, 0.625, 0.75, 1.0):
        if ang == 100 and d not in (0.5, 0.75):
            continue
        add(id=f"CSK-{d:.3f}-{ang}", type="countersink",
            description=f"{frac(d)} in {ang} degree single flute countersink, HSS", diameter=d, tip_diameter=0.06,
            point_angle=ang, flute_length=d / 2, overall_length=2.0 if d < 0.5 else 2.75,
            shank_diameter=min(d, 0.375) if d < 0.5 else 0.5, flutes=1, material="hss")

# ------------------------------------------------------------------------------------------- counterbores
for screw, cb, pilot in (("#4", 0.219, 0.120), ("#6", 0.281, 0.147), ("#8", 0.312, 0.173), ("#10", 0.375, 0.201),
                         ("1/4", 0.438, 0.260), ("5/16", 0.531, 0.323), ("3/8", 0.625, 0.385), ("1/2", 0.812, 0.510)):
    add(id=f"CB-{screw.replace('/', '_')}", type="counterbore",
        description=f"counterbore for {screw} socket head cap screw, {cb:.3f} in cut, {pilot:.3f} in pilot, HSS",
        diameter=cb, pilot_diameter=pilot, flute_length=0.5 if cb < 0.4 else 0.75, overall_length=3.5 if cb < 0.4 else 4.5,
        shank_diameter=min(cb, 0.5), flutes=3, material="hss")

# ------------------------------------------------------------------------------------------- boring
for bmin, bmax, bar in ((0.25, 0.40, 0.18), (0.375, 0.625, 0.25), (0.40, 0.60, 0.25), (0.5, 1.0, 0.375), (0.75, 1.5, 0.5), (1.0, 3.0, 0.5)):
    add(id=f"BH-{bmin:.3f}-{bmax:.3f}", type="boring",
        description=f"adjustable boring head with carbide bar, bore range {bmin:g}-{bmax:g} in, bar {bar:g} in "
                    "(give set_diameter in tools.json)",
        diameter=bmin, min_bore=bmin, max_bore=bmax, flute_length=min(2.5, 4 * bar), overall_length=min(2.5, 4 * bar) + 1.0,
        shank_diameter=bar, flutes=1, material="carbide", holder="CT40-BORING-HEAD-2.0")

# ------------------------------------------------------------------------------------------- undercut cutters
for d, w, neck, reach in ((0.5, 0.03125, 0.25, 0.75), (0.5, 0.0625, 0.25, 0.75), (0.5, 0.09375, 0.25, 0.75),
                          (0.625, 0.125, 0.3125, 0.75), (0.75, 0.125, 0.375, 0.75), (1.0, 0.125, 0.375, 1.0),
                          (1.0, 0.1875, 0.5, 1.0), (1.0, 0.25, 0.5, 1.25), (1.25, 0.25, 0.5, 1.25)):
    add(id=f"KEY-{d:.3f}-{w:.4f}", type="keyseat", description=f"{d:g} x {w:g} in keyseat cutter, HSS-Co",
        diameter=d, flute_length=w, overall_length=2.5 if d < 1 else 3.0, shank_diameter=0.5 if d < 1 else 0.75,
        neck_diameter=neck, neck_length=reach, flutes=8 if d < 1 else 10, material="hss-co")
for bolt, d, w, neck, reach in (("1/4", 0.594, 0.25, 0.281, 0.5), ("5/16", 0.75, 0.3125, 0.344, 0.6),
                                ("3/8", 0.875, 0.375, 0.406, 0.7), ("1/2", 1.0, 0.4375, 0.531, 0.85)):
    add(id=f"TSL-{bolt.replace('/', '_')}", type="t_slot", description=f"T-slot cutter for {bolt} in T-bolt, {d:g} x {w:g} in, HSS-Co",
        diameter=d, flute_length=w, overall_length=3.25, shank_diameter=0.5 if d < 0.8 else 0.75, neck_diameter=neck,
        neck_length=reach, flutes=8, material="hss-co")
for ang in (45, 60):
    for d, h in ((0.375, 0.125), (0.5, 0.1875), (0.75, 0.3125), (1.0, 0.375)):
        add(id=f"DVT-{ang}-{d:.3f}", type="dovetail", description=f"{frac(d)} in {ang} degree dovetail cutter, carbide",
            diameter=d, flute_length=h, overall_length=2.5, shank_diameter=0.375 if d < 0.6 else 0.5, taper_angle=90 - ang,
            neck_diameter=round(d - 2 * h / __import__('math').tan(__import__('math').radians(ang)), 4) - 0.02,
            neck_length=0.3, flutes=6, material="carbide")
for d, w, hub in ((2.0, 0.020, 1.5), (2.0, 0.040, 1.5), (2.75, 0.0625, 1.5), (3.0, 0.125, 1.5)):
    add(id=f"SAW-{d:.2f}-{w:.4f}", type="slitting_saw", description=f"{d:g} x {w:g} in slitting saw, 1 in bore, on arbor, HSS",
        diameter=d, flute_length=w, overall_length=3.0, shank_diameter=hub, neck_diameter=hub, neck_length=0.25,
        flutes=72, material="hss", holder="CT40-SAW-ARBOR-1.00", stickout_fixed=3.0)

# ------------------------------------------------------------------------------------------- engravers
for ang, tip in ((60, 0.005), (90, 0.010)):
    add(id=f"ENG-{ang}-{tip:.3f}", type="chamfer", description=f"1/8 in {ang} degree spotting engraver, {tip:g} in tip, carbide",
        diameter=0.125, tip_diameter=tip, point_angle=ang, flute_length=0.25, overall_length=1.5, shank_diameter=0.125,
        flutes=1, material="carbide", engraver=True)


def main():
    ids = [r["id"] for r in ROWS]
    dup = {i for i in ids if ids.count(i) > 1}
    if dup:
        raise SystemExit(f"duplicate ids: {sorted(dup)}")
    doc = {"schema": "cncgym.crib/1",
           "note": "The tools of the CNC Gym shop. Standard catalogue sizes; lengths are typical, not one maker's. "
                   "Lengths are in each row's units. A program may use only these tools.",
           "holders": HOLDERS, "tools": ROWS}
    (HERE / "crib.json").write_text(json.dumps(doc, indent=1) + "\n")
    kinds = {}
    for r in ROWS:
        kinds[r["type"]] = kinds.get(r["type"], 0) + 1
    print(f"{len(ROWS)} tools, {len(HOLDERS)} holders: " + ", ".join(f"{k} {v}" for k, v in sorted(kinds.items())))


if __name__ == "__main__":
    main()
