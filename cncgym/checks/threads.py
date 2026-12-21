"""Thread sizes as data (inches), for the checks that tie taps and thread mills to modelled holes.

Standard dimensional facts only: Unified (ASME B1.1) major diameters, ISO metric coarse pitches,
NPT pipe outside diameters and threads per inch, and the usual pipe tap drills.
"""
from __future__ import annotations

import re

MM = 25.4

UNIFIED_MAJOR = {"#0": 0.060, "#1": 0.073, "#2": 0.086, "#3": 0.099, "#4": 0.112, "#5": 0.125, "#6": 0.138,
                 "#8": 0.164, "#10": 0.190, "#12": 0.216}

# ISO metric coarse pitch by nominal diameter (mm)
METRIC_COARSE = {1: 0.25, 1.2: 0.25, 1.4: 0.3, 1.6: 0.35, 2: 0.4, 2.5: 0.45, 3: 0.5, 3.5: 0.6, 4: 0.7, 5: 0.8,
                 6: 1.0, 7: 1.0, 8: 1.25, 10: 1.5, 12: 1.75, 14: 2.0, 16: 2.0, 18: 2.5, 20: 2.5, 22: 2.5,
                 24: 3.0, 27: 3.0, 30: 3.5, 33: 3.5, 36: 4.0, 42: 4.5, 48: 5.0}

# NPT: pipe outside diameter (in) and threads per inch
PIPE_OD_IN = {"1/16-27 NPT": 0.3125, "1/8-27 NPT": 0.405, "1/4-18 NPT": 0.540, "3/8-18 NPT": 0.675,
              "1/2-14 NPT": 0.840, "3/4-14 NPT": 1.050, "1-11.5 NPT": 1.315}
NPT_BASIC = {k: {"D": v, "tpi": float(k.split("-")[-1].split()[0])} for k, v in PIPE_OD_IN.items()}
# the usual tap drill of each pipe size (name, diameter in)
PIPE_TAP_DRILLS = {"1/16-27 NPT": ("C", 0.242), "1/8-27 NPT": ("R", 0.339), "1/4-18 NPT": ("7/16", 0.4375),
                   "3/8-18 NPT": ("37/64", 0.5781), "1/2-14 NPT": ("23/32", 0.7188),
                   "3/4-14 NPT": ("59/64", 0.9219), "1-11.5 NPT": ("1-5/32", 1.1562)}


def clean_text(text) -> str:
    t = str(text)
    for c in "\u2010\u2011\u2012\u2013\u2014\u2015\u2212":
        t = t.replace(c, "-")
    return t.replace("\u00d7", "x")


def metric_coarse(d_mm: float) -> float | None:
    for k, p in METRIC_COARSE.items():
        if abs(k - d_mm) < 1e-6:
            return p
    return None


def parse_thread(text: str) -> dict | None:
    """'1/4-20 UNC', '#10-32', 'M6x1', 'M8', '1/8-27 NPT', '1/4 NPT' -> {name, major_in, tpi, pitch_in, kind,
    table_key, hand}. kind: unified, metric or npt (major_in None for npt: PIPE_OD_IN holds it)."""
    th = _parse(text)
    if th is not None:
        th["hand"] = "left" if re.search(r"\bLH\b|LEFT[\s_-]*HAND", str(text).upper()) else "right"
    return th


def _parse(text: str) -> dict | None:
    if not text:
        return None
    t = clean_text(text).upper().replace(" ", "")
    t = re.sub(r"(?<=\d)(?:\"|IN\.?|INCH)(?=-\d)", "", t)
    m = re.search(r"(?<![\d/.-])(\d+/\d+|1)(?:-(\d+(?:\.\d+)?))?NPTF?", t)
    if m:
        size = m.group(1)
        tpi = float(m.group(2)) if m.group(2) else next(
            (b["tpi"] for k, b in NPT_BASIC.items() if k.startswith(size + "-")), None)
        if tpi is None:
            return None
        name = f"{size}-{tpi:g} NPT"
        return {"name": name, "major_in": None, "tpi": float(tpi), "pitch_in": 1 / float(tpi),
                "kind": "npt", "table_key": name}
    m = re.search(r"M(\d+(?:\.\d+)?)(?:X(\d+(?:\.\d+)?))?", t)
    if m and (t.startswith("M") or "METRIC" in t):
        d = float(m.group(1))
        p = float(m.group(2)) if m.group(2) else metric_coarse(d)
        if not p or d <= 0:
            return None
        key = f"M{d:g}x{p:g}"
        return {"name": key, "major_in": d / MM, "tpi": MM / p, "pitch_in": p / MM, "kind": "metric", "table_key": key}
    m = re.search(r"(?<![\d/.])(\d+)-(\d+)/(\d+)-(\d+)", t)
    if m and int(m.group(3)) and int(m.group(4)):
        major, tpi = int(m.group(1)) + int(m.group(2)) / int(m.group(3)), float(m.group(4))
        key = f"{m.group(1)}-{m.group(2)}/{m.group(3)}-{int(tpi)}"
        return {"name": key, "major_in": major, "tpi": tpi, "pitch_in": 1 / tpi, "kind": "unified", "table_key": key}
    m = re.search(r"(#?\d+(?:/\d+)?)-(\d+)", t)
    if m and float(m.group(2)) > 0:
        size, tpi = m.group(1), float(m.group(2))
        if "/" in size:
            a, b = size.split("/")
            if not float(b):
                return None
            major = float(a) / float(b)
        elif size == "1" and int(tpi) not in (64, 72):
            major = 1.0
        else:
            key = size if size.startswith("#") else "#" + size
            if key not in UNIFIED_MAJOR:
                return None
            size, major = key, UNIFIED_MAJOR[key]
        key = f"{size}-{int(tpi)}"
        return {"name": key, "major_in": major, "tpi": tpi, "pitch_in": 1 / tpi, "kind": "unified", "table_key": key}
    return None
