"""stock_sim: 3-axis Z-map material removal of the posted G-code, compared with the part.

Per setup: stock box -> height field in the setup WCS; every move swept with its tool's shape;
part mesh rasterized top-down in the same WCS; gouge / leftover maps; rapid-through-stock,
holder collision and depth-beyond-flute detection per move.
"""
from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
from scipy import ndimage

from . import zmap
from .gcode import arc_points
from .job import Job, Setup, unit_factor
from .part_model import load_triangles

_MESH_CACHE: dict = {}
_MESH_INFO: dict = {}


def _mesh_key(job: Job):
    return (str(job.part_path), job.sim["mesh_tolerance"], job.units)


def part_triangles(job: Job) -> np.ndarray | None:
    if job.part_path is None:
        return None
    key = _mesh_key(job)
    if key not in _MESH_CACHE:
        tol_native = job.sim["mesh_tolerance"] * unit_factor(job.units, job.part_units)
        info: dict = {}
        tris = load_triangles(job.part_path, tolerance_mm=tol_native, info=info)
        _MESH_INFO[key] = info
        _MESH_CACHE[key] = tris * unit_factor(job.part_units, job.units)
    return _MESH_CACHE[key]


def mesh_note(job: Job) -> str | None:
    """Words for the report when the mesher dropped a face of the model at the tolerance asked and a finer mesh
    healed it (checks.part_model). None when the first mesh was whole or no STEP model was meshed."""
    info = _MESH_INFO.get(_mesh_key(job)) if job.part_path is not None else None
    if not info or not info.get("dropped"):
        return None
    k = unit_factor(job.part_units, job.units)
    w = max(info["dropped"], key=lambda b: b["area"])
    lo, hi = [v * k for v in w["min"]], [v * k for v in w["max"]]
    return (f"THE MESHER DROPPED {len(info['dropped'])} FACE(S) OF THE MODEL at sim.mesh_tolerance "
            f"{info['asked'] * k:.4g} {job.units} (the largest {w['area'] * k * k:.4g} {job.units}2 at part X "
            f"{lo[0]:.4g}..{hi[0]:.4g} Y {lo[1]:.4g}..{hi[1]:.4g} Z {lo[2]:.4g}..{hi[2]:.4g}): with that mesh the "
            f"checks would have called the part's own solid there leftover. The model was meshed again at "
            f"{info['tolerance'] * k:.4g} {job.units} ({info['retries']} step(s) finer) and every one of its "
            f"{info['faces']} faces now has its triangles; all checks used that mesh")


def build_segments(moves, tools, arc_tol):
    """Flatten moves into tool-tip segments. Returns arrays + mapping to (file, line)."""
    tool_ids = sorted(tools)
    tindex = {t: i for i, t in enumerate(tool_ids)}
    segs, stool, srapid, smove = [], [], [], []
    for mi, m in enumerate(moves):
        if m.source == "unknown_xy" or any(math.isnan(v) for v in m.start + m.end):
            continue
        pts = [m.start] + (arc_points(m, arc_tol) if m.kind == "arc" else [m.end])
        ti = tindex.get(m.tool, -1)
        for a, b in zip(pts, pts[1:]):
            if a == b:
                continue
            segs.append((*a, *b))
            stool.append(ti)
            srapid.append(1 if m.kind == "rapid" else 0)
            smove.append(mi)
    segs = np.asarray(segs, dtype=np.float64).reshape(-1, 6)
    return segs, np.asarray(stool, np.int64), np.asarray(srapid, np.int64), np.asarray(smove, np.int64), tool_ids


def tool_arrays(tools, tool_ids, drill_model):
    """Kernel arrays: kind, R, a, b, flute, cyl_off (n, K), cyl_r (n, K)."""
    from .job import HOLDER_CYLINDERS
    n = len(tool_ids)
    kind = np.zeros(n, np.int64)
    R, a, b, flute = (np.zeros(n) for _ in range(4))
    cyl_off = np.zeros((n, HOLDER_CYLINDERS))
    cyl_r = np.zeros((n, HOLDER_CYLINDERS))
    for i, t in enumerate(tool_ids):
        tl = tools[t]
        k, pa, pb = tl.profile(drill_model)
        kind[i] = k
        R[i] = tl.sim_radius
        a[i] = pa if k != 1 else tl.radius
        b[i] = pb
        flute[i] = tl.sim_flute_length
        for j, (off, r, _) in enumerate(tl.assembly()[:HOLDER_CYLINDERS]):
            cyl_off[i, j] = off
            cyl_r[i, j] = r
    return kind, R, a, b, flute, cyl_off, cyl_r


def zmap_body_radius(tool) -> float:
    """Radius of the tool body straight above the flutes for the Z-map's `beyond_flute_length`: the neck of a
    necked (long-reach) milling cutter, else the cutting radius. Only a stated neck narrows it: a drill or an
    end mill on a smaller shank keeps the full radius here (their flute limit is chip room, not rubbing)."""
    R = tool.sim_radius
    if tool.sim_mode == "normal" and 0 < tool.neck_diameter < tool.diameter - 1e-9 and tool.kind not in (
            "drill", "spot", "spot_drill", "center", "center_drill", "reamer", "boring", "boring_bar"):
        return min(R, tool.neck_diameter / 2.0)
    return R


def sim_tooling(job: Job, moves) -> dict:
    """Segments and kernel arrays of one setup, shared by the Z-map and the voxel simulation.

    Single-point boring bars (job.Tool.single_point_bore) get two things here:
    - `reach_extra[tool index]`: how much further than the insert height they may cut on a pure axial feed
      (the insert passes the whole bore, so the limit is the bar's reach, not `flute_length`);
    - a body probe: before every feed segment of the bar, a flat cylinder of the bar's minimum-bore radius
      (less 0.002 in) starting one insert height above the tip is swept as a synthetic tool. In a proper
      pre-bore it cuts nothing; any removal is reported as `boring_bar_in_solid` (`probe` marks the segments).
    """
    segs, stool, srapid, smove, tool_ids = build_segments(moves, job.tools, job.sim["arc_tolerance"])
    kind, R, a, b, flute, cyl_off, cyl_r = tool_arrays(job.tools, tool_ids, job.drill_model)
    n_tools = len(tool_ids)
    for i, t in enumerate(tool_ids):
        # corner-rounding cutters: the body starts where the arc ends, level with the face the round runs out
        # on. A shank wider than the body, at a pass of the right depth, is flush with that face: it counts as
        # a hit only from the gouge tolerance on (a pass that much too deep is a gouge by the arc as well)
        if kind[i] == 5:
            for j, (_, _, part) in enumerate(job.tools[t].assembly()[:cyl_off.shape[1]]):
                if part == "shank":
                    cyl_off[i, j] += float(job.tol["gouge"])
    body_up = np.zeros(n_tools)
    body_r = np.array([zmap_body_radius(job.tools[t]) for t in tool_ids])
    reach_extra = np.array([max(job.tools[t].axial_reach - job.tools[t].sim_flute_length, 0.0) for t in tool_ids])
    probe = np.zeros(len(segs), bool)
    bars = [i for i, t in enumerate(tool_ids) if job.tools[t].bar_body_radius > 0]
    sel = np.isin(stool, bars) & (srapid == 0) if bars and len(segs) else np.zeros(len(segs), bool)
    if sel.any():
        clr = 0.002 * unit_factor("inch", job.units)
        idx = np.repeat(np.arange(len(segs)), 1 + sel.astype(np.int64))
        first = np.ones(len(idx), bool)
        first[1:] = idx[1:] != idx[:-1]
        probe = sel[idx] & first
        segs, srapid, smove, stool = segs[idx].copy(), srapid[idx], smove[idx], stool[idx].copy()
        nb = len(bars)
        zf, zi = np.zeros(nb), np.zeros(nb, np.int64)
        up = np.zeros(nb)
        rb = np.zeros(nb)
        for j, i in enumerate(bars):
            tl = job.tools[tool_ids[i]]
            up[j] = tl.shoulder_length or tl.flute_length
            rb[j] = max(tl.bar_body_radius - clr, 0.0)
            m = probe & (stool == i)
            segs[m, 2] += up[j]
            segs[m, 5] += up[j]
            stool[m] = n_tools + j
        kind = np.concatenate([kind, zi])
        R, a, b = np.concatenate([R, rb]), np.concatenate([a, zf]), np.concatenate([b, zf])
        flute = np.concatenate([flute, np.full(nb, 1e30)])
        cyl_off = np.concatenate([cyl_off, np.zeros((nb, cyl_off.shape[1]))])
        cyl_r = np.concatenate([cyl_r, np.zeros((nb, cyl_r.shape[1]))])
        body_up = np.concatenate([body_up, up])
        body_r = np.concatenate([body_r, rb])
        reach_extra = np.concatenate([reach_extra, zf])
    return {"segs": np.ascontiguousarray(segs), "stool": stool, "srapid": srapid, "smove": smove,
            "tool_ids": tool_ids, "kind": kind, "R": R, "a": a, "b": b, "flute": flute,
            "cyl_off": np.ascontiguousarray(cyl_off), "cyl_r": np.ascontiguousarray(cyl_r),
            "probe": probe, "probe_up": body_up, "reach_extra": reach_extra, "n_tools": n_tools,
            "body_r": np.ascontiguousarray(body_r, dtype=np.float64)}


def apply_axial_reach(out_flute, tooling) -> None:
    """Pure axial feeds of single-point boring bars and of reamers with a body smaller than their flutes
    (job.Tool.relieved_reamer) are limited by the tool's reach, not by the insert height / flute length."""
    segs, stool = tooling["segs"], tooling["stool"]
    if not len(segs) or not tooling["reach_extra"].any():
        return
    axial = (segs[:, 0] == segs[:, 3]) & (segs[:, 1] == segs[:, 4])
    extra = np.where(axial & (stool >= 0), tooling["reach_extra"][np.clip(stool, 0, None)], 0.0)
    np.maximum(out_flute - extra, 0.0, out=out_flute)


BAR_IN_SOLID = ("boring bar body cut material: no pre-bore, or a pre-bore smaller than the bar's minimum bore")


def _regions(mask, values, grid, top=5):
    lab, n = ndimage.label(mask)
    if n == 0:
        return []
    idx = np.arange(1, n + 1)
    cnt = ndimage.sum(np.ones_like(values), lab, idx)
    mx = ndimage.maximum(values, lab, idx)
    pos = ndimage.maximum_position(values, lab, idx)
    order = np.argsort(-np.asarray(mx))[:top]
    out = []
    for k in order:
        iy, ix = pos[k]
        x, y = grid.xy(iy, ix)
        out.append({"max": round(float(mx[k]), 5), "area": round(float(cnt[k]) * grid.res ** 2, 5),
                    "cells": int(cnt[k]), "worst_xy": [round(float(x), 4), round(float(y), 4)]})
    return out


def inprocess_heights(setup: Setup, grid: zmap.Grid):
    """(top H, underside far) height fields in the setup WCS of the in-process stock the job provides
    (``setup.inprocess_stock``: npz with either height fields top / far / x0 / y0 / res on a WCS grid in job units,
    NaN = no material, or a mesh: vertices in part coords / job units and faces), or None."""
    p = getattr(setup, "inprocess_stock", None)
    if p is None or not Path(p).exists():
        return None
    d = np.load(p)
    if "top" in d:
        # height fields on a WCS grid (an upstream simulation): top / far, NaN = no material; nearest cell
        top, far0 = np.asarray(d["top"], float), np.asarray(d["far"], float)
        x0, y0, r = float(d["x0"]), float(d["y0"]), float(d["res"])
        xs, ys = grid.centers()
        ii = np.floor((xs - x0) / r).astype(int)
        jj = np.floor((ys - y0) / r).astype(int)
        okx = (ii >= 0) & (ii < top.shape[1])
        oky = (jj >= 0) & (jj < top.shape[0])
        T = np.full((len(ys), len(xs)), np.nan)
        Fa = np.full_like(T, np.nan)
        sub = np.ix_(np.nonzero(oky)[0], np.nonzero(okx)[0])
        T[sub] = top[np.ix_(jj[oky], ii[okx])]
        Fa[sub] = far0[np.ix_(jj[oky], ii[okx])]
        has = np.isfinite(T)
        return np.where(has, T, zmap.AIR), np.where(has, Fa, np.inf)
    V = setup.to_wcs(np.asarray(d["vertices"], float))
    tris = np.ascontiguousarray(V[np.asarray(d["faces"], np.int64)])
    top = grid.empty()
    zmap.raster_top(top, grid.x0, grid.y0, grid.res, tris)
    flipped = tris.copy()
    flipped[..., 2] *= -1
    bot = grid.empty()
    zmap.raster_top(bot, grid.x0, grid.y0, grid.res, np.ascontiguousarray(flipped))
    has = top > zmap.AIR * 0.5
    H = np.where(has, top, zmap.AIR)
    far = np.where(has, -bot, np.inf)
    return H, far


def voxel_heights(job: Job, setup: Setup, grid: zmap.Grid):
    """(H, far, quant, band) on the setup's WCS grid from ``setup.voxel_stock`` (an npz written by
    voxel_sim.simulate_setup: the stock at the start of this setup as seen along its tool axis), or None.

    npz: top / bot = WCS Z of the centre of the highest / lowest material voxel per column (NaN = none),
    raw = the cell above the top one lies outside the stock box (the top is a face of the raw blank),
    x0 / y0 / res = the grid, band = how far the real surface may be from a voxel centre along Z.
    H is exact where `raw` (the blank's own faces, rasterised from the stock box); elsewhere it is the low end
    of what is known (top centre - band / 2 ... + band / 2), marked `quant`."""
    p = getattr(setup, "voxel_stock", None)
    if p is None or not Path(p).exists():
        return None
    d = np.load(p)
    top, bot, raw = np.asarray(d["top"], float), np.asarray(d["bot"], float), np.asarray(d["raw"], bool)
    x0, y0, r, band = float(d["x0"]), float(d["y0"]), float(d["res"]), float(d["band"])
    xs, ys = grid.centers()
    ii = np.floor((xs - x0) / r).astype(int)
    jj = np.floor((ys - y0) / r).astype(int)
    okx = (ii >= 0) & (ii < top.shape[1])
    oky = (jj >= 0) & (jj < top.shape[0])
    T = np.full((len(ys), len(xs)), np.nan)
    B = np.full_like(T, np.nan)
    Rw = np.zeros(T.shape, bool)
    sub = np.ix_(np.nonzero(oky)[0], np.nonzero(okx)[0])
    src = np.ix_(jj[oky], ii[okx])
    T[sub], B[sub], Rw[sub] = top[src], bot[src], raw[src]
    has = np.isfinite(T)
    # the raw blank seen from this setup: exact top of its box
    c = setup.to_wcs(job.stock_corners())
    quads = ((0, 1, 3, 2), (4, 5, 7, 6), (0, 1, 5, 4), (2, 3, 7, 6), (0, 2, 6, 4), (1, 3, 7, 5))
    tris = np.array([[c[q[0]], c[q[1]], c[q[2]]] for q in quads] + [[c[q[0]], c[q[2]], c[q[3]]] for q in quads])
    Hbox = grid.empty()
    zmap.raster_top(Hbox, grid.x0, grid.y0, grid.res, np.ascontiguousarray(tris))
    exact = has & Rw & (Hbox > zmap.AIR * 0.5)
    H = np.where(exact, Hbox, np.where(has, T - band / 2.0, zmap.AIR))
    far = np.where(has, B - r / 2.0, np.inf)
    return np.ascontiguousarray(H), far, has & ~exact, band


def z_sign(setup: Setup):
    """+1 / -1 if the setup's tool axis is the part's +Z / -Z (top / flipped), else None (side or tilted)."""
    Rm = setup.matrix[:3, :3]
    if abs(Rm[2, 0]) < 1e-9 and abs(Rm[2, 1]) < 1e-9 and abs(abs(Rm[2, 2]) - 1) < 1e-9:
        return 1 if Rm[2, 2] > 0 else -1
    return None


def axis_sign(setup: Setup):
    """(a, s) when every WCS axis of the setup runs along a part axis (top, flip, side, end, in any of the 24
    square positions): a = the part axis (0, 1, 2) the tool axis runs along, s = +1 / -1 its direction (tip ->
    spindle). None for a tilted setup."""
    Rm = setup.matrix[:3, :3]
    A = np.abs(Rm)
    if np.abs(A - np.round(A)).max() > 1e-6 or not (np.round(A).sum(axis=0) == 1).all() \
            or not (np.round(A).sum(axis=1) == 1).all():
        return None
    a = int(np.argmax(A[2]))
    return a, (1 if Rm[2, a] > 0 else -1)


def view_setup(a: int, s: int) -> Setup:
    """A setup with no program that looks at the part along part axis a from its +/- side (WCS = part frame,
    turned): for the final leftover views."""
    r2 = np.zeros(3)
    r2[a] = s
    r0 = np.zeros(3)
    r0[(a + 1) % 3] = 1.0
    M = np.eye(4)
    M[:3, :3] = np.array([r0, np.cross(r2, r0), r2])
    return Setup(name=f"view {'+' if s > 0 else '-'}{'XYZ'[a]}", nc_files=[], matrix=M)


class ColumnStock:
    """In-process stock carried between setups, for setups whose tool axis is a part axis (top, flip, the four
    sides, in any order): per part axis one material interval [lo, hi] along that axis for every column of the
    part frame, kept on a grid over the other two axes. A 3-axis setup removes everything above its final
    height field, so the stock is exactly the stock box cut by the three interval sets, and a setup along X
    starts from what the top, flip and Y setups left, not from the raw box or the finished part.

    What a setup along axis a sees: the interval along a itself is exact (heights are stored as cut). Where the
    top of its column was made by a setup along another axis (a wall of a pocket milled from the top, seen from
    the side), the height is only known to one cell of the grid: `start` returns it at the low end of that cell
    and marks the column `quant`. Tilted (3+2) setups start from the raw stock box and do not update it.

    `top` / `bot` / `grid` are the Z intervals (the two-sided stock of top + flip jobs)."""

    def __init__(self, job: Job, res: float):
        lo, hi = np.asarray(job.stock_min, float), np.asarray(job.stock_max, float)
        m = job.sim["margin"]
        self.res = float(res)
        self.grids, self.f_lo, self.f_hi = [], [], []
        for a in range(3):
            u, v = [k for k in range(3) if k != a]
            g = zmap.Grid(lo[u] - m, lo[v] - m, hi[u] + m, hi[v] + m, res)
            us, vs = g.centers()
            inside = (us[None, :] >= lo[u]) & (us[None, :] <= hi[u]) & (vs[:, None] >= lo[v]) & (vs[:, None] <= hi[v])
            self.grids.append(g)
            f_hi, f_lo = np.where(inside, hi[a], -np.inf), np.where(inside, lo[a], np.inf)
            # job.json stock.air: a box without material. Along an axis on which it reaches a face of the stock
            # box the columns through it end at the box (both faces: no material in the column at all); the stock
            # is the cut of the three interval sets, so one axis is enough to take the box away
            eps = 1e-6 * float(np.abs(hi - lo).max())
            for lo_a, hi_a in getattr(job, "stock_air", None) or []:
                foot = (us[None, :] >= lo_a[u]) & (us[None, :] <= hi_a[u]) & (vs[:, None] >= lo_a[v]) & (vs[:, None] <= hi_a[v])
                top_open, bot_open = hi_a[a] >= hi[a] - eps, lo_a[a] <= lo[a] + eps
                if top_open and bot_open:
                    f_hi, f_lo = np.where(foot, -np.inf, f_hi), np.where(foot, np.inf, f_lo)
                elif top_open:
                    f_hi = np.where(foot, np.minimum(f_hi, lo_a[a]), f_hi)
                elif bot_open:
                    f_lo = np.where(foot, np.maximum(f_lo, hi_a[a]), f_lo)
            self.f_hi.append(f_hi)
            self.f_lo.append(f_lo)
        # where cell 0 starts along each part axis and how many cells (the same in every grid that has the axis)
        self.o = [self.grids[1].x0, self.grids[0].x0, self.grids[0].y0]
        self.n = [self.grids[1].nx, self.grids[0].nx, self.grids[0].ny]
        self.cut = [False, False, False]      # a setup along this axis has removed material
        if getattr(job, "stock_air", None):
            self.cut = [True, True, True]     # stock.air: the loaded stock is already not the plain box
        self.setups_done = 0

    grid = property(lambda self: self.grids[2])
    top = property(lambda self: self.f_hi[2])
    bot = property(lambda self: self.f_lo[2])

    @staticmethod
    def carries(setup: Setup) -> bool:
        """True when the setup starts from, and updates, the carried stock (its axes are part axes)."""
        return axis_sign(setup) is not None

    def _sample(self, arr, g: zmap.Grid, x, y, fill):
        ix = np.floor((x - g.x0) / g.res).astype(np.int64)
        iy = np.floor((y - g.y0) / g.res).astype(np.int64)
        ok = (ix >= 0) & (ix < g.nx) & (iy >= 0) & (iy < g.ny)
        out = np.full(x.shape, fill, dtype=arr.dtype)
        out[ok] = arr[iy[ok], ix[ok]]
        return out

    def _field(self, k: int, a: int, which):
        """Interval field of axis k as [cell along a, cell along the third axis]."""
        u, _ = [q for q in range(3) if q != k]
        F = which[k]
        return np.ascontiguousarray(F if u != a else F.T)

    def start(self, setup: Setup, grid: zmap.Grid):
        """(H, far, quant) on the setup's WCS grid: top of the stock, the far (lower) end of that material and
        which columns are only known to one cell (see the class text). AIR / inf where there is no stock."""
        return self.start_runs(setup, grid)[:3]

    def start_runs(self, setup: Setup, grid: zmap.Grid):
        """(H, far, quant, H2, gap, low): `start`, and what lies under the first material of a column when
        setups along the other axes hollowed it (a wall with a cavity behind it): H2 = top of the next material
        (AIR: none), gap = a height in the air between the two, low = the lower end of the whole column. H2 is
        None when no setup along another axis has cut (plain two-sided stock)."""
        a, s = axis_sign(setup)
        Rm, t = setup.matrix[:3, :3], setup.matrix[:3, 3]
        xs, ys = grid.centers()
        X, Y = np.meshgrid(xs, ys)
        p = np.stack([X - t[0], Y - t[1], np.zeros_like(X)], axis=-1) @ Rm   # R^T (w - t); component a unused
        b, c = [k for k in range(3) if k != a]
        hi = self._sample(self.f_hi[a], self.grids[a], p[..., b], p[..., c], -np.inf)
        lo = self._sample(self.f_lo[a], self.grids[a], p[..., b], p[..., c], np.inf)
        filled = hi > lo
        with np.errstate(invalid="ignore"):
            U = np.where(filled, (hi if s > 0 else -lo) + t[2], zmap.AIR)
            Lw = np.where(filled, (lo if s > 0 else -hi) + t[2], np.inf)
        if not (self.cut[b] or self.cut[c]):
            return U, Lw, np.zeros(U.shape, bool), None, None, Lw
        jb = np.floor((p[..., b] - self.o[b]) / self.res).astype(np.int64)
        jc = np.floor((p[..., c] - self.o[c]) / self.res).astype(np.int64)
        jb[(jb < 0) | (jb >= self.n[b])] = -1
        jc[(jc < 0) | (jc >= self.n[c])] = -1
        H, far, quant = np.empty(U.shape), np.empty(U.shape), np.zeros(U.shape, bool)
        H2, gap = np.empty(U.shape), np.empty(U.shape)
        zmap.column_scan(np.ascontiguousarray(U), np.ascontiguousarray(np.where(filled, Lw, 0.0)),
                         np.ascontiguousarray(p[..., b]), np.ascontiguousarray(p[..., c]), jb, jc, s, float(t[2]),
                         float(self.o[a]), self.res,
                         self._field(b, a, self.f_lo), self._field(b, a, self.f_hi),
                         self._field(c, a, self.f_lo), self._field(c, a, self.f_hi), H, far, quant, H2, gap)
        return H, far, quant, H2, gap, Lw

    def initial(self, setup: Setup, grid: zmap.Grid) -> np.ndarray:
        return self.start(setup, grid)[0]

    def far_end(self, setup: Setup, grid: zmap.Grid) -> np.ndarray:
        """WCS Z of the material's far (underside) end per cell; material exists between it and H."""
        return self.start(setup, grid)[1]

    def update(self, setup: Setup, grid: zmap.Grid, H: np.ndarray, H0: np.ndarray | None = None):
        """Take over what the setup cut: H = its final height field on `grid`, H0 = the field it started from
        (default: `start`). Only cells the setup lowered are stored, so a height that was only known to a cell
        is never written back as if a tool had cut it."""
        a, s = axis_sign(setup)
        if H0 is None:
            H0 = self.start(setup, grid)[0]
        Rm, t = setup.matrix[:3, :3], setup.matrix[:3, 3]
        g = self.grids[a]
        b, c = [k for k in range(3) if k != a]
        us, vs = g.centers()
        Uu, Vv = np.meshgrid(us, vs)
        P = np.zeros(Uu.shape + (3,))
        P[..., b], P[..., c] = Uu, Vv
        w = P @ Rm.T + t
        h = self._sample(H, grid, w[..., 0], w[..., 1], zmap.AIR)
        h0 = self._sample(H0, grid, w[..., 0], w[..., 1], zmap.AIR)
        cut = (h0 > zmap.AIR * 0.5) & (h > zmap.AIR * 0.5) & (h < h0 - 1e-9)
        zp = s * (h - t[2])
        if s > 0:
            self.f_hi[a] = np.where(cut, np.minimum(self.f_hi[a], zp), self.f_hi[a])
        else:
            self.f_lo[a] = np.where(cut, np.maximum(self.f_lo[a], zp), self.f_lo[a])
        if cut.any():
            self.cut[a] = True
        self.setups_done += 1


def _leftover_view(job: Job, column: ColumnStock, a: int, s: int, tris):
    """Leftover of the carried stock seen along part axis a from its +/- side: (left on the part, left outside
    the part's outline, grid, view setup, H)."""
    vs = view_setup(a, s)
    lo, hi = job.stock_box_wcs(vs)
    m = job.sim["margin"]
    g = zmap.Grid(lo[0] - m, lo[1] - m, hi[0] + m, hi[1] + m, column.res)
    H, far, _ = column.start(vs, g)
    tw = vs.to_wcs(tris.reshape(-1, 3)).reshape(-1, 3, 3)
    P = g.empty()
    zmap.raster_top(P, g.x0, g.y0, g.res, np.ascontiguousarray(tw))
    part = P > zmap.AIR * 0.5
    size = 2 * int(job.sim["edge_band_cells"]) + 1
    T = ndimage.maximum_filter(np.where(part, P, -np.inf), size=size, mode="nearest")
    near = np.isfinite(T)
    material = (H > zmap.AIR * 0.5) & (H > far + 1e-9)
    with np.errstate(invalid="ignore"):
        on = np.where(material & near, H - np.maximum(T, far), 0.0)
        out = np.where(material & ~near, H - far, 0.0)
    return np.maximum(on, 0.0), np.maximum(out, 0.0), g, vs, H, int(part.sum())


def final_check(job: Job, column: ColumnStock, save_dir=None, png=False) -> dict:
    """Leftover after all setups. Top + flip jobs: part top from +Z, part bottom from -Z, nothing outside the
    part. Jobs with side setups: the same from every side that had a setup, on the stock all setups left."""
    tris = part_triangles(job)
    if column.cut[0] or column.cut[1]:
        return _final_views(job, column, tris, save_dir)
    g = column.grid
    Pt = g.empty()
    zmap.raster_top(Pt, g.x0, g.y0, g.res, np.ascontiguousarray(tris))
    flipped = tris.copy()
    flipped[..., 2] *= -1
    Pb = g.empty()
    zmap.raster_top(Pb, g.x0, g.y0, g.res, np.ascontiguousarray(flipped))
    part = Pt > zmap.AIR * 0.5
    Pb = -Pb
    size = 2 * int(job.sim["edge_band_cells"]) + 1
    Ttop = ndimage.maximum_filter(np.where(part, Pt, -np.inf), size=size, mode="nearest")
    Tbot = ndimage.minimum_filter(np.where(part, Pb, np.inf), size=size, mode="nearest")
    top, bot = column.top, column.bot
    filled = top > bot
    near = np.isfinite(Ttop)
    with np.errstate(invalid="ignore"):
        left_top = np.where(filled & near, top - Ttop, 0.0)
        left_bot = np.where(filled & near, Tbot - bot, 0.0)
        left_out = np.where(filled & ~near, top - bot, 0.0)
    left = np.maximum(np.maximum(left_top, left_bot), left_out)
    tol = job.tol
    lmask = left > tol["leftover"]
    part_cells = max(int(part.sum()), 1)
    res = {"leftover": {"max": round(float(left.max(initial=0.0)), 5),
                        "area_pct": round(100 * lmask.sum() / part_cells, 3), "cells": int(lmask.sum()),
                        "regions": _regions(lmask, left, g), "frame": "part"},
           "from_top_max": round(float(left_top.max(initial=0.0)), 5),
           "from_bottom_max": round(float(left_bot.max(initial=0.0)), 5),
           "outside_part_max": round(float(left_out.max(initial=0.0)), 5)}
    if save_dir is not None:
        np.savez_compressed(Path(save_dir) / "final_columns.npz", top=np.where(filled, top, np.nan),
                            bot=np.where(filled, bot, np.nan), leftover=left, extent=np.array(g.extent()))
    return res


def _final_views(job: Job, column: ColumnStock, tris, save_dir=None) -> dict:
    """final_check for a job with side setups: leftover seen from +Z, -Z and both sides of every other part axis
    a setup worked along. Heights that are only known to a cell are taken at their low end, so a side face that
    is finished never shows as leftover; what is reported is at least that thick."""
    tol = job.tol
    views = [(2, 1), (2, -1)] + [(a, s) for a in (0, 1) if column.cut[a] for s in (1, -1)]
    per, regions, cells, pct, outside = {}, [], 0, 0.0, 0.0
    for a, s in views:
        on, out, g, vs, H, part_cells = _leftover_view(job, column, a, s, tris)
        left = np.maximum(on, out)
        lmask = left > tol["leftover"]
        name = vs.name[5:]
        per[name] = round(float(left.max(initial=0.0)), 5)
        outside = max(outside, float(out.max(initial=0.0)))
        cells += int(lmask.sum())
        pct = max(pct, 100 * lmask.sum() / max(part_cells, 1))
        Rm, t = vs.matrix[:3, :3], vs.matrix[:3, 3]
        for r in _regions(lmask, left, g):
            x, y = r["worst_xy"]
            iy = min(max(int((y - g.y0) / g.res), 0), g.ny - 1)
            ix = min(max(int((x - g.x0) / g.res), 0), g.nx - 1)
            pt = (np.array([x, y, H[iy, ix]]) - t) @ Rm
            regions.append({**r, "view": name, "worst_xy": [round(float(v), 4) for v in pt]})
        if save_dir is not None and (a, s) == (2, 1):
            np.savez_compressed(Path(save_dir) / "final_columns.npz", top=np.where(H > zmap.AIR * 0.5, H, np.nan),
                                leftover=left, extent=np.array(g.extent()))
    regions.sort(key=lambda r: -r["max"])
    return {"leftover": {"max": max(per.values()), "area_pct": round(pct, 3), "cells": cells,
                         "regions": regions[:10], "frame": "part, one view per machined side"},
            "views": per, "from_top_max": per["+Z"], "from_bottom_max": per["-Z"],
            "outside_part_max": round(outside, 5)}


def simulate_setup(job: Job, setup: Setup, moves, *, res=None, save_dir=None, png=False,
                   column: ColumnStock | None = None) -> dict:
    t_start = time.perf_counter()
    res = res or job.sim["resolution"]
    tol = job.tol
    lo, hi = job.stock_box_wcs(setup)
    margin = job.sim["margin"]
    grid = zmap.Grid(lo[0] - margin, lo[1] - margin, hi[0] + margin, hi[1] + margin, res)
    xs, ys = grid.centers()
    inside = (xs[None, :] >= lo[0]) & (xs[None, :] <= hi[0]) & (ys[:, None] >= lo[1]) & (ys[:, None] <= hi[1])
    carried = column is not None and column.carries(setup)
    quant = np.zeros((grid.ny, grid.nx), bool)
    from_part = False
    H2 = gap = low = None        # columns hollowed by setups along another axis (ColumnStock.start_runs)
    if carried:
        H, far, quant, H2, gap, low = column.start_runs(setup, grid)
        stock_label = "in-process stock from previous setups" if column.setups_done else "raw stock box"
    else:
        H, far = np.where(inside, hi[2], zmap.AIR), np.full((grid.ny, grid.nx), float(lo[2]))
        stock_label = "raw stock box"
    if getattr(setup, "initial_stock", None) == "part" and part_triangles(job) is not None:
        # job.json says so (the setups before this one are not in the job): start from the finished part seen
        # from this setup's tool axis. Nothing is known about the stock then: no leftover, no rapid into stock.
        tw0 = setup.to_wcs(part_triangles(job).reshape(-1, 3)).reshape(-1, 3, 3)
        P0 = grid.empty()
        zmap.raster_top(P0, grid.x0, grid.y0, grid.res, np.ascontiguousarray(tw0))
        H = np.where(P0 > zmap.AIR * 0.5, P0, zmap.AIR)
        far = np.full(H.shape, float(lo[2]))
        quant[:] = False
        H2 = None
        carried, from_part = False, True
        stock_label = "finished part (initial_stock: part)"
    ip = inprocess_heights(setup, grid) if not from_part else None
    vs = voxel_heights(job, setup, grid) if ip is None and not from_part else None
    from_voxel = False
    quant_band = None
    if ip is not None:
        # exact in-process stock from the primary simulation (faced surfaces, side setups, earlier setups)
        H, far = ip
        quant[:] = False
        H2 = None
        stock_label = "in-process stock (primary simulation)"
    elif vs is not None:
        # the stock the setups before this one left, from the 3D voxel simulation, seen along this setup's
        # tool axis (run.py hands it to tilted setups and to every setup after one: the column stock cannot
        # carry a tilted cut). Raw faces of the blank are exact; a face an earlier setup made is known to
        # `quant_band` and taken at its low end.
        H, far, quant, quant_band = vs
        H2 = None
        carried, from_voxel = False, True
        stock_label = (f"stock left by the setups before, from the 3D voxel simulation (machined faces known to "
                       f"{quant_band:.3g} {job.units})")
    elif setup is not job.setups[0]:
        stock_label += " [raw-blank assumption]" if not (carried or from_part) else ""
    H = np.ascontiguousarray(H, dtype=np.float64)
    H_init = H.copy()
    last = np.full(H.shape, -1, np.int64)
    # underside of the first material and top of the next (zmap.sweep_range). The underside is always given: a
    # column this setup cuts right through (down to where an earlier setup cut from the other side, or out of the
    # blank's far face) holds no stock from then on, so a later rapid or feed in it removes nothing. Without it a
    # move below the level the column was cut to counted as "rapid through stock" in a column that is empty.
    F = np.ascontiguousarray(np.where(np.isfinite(far) & (H > zmap.AIR * 0.5), far, zmap.AIR))
    far_init = np.where(np.isfinite(far), far, np.nan)
    H2 = np.ascontiguousarray(H2) if H2 is not None else np.full(H.shape, zmap.AIR)
    F_init, H2_init = F.copy(), H2.copy()

    missing = sorted({m.tool for m in moves if m.tool and m.tool not in job.tools})
    from . import intended
    intended.prepare_job(job)            # adjustable boring heads: dialled diameter (no-op once done)
    tk = sim_tooling(job, moves)
    segs, stool, srapid, smove, tool_ids = tk["segs"], tk["stool"], tk["srapid"], tk["smove"], tk["tool_ids"]
    n = len(segs)
    out_depth, out_vol, out_holder, out_flute = (np.zeros(n) for _ in range(4))
    out_holder_k = np.full(n, -1, np.int64)
    near_rows, restart_rows, beside_rows = [], [], []
    # job.json "blank": rapids and entries against the largest blank the sheet allows (BlankWatch), read during
    # the one sweep of this setup. None when no blank is declared: nothing below changes then
    watch = BlankWatch.for_setup(job, setup, grid, lo, hi, tk, from_part)
    t0 = time.perf_counter()
    if n:
        zmax = float(max(hi[2], H.max()))
        args = (tk["kind"], tk["R"], tk["a"], tk["b"], tk["flute"], tk["body_r"], tk["cyl_off"], tk["cyl_r"],
                zmax, float(tol["holder_clearance"]), float(job.sim["search_tolerance"]))
        near_rows, restart_rows, beside_rows = _sweep_blocks(job, grid, H, H_init, quant, last, moves, tk, args, tol,
                                                out_depth, out_vol, out_holder, out_holder_k, out_flute, F, H2,
                                                qadd=quant_band, watch=watch)
        apply_axial_reach(out_flute, tk)
    t_sweep = time.perf_counter() - t0
    # cells where a tool went through the first material into the room behind it: the height is now the top of
    # the next material. `stopped`: the tool ended in that room, so that top is another setup's surface (known
    # to one cell); the stock keeps a height in the air above it, not that surface as if this setup had cut it.
    broke = (F_init > zmap.AIR * 0.5) & (F < zmap.AIR * 0.5)
    stopped = broke & (H >= H2_init - 1e-12)
    if broke.any():
        far = np.where(broke, low, far)
    if carried:
        column.update(setup, grid, np.where(stopped, gap, H) if stopped.any() else H, H_init)

    def moves_report(mask, values, what, part=None):
        idx = np.nonzero(mask)[0]
        rows = {}
        for s in idx:
            m = moves[smove[s]]
            k = (m.file, m.line)
            v = float(values[s])
            if k not in rows or v > rows[k]["max"]:
                rows[k] = {"file": m.file, "line": m.line, "tool": m.tool, "max": round(v, 5), "text": m.text}
                if what.startswith("rapid"):
                    rows[k]["stock"] = _stock_under(grid, H_init, far_init, quant, segs[s], float(tk["R"][stool[s]]))
                if part is not None and m.tool in job.tools:
                    asm = job.tools[m.tool].assembly()
                    kk = int(part[s])
                    rows[k]["part"] = asm[kk][2] if 0 <= kk < len(asm) else "?"
        rows = sorted(rows.values(), key=lambda r: -r["max"])
        return {"count": len(rows), "worst": rows[:10], "what": what}

    rapid = moves_report((srapid == 1) & (out_depth > tol["rapid_contact"]), out_depth,
                         "rapid removes material (rapid through stock)")
    holder = moves_report(out_holder > 0, out_holder, "shank or holder below the top of remaining material",
                          part=out_holder_k)
    flutes = moves_report(out_flute > tol["gouge"], out_flute, "cut deeper than the tool's flute length")
    thread_idx = [i for i, t in enumerate(tool_ids) if job.tools[t].sim_mode == "thread"]
    thread = moves_report(np.isin(stool, thread_idx) & (srapid == 0) & (out_depth > tol["rapid_contact"]),
                          out_depth, "tap/thread mill cut material inside 0.75 x its diameter (hole not drilled?)")
    bar = moves_report(tk["probe"] & (out_depth > tol["rapid_contact"]), out_depth, BAR_IN_SOLID)
    used = {tool_ids[i] for i in np.unique(stool) if 0 <= i < len(tool_ids)}
    not_simulated = sorted({f"T{t}" for t in tool_ids if job.tools[t].sim_mode == "skip"})
    # of those: the ones the 3D voxel check sweeps (keyseat, T-slot, dovetail), and the ones nothing sweeps
    in_voxel = sorted({f"T{t}" for t in used if job.tools[t].sim_mode == "skip" and job.tools[t].undercut_form})
    nowhere = sorted({f"T{t}" for t in used if job.tools[t].sim_mode == "skip" and not job.tools[t].undercut_form})
    no_holder = sorted({f"T{t}" for t in tool_ids if not job.tools[t].assembly()})

    # per-tool removed volume and air cutting share
    per_tool = {}
    for i, t in enumerate(tool_ids):
        sel = (stool == i) & (srapid == 0)
        if sel.any():
            lens = np.linalg.norm(segs[sel, 3:] - segs[sel, :3], axis=1)
            cutting = lens[out_vol[sel] > 0].sum()
            per_tool[f"T{t}"] = {"removed_volume": round(float(out_vol[sel].sum()), 4),
                                 "feed_length": round(float(lens.sum()), 3),
                                 "air_feed_pct": round(100 * (1 - cutting / max(lens.sum(), 1e-12)), 1)}

    result = {"setup": setup.name, "resolution": res, "grid": [grid.nx, grid.ny], "segments": n,
              "initial_stock": stock_label,
              "missing_tools": missing, "rapid_through_stock": rapid, "holder_collision": holder,
              "beyond_flute_length": flutes, "thread_tool_in_solid": thread, "boring_bar_in_solid": bar,
              "per_tool": per_tool,
              "tools_not_simulated": not_simulated, "tools_without_holder": no_holder,
              "undercut_in_voxel_only": in_voxel, "undercut_not_simulated": nowhere,
              # False: the setup started from the finished part (job.json initial_stock: part), so leftover,
              # rapids into stock and what a tool removes say nothing about the real stock
              "stock_judged": not from_part,
              "stock_known_to_a_cell_pct": round(100 * float(quant.sum()) / max(int((H_init > zmap.AIR * 0.5).sum()), 1), 1),
              "rapid_near_stock": {"count": len(near_rows), "limit": float(tol["rapid_clearance"]),
                                   "worst": sorted(near_rows, key=lambda r: r["clear"])[:20],
                                   "what": "G0 closer than rapid_clearance to the stock left at that moment"},
              "rapid_beside_wall": {"count": len(beside_rows), "limit": float(tol["rapid_clearance"]),
                                    "per_depth": float(tol["rapid_side_per_depth"]),
                                    "worst": sorted(beside_rows, key=lambda r: r["margin"])[:20],
                                    "what": "G0 that runs down or along beside stock another tool left, with less "
                                            "sideways room than rapid_clearance + rapid_side_per_depth x the depth "
                                            "it runs below the top of that stock"},
              "restart_needs_earlier_tool": {"count": len(restart_rows), "rows": restart_rows,
                                             "what": "G0 into room an earlier tool of this setup cut: fine in "
                                                     "sequence, a crash when the program is restarted at this "
                                                     "tool before that cut is there"}}

    if watch is not None:
        result["blank"] = watch.result(moves, out_vol, job.units, out_depth, float(tol["rapid_contact"]))

    # ---- compare with the part
    tris = part_triangles(job)
    if tris is not None:
        t1 = time.perf_counter()
        tw = setup.to_wcs(tris.reshape(-1, 3)).reshape(-1, 3, 3)
        P = grid.empty()
        zmap.raster_top(P, grid.x0, grid.y0, grid.res, np.ascontiguousarray(tw))
        t_raster = time.perf_counter() - t1
        has_part = P > zmap.AIR * 0.5
        k = int(job.sim["edge_band_cells"])
        size = 2 * k + 1
        big = 1e29
        P_lo = ndimage.minimum_filter(np.where(has_part, P, -big), size=size, mode="nearest")
        floor_z = setup.leftover_floor_z
        if floor_z is None:
            floor_z = float(tw[..., 2].min())
        T = np.where(has_part, P, floor_z)
        T_hi = ndimage.maximum_filter(T, size=size, mode="nearest")
        material = H > far + 1e-9   # far = stock bottom, or the underside carried from earlier setups
        Hc = np.maximum(H, np.where(np.isfinite(far), far, zmap.AIR))  # cutting below the underside removes nothing
        # A surface an earlier setup made and this setup did not touch is that setup's to answer for: a 3-axis
        # setup shows everything it removed in its own view, so its gouge is reported there (with the NC lines),
        # and here it would only repeat as "tool unknown". It also keeps the one-cell uncertainty of a column
        # whose top another axis' setup made (quant) out of this setup's gouge.
        inherited = (carried & (H >= H_init - 1e-9) & (H_init < float(hi[2]) - 1e-9)) | stopped
        if from_voxel:
            inherited = inherited | (H >= H_init - 1e-9)
        seen = inside | from_voxel
        gouge = np.where(has_part & seen & (P_lo > -big / 2) & ~inherited, P_lo - Hc, 0.0)
        gmask = gouge > tol["gouge"]
        left = np.where(material & inside, H - np.maximum(T_hi, np.where(np.isfinite(far), far, T_hi)), 0.0)
        if from_voxel:
            # a tilted blank is not a box in this view: no `inside` footprint, and a face this setup did not
            # touch is only known to quant_band (taken at its low end, like the column stock's side faces)
            left = np.where(material, H - np.maximum(T_hi, np.where(np.isfinite(far), far, T_hi)), 0.0)
        lmask = left > tol["leftover"]
        part_cells = max(int(has_part.sum()), 1)

        # cuts the model does not show but the tool and the geometry justify (checks.intended): a connected
        # gouge region is waived only when every cell of it is
        waived, intended_res, why, by_tool = _waive(job, setup, grid, gmask, gouge, Hc, last, smove, moves)
        fmask = gmask & ~waived
        culprits = {}
        for s in last[fmask]:
            if s >= 0:
                m = moves[smove[s]]
                key = (m.file, m.line)
                culprits[key] = culprits.get(key, 0) + 1
        top_culprits = sorted(culprits.items(), key=lambda kv: -kv[1])[:10]
        g_regions = _regions(fmask, np.where(fmask, gouge, 0.0), grid)
        for r in g_regions:
            r["not_waived"] = why(r["worst_xy"])
        result["gouge"] = {
            "max": round(float(gouge[fmask].max(initial=0.0)), 5),
            "area_pct": round(100 * fmask.sum() / part_cells, 3),
            "cells": int(fmask.sum()),
            "regions": g_regions,
            "lines": [{"file": f, "line": ln, "cells": c, "text": moves_by_line(moves, f, ln)}
                      for (f, ln), c in top_culprits],
            # unwaived gouge cells cut by a chamfer / spot / drill tool: the intended-cut limits were applied to
            # them cell by cell at this resolution and they are over the limit, so run.py never lets the coarser
            # voxel pass turn them into a warning
            "by_intended_tool": by_tool,
        }
        intended_res["area_pct"] = round(100 * waived.sum() / part_cells, 3)
        result["intended"] = intended_res
        result["leftover"] = {
            "max": round(float(left.max(initial=0.0)), 5),
            "area_pct": round(100 * lmask.sum() / part_cells, 3),
            "cells": int(lmask.sum()),
            "regions": _regions(lmask, left, grid),
            "floor_z": round(floor_z, 5),
        }
        result["part_cells"] = part_cells
        result["timing_s"] = {"sweep": round(t_sweep, 3), "raster": round(t_raster, 3)}
        if save_dir is not None:
            save_dir.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(save_dir / f"{_safe(setup.name)}_maps.npz", sim=np.where(material, H, np.nan),
                                part=np.where(has_part, P, np.nan), gouge=gouge, leftover=left,
                                intended=waived, extent=np.array(grid.extent()))
            if png:
                _png(save_dir / f"{_safe(setup.name)}_maps.png", grid, H, material, P, has_part,
                     np.where(waived, 0.0, gouge), left, tol, setup.name, job.units, waived=waived)
    else:
        result["timing_s"] = {"sweep": round(t_sweep, 3)}
    result["timing_s"]["total"] = round(time.perf_counter() - t_start, 3)
    return result


def _stock_under(grid, H0, far0, quant, sg, R) -> dict | None:
    """What the stock map held under one move when the setup started: the highest column within the tool radius
    of the path that stood above the move's lowest Z. {"top", "under" (None = solid down to the blank's far
    face), "x", "y", "cells", "known_to_cell"}: the words a reader needs to tell a real hit from the map's limit."""
    res = grid.res
    z = min(float(sg[2]), float(sg[5]))
    c0 = max(int((min(sg[0], sg[3]) - R - grid.x0) / res), 0)
    c1 = min(int((max(sg[0], sg[3]) + R - grid.x0) / res) + 1, grid.nx)
    j0 = max(int((min(sg[1], sg[4]) - R - grid.y0) / res), 0)
    j1 = min(int((max(sg[1], sg[4]) + R - grid.y0) / res) + 1, grid.ny)
    if c1 <= c0 or j1 <= j0:
        return None
    X, Y = np.meshgrid(grid.x0 + (np.arange(c0, c1) + 0.5) * res, grid.y0 + (np.arange(j0, j1) + 0.5) * res)
    d = np.array([sg[3] - sg[0], sg[4] - sg[1]], float)
    L2 = float(d @ d)
    t = np.zeros(X.shape) if L2 < 1e-18 else np.clip(((X - sg[0]) * d[0] + (Y - sg[1]) * d[1]) / L2, 0.0, 1.0)
    near = (X - sg[0] - t * d[0]) ** 2 + (Y - sg[1] - t * d[1]) ** 2 <= R * R
    h = H0[j0:j1, c0:c1]
    f = far0[j0:j1, c0:c1]
    with np.errstate(invalid="ignore"):
        hit = near & (h > zmap.AIR * 0.5) & (h > z + 1e-9) & ~(h <= f + 1e-9)
    if not hit.any():
        return None
    jj, ii = np.nonzero(hit)
    k = int(np.argmax(h[jj, ii]))
    under = float(f[jj[k], ii[k]])
    return {"top": round(float(h[jj[k], ii[k]]), 5), "under": None if not np.isfinite(under) else round(under, 5),
            "x": round(float(X[jj[k], ii[k]]), 4), "y": round(float(Y[jj[k], ii[k]]), 4), "cells": int(hit.sum()),
            "known_to_cell": bool(quant[j0:j1, c0:c1][hit].any())}


def _seg_rect(ax, ay, bx, by, lo, hi):
    """Closest approach of the XY segment a-b to the rectangle lo..hi: (distance, point of the segment, point of
    the rectangle). Distance 0 when the segment touches or enters it (the points are then where it comes in)."""
    t0, t1, inside = 0.0, 1.0, True
    for a, b, l, h in ((ax, bx, lo[0], hi[0]), (ay, by, lo[1], hi[1])):
        d = b - a
        if abs(d) < 1e-12:
            if a < l or a > h:
                inside = False
                break
            continue
        x0, x1 = (l - a) / d, (h - a) / d
        t0, t1 = max(t0, min(x0, x1)), min(t1, max(x0, x1))
        if t0 > t1:
            inside = False
            break
    if inside:
        p = (ax + t0 * (bx - ax), ay + t0 * (by - ay))
        return 0.0, p, p
    best = None
    for px, py in ((ax, ay), (bx, by)):
        qx, qy = min(max(px, lo[0]), hi[0]), min(max(py, lo[1]), hi[1])
        d = math.hypot(px - qx, py - qy)
        if best is None or d < best[0]:
            best = (d, (px, py), (qx, qy))
    dx, dy = bx - ax, by - ay
    L2 = dx * dx + dy * dy
    for qx, qy in ((lo[0], lo[1]), (lo[0], hi[1]), (hi[0], lo[1]), (hi[0], hi[1])):
        t = 0.0 if L2 < 1e-18 else min(max(((qx - ax) * dx + (qy - ay) * dy) / L2, 0.0), 1.0)
        px, py = ax + t * dx, ay + t * dy
        d = math.hypot(px - qx, py - qy)
        if d < best[0]:
            best = (d, (px, py), (qx, qy))
    return best


class BlankWatch:
    """Rapids and entries of one setup against the LARGEST blank the sheet allows (job.json "blank",
    checks.job.blank_boxes), read during the setup's one sweep: no second simulation.

    The simulation knows the stock box only, to one cell, and its rapid rule looks straight down under the tool: a
    rapid that comes down BESIDE the blank is clear for it at any distance. Here the distance is geometry, exact:
    from the tool to the largest blank's box (and to the nominal one, for the message); the simulation is asked
    only whether the blank's own face still stands there at that moment (the stock cells nearest the move, above
    the tool tip), so a face the program has already cut away, a pocket wall and a finished wall are not findings.

      rapid, beside: the tool's tip is below the top of the largest blank and its side closer than tol
        rapid_clearance to a face of the largest blank that still stands (closer than 0: inside it)
      rapid, above: the tool passes over raw top (cells still at the stock box's top) lower than rapid_clearance
        above the top of the largest blank
      entry: a feed move going down that removes nothing in the simulation (the program takes it as in air)
        while the tool's side is inside the largest blank beside a face that still stands. Only where the
        largest blank is larger than the stock box: with the stock box at the largest blank the simulation
        itself has that move cutting, and a plunge into known stock is not this finding.
    Where the largest blank is larger than the stock box, the material between the two (the shell) is in no
    simulation. It is kept here as its own height field on the same grid and cut by the same moves (only those
    whose tool reaches beyond the stock box are swept on it, in order, up to the move looked at), so that a
    rapid into room an earlier pass cleared in a long blank is no finding and one beside what that pass left is.
    A setup after the first starts it from the stock box's own face cells: where that face was cut by an
    earlier setup the shell is taken as gone with it.
    Not judged: tilted setups and setups that start from the finished part (said in `why`); a move whose tool
    centre is over the stock box (the simulation's own rapid rules see that one)."""

    def __init__(self):
        self.active, self.why = False, ""
        self.rows, self.pending = {}, {}
        self.seconds = 0.0
        self.n_seen = 0

    @classmethod
    def for_setup(cls, job, setup, grid, lo, hi, tk, from_part):
        b = getattr(job, "blank", None)
        if not b:
            return None
        w = cls()
        w.setup = setup.name
        if axis_sign(setup) is None:
            w.why = (f"BLANK SIZES NOT JUDGED in {setup.name}: the setup is tilted (its axes are not part axes); "
                     f"rapids and entries were judged on the stock box only")
            return w
        if from_part:
            w.why = (f"BLANK SIZES NOT JUDGED in {setup.name}: it starts from the finished part (initial_stock: "
                     f"part), so no blank is in it")
            return w
        t0 = time.perf_counter()

        def box(name):
            p, q = np.array(b[name]["min"], float), np.array(b[name]["max"], float)
            c = setup.to_wcs(np.array([[x, y, z] for x in (p[0], q[0]) for y in (p[1], q[1]) for z in (p[2], q[2])]))
            return c.min(axis=0), c.max(axis=0)
        w.N, w.L, w.S = box("nominal"), box("largest"), (np.asarray(lo, float), np.asarray(hi, float))
        Rm = setup.matrix[:3, :3]
        w.faces = {}
        for k in range(3):
            j = int(np.argmax(np.abs(Rm[k])))
            for sgn in (1, -1):
                part = ("+" if sgn * Rm[k, j] > 0 else "-") + "XYZ"[j]
                name = ("+" if sgn > 0 else "-") + "XYZ"[k]
                grow = float(w.L[1][k] - w.N[1][k]) if sgn > 0 else float(w.N[0][k] - w.L[0][k])
                w.faces[(k, sgn)] = {"wcs": name, "part": part, "kind": b["faces"]["xyz"[j]], "plus": round(grow, 6),
                                     "words": f"{name} face" + (f" (part {part})" if part != name else "")}
        w.grid, w.tk, w.clear = grid, tk, float(job.tol["rapid_clearance"])
        w.shell = bool((w.L[1][:2] > w.S[1][:2] + 1e-9).any() or (w.L[0][:2] < w.S[0][:2] - 1e-9).any())
        w.Hs = None
        w.active = True
        w.seconds += time.perf_counter() - t0
        return w

    def start_shell(self, H_init, args):
        """The largest blank's material outside the stock box, as a height field of its own (see the class)."""
        t0 = time.perf_counter()
        g, (Llo, Lhi), (Slo, Shi) = self.grid, self.L, self.S
        res = g.res
        xs, ys = g.centers()
        X, Y = xs[None, :], ys[:, None]
        in_s = (X >= Slo[0]) & (X <= Shi[0]) & (Y >= Slo[1]) & (Y <= Shi[1])
        in_l = (X > Llo[0] - 0.5 * res) & (X < Lhi[0] + 0.5 * res) & (Y > Llo[1] - 0.5 * res) & (Y < Lhi[1] + 0.5 * res)
        # the stock box's own face cell next to each shell cell: raw there = the whole largest height stands
        jx = np.clip(np.floor((np.clip(xs, Slo[0] + 0.5 * res, Shi[0] - 0.5 * res) - g.x0) / res).astype(int), 0, g.nx - 1)
        jy = np.clip(np.floor((np.clip(ys, Slo[1] + 0.5 * res, Shi[1] - 0.5 * res) - g.y0) / res).astype(int), 0, g.ny - 1)
        face = H_init[jy[:, None], jx[None, :]]
        stands = np.where(face >= Shi[2] - 1e-6, float(Shi[2]), face)      # raw: taken to the largest top in look()
        self.Hs = np.ascontiguousarray(np.where(in_l & ~in_s, stands, zmap.AIR), dtype=np.float64)
        self.s_last = np.full(self.Hs.shape, -1, np.int64)
        self.s_F, self.s_H2 = np.full(self.Hs.shape, zmap.AIR), np.full(self.Hs.shape, zmap.AIR)
        tk = self.tk
        segs, stool = tk["segs"], tk["stool"]
        ok = (stool >= 0) & (stool < tk["n_tools"])
        R = np.where(ok, tk["R"][np.clip(stool, 0, len(tk["R"]) - 1)], 0.0)
        xlo, xhi = np.minimum(segs[:, 0], segs[:, 3]) - R, np.maximum(segs[:, 0], segs[:, 3]) + R
        ylo, yhi = np.minimum(segs[:, 1], segs[:, 4]) - R, np.maximum(segs[:, 1], segs[:, 4]) + R
        beyond = (xlo < Slo[0]) | (xhi > Shi[0]) | (ylo < Slo[1]) | (yhi > Shi[1])
        reach = (xhi >= Llo[0] - res) & (xlo <= Lhi[0] + res) & (yhi >= Llo[1] - res) & (ylo <= Lhi[1] + res)
        low = np.minimum(segs[:, 2], segs[:, 5]) < float(self.Hs.max()) + 1e-9
        self.s_idx = np.nonzero(ok & beyond & reach & low)[0]
        self.s_segs = np.ascontiguousarray(segs[self.s_idx])
        self.s_tool = np.ascontiguousarray(stool[self.s_idx])
        self.s_rapid = np.ascontiguousarray(tk["srapid"][self.s_idx])
        k = len(self.s_idx)
        self.s_out = (np.zeros(k), np.zeros(k), np.zeros(k), np.full(k, -1, np.int64), np.zeros(k))
        self.s_args, self.s_done = args, 0
        self.seconds += time.perf_counter() - t0

    def _shell_to(self, i):
        """Cut the shell with every move before segment i."""
        q = int(np.searchsorted(self.s_idx, i))
        if q > self.s_done:
            g = self.grid
            zmap.sweep_range_body(self.Hs, self.s_last, self.s_F, self.s_H2, g.x0, g.y0, g.res, self.s_segs,
                                  self.s_tool, self.s_rapid, *self.s_args, *self.s_out, self.s_done, q)
            self.s_done = q

    def candidates(self, cand, H_init=None, args=None):
        """Mask over the segments: the moves to look at with the stock as it is when they run."""
        if self.shell and H_init is not None:
            self.start_shell(H_init, args)
        t0 = time.perf_counter()
        tk, (Llo, Lhi), (Slo, Shi) = self.tk, self.L, self.S
        segs, stool, srapid = tk["segs"], tk["stool"], tk["srapid"]
        ok = (stool >= 0) & (stool < tk["n_tools"])
        R = np.where(ok, tk["R"][np.clip(stool, 0, len(tk["R"]) - 1)], 0.0)
        zlow = np.minimum(segs[:, 2], segs[:, 5])
        xlo, xhi = np.minimum(segs[:, 0], segs[:, 3]), np.maximum(segs[:, 0], segs[:, 3])
        ylo, yhi = np.minimum(segs[:, 1], segs[:, 4]), np.maximum(segs[:, 1], segs[:, 4])

        def reach(g):          # the tool, grown by g, reaches the largest blank's footprint
            return (xhi + R + g >= Llo[0]) & (xlo - R - g <= Lhi[0]) & (yhi + R + g >= Llo[1]) & (ylo - R - g <= Lhi[1])
        # both ends over the stock box: the simulation's own rules judge that move
        over = (segs[:, 0] >= Slo[0]) & (segs[:, 0] <= Shi[0]) & (segs[:, 3] >= Slo[0]) & (segs[:, 3] <= Shi[0]) \
            & (segs[:, 1] >= Slo[1]) & (segs[:, 1] <= Shi[1]) & (segs[:, 4] >= Slo[1]) & (segs[:, 4] <= Shi[1])
        beside = (zlow < Lhi[2]) & reach(self.clear) & ~over
        above = (zlow < Lhi[2] + self.clear) & reach(0.0)
        self.rapid = cand & ok & (beside | above)
        self.entry = (srapid == 0) & ok & (segs[:, 5] < segs[:, 2] - 1e-9) & beside & reach(0.0) if self.shell \
            else np.zeros(len(segs), bool)
        self.seconds += time.perf_counter() - t0
        return self.rapid | self.entry

    def _near(self, H, sg, D, ring=False):
        """Heights of the stock cells within D of the move's XY path. ring: only the outermost cells of the stock
        box's footprint (the blank's own side faces: a cell further in is a wall the program made)."""
        g = self.grid
        res = g.res
        c0 = max(int(math.floor((min(sg[0], sg[3]) - D - g.x0) / res)), 0)
        c1 = min(int(math.ceil((max(sg[0], sg[3]) + D - g.x0) / res)) + 1, g.nx)
        j0 = max(int(math.floor((min(sg[1], sg[4]) - D - g.y0) / res)), 0)
        j1 = min(int(math.ceil((max(sg[1], sg[4]) + D - g.y0) / res)) + 1, g.ny)
        if c1 <= c0 or j1 <= j0:
            return np.zeros(0)
        px = g.x0 + (np.arange(c0, c1) + 0.5) * res
        py = g.y0 + (np.arange(j0, j1) + 0.5) * res
        dx, dy = sg[3] - sg[0], sg[4] - sg[1]
        L2 = dx * dx + dy * dy
        X, Y = px[None, :], py[:, None]
        t = np.zeros((len(py), len(px))) if L2 < 1e-18 else np.clip(((X - sg[0]) * dx + (Y - sg[1]) * dy) / L2, 0.0, 1.0)
        d = np.hypot(sg[0] + t * dx - X, sg[1] + t * dy - Y)
        h = H[j0:j1, c0:c1]
        keep = (d <= D) & (h > zmap.AIR * 0.5)
        if ring:
            (Slo, Shi) = self.S
            keep &= ((X - Slo[0] < res) | (Shi[0] - X < res) | (Y - Slo[1] < res) | (Shi[1] - Y < res)) \
                & (X >= Slo[0]) & (X <= Shi[0]) & (Y >= Slo[1]) & (Y <= Shi[1])
        return h[keep]

    def _radius(self, ti, up):
        """The tool's radius `up` above its tip (a drill point or a ball is narrower near the tip)."""
        tk = self.tk
        R, kind = float(tk["R"][ti]), int(tk["kind"][ti])
        if kind == 0 or up <= 0:
            return R if kind == 0 else 0.0
        ds = np.linspace(0.0, R, 33)
        hs = np.array([zmap._h(kind, R, float(tk["a"][ti]), float(tk["b"][ti]), float(d)) for d in ds])
        return float(ds[hs <= up + 1e-12].max()) if (hs <= up + 1e-12).any() else 0.0

    def look(self, i, H):
        t0 = time.perf_counter()
        self.n_seen += 1
        tk, (Nlo, Nhi), (Llo, Lhi), (Slo, Shi) = self.tk, self.N, self.L, self.S
        sg, ti = tk["segs"][i], int(tk["stool"][i])
        z = float(min(sg[2], sg[5]))
        R = float(tk["R"][ti])
        res = self.grid.res
        row = None
        dS, pS, _ = _seg_rect(sg[0], sg[1], sg[3], sg[4], Slo, Shi)
        entry = bool(tk["srapid"][i] == 0)
        if z < Lhi[2] - 1e-9 and dS > 1e-9:
            # beside: the stock cells nearest the path are the blank's own face there; does it stand above the tip?
            near = self._near(H, sg, dS + 1.5 * res, ring=True)
            top = float(near.max()) if len(near) else None
            if self.Hs is not None:
                # and what the moves before this one left of the largest blank outside the stock box: within the
                # rapid clearance of the tool for a rapid, in the tool's way for an entry (to one cell)
                self._shell_to(i)
                out = self._near(self.Hs, sg, R + res + (0.0 if entry else self.clear))
                if len(out) and (top is None or float(out.max()) > top):
                    top = float(out.max())
            if top is not None and top > z + 1e-6:
                raw_top = top >= Shi[2] - 1e-6
                r = self._radius(ti, (float(Lhi[2]) if raw_top else top) - z)
                dL, pL, qL = _seg_rect(sg[0], sg[1], sg[3], sg[4], Llo, Lhi)
                dN = _seg_rect(sg[0], sg[1], sg[3], sg[4], Nlo, Nhi)[0]
                if dL - r < self.clear - 1e-9:
                    over = [(pL[0] - Lhi[0], (0, 1)), (Llo[0] - pL[0], (0, -1)), (pL[1] - Lhi[1], (1, 1)), (Llo[1] - pL[1], (1, -1))]
                    if dL <= 0:     # the centre path enters the largest blank: the face it comes in through
                        over = [(-abs(v), f) for v, f in over]
                    face = max(over, key=lambda x: x[0])[1]
                    # off a corner: the face that matters is the one the tolerance moves, when only one does
                    out2 = [f for v, f in over if v > 1e-9]
                    corner = None
                    if dL > 0 and len(out2) == 2:
                        grown = [f for f in out2 if self.faces[f]["plus"] > 1e-9]
                        if len(grown) == 1:
                            face = grown[0]
                        corner = [f for f in out2 if f != face][0]
                    row = {"what": "beside", "face": face, "corner": corner, "largest": dL - r, "nominal": dN - r}
        if row is None and z < Lhi[2] + self.clear - 1e-9:
            dL = _seg_rect(sg[0], sg[1], sg[3], sg[4], Llo, Lhi)[0]
            if dL < R:
                under = self._near(H, sg, R)
                if len(under) and (under >= Shi[2] - 1e-6).any():      # raw top under the tool, not yet cut
                    row = {"what": "above", "face": (2, 1), "corner": None, "largest": z - float(Lhi[2]),
                           "nominal": z - float(Nhi[2])}
        if row is not None:
            row.update(seg=int(i), entry=entry, to_z=z)
            if row["entry"] and (row["what"] != "beside" or row["largest"] >= -1e-9):
                row = None                  # an entry counts only INSIDE the largest blank, beside a face
        if row is not None:
            self.pending[int(i)] = row
        self.seconds += time.perf_counter() - t0

    def result(self, moves, out_vol, units, out_depth=None, contact=0.0) -> dict:
        """Rows per NC line (the worst move of the line), after the sweep: an entry counts only when the
        simulation had the move in air, and a rapid the simulation itself has cutting is its own finding
        (rapid_through_stock), not a second one here."""
        if not self.active:
            return {"judged": False, "why": self.why, "rapids": [], "entries": [], "seconds": 0.0}
        smove = self.tk["smove"]
        rows = {}
        for i, r in self.pending.items():
            if r["entry"] and out_vol[i] > 0:
                continue                    # the simulation has it cutting: a plunge into known stock
            if not r["entry"] and out_depth is not None and out_depth[i] > contact:
                continue                    # rapid_through_stock says it
            m = moves[smove[i]]
            key = (r["entry"], m.file, m.line)
            if key not in rows or r["largest"] < rows[key]["largest"]:
                f = self.faces[r["face"]]
                words = f["words"] + (f", at the corner with {self.faces[r['corner']]['wcs']}" if r["corner"] else "")
                rows[key] = {"file": m.file, "line": m.line, "tool": m.tool, "text": m.text, "what": r["what"],
                             "entry": r["entry"], "face": f["wcs"], "face_words": words, "kind": f["kind"],
                             "plus": f["plus"], "largest": round(r["largest"], 5), "nominal": round(r["nominal"], 5),
                             "to_z": round(r["to_z"], 5)}
        rows = sorted(rows.values(), key=lambda r: r["largest"])
        return {"judged": True, "why": "", "limit": self.clear, "seen": self.n_seen,
                "rapids": [r for r in rows if not r["entry"]], "entries": [r for r in rows if r["entry"]],
                "seconds": round(self.seconds, 3),
                "shell_moves": int(self.s_done) if self.Hs is not None else 0,
                "boxes_wcs": {k: [[round(float(v), 5) for v in b[0]], [round(float(v), 5) for v in b[1]]]
                              for k, b in (("stock", self.S), ("nominal", self.N), ("largest", self.L))}}


def _sweep_blocks(job, grid, H, H_init, quant, last, moves, tk, args, tol,
                  out_depth, out_vol, out_holder, out_holder_k, out_flute, F, H2, qadd=None, watch=None):
    """The sweep of one setup, tool block by tool block (the same result as one zmap.sweep over all segments),
    with two things read on the way:

    - rapid_near_stock: every G0 that is not a straight retract and not a canned cycle's own vertical move, whose
      tool comes closer than tol rapid_clearance to the stock as it is at that moment (the clearance-plane rule
      of nc_lint, judged against the real stock instead of the raw blank box). Rows per NC line.
    - rapid_beside_wall: every G0 below the stock top that is not a straight retract, the cycle's own rapid down to
      R included, with its sideways room to stock that stands higher than its tip and that this tool did not cut
      (zmap.rapid_beside): less than rapid_clearance + rapid_side_per_depth x the depth it runs below the top of
      that stock is a row.
    - restart_needs_earlier_tool: a tool block is swept once more alone on the stock the setup started from. A
      G0 of it that cuts there but not in sequence runs in room an earlier tool of this setup opened (a drill
      started at R below the face inside a larger bore, a bore bar positioned inside the roughed pocket). One
      row per tool: how deep, which lines, which earlier tools cut that room.
    """
    segs, stool, srapid, smove = tk["segs"], tk["stool"], tk["srapid"], tk["smove"]
    n = len(segs)
    clear_lim, contact = float(tol["rapid_clearance"]), float(tol["rapid_contact"])
    res = grid.res
    qadd = float(res if qadd is None else qadd)     # how much higher a `quant` cell's stock may really stand
    mtool = np.array([moves[i].tool or 0 for i in smove], np.int64)
    cuts = np.nonzero(np.diff(mtool))[0] + 1
    blocks = list(zip(np.r_[0, cuts], np.r_[cuts, n]))
    owner = np.zeros(H.shape, np.int64)
    eps = 1e-9
    F_init, H2_init = F.copy(), H2.copy()
    sx, sy = np.abs(segs[:, 0] - segs[:, 3]) < 1e-9, np.abs(segs[:, 1] - segs[:, 4]) < 1e-9
    vertical = sx & sy
    cyc = np.array([moves[i].source == "cycle" for i in smove], bool)
    skip = np.array([moves[i].source in ("home", "unknown_xy") for i in smove], bool)
    zlow = np.minimum(segs[:, 2], segs[:, 5])
    # candidates of the clearance rule (nc_lint's exclusions: pure retract, the cycle's own vertical rapids)
    cand = (srapid == 1) & (stool >= 0) & (stool < tk["n_tools"]) & ~skip & ~(vertical & (segs[:, 5] >= segs[:, 2] - eps)) \
        & ~(vertical & cyc)
    near, restart, beside = {}, [], {}
    any_cut = False
    # candidates of the sideways rule: every G0 below the stock top that is not a straight retract; the cycle's own
    # vertical rapid down to R is one of them (a drill started inside a cavity runs down beside its wall at rapid)
    side_k = float(tol["rapid_side_per_depth"])
    cand_side = (srapid == 1) & (stool >= 0) & (stool < tk["n_tools"]) & ~skip \
        & ~(vertical & (segs[:, 5] >= segs[:, 2] - eps)) & (zlow < args[8] - eps)
    # moves the blank watch wants to see with the stock as it is when they run (none without job.json "blank")
    wstop = watch.candidates(cand, H_init, args) if watch is not None and watch.active else None
    for i0, i1 in blocks:
        i0, i1 = int(i0), int(i1)
        tool = int(mtool[i0])
        deps = None
        if any_cut and ((srapid[i0:i1] == 1) & (zlow[i0:i1] < H_init.max())).any():
            # this block alone on the setup's start stock
            Ha, la = H_init.copy(), np.full(H.shape, -1, np.int64)
            od, ov, oh, of = (np.zeros(i1 - i0) for _ in range(4))
            ok_ = np.full(i1 - i0, -1, np.int64)
            zmap.sweep_range_body(Ha, la, F_init.copy(), H2_init.copy(), grid.x0, grid.y0, res, segs[i0:i1],
                                  stool[i0:i1], srapid[i0:i1], *args, od, ov, oh, ok_, of, 0, i1 - i0)
            hit = np.nonzero((srapid[i0:i1] == 1) & (od > contact))[0]
            if len(hit):
                deps = []
                for k in hit:
                    sg = segs[i0 + k]
                    R = float(tk["R"][stool[i0 + k]]) if stool[i0 + k] >= 0 else 0.0
                    j0 = max(int((min(sg[1], sg[4]) - R - grid.y0) / res), 0)
                    j1 = min(int((max(sg[1], sg[4]) + R - grid.y0) / res) + 1, grid.ny)
                    c0 = max(int((min(sg[0], sg[3]) - R - grid.x0) / res), 0)
                    c1 = min(int((max(sg[0], sg[3]) + R - grid.x0) / res) + 1, grid.nx)
                    # cells of that window the earlier tools lowered, down to where this rapid runs
                    w = (H_init[j0:j1, c0:c1] - H[j0:j1, c0:c1] > eps) & (H_init[j0:j1, c0:c1] > zlow[i0 + k] + eps)
                    deps.append((int(i0 + k), float(od[k]), sorted({int(t) for t in owner[j0:j1, c0:c1][w] if t})))
        # the block in sequence, stopping at every candidate rapid to read its clearance
        near_stop = cand[i0:i1] & (zlow[i0:i1] < args[8] + clear_lim)
        side_stop = cand_side[i0:i1]
        stops = i0 + np.nonzero((near_stop | side_stop) if wstop is None else near_stop | side_stop | wstop[i0:i1])[0]
        a = i0
        for sidx in list(stops) + [i1]:
            sidx = int(sidx)
            if sidx > a:
                zmap.sweep_range_body(H, last, F, H2, grid.x0, grid.y0, res, segs, stool, srapid, *args,
                                      out_depth, out_vol, out_holder, out_holder_k, out_flute, a, sidx)
                a = sidx
            if sidx < i1 and wstop is not None and wstop[sidx]:
                watch.look(sidx, H)
            if sidx < i1 and near_stop[sidx - i0]:
                ti = stool[sidx]
                sg = segs[sidx]
                c = zmap.rapid_clear(H, H_init, quant, qadd, F, grid.x0, grid.y0, res, sg[0], sg[1], sg[2], sg[3],
                                     sg[4], sg[5], tk["kind"][ti], tk["R"][ti], tk["a"][ti], tk["b"][ti])
                if c < clear_lim - 1e-9:
                    m = moves[smove[sidx]]
                    key = (m.file, m.line)
                    if key not in near or c < near[key]["clear"]:
                        near[key] = {"file": m.file, "line": m.line, "tool": m.tool,
                                     "clear": round(max(float(c), 0.0), 5), "to_z": round(float(sg[5]), 5),
                                     "text": m.text, "seg": sidx}
            if sidx < i1 and side_stop[sidx - i0]:
                ti = stool[sidx]
                sg = segs[sidx]
                mg, gap, dep, wx, wy = zmap.rapid_beside(H, F, last, owner, i0, tool, grid.x0, grid.y0, res, sg[0], sg[1],
                                                         sg[2], sg[3], sg[4], sg[5], tk["kind"][ti], tk["R"][ti],
                                                         tk["a"][ti], tk["b"][ti], clear_lim, side_k, float(args[8]))
                if mg < -1e-9:
                    m = moves[smove[sidx]]
                    key = (m.file, m.line)
                    if key not in beside or mg < beside[key]["margin"]:
                        beside[key] = {"file": m.file, "line": m.line, "tool": m.tool, "margin": round(float(mg), 5),
                                       "gap": round(max(float(gap), 0.0), 5), "depth": round(float(dep), 5),
                                       "need": round(clear_lim + side_k * float(dep), 5),
                                       "at": [round(float(wx), 4), round(float(wy), 4)],
                                       "to_z": round(float(min(sg[2], sg[5])), 5), "cycle": bool(cyc[sidx]),
                                       "text": m.text, "seg": sidx}
        mine = (last >= i0) & (last < i1)
        if mine.any():
            owner[mine] = tool
            any_cut = True
        if deps:
            rows = [(k, d, needs) for k, d, needs in deps if out_depth[k] <= contact]
            if rows:
                lines = []
                for k, _, _ in rows:
                    m = moves[smove[k]]
                    if (m.file, m.line) not in lines:
                        lines.append((m.file, m.line))
                kmax = max(rows, key=lambda r: r[1])
                restart.append({"tool": tool, "file": lines[0][0], "line": lines[0][1], "count": len(lines),
                                "lines": [f"{f}:{ln}" for f, ln in lines[:8]],
                                "depth": round(kmax[1], 5), "to_z": round(float(min(zlow[k] for k, _, _ in rows)), 5),
                                "text": moves[smove[kmax[0]]].text,
                                "needs": sorted({t for _, _, needs in rows for t in needs if t != tool})})
    # a rapid that cut is rapid_through_stock (a failure), not a near miss
    rows = [{k: v for k, v in r.items() if k != "seg"} for r in near.values() if out_depth[r["seg"]] <= contact]
    brows = [{k: v for k, v in r.items() if k != "seg"} for r in beside.values() if out_depth[r["seg"]] <= contact]
    return rows, restart, brows


def _waive(job, setup, grid, gmask, gouge, Hc, last, smove, moves):
    """Classify the gouge cells with checks.intended. Returns (waived mask, report dict, why(xy) -> reason,
    {cells, max, tools, worst_xy, not_waived} of the unwaived cells cut by a chamfer / spot / drill tool)."""
    from . import intended
    waived = np.zeros(gmask.shape, bool)
    empty = {"cells": 0, "max": 0.0, "area_pct": 0.0, "regions": [], "regions_total": 0}
    by_tool = {"cells": 0, "max": 0.0, "tools": [], "worst_xy": None, "not_waived": ""}
    if not gmask.any():
        return waived, empty, lambda xy: "", by_tool
    intent = intended.for_job(job)
    axis = setup.matrix[2, :3]
    Rm, t = setup.matrix[:3, :3], setup.matrix[:3, 3]
    xs, ys = grid.centers()
    move_tool = np.array([m.tool or 0 for m in moves] + [0], np.int64)
    move_line = np.array([m.line for m in moves] + [0], np.int64)
    iy, ix = np.nonzero(gmask)
    sg = last[iy, ix]
    mv = np.where(sg >= 0, smove[np.clip(sg, 0, None)], len(moves))
    tool_no = move_tool[mv]
    pts = (np.stack([xs[ix], ys[iy], Hc[iy, ix]], axis=1) - t) @ Rm
    rule, feat = intent.classify(pts, tool_no, axis)
    mk_of = np.full(len(rule), -1, np.int64)
    if intent.neg_ops:
        # an operation that declares negative stock to leave may cut that much past the model (intended rule 5)
        mfile = np.array([Path(m.file).name for m in moves] + [""])
        # the Z-map measures a gouge along the tool axis: only the AXIAL declaration covers it
        _, allow, op = intent.negative_stock(mfile[mv], move_line[mv])
        sel = (rule == 0) & (allow > 0) & (gouge[iy, ix] <= allow + intent.neg_slack)
        rule[sel], feat[sel] = 5, op[sel]
    if intent.marks:
        # a declared mark the model does not carry (intended rule 6): its own operation, a tool a mark is traced
        # with, no deeper below the modelled face than declared
        mfile = np.array([Path(m.file).name for m in moves] + [""])
        dep, mk, inb = intent.mark_at(mfile[mv], move_line[mv], tool_no, pts)
        sel = (rule == 0) & (mk >= 0) & inb & (gouge[iy, ix] <= dep)
        rule[sel], feat[sel] = 6, mk[sel]
        mk_of = np.where(rule == 0, mk, -1)
    if intent.past_ok:
        # a cut past the model inside a toleranced drawing callout (job.json past_model, intended rule 7): in the
        # declared box and no deeper than declared, measured along the tool axis
        dep, pk = intent.past_at(pts)
        sel = (rule == 0) & (pk >= 0) & (gouge[iy, ix] <= dep)
        rule[sel], feat[sel] = 7, pk[sel]
    lab, nlab = ndimage.label(gmask, structure=np.ones((3, 3), int))
    lid = lab[iy, ix] - 1
    all_ok = np.ones(nlab, bool)
    np.logical_and.at(all_ok, lid, rule > 0)
    ok = all_ok[lid]
    waived[iy[ok], ix[ok]] = True
    roles = {int(t): intended.tool_role(job.tools.get(int(t)), job.drill_model) for t in np.unique(tool_no)}
    bad = np.nonzero(~ok & np.array([roles[int(t)] is not None for t in tool_no], bool))[0]
    if len(bad):
        w = bad[int(np.argmax(gouge[iy[bad], ix[bad]]))]
        by_tool = {"cells": int(len(bad)), "max": round(float(gouge[iy[w], ix[w]]), 5),
                   "tools": [f"T{t} ({job.tools[t].kind})" for t in sorted({int(t) for t in tool_no[bad]})],
                   "worst_xy": [round(float(xs[ix[w]]), 4), round(float(ys[iy[w]]), 4)],
                   "not_waived": intent.explain(pts[w], tool_no[w], axis, int(mk_of[w]), float(gouge[iy[w], ix[w]])) if rule[w] == 0 else
                   "inside its limit, but part of a connected gouge that is not"}

    def why(xy):
        j = int(np.argmin((xs[ix] - xy[0]) ** 2 + (ys[iy] - xy[1]) ** 2))
        bad = np.nonzero((lid == lid[j]) & (rule == 0))[0]
        if not len(bad):
            return ""
        k = bad[int(np.argmax(gouge[iy[bad], ix[bad]]))]
        return (f"{len(bad)} of {int((lid == lid[j]).sum())} cells unexplained; worst: "
                + intent.explain(pts[k], tool_no[k], axis, int(mk_of[k]), float(gouge[iy[k], ix[k]])))

    regions = []
    if ok.any():
        # one row per connected patch of one rule, one tool and one feature (hole) / all edges
        fkey = np.where(rule == 1, -1, feat)
        keys = np.stack([rule.astype(np.int64), tool_no, fkey.astype(np.int64)], axis=1)[ok]
        uniq, inv = np.unique(keys, axis=0, return_inverse=True)
        inv = np.asarray(inv).reshape(-1)
        oi = np.nonzero(ok)[0]
        for q, (rl, tn, fk) in enumerate(uniq):
            sel = oi[inv == q]
            m = np.zeros(gmask.shape, bool)
            m[iy[sel], ix[sel]] = True
            if rl == 1:                             # edge breaks: one row per patch (gaps up to 6 cells joined)
                lab2, n2 = ndimage.label(ndimage.binary_dilation(m, iterations=3), structure=np.ones((3, 3), int))
                l2 = lab2[iy[sel], ix[sel]] - 1
            else:                                   # hole rules: one row per hole
                n2, l2 = 1, np.zeros(len(sel), np.int64)
            for c in range(n2):
                cs = sel[l2 == c]
                gv = gouge[iy[cs], ix[cs]]
                w = cs[int(np.argmax(gv))]
                ln, cnt = np.unique(move_line[mv[cs]], return_counts=True)
                order = np.argsort(-cnt)[:3]
                mw = moves[int(mv[w])] if mv[w] < len(moves) else None
                regions.append({
                    "rule": intended.RULES[int(rl)], "tool": int(tn),
                    "file": mw.file if mw else "", "line": int(ln[order[0]]),
                    "lines": [int(v) for v in ln[order]], "max": round(float(gv.max()), 5), "cells": int(len(cs)),
                    "worst_xy": [round(float(xs[ix[w]]), 4), round(float(ys[iy[w]]), 4)],
                    "allowed": intent.describe(int(rl), int(fk), int(tn)),
                    "hole": intent.feature_hole(int(rl), int(fk))})
        regions.sort(key=lambda r: -r["max"])
    res = {"cells": int(waived.sum()), "max": round(float(gouge[waived].max(initial=0.0)), 5),
           "regions": regions[:200], "regions_total": len(regions), "limits": intent.limits()}
    return waived, res, why, by_tool


def moves_by_line(moves, f, ln):
    for m in moves:
        if m.file == f and m.line == ln:
            return m.text
    return ""


def _safe(s):
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in s)


def _png(path, grid, H, material, P, has_part, gouge, left, tol, name, units, waived=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ext = grid.extent()
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.6), constrained_layout=True)
    im = axs[0].imshow(np.where(material, H, np.nan), origin="lower", extent=ext, cmap="viridis")
    axs[0].set_title(f"{name}: simulated stock Z")
    fig.colorbar(im, ax=axs[0], shrink=0.8, label=units)
    g = np.where(gouge > tol["gouge"], gouge, np.nan)
    axs[1].imshow(np.where(has_part, 0.0, np.nan), origin="lower", extent=ext, cmap="Greys", vmin=-1, vmax=1)
    im = axs[1].imshow(g, origin="lower", extent=ext, cmap="Reds", vmin=0)
    if waived is not None and waived.any():
        axs[1].imshow(np.where(waived, 1.0, np.nan), origin="lower", extent=ext, cmap="Wistia", vmin=0, vmax=1)
    axs[1].set_title(f"gouge > {tol['gouge']:g} (max {np.nanmax(gouge, initial=0):.4f}); intended = orange")
    fig.colorbar(im, ax=axs[1], shrink=0.8, label=units)
    lft = np.where(left > tol["leftover"], left, np.nan)
    axs[2].imshow(np.where(has_part, 0.0, np.nan), origin="lower", extent=ext, cmap="Greys", vmin=-1, vmax=1)
    im = axs[2].imshow(lft, origin="lower", extent=ext, cmap="Blues", vmin=0)
    axs[2].set_title(f"leftover > {tol['leftover']:g} (max {np.nanmax(left, initial=0):.4f})")
    fig.colorbar(im, ax=axs[2], shrink=0.8, label=units)
    for ax in axs:
        ax.set_aspect("equal")
    fig.savefig(path, dpi=110)
    plt.close(fig)
