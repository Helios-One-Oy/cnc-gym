"""voxel_sim: 3D voxel material removal of the posted G-code for every setup, compared with the part in 3D.

The in-process stock is one boolean voxel grid in the PART frame (default 0.01 in). Every setup is
simulated along its own tool axis, so top, flipped, side/end (90 deg) and general 3+2 setups all carry the
stock from the previous setups. After the last setup the stock is compared with the voxelised part:

- gouge: stock removed inside the part (exact distance to the part mesh, so tessellation and arc chords
  do not count). Removal that checks.intended can justify from the tool that cut it and a modelled feature
  (chamfer-tool edge break on a sharp edge, spot/chamfer at a hole mouth, drill point below a blind floor)
  is an "intended, not in the model" warning, listed per region with tool, NC line, depth and limit.
- leftover: stock outside the part that remains (thickness, % of part volume, regions with location).
- per setup: rapids into material, shank/holder collisions, cuts deeper than the flute length and taps or
  thread mills cutting solid, each traced to NC file:line.

How a setup is simulated:
- Setups whose WCS axes are a signed permutation of the part axes (top, flip, 90 deg side/end, rotations
  about Z by 90 deg) are exact: the part grid is transposed/flipped so the tool axis runs along the
  contiguous array axis, the sweep runs, and the grid is transposed back.
- Other (general 3+2) setups are resampled: the stock is sampled into a grid aligned with the setup's WCS,
  swept there, and the removal is mapped back to the part grid with an exact point-in-swept-tool test
  against the segments that cut the neighbouring cells.
- The sweep kernel works on tool-axis columns. For every column within the tool radius it finds the lowest
  point of the cutting profile over the segment (same maths as zmap.sweep) and removes the voxels from
  there up to the top of the tool body (stickout). A per-column upper bound of the highest material voxel
  skips columns the tool cannot reach, which keeps it fast.

CLI: python -m checks.voxel_sim JOB_DIR [--res 0.01] [--png] [--out DIR]
     writes JOB_DIR/check_out/voxel_report.{json,md} (+ voxel_final.npz, voxel_final.png)
Python: run_voxel(job_dir, out_dir=None, res=None, png=False, overrides=None, write=True) -> report dict.

Settings: VOXEL_DEFAULTS_INCH below, overridable in job.json under "voxel" (lengths in job units).
job.json "tolerances" gouge / leftover / rapid_contact / holder_clearance are shared with stock_sim.
Pass/fail: any gouge voxel (after the checks.intended rules), any rapid into stock, holder/shank hit, cut
beyond the flute length, thread tool in solid, boring bar body in solid or missing tool; leftover fails when a region is thicker
than leftover_max (measured from the part surface) with >= leftover_min_region_voxels voxels, or when
leftover exceeds leftover_volume_pct_max % of the part volume. Depth/thickness values are +-res/2.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy import ndimage

from . import stock_sim
from .gcode import Interpreter
from .job import Job, Setup, load_job, start_stock_sha, unit_factor
from .zmap import _h, _zmin_sampled

try:
    from numba import njit
except ImportError:  # pragma: no cover
    def njit(*a, **k):
        if a and callable(a[0]):
            return a[0]
        return lambda f: f

# Defaults in inches (scaled for mm jobs). Override in job.json under "voxel" (job units).
VOXEL_DEFAULTS_INCH = {
    "resolution": 0.01,
    "pad_voxels": 2,                 # empty voxels around stock + part
    "sharp_edge_deg": 30.0,          # dihedral angle above which a mesh edge is a sharp edge (checks.intended)
    "distance_cap": 0.05,            # exact mesh distance up to this; deeper values from a distance transform
    "leftover_max": 0.02,            # a leftover region thicker than this ...
    "leftover_min_region_voxels": 20,  # ... with at least this many voxels fails
    "leftover_volume_pct_max": 0.5,  # or total leftover above this % of the part volume
    "gouge_min_voxels": 1,           # gouge voxels (after edge-break filtering) needed to fail
    "edt_margin": 1.0,               # crop margin for the distance transform
    "buffer_capacity": 4_000_000,    # gouge culprit records per setup
}
_LENGTHS = {"resolution", "distance_cap", "leftover_max", "edt_margin"}


def voxel_config(job: Job, overrides: dict | None = None) -> dict:
    f = unit_factor("inch", job.units)
    cfg = {k: (v * f if k in _LENGTHS else v) for k, v in VOXEL_DEFAULTS_INCH.items()}
    try:
        raw = json.loads((Path(job.root) / "job.json").read_text()).get("voxel") or {}
    except (OSError, ValueError):
        raw = {}
    cfg.update(raw)
    cfg.update(overrides or {})
    return cfg


# ----------------------------------------------------------------------------------------------- kernels
@njit(cache=True)
def _col(px, py, ax, ay, az, dx, dy, dz, L2, L, kind, R, a, b, ztol, zcap, body, body_r, flute):
    """Tool-axis column at lateral (px, py) against one tip segment.
    Returns (hit, zb, zt): the swept tool occupies [zb, zt] along the axis in this column
    (zb = lowest point of the cutting profile over the segment, zt = top of the tool body).
    Misses when the column is outside the tool or the lowest possible profile point is above zcap.
    kind 4 = dovetail cutter: flat bottom of radius R, a cone that narrows upward (a = cot of the flank angle
    from the axis) and ends `flute` above the tip; the column is cut from the tip up to the flank.
    kind 6 = lollipop: a sphere of radius R with its lowest point at the tip, cut off `flute` above it.
    kind 7 = double-angle cutter: two cones base to base, radius R at flute / 2; flat of radius b at the tip and
    at the top, each flank rising a (= tan of the angle from the plane across the axis) per unit of radius.
    kind 8 = keyseat cutter with corner radii: a disc of radius R and height flute whose two corners are
    rounded with radius a.
    kind 5 = corner-rounding cutter (zmap._h): a normal tool, its body follows it."""
    slope = 0.0
    form = 0
    if kind == 4:
        slope = a
        kind = 0
    elif kind == 8:
        form = 7                # as the double-angle cutter: the top mirrors the bottom, which is a bull nose
        kind = 2
    elif kind == 6:
        form = 6
        kind = 1
    elif kind == 7:
        form = 7
        kind = 3
    if dz >= 0:
        zlo, zhi = az, az + dz
    else:
        zlo, zhi = az + dz, az
    if L2 < 1e-18:
        d = math.sqrt((px - ax) ** 2 + (py - ay) ** 2)
        if d > R:
            return False, 0.0, 0.0
        zb = zlo + _h(kind, R, a, b, d)
        if zb > zcap:
            return False, 0.0, 0.0
        up = body if d <= body_r else flute
        if slope > 0.0:
            up = min(flute, (R - d) * slope)
        elif form == 6:
            up = min(flute, R + math.sqrt(max(R * R - d * d, 0.0)))
        elif form == 7:
            up = flute - _h(kind, R, a, b, d)
        return True, zb, zhi + up
    tl = ((px - ax) * dx + (py - ay) * dy) / L2
    tc = min(max(tl, 0.0), 1.0)
    ex, ey = ax + tc * dx - px, ay + tc * dy - py
    dmin = math.sqrt(ex * ex + ey * ey)
    if dmin > R:
        return False, 0.0, 0.0
    if zlo + _h(kind, R, a, b, dmin) > zcap:
        return False, 0.0, 0.0
    up = body if dmin <= body_r else flute
    if slope > 0.0:
        up = min(flute, (R - dmin) * slope)
    elif form == 6:
        up = min(flute, R + math.sqrt(max(R * R - dmin * dmin, 0.0)))
    elif form == 7:
        up = flute - _h(kind, R, a, b, dmin)
    if abs(dz) < 1e-12:
        return True, az + _h(kind, R, a, b, dmin), az + up
    qx, qy = ax + tl * dx - px, ay + tl * dy - py
    dp2 = qx * qx + qy * qy
    hw = math.sqrt(max(R * R - dp2, 0.0)) / L
    ta = max(tl - hw, 0.0)
    tb = min(tl + hw, 1.0)
    za = az + dz * ta
    zc = az + dz * tb
    zt = max(za, zc) + up
    if kind == 0:
        return True, min(za, zc), zt
    if kind == 5:               # the corner-rounding arc is not convex: no golden-section search
        return True, _zmin_sampled(kind, R, a, b, az, dz, tl, L, dp2, ta, tb), zt
    lo, hi = ta, tb
    scale = L + abs(dz)
    g = 0.3819660112501051
    m1 = lo + g * (hi - lo)
    m2 = hi - g * (hi - lo)
    e1 = (m1 - tl) * L
    e2 = (m2 - tl) * L
    f1 = az + dz * m1 + _h(kind, R, a, b, min(math.sqrt(dp2 + e1 * e1), R))
    f2 = az + dz * m2 + _h(kind, R, a, b, min(math.sqrt(dp2 + e2 * e2), R))
    while (hi - lo) * scale > ztol:
        if f1 < f2:
            hi = m2
            m2 = m1
            f2 = f1
            m1 = lo + g * (hi - lo)
            e1 = (m1 - tl) * L
            f1 = az + dz * m1 + _h(kind, R, a, b, min(math.sqrt(dp2 + e1 * e1), R))
        else:
            lo = m1
            m1 = m2
            f1 = f2
            m2 = hi - g * (hi - lo)
            e2 = (m2 - tl) * L
            f2 = az + dz * m2 + _h(kind, R, a, b, min(math.sqrt(dp2 + e2 * e2), R))
    zb = min(f1, f2)
    ea = (ta - tl) * L
    eb = (tb - tl) * L
    zb = min(zb, za + _h(kind, R, a, b, min(math.sqrt(dp2 + ea * ea), R)),
             zc + _h(kind, R, a, b, min(math.sqrt(dp2 + eb * eb), R)))
    return True, zb, zt


@njit(cache=True)
def column_tops(G, top):
    nx, ny, nz = G.shape
    for i in range(nx):
        for j in range(ny):
            k = nz - 1
            while k >= 0 and G[i, j, k] == 0:
                k -= 1
            top[i, j] = k


@njit(cache=True)
def _max2(top):
    m = -1
    for i in range(top.shape[0]):
        for j in range(top.shape[1]):
            if top[i, j] > m:
                m = top[i, j]
    return m


@njit(cache=True)
def sweep_voxels(G, top, P, use_p, last, use_last, w0x, w0y, w0z, res, segs, seg_tool, seg_rapid,
                 t_kind, t_R, t_a, t_b, t_flute, t_body, t_body_r, cyl_off, cyl_r, cyl_clr, holder_tol, ztol,
                 out_depth, out_vol, out_holder, out_holder_k, out_flute, out_near, out_near_k,
                 buf_idx, buf_seg, buf_n):
    """Sweep tip segments (WCS) through the tool-frame voxel grid G[i, j, k] (k along the tool axis).
    top[i, j] is an upper bound of the highest material voxel per column (-1 = empty).
    Per segment: max material thickness removed in one column, removed volume, max material height above
    the flute length, and max shank/holder intrusion (+ which cylinder).
    cyl_clr[tool, c] > 0: also look in a ring that much wider than cylinder c (neck / shank of an undercut
    cutter); out_near[s] = the smallest (distance of a material column beside the cylinder - its radius), with
    out_near_k the cylinder (1e30 = nothing that close).
    Removed voxels inside the part (P) are recorded in buf_idx/buf_seg (flat tool-grid index, segment)."""
    nx, ny, nz = G.shape
    cap = buf_idx.shape[0]
    vox = res * res * res
    gtop = _max2(top)
    for s in range(segs.shape[0]):
        if s > 0 and (s & 255) == 0:
            gtop = _max2(top)
        ti = seg_tool[s]
        if ti < 0 or gtop < 0:
            continue
        ax, ay, az, bx, by, bz = segs[s, 0], segs[s, 1], segs[s, 2], segs[s, 3], segs[s, 4], segs[s, 5]
        kind, R, a, b = t_kind[ti], t_R[ti], t_a[ti], t_b[ti]
        body, body_r, flute = t_body[ti], t_body_r[ti], t_flute[ti]
        dx, dy, dz = bx - ax, by - ay, bz - az
        L2 = dx * dx + dy * dy
        L = math.sqrt(L2)
        zmin_seg = min(az, bz)
        gz = w0z + (gtop + 0.5) * res
        if zmin_seg <= gz and R > 0:
            i0 = max(int(math.floor((min(ax, bx) - R - w0x) / res)), 0)
            i1 = min(int(math.ceil((max(ax, bx) + R - w0x) / res)), nx - 1)
            j0 = max(int(math.floor((min(ay, by) - R - w0y) / res)), 0)
            j1 = min(int(math.ceil((max(ay, by) + R - w0y) / res)), ny - 1)
            maxd = 0.0
            cnt = 0
            beyond = 0.0
            for i in range(i0, i1 + 1):
                px = w0x + (i + 0.5) * res
                for j in range(j0, j1 + 1):
                    tk = top[i, j]
                    if tk < 0:
                        continue
                    py = w0y + (j + 0.5) * res
                    zc = w0z + (tk + 0.5) * res
                    hit, zb, zt = _col(px, py, ax, ay, az, dx, dy, dz, L2, L, kind, R, a, b, ztol, zc,
                                       body, body_r, flute)
                    if not hit:
                        continue
                    kb = int(math.ceil((zb - w0z) / res - 0.5))
                    if kb < 0:
                        kb = 0
                    kt = int(math.floor((zt - w0z) / res - 0.5))
                    if kt > tk:
                        kt = tk
                    if kb > kt:
                        continue
                    c = 0
                    hik = -1
                    for k in range(kb, kt + 1):
                        if G[i, j, k] != 0:
                            G[i, j, k] = 0
                            c += 1
                            hik = k
                            if use_last:
                                last[i, j, k] = s
                            if use_p and P[i, j, k] != 0:
                                n = buf_n[0]
                                if n < cap:
                                    buf_idx[n] = (i * ny + j) * nz + k
                                    buf_seg[n] = s
                                buf_n[0] = n + 1
                    if kt >= tk:
                        top[i, j] = kb - 1
                    if c > 0:
                        cnt += c
                        th = c * res
                        if th > maxd:
                            maxd = th
                        bey = w0z + (hik + 0.5) * res - zb - flute
                        if bey > beyond:
                            beyond = bey
            out_depth[s] = maxd
            out_vol[s] = cnt * vox
            if seg_rapid[s] == 0 and beyond > 0:
                out_flute[s] = beyond
        # ---- shank / holder cylinders above the tip (treated as unbounded upward, like zmap)
        worst = 0.0
        worst_k = -1
        near = 1e30
        near_k = -1
        for c in range(cyl_r.shape[1]):
            Rh = cyl_r[ti, c]
            off = cyl_off[ti, c]
            if Rh <= 0 or zmin_seg + off + holder_tol >= gz:
                continue
            clr = cyl_clr[ti, c]
            Rq = Rh + clr
            i0 = max(int(math.floor((min(ax, bx) - Rq - w0x) / res)), 0)
            i1 = min(int(math.ceil((max(ax, bx) + Rq - w0x) / res)), nx - 1)
            j0 = max(int(math.floor((min(ay, by) - Rq - w0y) / res)), 0)
            j1 = min(int(math.ceil((max(ay, by) + Rq - w0y) / res)), ny - 1)
            for i in range(i0, i1 + 1):
                px = w0x + (i + 0.5) * res
                for j in range(j0, j1 + 1):
                    tk = top[i, j]
                    if tk < 0:
                        continue
                    zc = w0z + (tk + 0.5) * res
                    if zc <= zmin_seg + off + holder_tol:
                        continue
                    py = w0y + (j + 0.5) * res
                    if L2 < 1e-18:
                        tc = 0.0
                    else:
                        tc = min(max(((px - ax) * dx + (py - ay) * dy) / L2, 0.0), 1.0)
                    qx, qy = ax + tc * dx - px, ay + tc * dy - py
                    q2 = qx * qx + qy * qy
                    if q2 > Rq * Rq:
                        continue
                    zh = az + dz * tc + off
                    if zc <= zh + holder_tol:
                        continue
                    k = tk
                    while k >= 0 and G[i, j, k] == 0:
                        k -= 1
                    top[i, j] = k
                    if k < 0:
                        continue
                    u = w0z + (k + 0.5) * res
                    if u <= zh + holder_tol:
                        continue
                    if q2 > Rh * Rh:
                        # beside the cylinder, inside its clearance ring (rapids do not count: the cut is over)
                        if seg_rapid[s] == 0 and math.sqrt(q2) - Rh < near:
                            near = math.sqrt(q2) - Rh
                            near_k = c
                    elif u - zh > worst:
                        worst = u - zh
                        worst_k = c
        out_holder[s] = worst
        out_holder_k[s] = worst_k
        out_near[s] = near
        out_near_k[s] = near_k


@njit(cache=True)
def _sample_to_tool(V, o, res, Rm, t, w0, G):
    """G[i, j, k] = V at the part voxel containing the tool-grid cell centre (nearest sampling)."""
    nx, ny, nz = G.shape
    px_, py_, pz_ = V.shape
    for i in range(nx):
        wx = w0[0] + (i + 0.5) * res - t[0]
        for j in range(ny):
            wy = w0[1] + (j + 0.5) * res - t[1]
            for k in range(nz):
                wz = w0[2] + (k + 0.5) * res - t[2]
                x = Rm[0, 0] * wx + Rm[1, 0] * wy + Rm[2, 0] * wz
                y = Rm[0, 1] * wx + Rm[1, 1] * wy + Rm[2, 1] * wz
                z = Rm[0, 2] * wx + Rm[1, 2] * wy + Rm[2, 2] * wz
                a = int(math.floor((x - o[0]) / res))
                b = int(math.floor((y - o[1]) / res))
                c = int(math.floor((z - o[2]) / res))
                if 0 <= a < px_ and 0 <= b < py_ and 0 <= c < pz_:
                    G[i, j, k] = V[a, b, c]
                else:
                    G[i, j, k] = 0


@njit(cache=True)
def _map_back(V, P, o, res, Rm, t, w0, last, segs, seg_tool, t_kind, t_R, t_a, t_b, t_flute, t_body,
              t_body_r, ztol, buf_idx, buf_seg, buf_n):
    """Resampled setups: clear part voxels that lie inside the swept tool of a segment that removed one of
    the 8 surrounding tool-grid cells (exact point test). Records removed in-part voxels (part flat index)."""
    nx, ny, nz = V.shape
    tx, ty, tz = last.shape
    cap = buf_idx.shape[0]
    cand = np.empty(8, np.int64)
    removed = 0
    for i in range(nx):
        x = o[0] + (i + 0.5) * res
        for j in range(ny):
            y = o[1] + (j + 0.5) * res
            for k in range(nz):
                if V[i, j, k] == 0:
                    continue
                z = o[2] + (k + 0.5) * res
                wx = Rm[0, 0] * x + Rm[0, 1] * y + Rm[0, 2] * z + t[0]
                wy = Rm[1, 0] * x + Rm[1, 1] * y + Rm[1, 2] * z + t[1]
                wz = Rm[2, 0] * x + Rm[2, 1] * y + Rm[2, 2] * z + t[2]
                fx = (wx - w0[0]) / res - 0.5
                fy = (wy - w0[1]) / res - 0.5
                fz = (wz - w0[2]) / res - 0.5
                a0 = int(math.floor(fx))
                b0 = int(math.floor(fy))
                c0 = int(math.floor(fz))
                nc = 0
                for da in range(2):
                    aa = a0 + da
                    if aa < 0 or aa >= tx:
                        continue
                    for db in range(2):
                        bb = b0 + db
                        if bb < 0 or bb >= ty:
                            continue
                        for dc in range(2):
                            cc = c0 + dc
                            if cc < 0 or cc >= tz:
                                continue
                            sg = last[aa, bb, cc]
                            if sg < 0:
                                continue
                            dup = False
                            for q in range(nc):
                                if cand[q] == sg:
                                    dup = True
                            if not dup:
                                cand[nc] = sg
                                nc += 1
                for q in range(nc):
                    s = cand[q]
                    ti = seg_tool[s]
                    if ti < 0:
                        continue
                    ax, ay, az = segs[s, 0], segs[s, 1], segs[s, 2]
                    dx, dy, dz = segs[s, 3] - ax, segs[s, 4] - ay, segs[s, 5] - az
                    L2 = dx * dx + dy * dy
                    hit, zb, zt = _col(wx, wy, ax, ay, az, dx, dy, dz, L2, math.sqrt(L2), t_kind[ti], t_R[ti],
                                       t_a[ti], t_b[ti], ztol, 1e30, t_body[ti], t_body_r[ti], t_flute[ti])
                    if hit and zb <= wz <= zt:
                        V[i, j, k] = 0
                        removed += 1
                        if P[i, j, k] != 0:
                            n = buf_n[0]
                            if n < cap:
                                buf_idx[n] = (i * ny + j) * nz + k
                                buf_seg[n] = s
                            buf_n[0] = n + 1
                        break
    return removed


# ---- part voxelisation: winding number along +Z rays through the voxel column centres
@njit(cache=True)
def _vox_count(tris, x0, y0, res, jx, jy, counts):
    nx, ny = counts.shape
    for m in range(tris.shape[0]):
        ax, ay = tris[m, 0, 0], tris[m, 0, 1]
        bx, by = tris[m, 1, 0], tris[m, 1, 1]
        cx, cy = tris[m, 2, 0], tris[m, 2, 1]
        den = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
        if abs(den) < 1e-18:
            continue
        i0 = max(int(math.ceil((min(ax, bx, cx) - jx - x0) / res - 0.5)), 0)
        i1 = min(int(math.floor((max(ax, bx, cx) - jx - x0) / res - 0.5)), nx - 1)
        j0 = max(int(math.ceil((min(ay, by, cy) - jy - y0) / res - 0.5)), 0)
        j1 = min(int(math.floor((max(ay, by, cy) - jy - y0) / res - 0.5)), ny - 1)
        for i in range(i0, i1 + 1):
            px = x0 + (i + 0.5) * res + jx
            for j in range(j0, j1 + 1):
                py = y0 + (j + 0.5) * res + jy
                w1 = ((by - cy) * (px - cx) + (cx - bx) * (py - cy)) / den
                w2 = ((cy - ay) * (px - cx) + (ax - cx) * (py - cy)) / den
                if w1 < 0 or w2 < 0 or 1.0 - w1 - w2 < 0:
                    continue
                counts[i, j] += 1


@njit(cache=True)
def _vox_fill(tris, x0, y0, res, jx, jy, starts, pos, zs, sg):
    nx, ny = pos.shape
    for m in range(tris.shape[0]):
        ax, ay, az = tris[m, 0, 0], tris[m, 0, 1], tris[m, 0, 2]
        bx, by, bz = tris[m, 1, 0], tris[m, 1, 1], tris[m, 1, 2]
        cx, cy, cz = tris[m, 2, 0], tris[m, 2, 1], tris[m, 2, 2]
        den = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
        if abs(den) < 1e-18:
            continue
        nzs = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
        sgn = 1 if nzs < 0 else -1  # facing down: a ray going up enters the solid
        i0 = max(int(math.ceil((min(ax, bx, cx) - jx - x0) / res - 0.5)), 0)
        i1 = min(int(math.floor((max(ax, bx, cx) - jx - x0) / res - 0.5)), nx - 1)
        j0 = max(int(math.ceil((min(ay, by, cy) - jy - y0) / res - 0.5)), 0)
        j1 = min(int(math.floor((max(ay, by, cy) - jy - y0) / res - 0.5)), ny - 1)
        for i in range(i0, i1 + 1):
            px = x0 + (i + 0.5) * res + jx
            for j in range(j0, j1 + 1):
                py = y0 + (j + 0.5) * res + jy
                w1 = ((by - cy) * (px - cx) + (cx - bx) * (py - cy)) / den
                w2 = ((cy - ay) * (px - cx) + (ax - cx) * (py - cy)) / den
                w3 = 1.0 - w1 - w2
                if w1 < 0 or w2 < 0 or w3 < 0:
                    continue
                q = starts[i * ny + j] + pos[i, j]
                zs[q] = w1 * az + w2 * bz + w3 * cz
                sg[q] = sgn
                pos[i, j] += 1


@njit(cache=True)
def _vox_columns(counts, starts, zs, sg, z0, res, P, bad):
    nx, ny, nz = P.shape
    for i in range(nx):
        for j in range(ny):
            n = counts[i, j]
            if n == 0:
                continue
            s0 = starts[i * ny + j]
            zz = zs[s0:s0 + n]
            ss = sg[s0:s0 + n]
            order = np.argsort(zz)
            w = 0
            for q in range(n):
                w += ss[order[q]]
                if q < n - 1 and w > 0:
                    za = zz[order[q]]
                    zb = zz[order[q + 1]]
                    k0 = max(int(math.ceil((za - z0) / res - 0.5)), 0)
                    k1 = min(int(math.floor((zb - z0) / res - 0.5)), nz - 1)
                    for k in range(k0, k1 + 1):
                        P[i, j, k] = 1
            if w != 0:
                bad[i, j] = 1


# ---- exact distances to the mesh / to sharp edges through a bucket grid
@njit(cache=True)
def _bucket(lo, hi, pn, pd, use_plane, o, cell, dims, counts_only, starts, items):
    """Register primitives (AABB lo/hi, optional plane filter) into cells. Two passes: counts then fill."""
    nxc, nyc, nzc = dims[0], dims[1], dims[2]
    fillpos = np.zeros(nxc * nyc * nzc, np.int64)
    counts = np.zeros(nxc * nyc * nzc, np.int64)
    half = 0.8660254037844386 * cell
    for m in range(lo.shape[0]):
        if use_plane and pn[m, 0] == 0.0 and pn[m, 1] == 0.0 and pn[m, 2] == 0.0:
            continue
        a0 = max(int(math.floor((lo[m, 0] - o[0]) / cell)), 0)
        a1 = min(int(math.floor((hi[m, 0] - o[0]) / cell)), nxc - 1)
        b0 = max(int(math.floor((lo[m, 1] - o[1]) / cell)), 0)
        b1 = min(int(math.floor((hi[m, 1] - o[1]) / cell)), nyc - 1)
        c0 = max(int(math.floor((lo[m, 2] - o[2]) / cell)), 0)
        c1 = min(int(math.floor((hi[m, 2] - o[2]) / cell)), nzc - 1)
        for a in range(a0, a1 + 1):
            for b in range(b0, b1 + 1):
                for c in range(c0, c1 + 1):
                    if use_plane:
                        cx = o[0] + (a + 0.5) * cell
                        cy = o[1] + (b + 0.5) * cell
                        cz = o[2] + (c + 0.5) * cell
                        if abs(pn[m, 0] * cx + pn[m, 1] * cy + pn[m, 2] * cz - pd[m]) > half:
                            continue
                    f = (a * nyc + b) * nzc + c
                    if counts_only:
                        counts[f] += 1
                    else:
                        items[starts[f] + fillpos[f]] = m
                        fillpos[f] += 1
    return counts


@njit(cache=True)
def _d2_tri(px, py, pz, T, m):
    """Squared distance from a point to triangle m (Ericson, closest point on triangle)."""
    ax, ay, az = T[m, 0, 0], T[m, 0, 1], T[m, 0, 2]
    bx, by, bz = T[m, 1, 0], T[m, 1, 1], T[m, 1, 2]
    cx, cy, cz = T[m, 2, 0], T[m, 2, 1], T[m, 2, 2]
    abx, aby, abz = bx - ax, by - ay, bz - az
    acx, acy, acz = cx - ax, cy - ay, cz - az
    apx, apy, apz = px - ax, py - ay, pz - az
    d1 = abx * apx + aby * apy + abz * apz
    d2 = acx * apx + acy * apy + acz * apz
    if d1 <= 0 and d2 <= 0:
        return apx * apx + apy * apy + apz * apz
    bpx, bpy, bpz = px - bx, py - by, pz - bz
    d3 = abx * bpx + aby * bpy + abz * bpz
    d4 = acx * bpx + acy * bpy + acz * bpz
    if d3 >= 0 and d4 <= d3:
        return bpx * bpx + bpy * bpy + bpz * bpz
    vc = d1 * d4 - d3 * d2
    if vc <= 0 and d1 >= 0 and d3 <= 0:
        v = d1 / (d1 - d3)
        qx, qy, qz = ax + v * abx - px, ay + v * aby - py, az + v * abz - pz
        return qx * qx + qy * qy + qz * qz
    cpx, cpy, cpz = px - cx, py - cy, pz - cz
    d5 = abx * cpx + aby * cpy + abz * cpz
    d6 = acx * cpx + acy * cpy + acz * cpz
    if d6 >= 0 and d5 <= d6:
        return cpx * cpx + cpy * cpy + cpz * cpz
    vb = d5 * d2 - d1 * d6
    if vb <= 0 and d2 >= 0 and d6 <= 0:
        w = d2 / (d2 - d6)
        qx, qy, qz = ax + w * acx - px, ay + w * acy - py, az + w * acz - pz
        return qx * qx + qy * qy + qz * qz
    va = d3 * d6 - d5 * d4
    if va <= 0 and (d4 - d3) >= 0 and (d5 - d6) >= 0:
        w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        qx = bx + w * (cx - bx) - px
        qy = by + w * (cy - by) - py
        qz = bz + w * (cz - bz) - pz
        return qx * qx + qy * qy + qz * qz
    den = 1.0 / (va + vb + vc)
    v = vb * den
    w = vc * den
    qx = ax + abx * v + acx * w - px
    qy = ay + aby * v + acy * w - py
    qz = az + abz * v + acz * w - pz
    return qx * qx + qy * qy + qz * qz


@njit(cache=True)
def _d2_seg(px, py, pz, S, m):
    ax, ay, az = S[m, 0, 0], S[m, 0, 1], S[m, 0, 2]
    dx, dy, dz = S[m, 1, 0] - ax, S[m, 1, 1] - ay, S[m, 1, 2] - az
    L2 = dx * dx + dy * dy + dz * dz
    t = 0.0
    if L2 > 0:
        t = min(max(((px - ax) * dx + (py - ay) * dy + (pz - az) * dz) / L2, 0.0), 1.0)
    qx, qy, qz = ax + t * dx - px, ay + t * dy - py, az + t * dz - pz
    return qx * qx + qy * qy + qz * qz


@njit(cache=True)
def _query(pts, prims, is_tri, o, cell, dims, starts, items, cap, out):
    nxc, nyc, nzc = dims[0], dims[1], dims[2]
    for q in range(pts.shape[0]):
        px, py, pz = pts[q, 0], pts[q, 1], pts[q, 2]
        a = int(math.floor((px - o[0]) / cell))
        b = int(math.floor((py - o[1]) / cell))
        c = int(math.floor((pz - o[2]) / cell))
        best = cap * cap
        for aa in range(a - 1, a + 2):
            if aa < 0 or aa >= nxc:
                continue
            for bb in range(b - 1, b + 2):
                if bb < 0 or bb >= nyc:
                    continue
                for cc in range(c - 1, c + 2):
                    if cc < 0 or cc >= nzc:
                        continue
                    f = (aa * nyc + bb) * nzc + cc
                    for r in range(starts[f], starts[f + 1]):
                        m = items[r]
                        d2 = _d2_tri(px, py, pz, prims, m) if is_tri else _d2_seg(px, py, pz, prims, m)
                        if d2 < best:
                            best = d2
        out[q] = math.sqrt(best)


class DistanceField:
    """Exact unsigned distance (capped) from points to triangles or segments, via a bucket grid."""

    def __init__(self, prims: np.ndarray, cap: float, triangles=True):
        self.prims = np.ascontiguousarray(prims, dtype=np.float64)
        self.cap = float(cap)
        self.is_tri = triangles
        self.cell = self.cap
        if len(self.prims) == 0:
            self.dims = np.array([1, 1, 1], np.int64)
            self.o = np.zeros(3)
            self.starts = np.zeros(2, np.int64)
            self.items = np.zeros(0, np.int64)
            return
        lo = self.prims.min(axis=1)
        hi = self.prims.max(axis=1)
        self.o = lo.min(axis=0) - self.cell
        self.dims = (np.ceil((hi.max(axis=0) - self.o) / self.cell).astype(np.int64) + 2)
        if triangles:
            n = np.cross(self.prims[:, 1] - self.prims[:, 0], self.prims[:, 2] - self.prims[:, 0])
            ln = np.linalg.norm(n, axis=1)
            ok = ln > 1e-30
            pn = np.zeros_like(n)
            pn[ok] = n[ok] / ln[ok, None]
            pd = np.einsum("ij,ij->i", pn, self.prims[:, 0])
        else:
            pn = np.zeros((len(self.prims), 3))
            pd = np.zeros(len(self.prims))
        dummy = np.zeros(1, np.int64)
        counts = _bucket(lo, hi, pn, pd, triangles, self.o, self.cell, self.dims, True, dummy, dummy)
        self.starts = np.zeros(len(counts) + 1, np.int64)
        np.cumsum(counts, out=self.starts[1:])
        self.items = np.zeros(int(self.starts[-1]), np.int64)
        _bucket(lo, hi, pn, pd, triangles, self.o, self.cell, self.dims, False, self.starts, self.items)

    def __call__(self, pts: np.ndarray) -> np.ndarray:
        pts = np.ascontiguousarray(pts, dtype=np.float64).reshape(-1, 3)
        out = np.full(len(pts), self.cap)
        if len(pts) and len(self.items):
            _query(pts, self.prims, self.is_tri, self.o, self.cell, self.dims, self.starts, self.items,
                   self.cap, out)
        return out


def sharp_convex_edges(tris: np.ndarray, angle_deg=30.0, weld=1e-6, return_normals=False):
    """Mesh edges (E, 2, 3) where two faces meet at a convex dihedral angle above angle_deg.
    Returns (edges, stats), or (edges, stats, n1, n2) with the outward unit normals of the two faces.
    Vertices are welded by rounding (OCCT triangulates shared edges conformingly)."""
    V = tris.reshape(-1, 3)
    key = np.round(V / weld).astype(np.int64)
    _, vid = np.unique(key, axis=0, return_inverse=True)
    vid = vid.reshape(-1, 3)
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    ln = np.linalg.norm(n, axis=1)
    good = ln > 1e-14
    nrm = np.zeros_like(n)
    nrm[good] = n[good] / ln[good, None]
    tri_idx = np.nonzero(good)[0]
    e = []
    for a, b, c in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
        e.append(np.stack([vid[tri_idx, a], vid[tri_idx, b], tri_idx, np.full(len(tri_idx), c),
                           np.full(len(tri_idx), a), np.full(len(tri_idx), b)], axis=1))
    e = np.concatenate(e)
    lo = np.minimum(e[:, 0], e[:, 1])
    hi = np.maximum(e[:, 0], e[:, 1])
    order = np.lexsort((hi, lo))
    lo, hi, e = lo[order], hi[order], e[order]
    brk = np.ones(len(e), bool)
    brk[1:] = (lo[1:] != lo[:-1]) | (hi[1:] != hi[:-1])
    gid = np.cumsum(brk) - 1
    cnt = np.bincount(gid)
    first = np.nonzero(brk)[0]
    pair = first[cnt[gid[first]] == 2]
    t1, t2 = e[pair, 2], e[pair + 1, 2]
    cosang = np.einsum("ij,ij->i", nrm[t1], nrm[t2])
    sharp = cosang < math.cos(math.radians(angle_deg))
    opp2 = tris[t2, e[pair + 1, 3]]
    p0 = tris[t1, e[pair, 4]]
    size = max(float(np.ptp(V, axis=0).max()), 1e-9)
    convex = np.einsum("ij,ij->i", opp2 - p0, nrm[t1]) < -1e-9 * size
    sel = pair[sharp & convex]
    edges = np.stack([tris[e[sel, 2], e[sel, 4]], tris[e[sel, 2], e[sel, 5]]], axis=1)
    stats = {"edges": int(len(first)), "manifold_pairs": int(len(pair)),
             "boundary_edges": int((cnt == 1).sum()), "sharp_convex": int(len(sel))}
    if return_normals:
        keep = sharp & convex
        return edges, stats, nrm[t1[keep]], nrm[t2[keep]]
    return edges, stats


# ----------------------------------------------------------------------------------------------- grid
class VGrid:
    """Part-frame voxel grid: voxel (i, j, k) centre = o + (idx + 0.5) * res. Arrays are [x, y, z] (z contiguous)."""

    def __init__(self, lo, hi, res, pad=2):
        self.res = float(res)
        lo, hi = np.asarray(lo, float), np.asarray(hi, float)
        self.o = (np.floor(lo / self.res + 1e-9) - pad) * self.res
        self.n = (np.ceil((hi - self.o) / self.res - 1e-9) + pad).astype(np.int64)

    @property
    def shape(self):
        return tuple(int(v) for v in self.n)

    def centers(self, idx):
        return self.o + (np.asarray(idx, float) + 0.5) * self.res

    def box_mask(self, lo, hi):
        ax = [self.o[a] + (np.arange(self.n[a]) + 0.5) * self.res for a in range(3)]
        m = [(ax[a] >= lo[a]) & (ax[a] <= hi[a]) for a in range(3)]
        return (m[0][:, None, None] & m[1][None, :, None] & m[2][None, None, :]).astype(np.uint8)


def voxelize_part(tris: np.ndarray, grid: VGrid) -> tuple[np.ndarray, int]:
    """Inside test by the winding number along +Z rays through the voxel centres. Returns (P uint8, bad)."""
    tris = np.ascontiguousarray(tris, dtype=np.float64)
    nx, ny, nz = grid.shape
    res = grid.res
    P = np.zeros(grid.shape, np.uint8)
    bad_all = None
    for jx, jy in ((res * 7.3e-5, res * 3.1e-5), (-res * 4.7e-5, res * 8.9e-5)):
        counts = np.zeros((nx, ny), np.int64)
        _vox_count(tris, grid.o[0], grid.o[1], res, jx, jy, counts)
        starts = np.zeros(nx * ny + 1, np.int64)
        np.cumsum(counts.ravel(), out=starts[1:])
        zs = np.zeros(int(starts[-1]))
        sg = np.zeros(int(starts[-1]), np.int64)
        _vox_fill(tris, grid.o[0], grid.o[1], res, jx, jy, starts, np.zeros((nx, ny), np.int64), zs, sg)
        Pk = np.zeros(grid.shape, np.uint8)
        bad = np.zeros((nx, ny), np.uint8)
        _vox_columns(counts, starts, zs, sg, grid.o[2], res, Pk, bad)
        if bad_all is None:
            P, bad_all = Pk, bad
        else:
            fix = (bad_all == 1) & (bad == 0)
            P[fix] = Pk[fix]
            bad_all = bad_all & bad
    nbad = int(bad_all.sum())
    if nbad:  # still inconsistent: copy the nearest good column along X
        for i, j in zip(*np.nonzero(bad_all)):
            for di in (1, -1, 2, -2, 3, -3):
                ii = i + di
                if 0 <= ii < nx and not bad_all[ii, j]:
                    P[i, j] = P[ii, j]
                    break
    return P, nbad


# ----------------------------------------------------------------------------------------------- frames
class Frame:
    """Maps the part grid into a setup's tool frame (WCS, tool axis = +Z = last array axis) and back."""

    def __init__(self, setup: Setup, grid: VGrid):
        self.grid = grid
        M = setup.matrix
        self.R = np.ascontiguousarray(M[:3, :3], dtype=np.float64)
        self.t = np.ascontiguousarray(M[:3, 3], dtype=np.float64)
        A = np.abs(self.R)
        perm = A.argmax(axis=1)
        self.aligned = bool(np.allclose(A.max(axis=1), 1.0, atol=1e-7) and len(set(perm.tolist())) == 3
                            and np.allclose(np.sort(A, axis=1)[:, :2], 0.0, atol=1e-7))
        self.tool_axis_part = self.R[2].copy()  # part-frame direction of the WCS +Z (spindle) axis
        if self.aligned:
            self.perm = perm
            self.sgn = np.sign(self.R[np.arange(3), perm]).astype(int)
            res = grid.res
            self.w0 = np.array([grid.o[perm[a]] + self.t[a] if self.sgn[a] > 0
                                else self.t[a] - grid.o[perm[a]] - grid.n[perm[a]] * res for a in range(3)])
            self.shape = tuple(int(grid.n[perm[a]]) for a in range(3))
        else:
            c = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], float)
            corners = grid.o + c * grid.n * grid.res
            w = corners @ self.R.T + self.t
            lo, hi = w.min(axis=0), w.max(axis=0)
            res = grid.res
            self.w0 = np.floor(lo / res) * res - res
            self.shape = tuple(int(v) for v in np.ceil((hi - self.w0) / res).astype(np.int64) + 1)

    def describe(self):
        ax = self.tool_axis_part
        names = "XYZ"
        if self.aligned:
            k = int(np.argmax(np.abs(ax)))
            return f"exact (tool axis = part {'+' if ax[k] > 0 else '-'}{names[k]})"
        return "resampled 3+2 (tool axis = part [{:.3f}, {:.3f}, {:.3f}])".format(*ax)

    def to_tool(self, V):
        if self.aligned:
            G = np.transpose(V, self.perm)
            for a in range(3):
                if self.sgn[a] < 0:
                    G = np.flip(G, a)
            return np.ascontiguousarray(G)
        G = np.zeros(self.shape, np.uint8)
        _sample_to_tool(V, self.grid.o, self.grid.res, self.R, self.t, self.w0, G)
        return G

    def to_part(self, G):
        assert self.aligned
        for a in range(3):
            if self.sgn[a] < 0:
                G = np.flip(G, a)
        return np.ascontiguousarray(np.transpose(G, np.argsort(self.perm)))

    def tool_flat_to_part_flat(self, idx):
        idx = np.asarray(idx, np.int64)
        tijk = np.stack(np.unravel_index(idx, self.shape), axis=1)
        pijk = np.zeros_like(tijk)
        for a in range(3):
            p = self.perm[a]
            pijk[:, p] = tijk[:, a] if self.sgn[a] > 0 else self.grid.n[p] - 1 - tijk[:, a]
        return np.ravel_multi_index(pijk.T, self.grid.shape)


# ----------------------------------------------------------------------------------------------- simulation
def _tool_kernel_arrays(job: Job, tk: dict):
    """Voxel kernel arrays from stock_sim.sim_tooling (rows past the tool list are boring-bar body probes).

    - normal tools: the body straight above the flutes (job.Tool.body_radius: the neck of a long-reach end
      mill, a shank smaller than the cutter) is swept up to the stickout inside its own radius; between it and
      the cutting radius only the flutes cut, so a wall beside a relieved neck is left alone.
    - undercut cutters with a form (job.Tool.undercut_form): the head is swept over its own height only: a
      disc of the cutting diameter (keyseat, Woodruff, T-slot, slitting saw; with `corner_radius` its two
      corners are rounded, kind 8), a cone that narrows upward
      (dovetail and back-chamfer cutters, kernel kind 4), a sphere (lollipop, kind 6) or two cones base to base
      (double-angle cutter, kind 7). Neck and shank are collision cylinders (Tool.assembly) with a clearance
      ring of tolerances.neck_clearance (`cyl_clr`).
    - undercut cutters without a form (a dovetail / back-chamfer / double-angle cutter of unknown angle, a
      lollipop shorter than its ball radius) are not swept (checks.forms)."""
    kind, R, a, b, flute = tk["kind"].copy(), tk["R"].copy(), tk["a"].copy(), tk["b"].copy(), tk["flute"].copy()
    tool_ids = tk["tool_ids"]
    n = len(R)
    body, body_r = np.zeros(n), R.copy()
    cyl_clr = np.zeros(tk["cyl_r"].shape)
    clr = float(job.tol.get("neck_clearance", 0.0))
    for i, t in enumerate(tool_ids):
        tl = job.tools[t]
        body[i] = max(tl.stickout if tl.stickout > 0 else tl.flute_length, tl.flute_length)
        form = tl.undercut_form
        if form:
            R[i], flute[i], body[i], body_r[i] = tl.radius, tl.flute_length, tl.flute_length, -1.0
            kind[i], a[i], b[i] = 0, 0.0, 0.0
            if form == "disc" and tl.corner_radius > 0:      # a keyseat cutter with corner radii (full radius too)
                kind[i], a[i] = 8, min(tl.corner_radius, tl.flute_length / 2.0, tl.radius)
            elif form == "dovetail":
                kind[i], a[i] = 4, 1.0 / math.tan(math.radians(tl.flank_angle))
            elif form == "lollipop":
                kind[i], flute[i], body[i] = 6, min(tl.flute_length, tl.diameter), min(tl.flute_length, tl.diameter)
            elif form == "double_angle":
                kind[i], a[i] = 7, math.tan(math.radians(tl.taper_angle))
                b[i] = max(tl.double_angle_root_radius, 0.0)
            for c, (_, _, label) in enumerate(tl.assembly()[:cyl_clr.shape[1]]):
                if label in ("neck", "shank") and clr > 0:
                    cyl_clr[i, c] = clr
        elif tl.sim_mode == "normal" and 0 < tl.body_radius < tl.radius:
            body_r[i] = min(R[i], tl.body_radius)
    bars = [i for i, t in enumerate(tool_ids) if job.tools[t].bar_body_radius > 0]
    for j in range(n - len(tool_ids)):           # probe rows, in the order of `bars`
        body[len(tool_ids) + j] = max(body[bars[j]] - tk["probe_up"][len(tool_ids) + j], 0.0)
    return dict(t_kind=kind, t_R=R, t_a=a, t_b=b, t_flute=np.minimum(flute, 1e9), t_body=body, t_body_r=body_r,
                cyl_off=tk["cyl_off"], cyl_r=tk["cyl_r"], cyl_clr=np.ascontiguousarray(cyl_clr))


@njit(cache=True)
def column_bots(G, bot):
    nx, ny, nz = G.shape
    for i in range(nx):
        for j in range(ny):
            k = 0
            while k < nz and G[i, j, k] == 0:
                k += 1
            bot[i, j] = k if k < nz else -1


@njit(cache=True)
def column_run_bots(G, top, run):
    """Per column the index of the lowest voxel of the TOPMOST unbroken run of material (-1: empty column)."""
    nx, ny, nz = G.shape
    for i in range(nx):
        for j in range(ny):
            k = top[i, j]
            if k < 0:
                run[i, j] = -1
                continue
            while k > 0 and G[i, j, k - 1] != 0:
                k -= 1
            run[i, j] = k


def nc_sha_before(job: Job, k: int) -> str:
    """sha256 of the bytes of every NC file of the setups before setup index k, in order: what the stock a setup
    starts from was made by. A reader of start_stock_<k+1>.npz compares it to know the file is not stale."""
    import hashlib
    h = hashlib.sha256()
    for s in job.setups[:k]:
        for f in s.nc_files:
            try:
                h.update(Path(f).read_bytes())
            except OSError:
                h.update(b"?")
    return h.hexdigest()


def write_start_stock(path, job: Job, frame: "Frame", G, top, nc_sha: str = "", job_sha: str = "") -> None:
    """The stock at the start of a setup as its own Z-map sees it (read by stock_sim.voxel_heights and by the
    height map of checks.productivity): per tool-axis column the top and the bottom of the material in WCS Z, and
    whether the top is a face of the raw blank. Arrays are [y, x]. top = upper end of the highest material voxel's
    cell, bot = centre of the lowest, run_bot = centre of the lowest voxel of the TOPMOST unbroken run of material
    (equal to bot in a column with no hollow under its top run; above it where a pocket, a bore or a cavity cut
    from another side lies under the top run: below run_bot the column is not all metal), band = how wide the
    range is in which the real top lies below `top` (one voxel for an exact frame; a resampled frame adds the
    nearest-voxel sampling error along the tool axis on both sides), nc_sha = nc_sha_before() of this setup,
    job_sha = checks.job.start_stock_sha() of it: the blank, the tool rows, the holding and the NC it was made from."""
    res = frame.grid.res
    bot = np.zeros(top.shape, np.int64)
    column_bots(G, bot)
    run = np.zeros(top.shape, np.int64)
    column_run_bots(G, top, run)
    has = top >= 0
    zc = frame.w0[2] + (top + 0.5) * res
    e = 0.0 if frame.aligned else 0.5 * res * float(np.abs(frame.R[2]).sum())
    # raw: the point one cell above the top voxel is outside the stock box (nothing above it was ever stock)
    xs = frame.w0[0] + (np.arange(top.shape[0]) + 0.5) * res
    ys = frame.w0[1] + (np.arange(top.shape[1]) + 0.5) * res
    W = np.stack([np.broadcast_to(xs[:, None], top.shape), np.broadcast_to(ys[None, :], top.shape), zc + res], axis=-1)
    Pp = (W - frame.t) @ frame.R                       # WCS -> part: R^T (w - t)
    eps = 1e-6 * res
    raw = has & ((Pp < job.stock_min - eps) | (Pp > job.stock_max + eps)).any(axis=-1)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, top=np.where(has, zc + res / 2.0, np.nan).T,
                        bot=np.where(has, frame.w0[2] + (bot + 0.5) * res, np.nan).T, raw=raw.T,
                        run_bot=np.where(has, frame.w0[2] + (run + 0.5) * res, np.nan).T, nc_sha=str(nc_sha), job_sha=str(job_sha),
                        x0=frame.w0[0], y0=frame.w0[1], res=res, band=res + 2.0 * e)


def _parse_setup(job: Job, setup: Setup):
    lo, hi = job.stock_box_wcs(setup)
    home_z = float(hi[2] + job.machine["home_z_above_stock"])
    moves = []
    for f in setup.nc_files:
        moves.extend(Interpreter(job.units, home_z).run_file(f).program().moves)
    return moves


def _moves_report(moves, smove, mask, values, what, job=None, part=None):
    idx = np.nonzero(mask)[0]
    rows = {}
    for s in idx:
        m = moves[smove[s]]
        k = (m.file, m.line)
        v = float(values[s])
        if k not in rows or v > rows[k]["max"]:
            rows[k] = {"file": m.file, "line": m.line, "tool": m.tool, "max": round(v, 5), "text": m.text}
            if part is not None and m.tool in job.tools:
                asm = job.tools[m.tool].assembly()
                kk = int(part[s])
                rows[k]["part"] = asm[kk][2] if 0 <= kk < len(asm) else "?"
    rows = sorted(rows.values(), key=lambda r: -r["max"])
    return {"count": len(rows), "worst": rows[:10], "what": what}


def simulate_setup(job: Job, setup: Setup, V: np.ndarray, P: np.ndarray | None, grid: VGrid, cfg: dict,
                   buf_idx, buf_seg, moves=None, start_out=None, start_sha: str = "",
                   start_job_sha: str = "") -> tuple[np.ndarray, dict, dict]:
    """Sweep one setup through the part-frame stock V. Returns (V, result, record) where record holds the
    removed in-part voxels (part flat index) with the segment and move mapping for culprit lookup.
    start_out: path of an npz to write the stock at the start of this setup to (write_start_stock)."""
    t0 = time.perf_counter()
    tol = job.tol
    if moves is None:
        moves = _parse_setup(job, setup)
    t_parse = time.perf_counter() - t0
    missing = sorted({m.tool for m in moves if m.tool and m.tool not in job.tools})
    from . import intended
    intended.prepare_job(job)            # adjustable boring heads: dialled diameter (no-op once done)
    tk = stock_sim.sim_tooling(job, moves)
    segs, stool, srapid, smove, tool_ids = tk["segs"], tk["stool"], tk["srapid"], tk["smove"], tk["tool_ids"]
    n = len(segs)
    frame = Frame(setup, grid)
    ta = _tool_kernel_arrays(job, tk)
    out_depth, out_vol, out_holder, out_flute = (np.zeros(n) for _ in range(4))
    out_holder_k = np.full(n, -1, np.int64)
    out_near, out_near_k = np.full(n, 1e30), np.full(n, -1, np.int64)
    buf_n = np.zeros(1, np.int64)
    t1 = time.perf_counter()
    G = frame.to_tool(V)
    top = np.zeros(G.shape[:2], np.int64)
    column_tops(G, top)
    if start_out is not None:
        write_start_stock(start_out, job, frame, G, top, start_sha, start_job_sha)
    use_p = P is not None and frame.aligned
    Pt = frame.to_tool(P) if use_p else np.zeros((1, 1, 1), np.uint8)
    last = np.full(G.shape, -1, np.int32) if not frame.aligned else np.zeros((1, 1, 1), np.int32)
    before = int(np.count_nonzero(G)) if frame.aligned else int(np.count_nonzero(V))
    t_frame = time.perf_counter() - t1
    t2 = time.perf_counter()
    if n:
        sweep_voxels(G, top, Pt, use_p, last, not frame.aligned, frame.w0[0], frame.w0[1], frame.w0[2],
                     grid.res, np.ascontiguousarray(segs), stool, srapid, ta["t_kind"], ta["t_R"], ta["t_a"],
                     ta["t_b"], ta["t_flute"], ta["t_body"], ta["t_body_r"], ta["cyl_off"], ta["cyl_r"],
                     ta["cyl_clr"], float(tol["holder_clearance"]), float(job.sim["search_tolerance"]),
                     out_depth, out_vol, out_holder, out_holder_k, out_flute, out_near, out_near_k,
                     buf_idx, buf_seg, buf_n)
        stock_sim.apply_axial_reach(out_flute, tk)
    t_sweep = time.perf_counter() - t2
    t3 = time.perf_counter()
    if frame.aligned:
        V = frame.to_part(G)
        nrec = int(min(buf_n[0], len(buf_idx)))
        rec_idx = frame.tool_flat_to_part_flat(buf_idx[:nrec]) if nrec else np.zeros(0, np.int64)
        rec_seg = buf_seg[:nrec].copy()
    else:
        del G
        Pm = P if P is not None else np.zeros(V.shape, np.uint8)
        _map_back(V, Pm, grid.o, grid.res, frame.R, frame.t, frame.w0, last, np.ascontiguousarray(segs), stool,
                  ta["t_kind"], ta["t_R"], ta["t_a"], ta["t_b"], ta["t_flute"], ta["t_body"], ta["t_body_r"],
                  float(job.sim["search_tolerance"]), buf_idx, buf_seg, buf_n)
        nrec = int(min(buf_n[0], len(buf_idx)))
        rec_idx = buf_idx[:nrec].copy()
        rec_seg = buf_seg[:nrec].copy()
    after = int(np.count_nonzero(V))
    t_back = time.perf_counter() - t3
    vox = grid.res ** 3

    rapid = _moves_report(moves, smove, (srapid == 1) & (out_depth > tol["rapid_contact"]), out_depth,
                          "rapid removes material (rapid into stock); max = material thickness in one column")
    holder = _moves_report(moves, smove, out_holder > 0, out_holder,
                           "shank or holder inside remaining material", job=job, part=out_holder_k)
    flutes = _moves_report(moves, smove, out_flute > tol["gouge"], out_flute,
                           "material above the flute length (cut deeper than the flutes)")
    thread_idx = [i for i, t in enumerate(tool_ids) if job.tools[t].sim_mode == "thread"]
    thread = _moves_report(moves, smove, np.isin(stool, thread_idx) & (srapid == 0) & (out_depth > tol["rapid_contact"]),
                           out_depth, "tap/thread mill cut material inside 0.75 x its diameter (hole not drilled?)")
    bar = _moves_report(moves, smove, tk["probe"] & (out_depth > tol["rapid_contact"]), out_depth,
                        stock_sim.BAR_IN_SOLID)
    # neck / shank of an undercut cutter beside a wall, closer than tolerances.neck_clearance (a warning: the
    # grid sees the nearest material column, so the real room is between `max` - one voxel and `max`)
    near = _moves_report(moves, smove, out_near < 1e29, -out_near,
                         "neck or shank of an undercut cutter closer than neck_clearance to a wall beside it",
                         job=job, part=out_near_k)
    for w in near["worst"]:
        w["max"] = round(-w["max"], 5)
    used = {tool_ids[i] for i in np.unique(stool) if 0 <= i < len(tool_ids)}
    per_tool = {}
    for i, t in enumerate(tool_ids):
        sel = (stool == i) & (srapid == 0)
        if sel.any():
            lens = np.linalg.norm(segs[sel, 3:] - segs[sel, :3], axis=1)
            cutting = lens[out_vol[sel] > 0].sum()
            per_tool[f"T{t}"] = {"removed_volume": round(float(out_vol[sel].sum()), 4),
                                 "feed_length": round(float(lens.sum()), 3),
                                 "air_feed_pct": round(100 * (1 - cutting / max(lens.sum(), 1e-12)), 1)}
    # undercut cutters, per NC block: what each feed block removed. A view from above (the kit's pictures) cannot
    # see these cuts, so it takes the numbers of an operation from here, by its lines.
    undercut_cuts = []
    for i, t in enumerate(tool_ids):
        if not job.tools[t].undercut_form:
            continue
        agg = {}
        for s in np.nonzero((stool == i) & (srapid == 0))[0]:
            m = moves[smove[s]]
            ln = float(np.linalg.norm(segs[s, 3:] - segs[s, :3]))
            a = agg.setdefault((Path(str(m.file)).name, int(m.line)), [0.0, 0.0, 0.0])
            a[0] += float(out_vol[s])
            a[1] += ln
            a[2] += ln if out_vol[s] <= 0 else 0.0
        undercut_cuts += [{"file": f, "line": ln, "tool": int(t), "removed_volume": round(v[0], 5),
                           "feed_length": round(v[1], 4), "air_length": round(v[2], 4)}
                          for (f, ln), v in sorted(agg.items())]
    result = {
        "setup": setup.name, "wcs": setup.wcs, "nc_files": [f.name for f in setup.nc_files],
        "frame": frame.describe(), "tool_axis_part": [round(float(v), 6) for v in frame.tool_axis_part],
        "moves": len(moves), "segments": n,
        "removed_volume": round((before - after) * vox, 5),
        "missing_tools": missing,
        "rapid_through_stock": rapid, "holder_collision": holder, "beyond_flute_length": flutes,
        "thread_tool_in_solid": thread, "boring_bar_in_solid": bar, "per_tool": per_tool,
        "neck_clearance": near,
        # undercut cutters: swept with head, neck and shank / not swept at all (no form: see Tool.undercut_form)
        "undercut_simulated": sorted({f"T{t}" for t in used if job.tools[t].undercut_form}),
        "undercut_cuts": undercut_cuts,
        "tools_not_simulated": sorted({f"T{t}" for t in used if job.tools[t].sim_mode == "skip"
                                       and not job.tools[t].undercut_form}),
        "tools_without_holder": sorted({f"T{t}" for t in tool_ids if not job.tools[t].assembly()}),
        "in_part_removals_recorded": int(buf_n[0]),
        "timing_s": {"parse": round(t_parse, 3), "frame": round(t_frame, 3), "sweep": round(t_sweep, 3),
                     "map_back": round(t_back, 3), "total": round(time.perf_counter() - t0, 3)},
    }
    if buf_n[0] > len(buf_idx):
        result["note"] = f"culprit buffer full: {int(buf_n[0])} in-part removals, first {len(buf_idx)} traced"
    record = {"idx": rec_idx, "seg": rec_seg, "smove": smove, "moves": moves,
              "axis": frame.tool_axis_part.copy()}
    from . import forms as _forms
    record.update(_forms.record_extra(tk, frame))     # tip segments and frame, for tools that are not swept
    return V, result, record


FAIL_KEYS = ("rapid_through_stock", "holder_collision", "beyond_flute_length", "thread_tool_in_solid",
             "boring_bar_in_solid")


def intended_markdown(it: dict | None, u: str, unit_name: str, top=30) -> list[str]:
    """Report lines for the waived (intended, not in the model) regions: rule, tool, NC line, max depth, limit."""
    if not it or not it.get(unit_name):
        return ["- intended, not in the model (warning): none"]
    L = [f"- intended, not in the model (warning): {it[unit_name]} {unit_name}, max depth "
         f"{it.get('max_depth', it.get('max'))} {u}, {it['regions_total']} region(s)"]
    for r in it["regions"][:top]:
        where = r.get("worst_xyz") or r.get("worst_xy")
        lines = ", ".join(f"{r['file']}:{x}" for x in (r.get("lines") or [r.get("line")])[:3])
        L.append(f"  - {r['rule']}: T{r['tool']} {lines}{', hole ' + r['hole'] if r.get('hole') else ''}, max {r['max']} {u}, {r[unit_name]} {unit_name} at {where}; "
                 f"allowed: {r['allowed']}")
    if it["regions_total"] > top:
        L.append(f"  - ... {it['regions_total'] - top} more in the json report")
    return L


EDT_MAX_VOXELS = 24_000_000  # larger crops are block-reduced before the distance transform


def _block_reduce(m: np.ndarray, f: int, how: str) -> np.ndarray:
    pad = [(0, (-n) % f) for n in m.shape]
    mp = np.pad(m, pad, constant_values=(how == "all"))
    sh = []
    for n in mp.shape:
        sh += [n // f, f]
    r = mp.reshape(sh)
    return r.any(axis=(1, 3, 5)) if how == "any" else r.all(axis=(1, 3, 5))


def _edt_to(target: np.ndarray, pts_idx: np.ndarray, res: float, margin_vox: int) -> np.ndarray:
    """Euclidean distance from voxel centres pts_idx (N, 3) to the nearest True voxel centre of `target`,
    computed on a crop around the points (values >= margin are lower bounds). Large crops are reduced
    in blocks of f voxels first (distance then within about f * res)."""
    if len(pts_idx) == 0:
        return np.zeros(0)
    lo = np.maximum(pts_idx.min(axis=0) - margin_vox, 0)
    hi = np.minimum(pts_idx.max(axis=0) + margin_vox + 1, np.array(target.shape))
    crop = target[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]].astype(bool)
    if not crop.any():
        return np.full(len(pts_idx), margin_vox * res)
    f = max(1, int(math.ceil((crop.size / EDT_MAX_VOXELS) ** (1 / 3))))
    q = pts_idx - lo
    if f == 1:
        d = ndimage.distance_transform_edt(~crop, sampling=res)
        return d[q[:, 0], q[:, 1], q[:, 2]]
    c = _block_reduce(crop, f, "any")
    d = ndimage.distance_transform_edt(~c, sampling=res * f).astype(np.float32)
    q //= f
    return d[q[:, 0], q[:, 1], q[:, 2]].astype(float)


def _local_thickness(ids: np.ndarray, res: float) -> float:
    """2 x the largest inscribed radius of one voxel region (skin / web thickness)."""
    lo = ids.min(axis=0) - 1
    shape = ids.max(axis=0) - lo + 2
    f = max(1, int(math.ceil((float(np.prod(shape)) / EDT_MAX_VOXELS) ** (1 / 3))))
    m = np.zeros(tuple(shape), bool)
    q = ids - lo
    m[q[:, 0], q[:, 1], q[:, 2]] = True
    if f > 1:
        m = _block_reduce(m, f, "all")
    if not m.any():
        return float(f * res)
    return float(2 * ndimage.distance_transform_edt(m, sampling=res * f).max() - res * f)


_NB13 = np.array([(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1)
                  if (a, b, c) > (0, 0, 0)], np.int64)


def _label(mask_idx: np.ndarray) -> np.ndarray:
    """Connected-component id (26-connectivity) of voxels given as (N, 3) indices; memory O(N)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    n = len(mask_idx)
    if n == 0:
        return np.zeros(0, np.int64)
    lo = mask_idx.min(axis=0) - 1
    q = mask_idx - lo
    shape = q.max(axis=0) + 2
    flat = np.ravel_multi_index(q.T, shape)
    order = np.argsort(flat)
    fs = flat[order]
    rows, cols = [], []
    for off in _NB13:
        nf = np.ravel_multi_index((q + off).T, shape)
        pos = np.minimum(np.searchsorted(fs, nf), n - 1)
        hit = fs[pos] == nf
        rows.append(np.nonzero(hit)[0])
        cols.append(order[pos[hit]])
    r = np.concatenate(rows)
    c = np.concatenate(cols)
    g = coo_matrix((np.ones(len(r), np.int8), (r, c)), shape=(n, n))
    _, lab = connected_components(g, directed=False)
    return lab.astype(np.int64)


def _regions(mask_idx: np.ndarray, values: np.ndarray, grid: VGrid, top=8, extra=None):
    """Connected regions (26-connectivity) of voxels given as (N, 3) indices, sorted by max value."""
    if len(mask_idx) == 0:
        return [], np.zeros(0, np.int64)
    lid = _label(mask_idx)
    order = np.argsort(-values)
    out = []
    seen = set()
    for p in order:
        r = int(lid[p])
        if r in seen:
            continue
        seen.add(r)
        sel = lid == r
        ids = mask_idx[sel]
        c = grid.centers(ids)
        row = {"max": round(float(values[p]), 5), "voxels": int(sel.sum()),
               "volume": round(float(sel.sum()) * grid.res ** 3, 6),
               "worst_xyz": [round(float(v), 4) for v in grid.centers(mask_idx[p])],
               "bbox_min": [round(float(v), 4) for v in c.min(axis=0) - grid.res / 2],
               "bbox_max": [round(float(v), 4) for v in c.max(axis=0) + grid.res / 2]}
        if extra is not None:
            row.update(extra(sel))
        out.append(row)
        if len(out) >= top:
            break
    return out, lid


# ---- a declared negative radial stock to leave, measured on the tool's edge (checks.intended rule 5)
@njit(cache=True)
def _edge_z(px, py, sidx, segs, stool, t_kind, t_R, t_a, t_b, t_flute, t_body, t_body_r, ztol, zb, zt):
    """Per point (px, py) of segment sidx: the heights zb..zt the swept tool takes in that column (zb > zt: none)."""
    for i in range(px.shape[0]):
        s = sidx[i]
        ti = stool[s]
        ax, ay, az = segs[s, 0], segs[s, 1], segs[s, 2]
        dx, dy, dz = segs[s, 3] - ax, segs[s, 4] - ay, segs[s, 5] - az
        L2 = dx * dx + dy * dy
        hit, lo, hi = _col(px[i], py[i], ax, ay, az, dx, dy, dz, L2, math.sqrt(L2), t_kind[ti], t_R[ti], t_a[ti],
                           t_b[ti], ztol, 1e30, t_body[ti], t_body_r[ti], t_flute[ti])
        if hit:
            zb[i], zt[i] = lo, hi
        else:
            zb[i], zt[i] = 1.0, 0.0


NEG_EDGE_MAX_POINTS = 30_000_000     # more points than this on one operation's edge: not measured, and said


def _edge_xy(segs, ss, R, h):
    """Points (x, y, segment) on the outline of what a tool of radius R sweeps along the segments `ss` (in program
    order), no farther apart than h: both sides of every segment, the arc round every joint, the circle at the
    ends of a run and at a plunge. Every point lies inside the swept tool; the deepest point of the cut is one."""
    X, Y, Sg = [], [], []

    def arc(c, a0, a1, s):
        n = max(int(math.ceil(abs(a1 - a0) * R / h)), 1) + 1
        a = np.linspace(a0, a1, n)
        X.append(c[0] + R * np.cos(a)); Y.append(c[1] + R * np.sin(a)); Sg.append(np.full(n, s, np.int64))

    prev = None                      # (segment, direction angle) of the segment that ends where this one starts
    for q, s in enumerate(ss):
        a, b = segs[s, 0:3], segs[s, 3:6]
        d = b[:2] - a[:2]
        L = float(np.hypot(d[0], d[1]))
        nxt = ss[q + 1] if q + 1 < len(ss) else -1
        joined = nxt == s + 1 and bool(np.all(np.abs(segs[nxt, 0:3] - b) < 1e-9))
        if L < 1e-9:                 # a plunge: the whole circle
            arc(a, 0.0, 2 * math.pi, s)
            prev = None
            continue
        phi = math.atan2(d[1], d[0])
        n = max(int(math.ceil(L / h)), 1) + 1
        t = np.linspace(0.0, 1.0, n)
        for sg in (1.0, -1.0):
            X.append(a[0] + t * d[0] - sg * R * d[1] / L); Y.append(a[1] + t * d[1] + sg * R * d[0] / L)
            Sg.append(np.full(n, s, np.int64))
        if prev is None:
            arc(a, 0.0, 2 * math.pi, s)
        else:                        # the joint with the segment before: the arc on the outside of the turn
            turn = (phi - prev[1] + math.pi) % (2 * math.pi) - math.pi
            if abs(turn) * R > h / 2:
                side = -math.pi / 2 if turn > 0 else math.pi / 2
                arc(a, prev[1] + side, prev[1] + side + turn, s)
        if joined and float(np.hypot(*(segs[nxt, 3:5] - segs[nxt, 0:2]))) >= 1e-9:
            prev = (s, phi)
        else:
            arc(b, 0.0, 2 * math.pi, s)
            prev = None
    if not X:
        return np.zeros(0), np.zeros(0), np.zeros(0, np.int64)
    return np.concatenate(X), np.concatenate(Y), np.concatenate(Sg)


def _declared_walls(job: Job, grid: VGrid, Sb, Pb, records, intent, dist_mesh) -> list:
    """Every operation that declares a negative RADIAL stock to leave, measured off the voxel grid.

    The grid sees a wall at voxel centres, one cell apart: it cannot tell a cut at the declared figure from one a
    cell deeper. Here the outline of what the operation's tool sweeps (`_edge_xy`, points every h = min(res / 5,
    gouge tolerance / 2) along the path) is taken at every voxel layer the tool cuts in that column, and each
    point's exact distance to the model is its depth past the model when the point is in the part. Which side of
    the surface a point is on is told by a voxel centre: no surface lies within a point's distance to the model,
    so a centre nearer than that (or a centre whose own clear distance reaches the point) is on the point's side.
    Depth is 1-Lipschitz along the outline, so the deepest point found is within h / 2 of the deepest there is.
    - deeper than declared + the gouge tolerance: the operation FAILS (a gouge, with the figure and the place);
    - deeper than declared + the slack of checks.intended (mesh error; on an arc move also the chord error of the
      simulated arc), within the gouge tolerance: a WARNING with the figure (the cut is not what is declared);
    - else the row says so.
    Sets intent.neg_measure[op] (the sentence `describe` prints) and returns one row per operation; row
    ["measured"] tells compare_final that the amount past a wall was judged here, not at the voxel centres."""
    from . import intended
    rows = []
    res, u = float(grid.res), job.units
    h = min(res / 5.0, float(job.tol["gouge"]) / 2.0)
    shape = np.array(grid.shape, np.int64)
    mat = None
    c8 = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)], np.int64)
    c64 = np.array([[i, j, k] for i in range(-1, 3) for j in range(-1, 3) for k in range(-1, 3)], np.int64)

    def at(arr, idx):                # arr at voxel indices (.., 3); False outside the grid
        ok = np.all((idx >= 0) & (idx < shape), axis=-1)
        j = np.clip(idx, 0, shape - 1)
        return arr[j[..., 0], j[..., 1], j[..., 2]] & ok

    for k, r in enumerate(records):
        moves = r["moves"]
        mf = np.array([Path(x.file).name for x in moves])
        ml = np.array([x.line for x in moves], np.int64)
        rad, axl, opm = intent.negative_stock(mf, ml) if len(moves) else (np.zeros(0), np.zeros(0), np.zeros(0, np.int32))
        for o in np.unique(opm[(opm >= 0) & (rad > 0)]):
            O = intent.neg_ops[int(o)]
            who = f"{O['id']} {O['name']}"
            # A point on the tool's edge is past a WALL: the radial figure alone is its allowance. Only where the end
            # of the tool is also below a floor by the declared axial figure (the lowest `axial_allow` of the cut,
            # in the corner under wall and floor) is the point as far from the model as both together.
            reach, axl_allow = float(O["radial_allow"]), float(O["axial_allow"])
            corner = math.hypot(reach, axl_allow)
            over = max(float(job.tol["gouge"]), intent.neg_slack + intent.neg_arc)
            lim, lim_arc = reach + intent.neg_slack, reach + intent.neg_slack + intent.neg_arc
            hard = reach + over
            row = {"op": O["id"], "index": int(o), "name": O["name"], "setup": job.setups[k].name,
                   "declared": round(reach, 6), "limit": round(hard, 6), "pitch": round(h, 6), "points": 0,
                   "deeper": 0, "over_limit": 0, "max": 0.0, "not_told": 0, "measured": False, "fail": None,
                   "note": None}
            rows.append(row)

            def not_measured(why):
                row["note"] = (f"{who}: WALL NOT MEASURED OFF THE GRID ({why}). Its declared negative stock is "
                               f"judged at the voxel centres only, {res:g} {u} apart: a cut up to one voxel deeper "
                               f"than declared can pass. Measure that size on the first part")
                intent.neg_measure[int(o)] = (f"WALL NOT MEASURED OFF THE GRID ({why}): judged at the voxel centres "
                                              f"only, {res:g} {u} apart; a cut up to one voxel deeper than declared "
                                              f"can pass.")

            if "segs" not in r or len(r["segs"]) != len(r["smove"]):
                not_measured("the setup's tool path was not kept")
                continue
            segs, stool, smove = np.ascontiguousarray(r["segs"], np.float64), r["stool"], r["smove"]
            ss = np.nonzero((opm[smove] == o) & (np.asarray(r["srapid"]) == 0) & ~np.asarray(r["probe"], bool)
                            & (stool >= 0))[0]
            tis = np.unique(stool[ss])
            if len(ss) == 0:
                not_measured("no cutting move of it was simulated")
                continue
            tk = stock_sim.sim_tooling(job, moves)
            if len(tk["segs"]) != len(segs):
                not_measured("the setup's tool path was not kept")
                continue
            ta = _tool_kernel_arrays(job, tk)
            frame = Frame(job.setups[k], grid)
            Xs, Ys, Ss = [], [], []
            for ti in tis[ta["t_R"][tis] > 0]:
                x_, y_, s_ = _edge_xy(segs, ss[stool[ss] == ti], float(ta["t_R"][ti]) * (1 - 1e-9), h)
                Xs.append(x_); Ys.append(y_); Ss.append(s_)
            px, py, ps = (np.concatenate(v) if v else np.zeros(0, t) for v, t in ((Xs, float), (Ys, float), (Ss, np.int64)))
            zb, zt = np.zeros(len(px)), np.zeros(len(px))
            _edge_z(px, py, ps, segs, stool, ta["t_kind"], ta["t_R"], ta["t_a"], ta["t_b"], ta["t_flute"],
                    ta["t_body"], ta["t_body_r"], float(job.sim["search_tolerance"]), zb, zt)
            w0z, nzt = float(frame.w0[2]), int(frame.shape[2])
            k0 = np.clip(np.ceil((zb - w0z) / res - 0.5 - 1e-9).astype(np.int64), 0, nzt)
            k1 = np.clip(np.floor((zt - w0z) / res - 0.5 + 1e-9).astype(np.int64), -1, nzt - 1)
            cnt = np.maximum(k1 - k0 + 1, 0)
            if int(cnt.sum()) > NEG_EDGE_MAX_POINTS:
                not_measured(f"{int(cnt.sum())} points on its edge, more than {NEG_EDGE_MAX_POINTS}")
                continue
            if mat is None:
                mat = Sb & Pb
            arc_seg = np.array([x.kind == "arc" for x in moves], bool)[smove]
            best = None                  # (depth, part xyz, segment) of the deepest point in the part
            step = max(1, int(2_000_000 // max(int(cnt.max(initial=1)), 1)))
            for i0 in range(0, len(px), step):
                c = cnt[i0:i0 + step]
                if not c.sum():
                    continue
                rep_i = np.repeat(np.arange(i0, i0 + len(c)), c)
                kz = k0[rep_i] + np.arange(int(c.sum())) - np.repeat(np.cumsum(c) - c, c)     # each layer zb..zt
                pw = np.stack([px[rep_i], py[rep_i], w0z + (kz + 0.5) * res], axis=1)
                allow = np.where(pw[:, 2] > zb[rep_i] + axl_allow + 1e-9, reach, corner)
                pp = (pw - r["t"]) @ r["R"]
                base = np.floor((pp - grid.o) / res - 0.5).astype(np.int64)
                near = np.zeros(len(pp), bool)
                for off in c8:
                    near |= at(mat, base + off)
                if not near.any():
                    continue
                pp, base, sg, allow = pp[near], base[near], ps[rep_i[near]], allow[near]
                row["points"] += len(pp)
                d = dist_mesh(pp)
                deep = d > allow + intent.neg_slack + np.where(arc_seg[sg], intent.neg_arc, 0.0)
                if not deep.any():
                    continue
                pp, base, sg, d, allow = pp[deep], base[deep], sg[deep], d[deep], allow[deep]
                # which side: a voxel centre inside the point's own clear ball, else a centre whose clear ball
                # holds the point
                side = np.zeros(len(pp), np.int8)            # 1 in the part and in the stock, -1 not, 0 not told
                near_d = np.full(len(pp), np.inf)
                for off in c8:
                    cc = grid.centers(base + off)
                    dc = np.linalg.norm(cc - pp, axis=1)
                    take = (dc < d - 1e-9) & (dc < near_d) & np.all((base + off >= 0) & (base + off < shape), axis=1)
                    near_d[take] = dc[take]
                    side[take] = np.where(at(mat, base[take] + off), 1, -1)
                un = np.nonzero(side == 0)[0]
                if len(un):
                    idx = base[un][:, None, :] + c64[None, :, :]
                    okc = np.all((idx >= 0) & (idx < shape), axis=-1)
                    cc = grid.centers(idx)
                    dc = np.linalg.norm(cc - pp[un][:, None, :], axis=2)
                    clear = dist_mesh(cc.reshape(-1, 3)).reshape(dc.shape)
                    cover = okc & (dc < clear - 1e-9)
                    m_in = at(mat, idx)
                    p_in = at(Pb, idx)
                    side[un] = np.where((cover & m_in).any(axis=1), 1, np.where((cover & ~p_in).any(axis=1), -1,
                                        np.where((cover & p_in).any(axis=1), -1, 0)))
                row["not_told"] += int((side == 0).sum())
                bad = side == 1
                row["deeper"] += int(bad.sum())
                row["over_limit"] += int((bad & (d > allow + over)).sum())
                if bad.any():                # the worst point is the one furthest past its own allowance
                    w = np.nonzero(bad)[0][int(np.argmax((d - allow)[bad]))]
                    if best is None or d[w] - allow[w] > best[0] - best[3]:
                        best = (float(d[w]), pp[w].copy(), int(sg[w]), float(allow[w]))
            row["measured"] = True
            form = "" if all(int(ta["t_kind"][ti]) == 0 for ti in tis) else (
                " NOT MEASURED: where the nose of a tool that is not flat cuts the wall (below its full radius).")
            told = (f" {row['not_told']} POINT(S) NOT TOLD (a rib thinner than two voxels: no voxel centre tells "
                    f"which side of the surface they are on).") if row["not_told"] else ""
            head = (f"The voxel depths are +-{res / 2:g} and cannot tell this cut from one a voxel deeper, so the "
                    f"wall was measured on the tool's own edge ({row['points']} points, every {h:g} along the path "
                    f"at each voxel layer)")
            both = (f" The axial figure it declares is for the floor: it widens nothing on the wall, only the "
                    f"lowest {axl_allow:g} of the cut, in the corner under wall and floor, is judged at "
                    f"{corner:.4g} (both together).") if axl_allow > 0 else ""
            tail = (f" On a measured wall a cut deeper than that figure is a warning with its size; more than "
                    f"{hard - reach:g} (the gouge tolerance) deeper than declared fails.{both} Not told: a step between "
                    f"two voxel layers ({res:g} along the tool axis); floors are judged by the Z-map.{form}{told}")
            if best is None:
                intent.neg_measure[int(o)] = (f"{head}: no point is more than {lim:g} deep in the part"
                                              + (f" ({lim_arc:g} on an arc move, which the simulation follows in "
                                                 f"chords)" if arc_seg[ss].any() and lim_arc > lim else "")
                                              + f".{tail}")
                continue
            mv = moves[int(smove[best[2]])]
            row["max"] = round(best[0], 5)
            row["worst_xyz"] = [round(float(v), 4) for v in best[1]]
            row["file"], row["line"] = Path(mv.file).name, int(mv.line)
            where = f"at part XYZ {row['worst_xyz']} ({row['setup']} {row['file']}:{row['line']} T{mv.tool})"
            chord = (f" (an arc move: up to {intent.neg_arc:g} of it may be the chord the simulation follows)"
                     if arc_seg[best[2]] and intent.neg_arc > 0 else "")
            decl = (f"the {reach:g} it declares" if best[3] <= reach + 1e-12 else
                    f"the {best[3]:.4g} its radial {reach:g} and axial {axl_allow:g} make in the corner under wall and floor")
            if row["over_limit"]:
                row["fail"] = (
                    f"gouge: {who} cuts {best[0]:.4f} {u} past the model {where}{chord}, measured on the tool's "
                    f"own edge: {row['over_limit']} of {row['points']} points are deeper in the part than "
                    f"{best[3] + over:.4g} = {decl} + the gouge tolerance. Deeper than declared is a gouge: declare "
                    f"what is cut (operations.json stock_to_leave, at most "
                    f"{intended.NEG_STOCK_MAX_INCH * intent.f_in:g}) or cut what is declared")
                intent.neg_measure[int(o)] = (f"{head}: MEASURED DEEPER THAN DECLARED, {best[0]:.4f} {u} past the "
                                              f"model {where}: see the gouge failure.{tail}")
            else:
                row["note"] = (
                    f"negative_stock: {who} declares {best[3]:.4g}{'' if best[3] <= reach + 1e-12 else ' (radial and axial together, in the corner under wall and floor)'}"
                    f" and cuts {best[0]:.4f} {u} past the model {where}"
                    f"{chord}, measured on the tool's own edge ({row['deeper']} of {row['points']} points deeper "
                    f"than {best[3] + intent.neg_slack:.4g}): {best[0] - best[3]:.4f} more than declared, inside the gouge tolerance "
                    f"({over:g}), so no failure. The sheet gives the size cut, not the size declared")
                intent.neg_measure[int(o)] = (f"{head}: deepest {best[0]:.4f} {u} past the model {where}{chord}, "
                                              f"{best[0] - best[3]:.4f} more than declared.{tail}")
    return rows


def compare_final(job: Job, grid: VGrid, S, P, V, tris, cfg, records) -> dict:
    """Gouge / intended-not-in-model / leftover in the part frame after all setups."""
    from . import intended
    res = grid.res
    tol = job.tol
    cap = max(float(cfg["distance_cap"]), 3 * res)
    margin = max(int(math.ceil(cfg["edt_margin"] / res)), 4)
    t0 = time.perf_counter()
    dist_mesh = DistanceField(tris, cap, triangles=True)
    _, estats = sharp_convex_edges(tris, cfg["sharp_edge_deg"], weld=1e-7 * max(float(np.ptp(tris)), 1.0))
    intent = intended.for_job(job)
    t_fields = time.perf_counter() - t0

    part_vox = int(P.sum())
    part_vol = part_vox * res ** 3
    Sb, Pb, Vb = S.view(bool), P.view(bool), V.view(bool)

    # culprit lookup: every removed in-part voxel was removed once: part flat index -> (setup, segment)
    rec_idx = np.concatenate([r["idx"] for r in records]) if records else np.zeros(0, np.int64)
    rec_setup = np.concatenate([np.full(len(r["idx"]), k) for k, r in enumerate(records)]) if records else np.zeros(0, np.int64)
    rec_seg = np.concatenate([r["seg"] for r in records]) if records else np.zeros(0, np.int64)
    rec_order = np.argsort(rec_idx, kind="stable")
    rec_sorted = rec_idx[rec_order]
    mtool = [np.array([m.tool or 0 for m in r["moves"]] + [0], np.int64) for r in records]

    def lines_for(flat):
        if len(flat) == 0 or len(rec_idx) == 0:
            return []
        sel = np.isin(rec_idx, flat)
        cnt = {}
        for k, s in zip(rec_setup[sel], rec_seg[sel]):
            r = records[int(k)]
            m = r["moves"][r["smove"][int(s)]]
            key = (int(k), m.file, m.line)
            if key not in cnt:
                cnt[key] = [0, m.text, m.tool]
            cnt[key][0] += 1
        rows = sorted(cnt.items(), key=lambda kv: -kv[1][0])[:10]
        return [{"setup": job.setups[k].name, "file": f, "line": ln, "voxels": c, "tool": tl, "text": tx}
                for (k, f, ln), (c, tx, tl) in rows]

    # ---- gouge / intended cuts the model does not show (checks.intended)
    gi = np.argwhere(Sb & Pb & ~Vb)
    gc = grid.centers(gi)
    gd = dist_mesh(gc)
    deep = gd >= cap - 1e-12
    if deep.any():
        gd[deep] = np.maximum(cap, _edt_to(~Pb, gi[deep], res, margin) - res / 2)
    flat_all = np.ravel_multi_index(gi.T, grid.shape) if len(gi) else np.zeros(0, np.int64)
    # the tool and setup that removed each voxel (unknown = trace buffer overflow: never waived)
    v_setup = np.full(len(gi), -1, np.int64)
    v_tool = np.zeros(len(gi), np.int64)
    v_move = np.full(len(gi), -1, np.int64)
    if len(gi) and len(rec_sorted):
        pos = np.minimum(np.searchsorted(rec_sorted, flat_all), len(rec_sorted) - 1)
        found = rec_sorted[pos] == flat_all
        ro = rec_order[pos[found]]
        v_setup[found] = rec_setup[ro]
        fi = np.nonzero(found)[0]
        for k, r in enumerate(records):
            m = rec_setup[ro] == k
            if m.any():
                v_tool[fi[m]] = mtool[k][r["smove"][rec_seg[ro[m]]]]
                v_move[fi[m]] = r["smove"][rec_seg[ro[m]]]
    # judged like the Z-map: a cut counts as a gouge past the gouge tolerance on the programmed path. The voxel
    # centres are measured against the model mesh (up to sim mesh_tolerance off the true surface, intent.neg_slack)
    # and an arc move is simulated in chords (up to sim.arc_tolerance deeper than the arc, intent.neg_arc): neither
    # error is the program's, so both are added to the tolerance (a wall cut 0.0017 past the model on an arc read
    # as 0.0073 before)
    v_arc = np.zeros(len(gi), bool)
    for k, r in enumerate(records):
        m = (v_setup == k) & (v_move >= 0)
        if m.any():
            kinds = np.array([x.kind == "arc" for x in r["moves"]] + [False], bool)
            v_arc[m] = kinds[v_move[m]]
    real = gd > float(tol["gouge"]) + intent.neg_slack + np.where(v_arc, intent.neg_arc, 0.0)
    rule = np.zeros(len(gi), np.int8)
    feat = np.full(len(gi), -1, np.int32)
    mk_all = np.full(len(gi), -1, np.int64)        # the declared mark whose operation cut a voxel deeper than declared
    # a declared negative RADIAL stock to leave is measured on the tool's edge, off the grid: where that ran, the
    # amount past a wall is judged there (to the gouge tolerance) and the voxel centres judge the direction and
    # the section; where it did not run, the centres judge the amount too, as before
    walls = _declared_walls(job, grid, Sb, Pb, records, intent, dist_mesh) if intent.neg_ops else []
    measured = {w["index"] for w in walls if w["measured"]}
    for k, r in enumerate(records):
        m = real & (v_setup == k)
        if m.any():
            rule[m], feat[m] = intent.classify(gc[m], v_tool[m], r["axis"])
        # an operation that declares negative stock to leave may cut that much past the model (intended rule 5)
        q = np.nonzero(m & (rule == 0) & (v_move >= 0))[0] if intent.neg_ops else []
        if len(q):
            mf = np.array([Path(x.file).name for x in r["moves"]])
            ml = np.array([x.line for x in r["moves"]], np.int64)
            rad, axl, op = intent.negative_stock(mf[v_move[q]], ml[v_move[q]])
            # a wall cut by an arc move: the simulation ran along chords, up to sim.arc_tolerance deeper than
            # the arc (intent.neg_arc); a straight move has no such error
            on_arc = np.array([x.kind == "arc" for x in r["moves"]], bool)[v_move[q]] & (rad > 0)
            sel = np.zeros(len(q), bool)
            for o in np.unique(op[op >= 0]):
                for arc in (False, True):
                    w = (op == o) & (on_arc == arc)
                    if not w.any():
                        continue
                    slack = intent.neg_slack + (intent.neg_arc if arc else 0.0)
                    if int(o) in measured and float(rad[w][0]) > 0:
                        slack = max(slack, float(tol["gouge"]))
                    sel[w] = intended.within_declared(dist_mesh, gc[q[w]], r["axis"], float(rad[w][0]),
                                                      float(axl[w][0]), slack)
            rule[q[sel]], feat[q[sel]] = 5, op[sel]
        # a declared mark the model does not carry (intended rule 6): its own operation and tool, the modelled face
        # within the declared depth along the tool axis
        q = np.nonzero(m & (rule == 0) & (v_move >= 0))[0] if intent.marks else []
        if len(q):
            mf = np.array([Path(x.file).name for x in r["moves"]])
            ml = np.array([x.line for x in r["moves"]], np.int64)
            dep, mk, inb = intent.mark_at(mf[v_move[q]], ml[v_move[q]], v_tool[q], gc[q])
            sel = np.zeros(len(q), bool)
            for o in np.unique(mk[mk >= 0]):
                w = mk == o
                sel[w] = inb[w] & intended.within_declared(dist_mesh, gc[q[w]], r["axis"], 0.0, float(dep[w][0]),
                                                           intent.neg_slack)
            rule[q[sel]], feat[q[sel]] = 6, mk[sel]
            mk_all[q[~sel]] = mk[~sel]
        # a cut past the model inside a toleranced drawing callout (job.json past_model, intended rule 7): the voxel
        # in the declared box and no deeper in the part than declared
        q = np.nonzero(m & (rule == 0))[0] if intent.past_ok else []
        if len(q):
            dep, pk = intent.past_at(gc[q])
            sel = (pk >= 0) & (gd[q] <= dep)
            rule[q[sel]], feat[q[sel]] = 7, pk[sel]
    # a connected removed region is waived only if every voxel of it is
    ok = np.zeros(len(gi), bool)
    lid_real = np.full(len(gi), -1, np.int64)
    ri = np.nonzero(real)[0]
    if len(ri):
        lid = _label(gi[ri])
        lid_real[ri] = lid
        all_ok = np.ones(lid.max() + 1, bool)
        np.logical_and.at(all_ok, lid, rule[ri] > 0)
        ok[ri] = all_ok[lid]
    gouge = real & ~ok

    def region_lines(flat_sel):
        return lambda sel: {"lines": lines_for(flat_sel[sel])[:5]}

    g_idx, g_val, g_flat = gi[gouge], gd[gouge] + res / 2, flat_all[gouge]
    g_sel = np.nonzero(gouge)[0]

    def gouge_extra(sel):
        out = {"lines": lines_for(g_flat[sel])[:5]}
        mine = g_sel[sel]
        bad = mine[rule[mine] == 0]
        if len(bad):
            w = bad[int(np.argmax(gd[bad]))]
            axis = records[int(v_setup[w])]["axis"] if v_setup[w] >= 0 else np.zeros(3)
            out["unexplained_voxels"] = int(len(bad))
            out["not_waived"] = intent.explain(gc[w], int(v_tool[w]), axis, int(mk_all[w]),
                                               float(gd[w] + res / 2))
        return out

    g_regions, _ = _regions(g_idx, g_val, grid, extra=gouge_extra)
    gouge_res = {"voxels": int(gouge.sum()), "max_depth": round(float(g_val.max(initial=0.0)), 5),
                 "volume": round(float(gouge.sum()) * res ** 3, 6),
                 "volume_pct": round(100 * float(gouge.sum()) / max(part_vox, 1), 4),
                 "regions": g_regions, "lines": lines_for(g_flat),
                 "ignored_below_tol": int((~real).sum())}

    # waived voxels: one row per connected patch of one rule, one tool, one setup and one hole (all edges)
    w_rows = []
    by_rule = {}
    oi = np.nonzero(ok)[0]
    if len(oi):
        fkey = np.where(rule[oi] == 1, -1, feat[oi]).astype(np.int64)
        keys = np.stack([rule[oi].astype(np.int64), v_tool[oi], v_setup[oi], fkey], axis=1)
        uniq, inv = np.unique(keys, axis=0, return_inverse=True)
        inv = np.asarray(inv).reshape(-1)
        for q, (rl, tn, sk, fk) in enumerate(uniq):
            sel = oi[inv == q]
            if rl == 1:      # edge breaks: one row per patch (voxels within 4 cells of each other)
                coarse, cinv = np.unique(gi[sel] // 4, axis=0, return_inverse=True)
                lab = _label(coarse)[np.asarray(cinv).reshape(-1)]
            else:            # hole rules: one row per hole
                lab = np.zeros(len(sel), np.int64)
            for c in range(int(lab.max()) + 1):
                cs = sel[lab == c]
                w = cs[int(np.argmax(gd[cs]))]
                ln = lines_for(flat_all[cs])[:3]
                w_rows.append({"rule": intended.RULES[int(rl)], "tool": int(tn), "setup": job.setups[int(sk)].name,
                               "file": ln[0]["file"] if ln else "", "line": ln[0]["line"] if ln else 0,
                               "lines": [int(x["line"]) for x in ln],
                               "max": round(float(gd[cs].max() + res / 2), 5), "voxels": int(len(cs)),
                               "worst_xyz": [round(float(v), 4) for v in gc[w]],
                               "allowed": intent.describe(int(rl), int(fk), int(tn)),
                               "hole": intent.feature_hole(int(rl), int(fk))})
        w_rows.sort(key=lambda r: -r["max"])
        for code, name in intended.RULES.items():
            m = oi[rule[oi] == code]
            if len(m):
                by_rule[name] = {"voxels": int(len(m)), "max_depth": round(float(gd[m].max() + res / 2), 5),
                                 "regions": sum(1 for r in w_rows if r["rule"] == name),
                                 "lines": lines_for(flat_all[m])}
    eb = ok & (rule == 1)
    e_idx, e_val, e_flat = gi[eb], gd[eb] + res / 2, flat_all[eb]
    e_regions, _ = _regions(e_idx, e_val, grid, top=5, extra=region_lines(e_flat))
    eb_res = {"voxels": int(eb.sum()), "max_depth": round(float(e_val.max(initial=0.0)), 5),
              "regions": e_regions, "lines": lines_for(e_flat)}
    w_idx, w_val = gi[ok], gd[ok] + res / 2
    intended_res = {"voxels": int(ok.sum()), "max_depth": round(float(w_val.max(initial=0.0)), 5),
                    "by_rule": by_rule, "regions": w_rows[:200], "regions_total": len(w_rows),
                    "limits": intent.limits(), "declared_walls": walls}

    # ---- leftover
    # declared scrap (job.json "scrap", checks.scrap): free pieces of a declared frame are not measured at all
    from . import scrap as _scrap
    sj = _scrap.Judge(job, grid, Pb, Vb, tris) if getattr(job, "scrap", None) else None
    li = np.argwhere(Vb & ~Pb) if sj is None or sj.free is None else np.argwhere(Vb & ~Pb & ~sj.free)
    lc = grid.centers(li)
    ld = dist_mesh(lc)
    deep = ld >= cap - 1e-12
    if deep.any():
        ld[deep] = np.maximum(cap, _edt_to(Pb, li[deep], res, margin) - res / 2)
    if sj is not None:          # scrap held by declared tabs / a skin, offcut boxes: not leftover
        s_keep = sj.keep(li, ld, tol["leftover"])
        li, ld = li[s_keep], ld[s_keep]
    lreal = ld > tol["leftover"]
    # a one-sided limit on one face (job.json "left_on_face", checks.notcut): stock standing on that face inside
    # the declared slab is leftover only beyond the face's own declared limit
    lo_rep = None
    if getattr(job, "left_on_face", None):
        from . import notcut as _notcut
        lo_rep, lo_tol = _notcut.left_on(job, grid, Pb, li, ld, tol["leftover"])
        lreal = ld > lo_tol
    # tools the checks do not sweep (checks.forms): with a declared verified_by, leftover inside the envelope of
    # their own cutting moves is theirs and is not judged; gouge above is untouched
    from . import forms as _forms
    ns_rows, ns_waive = _forms.judge(job, grid, records, li, lreal)
    lreal = lreal & ~ns_waive
    # a modelled cut declared as deliberately not made (job.json "not_cut", checks.notcut): a leftover region that
    # lies wholly inside a declared box is not judged; a gouge there is, and so is leftover that reaches out of it
    nc_rep = None
    if getattr(job, "not_cut", None):
        from . import notcut as _notcut
        nc_rep, nc_waive = _notcut.judge(job, grid, tris, li, lreal, part_vol)
        lreal = lreal & ~nc_waive
    l_idx, l_val = li[lreal], ld[lreal] + res / 2
    # local thickness of the leftover itself (skin / web): 2 x inscribed radius, per reported region
    l_regions, l_lid = _regions(l_idx, l_val, grid, top=10,
                            extra=lambda sel: {"local_thickness": round(_local_thickness(l_idx[sel], res), 5)})
    lvol = float(lreal.sum()) * res ** 3
    left_res = {"voxels": int(lreal.sum()), "max_thickness": round(float(l_val.max(initial=0.0)), 5),
                "max_local_thickness": max([r["local_thickness"] for r in l_regions], default=0.0),
                "volume": round(lvol, 6), "volume_pct": round(100 * lvol / max(part_vol, 1e-12), 4),
                "regions": l_regions, "ignored_below_tol": int((~lreal).sum())}
    if nc_rep is not None:      # run_voxel moves it to report["not_cut"]
        left_res["not_cut"] = nc_rep
    if lo_rep is not None:      # run_voxel moves it to report["left_on_face"]
        left_res["left_on_face"] = lo_rep
    if sj is not None:          # what was declared and what it covered; run_voxel moves it to report["scrap"]
        left_res["scrap"] = sj.finish(l_idx, l_val, l_lid, left_res, tol["leftover"], cfg)
    else:                       # a failing leftover that is a free piece: say it can be declared
        _scrap.free_hint(grid, Pb, Vb, left_res, cfg, job.units)
    missing = int((Pb & ~Sb).sum())
    return {"gouge": gouge_res, "edge_break": eb_res, "intended": intended_res, "leftover": left_res,
            "not_simulated": ns_rows, "part_voxels": part_vox, "part_volume": round(part_vol, 5),
            "part_outside_stock_voxels": missing, "mesh_edges": estats,
            "distance_cap": round(cap, 5), "timing_s": {"fields": round(t_fields, 3),
                                                        "total": round(time.perf_counter() - t0, 3)},
            "_arrays": {"gouge": (g_idx, g_val), "edge_break": (w_idx, w_val), "leftover": (l_idx, l_val)}}


def run_voxel(job_dir, out_dir=None, *, res=None, png=False, overrides=None, write=True, start_stock=None) -> dict:
    """start_stock: {setup index: npz path}: write the stock at the start of those setups (write_start_stock),
    for the Z-map of a tilted setup and of the setups after it (checks.run)."""
    t0 = time.perf_counter()
    job = load_job(job_dir)
    from . import intended
    intended.prepare_job(job)
    cfg = voxel_config(job, overrides)
    res = float(res or cfg["resolution"])
    tris = stock_sim.part_triangles(job)
    lo, hi = job.stock_min.copy(), job.stock_max.copy()
    if tris is not None:
        lo = np.minimum(lo, tris.reshape(-1, 3).min(axis=0))
        hi = np.maximum(hi, tris.reshape(-1, 3).max(axis=0))
    grid = VGrid(lo, hi, res, int(cfg["pad_voxels"]))
    S = grid.box_mask(job.stock_min, job.stock_max)
    for lo_a, hi_a in getattr(job, "stock_air", None) or []:      # stock.air: no material there (soft-jaw opening)
        S &= 1 - grid.box_mask(lo_a, hi_a)
    t1 = time.perf_counter()
    P, nbad = voxelize_part(tris, grid) if tris is not None else (None, 0)
    t_vox = time.perf_counter() - t1
    V = S.copy()
    cap = int(cfg["buffer_capacity"])
    buf_idx = np.zeros(cap, np.int64)
    buf_seg = np.zeros(cap, np.int64)
    setups, records = [], []
    for k, s in enumerate(job.setups):
        V, r, rec = simulate_setup(job, s, V, P, grid, cfg, buf_idx, buf_seg,
                                   start_out=(start_stock or {}).get(k),
                                   start_sha=nc_sha_before(job, k) if (start_stock or {}).get(k) else "",
                                   start_job_sha=start_stock_sha(job_dir, k) if (start_stock or {}).get(k) else "")
        setups.append(r)
        records.append(rec)
    u = job.units
    report = {"job": str(Path(job_dir).resolve()), "units": u, "status": "pass", "resolution": res,
              "grid": {"origin": [round(float(v), 6) for v in grid.o], "shape": list(grid.shape),
                       "voxels": int(np.prod(grid.shape)),
                       "memory_mb_per_grid": round(float(np.prod(grid.shape)) / 2 ** 20, 1)},
              "stock_volume": round(float(S.sum()) * res ** 3, 5), "setups": setups,
              "config": {k: v for k, v in cfg.items()},
              "timing_s": {"voxelize_part": round(t_vox, 3)}}
    if nbad:
        report["voxelize_warning"] = f"{nbad} ray columns had an unbalanced winding (mesh not watertight?)"
    fails, warns = [], []
    for nt in job.notes:
        if nt["severity"] == "error":
            fails.append(nt["message"])
        else:
            warns.append(("note: " if nt["severity"] == "info" else "") + nt["message"])
    for r in setups:
        tag = r["setup"]
        if r["missing_tools"]:
            fails.append(f"{tag}: tools missing from the tool list: {r['missing_tools']}")
        if r["tools_not_simulated"]:
            desc = ", ".join(f"{t} ({job.tools[int(t[1:])].name or job.tools[int(t[1:])].type})"
                             for t in r["tools_not_simulated"])
            warns.append(f"{tag}: undercut tools NOT simulated: {desc}: what they cut stays in the stock (leftover "
                         f"there is theirs) and neck, shank and gouge are not checked. Simulated forms: keyseat / "
                         f"Woodruff / T-slot / slitting saw (tool type slot mill), dovetail and back-chamfer "
                         f"cutters with a flank angle (taper_angle, or '60deg' in the name), double-angle cutters "
                         f"with taper_angle (half the V angle), lollipops whose flute_length reaches the ball "
                         f"centre. See the 'verified by' line of each tool")
        nc = r["neck_clearance"]
        if nc["count"]:
            w = nc["worst"][0]
            lo = max(w["max"] - res, 0.0)
            warns.append(f"{tag} neck_clearance: {nc['count']} line(s): the {w.get('part', 'neck')} of T{w['tool']} "
                         f"runs within {lo:.3f} to {w['max']:.3f} {u} of a wall beside it (limit "
                         f"{float(job.tol.get('neck_clearance', 0.0)):g}, voxel {res:g}; 0 = rubbing) at "
                         f"{w['file']}:{w['line']} `{w['text']}`. Use a cutter with a smaller neck or open the "
                         f"slot above the head")
        if r["tools_without_holder"]:
            warns.append(f"{tag}: no holder data, holder collisions not checked: {r['tools_without_holder']}")
        for key in FAIL_KEYS:
            x = r[key]
            if x["count"]:
                w = x["worst"][0]
                fails.append(f"{tag} {key}: {x['count']} line(s); worst {w['max']:.4f} {u} at {w['file']}:"
                             f"{w['line']} T{w['tool']}" + (f" ({w['part']})" if w.get("part") else "")
                             + f" `{w['text']}`")
        if not r["frame"].startswith("exact"):
            warns.append(f"{tag}: {r['frame']}: removal mapped back with an exact point test, but detections "
                         f"(rapids, holder, flutes) are on a resampled grid (+-1 voxel)")
        # a chamfer pass that removed no voxel is NOT a verified cut: an edge break thinner than the voxel on an
        # edge that does not run along the grid (a tilted setup) falls between the voxel centres. Said, not silent.
        from . import intended
        unseen = [t for t, v in (r.get("per_tool") or {}).items()
                  if v["removed_volume"] == 0 and v["feed_length"] > 0 and int(t[1:]) in job.tools
                  and job.tools[int(t[1:])].kind in intended.CHAMFER_KINDS and job.tools[int(t[1:])].sim_mode == "normal"]
        r["chamfer_not_seen"] = unseen
        for t in unseen:
            v = r["per_tool"][t]
            warns.append(f"{tag}: chamfer pass of {t} NOT SEEN: {v['feed_length']:g} {u} of feed removed no voxel "
                         f"(voxel {res:g}). Its cut is smaller than the voxel (an edge break under about "
                         f"{1.5 * res:g} leg on an edge that does not run along the grid) or it cuts air: this check "
                         f"neither accepts it nor finds a gouge by it. Check the leg by its numbers (tool radius at "
                         f"the edge height less the distance of the tool centre from the edge), or run "
                         f"`python -m checks.voxel_sim JOB --res {res / 2.5:g}`")
    if tris is not None:
        fin = compare_final(job, grid, S, P, V, tris, cfg, records)
        arrays = fin.pop("_arrays")
        # attribute gouge / edge-break lines to setups
        for r in setups:
            r["gouge_lines"] = [x for x in fin["gouge"]["lines"] if x["setup"] == r["setup"]]
            r["edge_break_lines"] = [x for x in fin["edge_break"]["lines"] if x["setup"] == r["setup"]]
        g, lf = fin["gouge"], fin["leftover"]
        if g["voxels"] >= int(cfg["gouge_min_voxels"]):
            rg = g["regions"][0] if g["regions"] else {}
            lines = ", ".join(f"{x['setup']} {x['file']}:{x['line']}" for x in g["lines"][:3])
            fails.append(f"gouge: max {g['max_depth']:.4f} {u} (+-{res / 2:g}), {g['voxels']} voxels "
                         f"({g['volume_pct']}% of part volume), worst at part XYZ {rg.get('worst_xyz')}; lines {lines}"
                         + (f". Not waived: {rg['not_waived']}" if rg.get("not_waived") else ""))
        for w in fin["intended"].get("declared_walls") or []:      # negative radial stock, measured off the grid
            if w.get("fail"):
                fails.append(w["fail"])
            if w.get("note"):
                warns.append(w["note"])
        lim = fin["intended"]["limits"]
        what = {"edge_break": f"chamfer-tool edge breaks on modelled sharp edges (leg <= {lim['edge_break']:g} {u})",
                "hole_chamfer": f"spot / chamfer tool at modelled hole mouths (<= {lim['hole_chamfer']:g} {u} beyond "
                                f"the hole or thread major radius"
                                + ("; own limits: " + ", ".join(f"{k} {v:g}" for k, v in lim["hole_chamfer_by"].items())
                                   if lim.get("hole_chamfer_by") else "") + ")",
                "drill_point": f"drill point below modelled hole floors (cone + {lim['drill_point_margin']:g} {u})",
                "negative_stock": "cut past the model by an operation that declares negative stock to leave "
                                  "(operations.json), inside what it declares: the drawing tolerance must cover it. "
                                  f"The depth given is a voxel's (+-{res / 2:g}), not the cut's: a wall is measured "
                                  "on the tool's own edge, see its line under 'intended, not in the model'",
                "past_model": "a cut past the model inside a box declared in job.json past_model, no deeper than "
                              "declared: a toleranced drawing callout allows it",
                "mark": "a mark declared in job.json marks, cut by its own operation no deeper than declared: the "
                        "model does not carry it, the inspector reads it against the drawing note",
                "tap_drill_depth": "tap drill below the modelled floor of a hole a tap of this job cuts (full "
                                   "diameter to the tap tip + 2 pitches as far as the metal under the hole "
                                   "allows, then the point cone; breakout and thin floors still fail)"}
        for name, x in fin["intended"]["by_rule"].items():
            lines = ", ".join(f"{y['setup']} {y['file']}:{y['line']} T{y['tool']}" for y in x["lines"][:3])
            warns.append(f"{name}: {x['voxels']} voxels intended but not in the model, max {x['max_depth']:.4f} "
                         f"deep, {x['regions']} region(s): {what[name]}; lines {lines}")
        for nt in lim["notes"]:
            warns.append(f"intended: {nt}")
        big = [x for x in lf["regions"] if x["max"] > cfg["leftover_max"]
               and x["voxels"] >= int(cfg["leftover_min_region_voxels"])]
        if lf["voxels"]:
            rg = lf["regions"][0] if lf["regions"] else {}
            msg = (f"leftover: max {lf['max_thickness']:.4f} {u} thick (+-{res / 2:g}), {lf['volume_pct']}% of "
                   f"part volume, {len(big)} region(s) over {cfg['leftover_max']:g}; worst at part XYZ "
                   f"{rg.get('worst_xyz')}")
            if big or lf["volume_pct"] > cfg["leftover_volume_pct_max"]:
                # declared scrap that is still joined to the part, or a free piece nobody declared (checks.scrap)
                msg += lf.get("scrap_note") or lf.get("free_hint") or ""
            (fails if (big or lf["volume_pct"] > cfg["leftover_volume_pct_max"]) else warns).append(msg)
        sc = lf.pop("scrap", None)
        if sc is not None:               # job.json "scrap": what was declared and what it covered
            report["scrap"] = sc
            fails.extend(sc["failures"])
            warns.append(sc["summary"])
        ncr = lf.pop("not_cut", None)
        if ncr is not None:              # job.json "not_cut": what was declared and what it covered
            report["not_cut"] = ncr
            fails.extend(ncr["failures"])
            warns.append(ncr["summary"])
        lor = lf.pop("left_on_face", None)
        if lor is not None:              # job.json "left_on_face": the face's own limit and what it covered
            report["left_on_face"] = lor
            fails.extend(lor["failures"])
            warns.extend(lor["warnings"])
        if fin["part_outside_stock_voxels"]:
            warns.append(f"{fin['part_outside_stock_voxels']} part voxels lie outside the stock box")
        report["final"] = fin
    else:
        arrays = None
        warns.append("no part model: gouge/leftover not compared")
        if getattr(job, "scrap", None):
            from . import scrap as _scrap
            report["scrap"] = _scrap.not_judged(job, "no part model, so there is no final comparison")
        if getattr(job, "not_cut", None):
            from . import notcut as _notcut
            report["not_cut"] = _notcut.not_judged(job, "no part model, so there is no final comparison")
        if getattr(job, "left_on_face", None):
            report["left_on_face"] = {"status": "not_judged", "failures": [], "lines": [], "sheet": [], "faces": [],
                                      "units": job.units, "warnings": [
                                          "job.json left_on_face is declared but was NOT judged: no part model"]}
    from . import forms as _forms       # tools that are not swept: one 'verified by' line each (a warning)
    report["not_simulated"] = _forms.finish(job, records, report.get("final"), warns, fails)
    report["failures"], report["warnings"] = fails, warns
    report["status"] = "fail" if fails else "pass"
    report["runtime_s"] = round(time.perf_counter() - t0, 2)
    if write:
        out = Path(out_dir) if out_dir else Path(job_dir) / "check_out"
        out.mkdir(parents=True, exist_ok=True)
        if arrays is not None:
            np.savez_compressed(out / "voxel_final.npz", res=res, origin=grid.o,
                                **{f"{k}_xyz": grid.centers(v[0]).astype(np.float32) for k, v in arrays.items()},
                                **{f"{k}_value": v[1].astype(np.float32) for k, v in arrays.items()})
            if png:
                _png(out / "voxel_final.png", grid, P, V, S, arrays, u, report)
                report["png"] = str(out / "voxel_final.png")
        (out / "voxel_report.json").write_text(json.dumps(report, indent=2, default=_json_default))
        (out / "voxel_report.md").write_text(markdown(report))
    return report


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def markdown(rep: dict) -> str:
    u = rep["units"]
    L = [f"# Voxel check: {rep['status'].upper()}", "",
         f"Job `{rep['job']}` ({u}), {rep['resolution']:g} {u} voxels, grid {rep['grid']['shape']} "
         f"({rep['grid']['voxels'] / 1e6:.1f} M), {rep['runtime_s']} s", ""]
    for s in rep["setups"]:
        L.append(f"## {s['setup']} ({s['wcs']}): {s['frame']}")
        L.append(f"- {', '.join(s['nc_files'])}: {s['moves']} moves, {s['segments']} segments, removed "
                 f"{s['removed_volume']} {u}^3, sweep {s['timing_s']['sweep']} s")
        L.append(f"- rapids into stock {s['rapid_through_stock']['count']}, holder/shank hits "
                 f"{s['holder_collision']['count']}, beyond flute {s['beyond_flute_length']['count']}, "
                 f"thread tool in solid {s['thread_tool_in_solid']['count']}")
        if s.get("boring_bar_in_solid", {}).get("count"):
            L.append(f"- boring bar body in solid {s['boring_bar_in_solid']['count']}")
        for key in FAIL_KEYS:
            for w in s.get(key, {}).get("worst", [])[:3]:
                L.append(f"  - {key}: {w['max']:.4f} at {w['file']}:{w['line']} T{w['tool']}"
                         + (f" ({w['part']})" if w.get("part") else "") + f" `{w['text']}`")
        for w in s.get("gouge_lines", [])[:3]:
            L.append(f"  - gouge: {w['voxels']} voxels from {w['file']}:{w['line']} T{w['tool']} `{w['text']}`")
        L.append("")
    fin = rep.get("final")
    if fin:
        g, lf = fin["gouge"], fin["leftover"]
        L.append("## Final part vs. stock (part frame, all setups)")
        L.append(f"- gouge: {g['voxels']} voxels, max depth {g['max_depth']} {u}, {g['volume_pct']}% of part volume")
        for r in g["regions"][:5]:
            L.append(f"  - {r['voxels']} vox, max {r['max']} at {r['worst_xyz']}; "
                     + ", ".join(f"{x['setup']} {x['file']}:{x['line']}" for x in r.get("lines", [])[:3])
                     + (f". Not waived: {r['not_waived']}" if r.get("not_waived") else ""))
        L += intended_markdown(fin.get("intended"), u, "voxels")
        L.append(f"- leftover: {lf['voxels']} voxels, max {lf['max_thickness']} {u} from the part surface, "
                 f"local thickness up to {lf['max_local_thickness']} {u}, {lf['volume_pct']}% of part volume")
        for r in lf["regions"][:6]:
            L.append(f"  - {r['voxels']} vox ({r['volume']} {u}^3), max {r['max']} from part (local "
                     f"{r['local_thickness']}) at {r['worst_xyz']}, bbox {r['bbox_min']}..{r['bbox_max']}")
        L.append("")
    if rep.get("scrap"):
        from . import scrap as _scrap
        L += _scrap.markdown_lines(rep["scrap"])
    if rep.get("not_cut"):
        from . import notcut as _notcut
        L += _notcut.markdown_lines(rep["not_cut"])
    if rep.get("left_on_face"):
        from . import notcut as _notcut
        L += _notcut.left_markdown(rep["left_on_face"])
    if rep["failures"]:
        L += ["## Failures"] + [f"- {x}" for x in rep["failures"]] + [""]
    if rep["warnings"]:
        L += ["## Warnings"] + [f"- {x}" for x in rep["warnings"]] + [""]
    return "\n".join(L)


def _png(path, grid, P, V, S, arrays, units, rep):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    res = grid.res
    ext_axes = [(grid.o[a], grid.o[a] + grid.n[a] * res) for a in range(3)]
    views = [("top (XY)", 2, (0, 1)), ("front (XZ)", 1, (0, 2)), ("side (YZ)", 0, (1, 2))]
    fig = plt.figure(figsize=(16, 10), constrained_layout=True)
    gs = fig.add_gridspec(2, 3)
    g_idx, g_val = arrays["gouge"]
    l_idx, l_val = arrays["leftover"]
    e_idx, _ = arrays["edge_break"]
    for c, (title, axis, (h, v)) in enumerate(views):
        ax = fig.add_subplot(gs[0, c])
        sil = P.any(axis=axis).T.astype(float)
        extent = [*ext_axes[h], *ext_axes[v]]
        ax.imshow(np.where(sil > 0, 0.25, np.nan), origin="lower", extent=extent, cmap="Greys", vmin=0, vmax=1)
        for idx, val, cmap in ((l_idx, l_val, "Blues"), (g_idx, g_val, "Reds")):
            if len(idx):
                img = np.full((grid.n[h], grid.n[v]), np.nan)
                np.fmax.at(img, (idx[:, h], idx[:, v]), val)
                ax.imshow(img.T, origin="lower", extent=extent, cmap=cmap, vmin=0,
                          vmax=max(float(np.nanmax(img)), 1e-9), alpha=0.9)
        if len(e_idx):
            cc = grid.centers(e_idx)
            ax.scatter(cc[:, h], cc[:, v], s=1, c="orange", alpha=0.5)
        ax.set_title(f"{title}: leftover (blue), gouge (red), intended / not in model (orange)", fontsize=9)
        ax.set_xlabel("XYZ"[h] + f" ({units})")
        ax.set_ylabel("XYZ"[v] + f" ({units})")
        ax.set_aspect("equal")
    ax3 = fig.add_subplot(gs[1, :], projection="3d")
    rng = np.random.default_rng(0)
    for idx, val, color, label in ((l_idx, l_val, "tab:blue", "leftover"), (g_idx, g_val, "tab:red", "gouge"),
                                   (e_idx, None, "orange", "intended, not in model")):
        if len(idx):
            take = idx if len(idx) <= 40000 else idx[rng.choice(len(idx), 40000, replace=False)]
            cc = grid.centers(take)
            ax3.scatter(cc[:, 0], cc[:, 1], cc[:, 2], s=1, c=color, label=f"{label} ({len(idx)} vox)")
    # part outline: surface voxels, subsampled
    surf = P.astype(bool) & ~ndimage.binary_erosion(P.astype(bool))
    si = np.argwhere(surf)
    if len(si):
        si = si[rng.choice(len(si), min(len(si), 30000), replace=False)]
        cc = grid.centers(si)
        ax3.scatter(cc[:, 0], cc[:, 1], cc[:, 2], s=0.3, c="0.7", alpha=0.15)
    lo = grid.o
    hi = grid.o + grid.n * res
    span = (hi - lo).max()
    mid = (hi + lo) / 2
    ax3.set_xlim(mid[0] - span / 2, mid[0] + span / 2)
    ax3.set_ylim(mid[1] - span / 2, mid[1] + span / 2)
    ax3.set_zlim(mid[2] - span / 2, mid[2] + span / 2)
    ax3.view_init(elev=28, azim=-55)
    ax3.legend(loc="upper left", fontsize=8)
    ax3.set_title(f"isometric, part frame ({rep['status'].upper()})", fontsize=10)
    fig.savefig(path, dpi=100)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m checks.voxel_sim")
    ap.add_argument("job")
    ap.add_argument("--res", type=float, help="voxel size in job units (default 0.01 in)")
    ap.add_argument("--png", action="store_true", help="write voxel_final.png")
    ap.add_argument("--out", help="output folder (default JOB/check_out)")
    a = ap.parse_args(argv)
    rep = run_voxel(a.job, a.out, res=a.res, png=a.png)
    out = Path(a.out) if a.out else Path(a.job) / "check_out"
    print((out / "voxel_report.md").read_text())
    return 0 if rep["status"] == "pass" else 1


if __name__ == "__main__":
    sys.exit(main())
