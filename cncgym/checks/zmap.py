"""Height-field (Z-map) kernels: tool sweep material removal and top-down mesh rasterization.

Grid convention: H[iy, ix] is the height at cell centre (x0 + (ix + .5) * res, y0 + (iy + .5) * res).
Air is -1e30. Kernels are compiled with numba when available (pure-Python fallback is ~100x slower).
"""
from __future__ import annotations

import math

import numpy as np

try:
    from numba import njit
except ImportError:  # pragma: no cover
    def njit(*a, **k):
        if a and callable(a[0]):
            return a[0]
        return lambda f: f

AIR = -1e30


@njit(cache=True, fastmath=False)
def _h(kind, R, a, b, d):
    """Height of the tool's cutting surface above its tip at radial distance d (d <= R).
    kind 0 flat, 1 ball, 2 bull (a = corner radius), 5 corner-rounding (a = the radius, b = tip flat radius),
    anything else a cone (3; a = cot(half angle), b = tip flat radius)."""
    if kind == 0:
        return 0.0
    if kind == 1:
        q = R * R - d * d
        return R - math.sqrt(q if q > 0 else 0.0)
    if kind == 2:
        c = R - a
        if d <= c:
            return 0.0
        e = d - c
        q = a * a - e * e
        return a - math.sqrt(q if q > 0 else 0.0)
    if kind == 5:
        # corner-rounding cutter: flat tip (pilot) of radius b = R - a, then a concave quarter arc of radius a
        # (centre at radius R, tip height) up to the body, radius R: it leaves a convex round of radius a on the
        # part edge. job.Tool gives b = diameter / 2 and R = b + a
        if d <= b:
            return 0.0
        e = R - d
        q = a * a - e * e
        return math.sqrt(q if q > 0 else 0.0)
    # cone: a = cot(half angle), b = tip flat radius
    if d <= b:
        return 0.0
    return (d - b) * a


@njit(cache=True)
def _zmin_sampled(kind, R, a, b, az, dz, tl, L, dp2, ta, tb):
    """Lowest az + dz * t + h(d(t)) over t in [ta, tb] for a profile whose f(t) is not convex (kind 5, the
    corner-rounding arc: concave in d, vertical tangent at the tip flat). d(t)^2 = dp2 + ((t - tl) * L)^2.
    Exact at the ends and where d(t) = b (the edge of the tip flat, where the arc starts); between them 32
    samples and a golden-section refinement around the lowest one."""
    best = 1e300
    tbest = ta
    n = 32
    for i in range(n + 1):
        t = ta + (tb - ta) * i / n
        e = (t - tl) * L
        f = az + dz * t + _h(kind, R, a, b, min(math.sqrt(dp2 + e * e), R))
        if f < best:
            best = f
            tbest = t
    if b * b > dp2 and L > 0:
        w = math.sqrt(b * b - dp2) / L
        for sg in (-1.0, 1.0):
            t = min(max(tl + sg * w, ta), tb)
            e = (t - tl) * L
            f = az + dz * t + _h(kind, R, a, b, min(math.sqrt(dp2 + e * e), R))
            if f < best:
                best = f
                tbest = t
    step = (tb - ta) / n
    lo, hi = max(tbest - step, ta), min(tbest + step, tb)
    g = 0.3819660112501051
    for _ in range(24):
        m1 = lo + g * (hi - lo)
        m2 = hi - g * (hi - lo)
        e1 = (m1 - tl) * L
        e2 = (m2 - tl) * L
        f1 = az + dz * m1 + _h(kind, R, a, b, min(math.sqrt(dp2 + e1 * e1), R))
        f2 = az + dz * m2 + _h(kind, R, a, b, min(math.sqrt(dp2 + e2 * e2), R))
        if f1 < f2:
            hi = m2
            if f1 < best:
                best = f1
        else:
            lo = m1
            if f2 < best:
                best = f2
    return best


@njit(cache=True)
def sweep_range(H, last, F, H2, x0, y0, res, segs, seg_tool, seg_rapid,
                t_kind, t_R, t_a, t_b, t_flute, cyl_off, cyl_r, zmax, holder_tol, ztol,
                out_depth, out_vol, out_holder, out_holder_k, out_flute, s0, s1):
    """sweep_range_body with every tool's body as wide as its cutting radius (the plain cylinder model)."""
    sweep_range_body(H, last, F, H2, x0, y0, res, segs, seg_tool, seg_rapid, t_kind, t_R, t_a, t_b, t_flute, t_R,
                     cyl_off, cyl_r, zmax, holder_tol, ztol, out_depth, out_vol, out_holder, out_holder_k, out_flute,
                     s0, s1)


@njit(cache=True)
def sweep_range_body(H, last, F, H2, x0, y0, res, segs, seg_tool, seg_rapid,
                     t_kind, t_R, t_a, t_b, t_flute, t_body_r, cyl_off, cyl_r, zmax, holder_tol, ztol,
                     out_depth, out_vol, out_holder, out_holder_k, out_flute, s0, s1):
    """Sweep segments s0 .. s1 - 1 in order through the height field.

    t_body_r: radius of the tool body straight above the flutes (a relieved neck or a shank smaller than the
    cutter; the cutting radius when there is none). `out_flute` (cut deeper than the flutes) counts only the
    cells within it: outside it the flutes are the only thing that passes, and the body clears what they cut.

    F / H2: the underside of the material under H and the top of the next material below it (a wall with a
    cavity behind it, cut by a setup along another axis); AIR = none. A tool that goes below F has cut only
    down to F: under it is air down to H2, which becomes the cell's height (and is cut from there on), and the
    cell's F and H2 are cleared (the material under H2 is taken as solid). With F all AIR this is the plain
    height field.

    segs: (N, 6) x0 y0 z0 x1 y1 z1 of the tool tip. seg_tool: index into the t_* arrays (-1 = skip).
    cyl_off / cyl_r: (tools, K) shank/holder cylinders (offset above the tip, radius; radius 0 = unused).
    Per segment outputs: max depth removed, removed volume, max shank/holder intrusion and which cylinder,
    max depth beyond flutes.
    `last` records the index of the last segment that lowered each cell.
    """
    ny, nx = H.shape
    cell_area = res * res
    for s in range(s0, s1):
        ti = seg_tool[s]
        if ti < 0:
            continue
        ax, ay, az, bx, by, bz = segs[s, 0], segs[s, 1], segs[s, 2], segs[s, 3], segs[s, 4], segs[s, 5]
        kind, R, a, b = t_kind[ti], t_R[ti], t_a[ti], t_b[ti]
        body_r = t_body_r[ti]
        dx, dy, dz = bx - ax, by - ay, bz - az
        L2 = dx * dx + dy * dy
        L = math.sqrt(L2)
        zmin_seg = min(az, bz)
        # ---- material removal
        if zmin_seg < zmax and R > 0:
            i0 = max(int(math.floor((min(ax, bx) - R - x0) / res)), 0)
            i1 = min(int(math.ceil((max(ax, bx) + R - x0) / res)), nx - 1)
            j0 = max(int(math.floor((min(ay, by) - R - y0) / res)), 0)
            j1 = min(int(math.ceil((max(ay, by) + R - y0) / res)), ny - 1)
            maxd = 0.0
            maxd_body = 0.0
            vol = 0.0
            for j in range(j0, j1 + 1):
                py = y0 + (j + 0.5) * res
                for i in range(i0, i1 + 1):
                    px = x0 + (i + 0.5) * res
                    old = H[j, i]
                    if old <= AIR * 0.5:
                        continue
                    if L2 < 1e-18:
                        d = math.sqrt((px - ax) ** 2 + (py - ay) ** 2)
                        if d > R:
                            continue
                        dmin = d
                        zb = zmin_seg + _h(kind, R, a, b, d)
                    else:
                        tl = ((px - ax) * dx + (py - ay) * dy) / L2
                        tc = min(max(tl, 0.0), 1.0)
                        ex, ey = ax + tc * dx - px, ay + tc * dy - py
                        dmin = math.sqrt(ex * ex + ey * ey)
                        if dmin > R:
                            continue
                        # lower bound: lowest tip height with the closest approach
                        if zmin_seg + _h(kind, R, a, b, dmin) >= old:
                            continue
                        if abs(dz) < 1e-12:
                            zb = az + _h(kind, R, a, b, dmin)
                        else:
                            qx, qy = ax + tl * dx - px, ay + tl * dy - py
                            dp2 = qx * qx + qy * qy
                            hw = math.sqrt(max(R * R - dp2, 0.0)) / L
                            ta = max(tl - hw, 0.0)
                            tb = min(tl + hw, 1.0)
                            if kind == 0:
                                zb = min(az + dz * ta, az + dz * tb)
                            elif kind == 5:
                                zb = _zmin_sampled(kind, R, a, b, az, dz, tl, L, dp2, ta, tb)
                            else:
                                # f(t) = z(t) + h(d(t)) is convex on [ta, tb]: golden-section search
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
                                za = az + dz * ta + _h(kind, R, a, b, min(math.sqrt(dp2 + ea * ea), R))
                                zc = az + dz * tb + _h(kind, R, a, b, min(math.sqrt(dp2 + eb * eb), R))
                                zb = min(zb, za, zc)
                    if zb < old:
                        fl = F[j, i]
                        # flutes: how far the top of the stock in this column stands above the tool tip, whatever is
                        # under the stock (a through cut leaves the far face with the tip well below it, and the
                        # body above the flutes is then in the cut all the same). A column with no stock left
                        # (H at or below F) holds nothing to rub on.
                        df = old - zb if old > fl else 0.0
                        if zb < fl:
                            dd = max(old - fl, 0.0)
                            nxt = H2[j, i]
                            if nxt > AIR * 0.5:
                                F[j, i] = AIR
                                H2[j, i] = AIR
                                if zb < nxt:
                                    dd += nxt - zb
                                    H[j, i] = zb
                                else:
                                    H[j, i] = nxt
                            else:
                                H[j, i] = zb
                        else:
                            dd = old - zb
                            H[j, i] = zb
                        if dd > maxd:
                            maxd = dd
                        if df > maxd_body and dmin <= body_r:
                            maxd_body = df
                        vol += dd
                        last[j, i] = s
            out_depth[s] = maxd
            out_vol[s] = vol * cell_area
            if seg_rapid[s] == 0 and maxd_body > t_flute[ti]:
                out_flute[s] = maxd_body - t_flute[ti]
        # ---- shank / holder: stacked cylinders `cyl_off` above the tip
        worst = 0.0
        worst_k = -1
        for k in range(cyl_r.shape[1]):
            Rh = cyl_r[ti, k]
            off = cyl_off[ti, k]
            if Rh <= 0 or zmin_seg + off >= zmax:
                continue
            i0 = max(int(math.floor((min(ax, bx) - Rh - x0) / res)), 0)
            i1 = min(int(math.ceil((max(ax, bx) + Rh - x0) / res)), nx - 1)
            j0 = max(int(math.floor((min(ay, by) - Rh - y0) / res)), 0)
            j1 = min(int(math.ceil((max(ay, by) + Rh - y0) / res)), ny - 1)
            for j in range(j0, j1 + 1):
                py = y0 + (j + 0.5) * res
                for i in range(i0, i1 + 1):
                    hz = H[j, i]
                    if hz <= AIR * 0.5 or hz <= zmin_seg + off + holder_tol:
                        continue
                    px = x0 + (i + 0.5) * res
                    if L2 < 1e-18:
                        tc = 0.0
                    else:
                        tc = min(max(((px - ax) * dx + (py - ay) * dy) / L2, 0.0), 1.0)
                    qx, qy = ax + tc * dx - px, ay + tc * dy - py
                    if qx * qx + qy * qy > Rh * Rh:
                        continue
                    zh = az + dz * tc + off
                    if hz > zh + holder_tol and hz - zh > worst:
                        worst = hz - zh
                        worst_k = k
        out_holder[s] = worst
        out_holder_k[s] = worst_k


@njit(cache=True)
def sweep(H, last, x0, y0, res, segs, seg_tool, seg_rapid,
          t_kind, t_R, t_a, t_b, t_flute, cyl_off, cyl_r, zmax, holder_tol, ztol,
          out_depth, out_vol, out_holder, out_holder_k, out_flute):
    """Sweep every segment in order through the height field (sweep_range over all of them, plain field)."""
    F = np.full(H.shape, AIR)
    sweep_range(H, last, F, F.copy(), x0, y0, res, segs, seg_tool, seg_rapid, t_kind, t_R, t_a, t_b, t_flute, cyl_off, cyl_r,
                zmax, holder_tol, ztol, out_depth, out_vol, out_holder, out_holder_k, out_flute, 0, segs.shape[0])


@njit(cache=True)
def rapid_clear(H, H0, quant, qadd, F, x0, y0, res, ax, ay, az, bx, by, bz, kind, R, a, b):
    """Smallest height of the tool's cutting surface above the stock along one move (negative = into it), over
    the cells within the tool radius of the path; 1e30 when there is no stock under it. A cell that is `quant`
    (its height is only known to a cell, taken at the low end) and still at its start height H0 counts qadd
    higher. A move that changes Z is taken at its lowest Z all along (never reads a clearance too large).
    F: the underside of the material under H (sweep_range_body; AIR = solid below). A cell whose H is at or
    below its F was cut through with nothing under it (a bore through a wall into an open channel, a hole
    through the blank): there is no stock in it, so it does not count."""
    ny, nx = H.shape
    dx, dy = bx - ax, by - ay
    L2 = dx * dx + dy * dy
    z = min(az, bz)
    best = 1e30
    i0 = max(int(math.floor((min(ax, bx) - R - x0) / res)), 0)
    i1 = min(int(math.ceil((max(ax, bx) + R - x0) / res)), nx - 1)
    j0 = max(int(math.floor((min(ay, by) - R - y0) / res)), 0)
    j1 = min(int(math.ceil((max(ay, by) + R - y0) / res)), ny - 1)
    for j in range(j0, j1 + 1):
        py = y0 + (j + 0.5) * res
        for i in range(i0, i1 + 1):
            h = H[j, i]
            if h <= AIR * 0.5:
                continue
            f = F[j, i]
            if f > AIR * 0.5 and h <= f + 1e-9:
                continue
            px = x0 + (i + 0.5) * res
            if L2 < 1e-18:
                tc = 0.0
            else:
                tc = min(max(((px - ax) * dx + (py - ay) * dy) / L2, 0.0), 1.0)
            ex, ey = ax + tc * dx - px, ay + tc * dy - py
            d = math.sqrt(ex * ex + ey * ey)
            if d > R:
                continue
            if quant[j, i] and h >= H0[j, i] - 1e-9:
                h += qadd
            c = z + _h(kind, R, a, b, d) - h
            if c < best:
                best = c
    return best


@njit(cache=True)
def rapid_beside(H, F, last, owner, i0, tool, x0, y0, res, ax, ay, az, bx, by, bz, kind, R, a, b, lim, per_depth, top):
    """Sideways room of one rapid beside stock that stands higher than the tool's tip: (margin, gap, depth, x, y)
    of the cell with the least margin, margin = gap - (lim + per_depth * depth); (1e30, ...) when nothing stands
    beside the tool within reach.
      gap: from the tool's surface at the height of the top of that stock to the cell, less half a cell (a cell
        says where the stock is to half a cell);
      depth: how far the tip runs below the top of that stock.
    Only cells OUTSIDE the tool's radius of the path count (those under the tool are rapid_clear's), and only stock
    this tool did not cut itself: a cell last cut in this tool block (`last` >= i0) or by an earlier block of the
    same tool number (`owner`) is left out, and so is a cell whose face toward the tool this tool cut (the cell one
    step toward the tool is lower and was cut by it: the wall of its own pocket), because a tool beside its own
    wall is where its own cut put it.
    A move that changes Z is taken at its lowest Z all along. F as in rapid_clear."""
    ny, nx = H.shape
    dx, dy = bx - ax, by - ay
    L2 = dx * dx + dy * dy
    z = min(az, bz)
    best, bgap, bdep, bxx, byy = 1e30, 0.0, 0.0, 0.0, 0.0
    # the reach covers the room the tallest stock there can be (`top`, the top of the stock the setup starts with:
    # heights only go down) asks for at this tip height
    reach = R + lim + per_depth * max(top - z, 0.0) + res
    i_lo = max(int(math.floor((min(ax, bx) - reach - x0) / res)), 0)
    i_hi = min(int(math.ceil((max(ax, bx) + reach - x0) / res)), nx - 1)
    j_lo = max(int(math.floor((min(ay, by) - reach - y0) / res)), 0)
    j_hi = min(int(math.ceil((max(ay, by) + reach - y0) / res)), ny - 1)
    for j in range(j_lo, j_hi + 1):
        py = y0 + (j + 0.5) * res
        for i in range(i_lo, i_hi + 1):
            h = H[j, i]
            if h <= AIR * 0.5 or h <= z + 1e-9:
                continue
            f = F[j, i]
            if f > AIR * 0.5 and h <= f + 1e-9:
                continue
            if last[j, i] >= i0 or (owner[j, i] == tool and last[j, i] >= 0):
                continue
            px = x0 + (i + 0.5) * res
            if L2 < 1e-18:
                tc = 0.0
            else:
                tc = min(max(((px - ax) * dx + (py - ay) * dy) / L2, 0.0), 1.0)
            ex, ey = ax + tc * dx - px, ay + tc * dy - py
            d = math.sqrt(ex * ex + ey * ey)
            if d <= R:
                continue
            # only the face of the stock that looks at the tool is measured: the cell one step toward the tool is
            # lower. When this tool cut that cell, the face is this tool's own wall
            i2 = int(math.floor((px + ex / d * res - x0) / res))
            j2 = int(math.floor((py + ey / d * res - y0) / res))
            if 0 <= i2 < nx and 0 <= j2 < ny:
                if H[j2, i2] >= h - 1e-9:
                    continue        # stock stands between this cell and the tool: that cell is the nearer one
                if last[j2, i2] >= i0 or (owner[j2, i2] == tool and last[j2, i2] >= 0):
                    continue
            hh = h - z
            # the tool's radius at the height of the top of this stock above the tip (the full radius above the point)
            r = R
            if kind != 0 and _h(kind, R, a, b, R) > hh:
                r = 0.0
                for k in range(64, -1, -1):
                    dd = R * k / 64.0
                    if _h(kind, R, a, b, dd) <= hh + 1e-12:
                        r = min(R, dd + R / 64.0)
                        break
            gap = d - r - 0.5 * res
            m = gap - (lim + per_depth * hh)
            if m < best:
                best, bgap, bdep, bxx, byy = m, gap, hh, px, py
    return best, bgap, bdep, bxx, byy


@njit(cache=True)
def column_scan(U, Lw, pb, pc, jb, jc, s, tz, a0, res, Fb_lo, Fb_hi, Fc_lo, Fc_hi, H, far, quant, H2, gap):
    """Top of the stock per column of a setup along part axis a, when setups along the other two part axes
    (b, c) have cut too. U / Lw: upper and lower end (WCS Z) of what the setups along a itself left in the column
    (U <= AIR/2: nothing). The column is walked down in cells of `res`; a cell is material when its centre is
    inside what the setups along b and c left: Fb_lo[k, jc] <= pb <= Fb_hi[k, jc] and the same for c (k = cell
    index along a, a0 = where cell 0 starts; pb, pc = the column's part coordinates along b and c; jb, jc = its
    cell indices there, -1 = outside the grids). Results: H = top of the first material (U itself when the top
    cell is material, or when the cells above the first material one lie beyond the end of the stock box; else
    the centre of the first material cell: the low end of what is known, quant = True),
    far = the lower end of that run of material (Lw, or the centre of its last cell); H2 = the top of the next
    material below it (centre of its first cell; AIR = none) and gap = the centre of the first empty cell
    between the two (a height that is certainly in the air between them)."""
    ny, nx = U.shape
    na = Fb_lo.shape[0]
    eps = 1e-9
    for j in range(ny):
        for i in range(nx):
            H[j, i] = AIR
            far[j, i] = np.inf
            quant[j, i] = False
            H2[j, i] = AIR
            gap[j, i] = np.inf
            u = U[j, i]
            lw = Lw[j, i]
            if u <= AIR * 0.5 or not (u - lw > 1e-7):
                continue
            ib = jb[j, i]
            ic = jc[j, i]
            if ib < 0 or ic < 0:
                continue
            vb = pb[j, i]
            vc = pc[j, i]
            k = int(math.floor((s * (u - eps - tz) - a0) / res))
            kend = int(math.floor((s * (lw + eps - tz) - a0) / res))
            step = -s
            if (kend - k) * step < 0:
                kend = k
            first = True
            found = False
            while True:
                if 0 <= k < na and Fb_lo[k, ic] <= vb and vb <= Fb_hi[k, ic] \
                        and Fc_lo[k, ib] <= vc and vc <= Fc_hi[k, ib]:
                    found = True
                    break
                if k == kend:
                    break
                # a cell whose centre lies beyond the end of the stock box along a (the part of a cell the box
                # ends in) was never stock in the grids of b and c, so no setup along them can have cut it: the
                # top stays U, exact, when the cell under it is material
                if not (first and (k < 0 or k >= na or (Fb_lo[k, ic] == np.inf and Fc_lo[k, ib] == np.inf))):
                    first = False
                k += step
            if not found:
                continue
            centre = s * (a0 + (k + 0.5) * res) + tz
            if first:
                H[j, i] = u
            else:
                H[j, i] = min(centre, u)
                quant[j, i] = True
            f = lw
            kl = k
            ended = False
            while k != kend:
                k += step
                if k < 0 or k >= na or (Fb_lo[k, ic] == np.inf and Fc_lo[k, ib] == np.inf):
                    break            # beyond the far end of the stock box (see above): the run ends at Lw, exact
                if not (0 <= k < na and Fb_lo[k, ic] <= vb and vb <= Fb_hi[k, ic]
                        and Fc_lo[k, ib] <= vc and vc <= Fc_hi[k, ib]):
                    f = max(s * (a0 + (kl + 0.5) * res) + tz, lw)
                    ended = True
                    break
                kl = k
            far[j, i] = min(f, H[j, i])
            gap[j, i] = far[j, i]
            if ended:
                kg = k
                while k != kend:
                    k += step
                    if 0 <= k < na and Fb_lo[k, ic] <= vb and vb <= Fb_hi[k, ic] \
                            and Fc_lo[k, ib] <= vc and vc <= Fc_hi[k, ib]:
                        g = s * (a0 + (kg + 0.5) * res) + tz
                        h2 = s * (a0 + (k + 0.5) * res) + tz
                        if h2 < g and g < far[j, i] and h2 > lw:
                            H2[j, i] = h2
                            gap[j, i] = g
                        break


@njit(cache=True)
def raster_top(H, x0, y0, res, tris):
    """Top-down Z-buffer: H = max(H, z of any triangle covering the cell centre). tris: (M, 3, 3)."""
    ny, nx = H.shape
    for k in range(tris.shape[0]):
        ax, ay, az = tris[k, 0, 0], tris[k, 0, 1], tris[k, 0, 2]
        bx, by, bz = tris[k, 1, 0], tris[k, 1, 1], tris[k, 1, 2]
        cx, cy, cz = tris[k, 2, 0], tris[k, 2, 1], tris[k, 2, 2]
        den = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
        if abs(den) < 1e-14:
            continue
        i0 = max(int(math.floor((min(ax, bx, cx) - x0) / res - 0.5)), 0)
        i1 = min(int(math.ceil((max(ax, bx, cx) - x0) / res - 0.5)), nx - 1)
        j0 = max(int(math.floor((min(ay, by, cy) - y0) / res - 0.5)), 0)
        j1 = min(int(math.ceil((max(ay, by, cy) - y0) / res - 0.5)), ny - 1)
        eps = 1e-9
        for j in range(j0, j1 + 1):
            py = y0 + (j + 0.5) * res
            for i in range(i0, i1 + 1):
                px = x0 + (i + 0.5) * res
                w1 = ((by - cy) * (px - cx) + (cx - bx) * (py - cy)) / den
                w2 = ((cy - ay) * (px - cx) + (ax - cx) * (py - cy)) / den
                w3 = 1.0 - w1 - w2
                if w1 < -eps or w2 < -eps or w3 < -eps:
                    continue
                z = w1 * az + w2 * bz + w3 * cz
                if z > H[j, i]:
                    H[j, i] = z


class Grid:
    def __init__(self, xmin, ymin, xmax, ymax, res):
        self.res = float(res)
        self.x0 = math.floor(xmin / res) * res
        self.y0 = math.floor(ymin / res) * res
        self.nx = int(math.ceil((xmax - self.x0) / res))
        self.ny = int(math.ceil((ymax - self.y0) / res))

    def centers(self):
        xs = self.x0 + (np.arange(self.nx) + 0.5) * self.res
        ys = self.y0 + (np.arange(self.ny) + 0.5) * self.res
        return xs, ys

    def empty(self, value=AIR):
        return np.full((self.ny, self.nx), value, dtype=np.float64)

    def xy(self, iy, ix):
        return self.x0 + (ix + 0.5) * self.res, self.y0 + (iy + 0.5) * self.res

    def extent(self):
        return [self.x0, self.x0 + self.nx * self.res, self.y0, self.y0 + self.ny * self.res]
