"""Declared scrap (job.json "scrap"): blank that is not the part and that the programs do not turn into chips.

The final 3D comparison (voxel_sim.compare_final) calls every voxel of the final stock that is outside the part
"leftover". A cover cut out of a plate leaves a window frame, a part on a bar leaves the rest of the bar: that is
scrap, not leftover on the part. A job declares it, and the declaration is judged, bounded and reported:

  "scrap": [
    {"kind": "frame", "note": "window frame, falls away when the outline is cut through"},
    {"kind": "frame", "note": "...", "tabs": {"count": 4, "width": 0.75, "thickness": 0.007}},
    {"kind": "frame", "note": "...", "skin": {"thickness": 0.010, "length": 13.4}},      (length: optional, the
                                              outline the skin runs round, for the bench time; not judged here)
    {"kind": "offcut", "min": [x, y, z], "max": [x, y, z], "how": "sawn off after op 1"}
  ]

frame (one entry at most): judged by CONNECTIVITY of the final stock, never by a box.
- A piece (26-connected voxels) that holds no part voxel and is not joined to the part's piece is free: its
  leftover is not judged. Every free piece is reported (volume, box).
- Nothing free: the leftover fails exactly as without the declaration, and the failure says where it is joined.
- A free piece that holds part material (the part cut in two) FAILS, and its leftover stays judged.
- tabs / skin: the frame may stay joined to the part, but only through bridges that show no thicker than the
  declared thickness (in whole voxels, see `bridge_voxels`). A piece of non-part stock is "held by bridges" when
  it is thick itself, touches neither the part nor material lying on the part, and reaches the part only through
  thin material. tabs: at most `count` bridges, each no wider than `width` + TAB_WIDTH_MARGIN, measured across
  the middle third of the gap between part and frame (the neck the bench breaks).
  Thicker bridges are not bridges (the frame is then attached: leftover, FAIL); more or wider ones FAIL by name.
- Hard limits (parse): tab / skin thickness <= 0.03 in (0.75 mm), tab width <= 1 in (25 mm), count 1..12.
- How thin they may be (`hold_need`, shop practice): what must still be there at worst plus what moves
  the two faces of a tab against each other. Thinner than that FAILS with the sum; so does a tab under the
  thickness a cut needs when an operation still cuts after the one that leaves it (`hold_of` reads the programs).

offcut: a box (part coordinates) of blank that leaves the part outside these programs (saw, a later job).
- Leftover inside the box is not judged. `how` is required. The box must reach a face of the stock box.
- Part material inside the box FAILS (as for stock.air) and then nothing in it is waived.
- Material inside the box that lies ON the part's surface (within two voxels of it, beyond the leftover tolerance)
  FAILS the same way: scrap never covers a face of the part. These programs must cut the part clear of the offcut.
- The material stays in both simulations (unlike stock.air): a rapid or a holder into it is still a crash.

What the voxel grid can and cannot tell apart is said in the report (`frame.can_tell`): a web thinner than one
voxel may fall between voxel centres and not show at all.
"""
from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np
from scipy import ndimage

KINDS = ("frame", "offcut")
TAB_COUNT_MAX = 12
TAB_WIDTH_MARGIN_PCT = 10.0      # a bridge may be this much wider at the part than the declared tab width ...
TAB_WIDTH_MARGIN_VOXELS = 2      # ... plus this many voxels
PART_PIECE_MIN_VOXELS = 20       # a second piece with at least this many part voxels: the part is cut in two
OFFCUT_ON_PART_MIN_VOXELS = 4    # this many voxels of an offcut box lying on the part's surface: the box is refused
_FRAME_KEYS = {"kind", "note", "tabs", "skin"}
_OFFCUT_KEYS = {"kind", "note", "min", "max", "how"}
_S26 = np.ones((3, 3, 3), bool)


def hard_limits(units: str) -> dict:
    """Largest tab / skin thickness and tab width a job may declare (job units)."""
    return {"thickness": 0.03, "width": 1.0} if units == "inch" else {"thickness": 0.75, "width": 25.0}


def _num(v, what: str) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise ValueError(f"job.json scrap: {what} must be a number, got {v!r}")
    return float(v)


def parse(raw, units: str, smin, smax) -> list[dict]:
    """job.json "scrap" -> validated entries (lengths in job units). ValueError on anything malformed: a
    declaration that waives leftover is never guessed at."""
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise ValueError('job.json scrap must be a list of {"kind": "frame" | "offcut", ...} entries')
    lim = hard_limits(units)
    smin, smax = np.asarray(smin, float), np.asarray(smax, float)
    out = []
    for i, e in enumerate(raw):
        tag = f"scrap[{i}]"
        if not isinstance(e, dict) or e.get("kind") not in KINDS:
            raise ValueError(f"job.json {tag}: needs \"kind\": \"frame\" or \"offcut\", got {e!r}")
        if e["kind"] == "frame":
            bad = sorted(set(e) - _FRAME_KEYS)
            if bad:
                raise ValueError(f"job.json {tag} (frame): unknown key(s) {bad}; known: {sorted(_FRAME_KEYS)}")
            if any(x["kind"] == "frame" for x in out):
                raise ValueError(f"job.json {tag}: a second frame entry. One frame entry covers every piece the "
                                 f"programs cut free")
            if "tabs" in e and "skin" in e:
                raise ValueError(f"job.json {tag}: tabs and skin together; declare the one the programs leave")
            row = {"kind": "frame", "note": str(e.get("note") or ""), "hold": "free"}
            for key in ("tabs", "skin"):
                if key not in e:
                    continue
                d = e[key]
                need = {"count", "width", "thickness"} if key == "tabs" else {"thickness"}
                if not isinstance(d, dict) or set(d) - ({"length"} if key == "skin" else set()) != need:
                    raise ValueError(f"job.json {tag}.{key}: needs exactly the keys {sorted(need)}"
                                     f"{' (and may give length, the outline it runs round)' if key == 'skin' else ''}, got {d!r}")
                if "length" in d:
                    row["length"] = _num(d["length"], f"{tag}.{key}.length")
                    if row["length"] <= 0:
                        raise ValueError(f"job.json {tag}.{key}.length {row['length']:g} {units}: must be over 0")
                t = _num(d["thickness"], f"{tag}.{key}.thickness")
                if not 0 < t <= lim["thickness"] * (1 + 1e-9):
                    raise ValueError(f"job.json {tag}.{key}.thickness {t:g} {units}: must be over 0 and at most "
                                     f"{lim['thickness']:g} {units} (hard limit: thicker is not a tab or a skin "
                                     f"the bench breaks, it is material left on the part)")
                row["hold"], row["thickness"] = key, t
                if key == "tabs":
                    c = d["count"]
                    if isinstance(c, bool) or not isinstance(c, int) or not 1 <= c <= TAB_COUNT_MAX:
                        raise ValueError(f"job.json {tag}.tabs.count {c!r}: a whole number from 1 to {TAB_COUNT_MAX}")
                    w = _num(d["width"], f"{tag}.tabs.width")
                    if not 0 < w <= lim["width"] * (1 + 1e-9):
                        raise ValueError(f"job.json {tag}.tabs.width {w:g} {units}: must be over 0 and at most "
                                         f"{lim['width']:g} {units} (hard limit)")
                    row["count"], row["width"] = c, w
            out.append(row)
            continue
        bad = sorted(set(e) - _OFFCUT_KEYS)
        if bad:
            raise ValueError(f"job.json {tag} (offcut): unknown key(s) {bad}; known: {sorted(_OFFCUT_KEYS)}")
        how = e.get("how")
        if not isinstance(how, str) or not how.strip():
            raise ValueError(f"job.json {tag} (offcut): \"how\" is required: say how this blank leaves the part "
                             f"outside these programs (\"sawn off after op 1\", \"milled in job 1234 op 3\")")
        try:
            lo = np.array([_num(v, f"{tag}.min") for v in e["min"]])
            hi = np.array([_num(v, f"{tag}.max") for v in e["max"]])
        except (KeyError, TypeError):
            raise ValueError(f"job.json {tag} (offcut): needs \"min\": [x, y, z] and \"max\": [x, y, z] in part "
                             f"coordinates") from None
        if lo.shape != (3,) or hi.shape != (3,) or (hi - lo <= 0).any():
            raise ValueError(f"job.json {tag} (offcut): min {e.get('min')} / max {e.get('max')} is not a box "
                             f"(three numbers each, max over min on every axis)")
        clo, chi = np.maximum(lo, smin), np.minimum(hi, smax)
        row = {"kind": "offcut", "how": how.strip(), "note": str(e.get("note") or ""),
               "declared_min": lo, "declared_max": hi, "min": clo, "max": chi, "inside_stock": True}
        if (chi - clo <= 0).any():
            row["inside_stock"] = False            # outside the stock box: covers nothing, reported as such
        else:
            eps = 1e-6 * float(np.abs(smax - smin).max())
            if not ((clo <= smin + eps) | (chi >= smax - eps)).any():
                raise ValueError(f"job.json {tag} (offcut): the box lies inside the stock box on every side. An "
                                 f"offcut leaves the blank from outside (a saw, a later job), so its box must "
                                 f"reach a face of the stock box")
        out.append(row)
    return out


# ------------------------------------------------------------------------------------------------ voxel helpers
def _open_line(A: np.ndarray, n: int, ax: int) -> np.ndarray:
    """Voxels of A that lie in a run of at least n along axis ax (1D opening)."""
    B = np.moveaxis(A, ax, 0)
    m = B.shape[0]
    O = np.zeros_like(B)
    if m >= n:
        E = B[:m - n + 1].copy()
        for k in range(1, n):
            E &= B[k:m - n + 1 + k]
        for k in range(n):
            O[k:k + m - n + 1] |= E
    return np.moveaxis(O, 0, ax)


def _dilate(A: np.ndarray) -> np.ndarray:
    """A grown by one voxel in the 26-neighbourhood (separable)."""
    out = A
    for ax in range(3):
        B = np.moveaxis(out, ax, 0)
        C = B.copy()
        C[1:] |= B[:-1]
        C[:-1] |= B[1:]
        out = np.moveaxis(C, 0, ax)
    return np.ascontiguousarray(out)


def label_pieces(V: np.ndarray, P: np.ndarray):
    """26-connected pieces of the final stock V. Returns (lab, sl, part_count, size, main): lab is the label
    array of the crop V[sl]; part_count[i] / size[i] the part voxels / all voxels of piece i; main the piece with
    the most part voxels (0: no part voxel is left in the stock)."""
    nz = [np.nonzero(V.any(axis=tuple(a for a in range(3) if a != ax)))[0] for ax in range(3)]
    if any(len(x) == 0 for x in nz):
        sl = tuple(slice(0, 0) for _ in range(3))
        return np.zeros((0, 0, 0), np.int32), sl, np.zeros(1, np.int64), np.zeros(1, np.int64), 0
    sl = tuple(slice(int(x[0]), int(x[-1]) + 1) for x in nz)
    lab, n = ndimage.label(V[sl], structure=_S26, output=np.int32)
    size = np.bincount(lab.ravel(), minlength=n + 1)
    pc = np.bincount(lab[P[sl]], minlength=n + 1)
    size[0] = pc[0] = 0
    main = int(pc.argmax()) if pc.max() > 0 else 0
    return lab, sl, pc, size, main


def _r(v, nd=4):
    return [round(float(x), nd) for x in v]


def _box_txt(lo, hi) -> str:
    return (f"part X {lo[0]:.4g}..{hi[0]:.4g}, Y {lo[1]:.4g}..{hi[1]:.4g}, Z {lo[2]:.4g}..{hi[2]:.4g}")


def _layer_width(ids: np.ndarray, res: float) -> float:
    """Largest extent of one layer of bridge voxels (the box diagonal across its two long sides)."""
    if not len(ids):
        return 0.0
    ext = np.sort((ids.max(axis=0) - ids.min(axis=0) + 1) * res)
    return float(math.hypot(ext[2], ext[1])) if ext[1] > res * 1.5 else float(ext[2])


def bridge_voxels(thickness: float, res: float) -> int:
    """Whole voxels a declared tab / skin thickness is accepted as. A slab of true thickness T holds floor(T/res)
    or one more voxel layers, depending on where the grid falls."""
    return max(1, int(math.ceil(thickness / res - 1e-6)))


class Judge:
    """One final comparison's scrap judgement. Use: Judge(...) (free pieces, offcut boxes), .free (pieces not to
    measure at all), .keep(li, ld, tol) (rows of the non-part stock that stay leftover), .finish(...) -> report."""

    def __init__(self, job, grid, P, V, tris):
        self.job, self.grid, self.res, self.u = job, grid, float(grid.res), job.units
        self.P, self.V = P, V
        self.entries = list(job.scrap)
        self.frame = next((e for e in self.entries if e["kind"] == "frame"), None)
        self.failures, self.warnings, self.lines, self.sheet = [], [], [], []
        self.free = None                 # dense bool: free pieces without part material (frame declared)
        self.box = None                  # dense bool: accepted offcut boxes
        self.pieces, self.pieces_total, self.pieces_vox = [], 0, 0
        self.bridges, self.held, self.held_vox, self.bridge_vox = [], [], 0, 0
        self.part_pieces = []
        self.offcuts = []
        self._boxes = []
        self.lab = None
        self.stock_vol = float(np.prod(job.stock_max - job.stock_min))
        if self.frame is not None:
            self._pieces()
        for e in self.entries:
            if e["kind"] == "offcut":
                self._offcut(e, tris)

    # -- frame: pieces of the final stock
    def _piece_row(self, sl0, obj, vox, free=True):
        g, r = self.grid, self.res
        lo = g.o + np.array([sl0[a].start + obj[a].start for a in range(3)]) * r
        hi = g.o + np.array([sl0[a].start + obj[a].stop for a in range(3)]) * r
        return {"voxels": int(vox), "volume": round(float(vox) * r ** 3, 6), "bbox_min": _r(lo), "bbox_max": _r(hi),
                "free": free}

    def _pieces(self):
        lab, sl, pc, size, main = label_pieces(self.V, self.P)
        self.lab, self.sl, self.main = lab, sl, main
        u = self.u
        if main == 0:
            self.failures.append("scrap frame: no part material is left in the final stock, so no piece can be told "
                                 "from the part: nothing is waived")
            return
        objs = ndimage.find_objects(lab)
        free_ids = np.nonzero((pc == 0) & (size > 0))[0]
        lut = np.zeros(len(size), bool)
        lut[free_ids] = True
        self.free = np.zeros(self.V.shape, bool)
        self.free[sl] = lut[lab]
        self.pieces_total, self.pieces_vox = len(free_ids), int(size[free_ids].sum())
        for i in sorted(free_ids, key=lambda k: -size[k])[:8]:
            self.pieces.append(self._piece_row(sl, objs[i - 1], size[i]))
        for i in np.nonzero(pc > 0)[0]:
            if i == main:
                continue
            row = self._piece_row(sl, objs[i - 1], size[i])
            row.update(free=False, part_voxels=int(pc[i]), part_volume=round(float(pc[i]) * self.res ** 3, 6))
            self.part_pieces.append(row)
            txt = (f"a piece of the final stock that is NOT joined to the part's main piece holds "
                   f"{row['part_volume']:.4g} {u}3 of the PART (piece of {row['volume']:.4g} {u}3 at "
                   f"{_box_txt(row['bbox_min'], row['bbox_max'])})")
            if pc[i] >= PART_PIECE_MIN_VOXELS:
                self.failures.append(f"scrap frame: {txt}: the part is cut in two, or the cut that frees the frame "
                                     f"runs through the part. That piece is not scrap: its leftover stays judged")
            else:
                self.warnings.append(f"scrap frame: {txt}. Under {PART_PIECE_MIN_VOXELS} voxels: a crumb at the voxel "
                                     f"size; that piece is not waived")

    # -- offcut boxes
    def _offcut(self, e, tris):
        g, r, u = self.grid, self.res, self.u
        lo, hi = e["min"], e["max"]
        row = {"how": e["how"], "note": e["note"], "min": _r(lo, 5), "max": _r(hi, 5),
               "declared_min": _r(e["declared_min"], 5), "declared_max": _r(e["declared_max"], 5),
               "volume": 0.0, "stock_pct": 0.0, "part_volume": 0.0, "waived_voxels": 0, "waived_volume": 0.0,
               "touch_area": 0.0, "touch_bbox_min": None, "touch_bbox_max": None, "accepted": False}
        self.offcuts.append(row)
        if not e["inside_stock"]:
            self.warnings.append(f"scrap offcut ({e['how']}): the box {_box_txt(e['declared_min'], e['declared_max'])} "
                                 f"lies outside the stock box: it covers nothing")
            return
        size = hi - lo
        box = _box_txt(lo, hi)
        row["volume"] = round(float(np.prod(size)), 5)
        row["stock_pct"] = round(100 * float(np.prod(size)) / self.stock_vol, 2)
        from . import voxel_sim
        rr = min(r, float(size.min()) / 4)
        gg = voxel_sim.VGrid(lo, hi, rr, 1)
        Pf, _ = voxel_sim.voxelize_part(tris, gg)
        n = int((Pf & gg.box_mask(lo + rr / 2, hi - rr / 2)).sum())
        row["part_volume"] = round(n * rr ** 3, 6)
        if n:
            self.failures.append(
                f"scrap offcut ({e['how']}): the box at {box} holds {row['part_volume']:.4g} {u}3 of the PART. An "
                f"offcut may be declared only where there is no part: nothing in this box is waived")
            return
        m = g.box_mask(lo, hi).view(bool)
        cover = m & self.V & ~self.P
        row["accepted"] = True
        row["waived_voxels"] = int(cover.sum())
        row["waived_volume"] = round(row["waived_voxels"] * r ** 3, 6)
        self.box = m if self.box is None else (self.box | m)
        self._boxes.append((row, m, e))
        # part faces that material inside the box lies against: not made by these programs
        P = self.P
        touch = np.zeros(P.shape, bool)
        faces = 0
        for ax in range(3):
            Pm, Cm, Tm = (np.moveaxis(x, ax, 0) for x in (P, cover, touch))
            a = Pm[:-1] & Cm[1:]
            b = Pm[1:] & Cm[:-1]
            faces += int(a.sum()) + int(b.sum())
            Tm[:-1] |= a
            Tm[1:] |= b
        if faces:
            ti = np.argwhere(touch)
            row["touch_area"] = round(faces * r * r, 5)
            row["touch_bbox_min"] = _r(g.o + ti.min(axis=0) * r)
            row["touch_bbox_max"] = _r(g.o + (ti.max(axis=0) + 1) * r)

    # -- frame held by tabs / a skin; offcut boxes
    def keep(self, li, ld, tol_left):
        """li (N, 3): voxels of the final stock outside the part (free pieces already out); ld their distance to
        the part. Returns the rows that stay judged as leftover."""
        keep = np.ones(len(li), bool)
        if self._boxes and len(li):
            # scrap never covers a face of the part: material of a box that lies ON the part's surface (within two
            # voxels of it, beyond the leftover tolerance) is leftover on that face, and a box that holds it is
            # refused whole, as a box that holds part material is
            near, r, u = tol_left + 2 * self.res, self.res, self.u
            self.box = None
            # ... and never stock that is joined to such material: a box drawn just clear of a face (above the two
            # voxels) holds none of it, but the blank it holds is one piece with the stock standing on that face.
            # `face`: stock lying on the part's surface anywhere; `lab`: the pieces of the stock outside the part
            face = (ld <= near) & (ld > tol_left)
            lab = None
            if face.any():
                A = np.zeros(self.P.shape, bool)
                A[li[:, 0], li[:, 1], li[:, 2]] = True
                labA, _ = ndimage.label(A, structure=_S26, output=np.int32)
                lab = labA[li[:, 0], li[:, 1], li[:, 2]]
                del A, labA
            for row, m, e in self._boxes:
                inb = m[li[:, 0], li[:, 1], li[:, 2]].astype(bool)
                on = inb & face
                joined = (face & ~inb & np.isin(lab, np.unique(lab[inb]))) if lab is not None and inb.any() else None
                if int(on.sum()) < OFFCUT_ON_PART_MIN_VOXELS and joined is not None \
                        and int(joined.sum()) >= OFFCUT_ON_PART_MIN_VOXELS:
                    ids = li[joined]
                    area = round(float(joined.sum()) * r * r / 2, 5)
                    row.update(accepted=False, waived_voxels=0, waived_volume=0.0, joined_area=area,
                               joined_bbox_min=_r(self.grid.o + ids.min(axis=0) * r),
                               joined_bbox_max=_r(self.grid.o + (ids.max(axis=0) + 1) * r))
                    self.failures.append(
                        f"scrap offcut ({e['how']}): the stock in the box is ONE PIECE WITH STOCK LYING ON THE "
                        f"PART'S SURFACE outside the box, over about {area:.4g} {u}2 at "
                        f"{_box_txt(row['joined_bbox_min'], row['joined_bbox_max'])} (joined through stock that is "
                        f"not part). Declared scrap never covers a face of the part: a box drawn just clear of the "
                        f"face would let any thickness of stock on it pass as scrap, and these programs do not make "
                        f"that face. NOTHING in this box is waived. Cut the part clear of the offcut in these "
                        f"programs (a kerf between them); the face is then made and the offcut a piece of its own")
                    continue
                if int(on.sum()) >= OFFCUT_ON_PART_MIN_VOXELS:
                    ids = li[on]
                    area = row["touch_area"] or round(float(on.sum()) * r * r / 2, 5)
                    row.update(accepted=False, waived_voxels=0, waived_volume=0.0, on_part_area=area,
                               on_part_bbox_min=_r(self.grid.o + ids.min(axis=0) * r),
                               on_part_bbox_max=_r(self.grid.o + (ids.max(axis=0) + 1) * r))
                    self.failures.append(
                        f"scrap offcut ({e['how']}): material in the box lies ON THE PART'S SURFACE over about "
                        f"{area:.4g} {u}2 at {_box_txt(row['on_part_bbox_min'], row['on_part_bbox_max'])}. Declared "
                        f"scrap never covers a face of the part: these programs do not make that face, and leftover "
                        f"on it would pass unseen. NOTHING in this box is waived. Cut the part clear of the offcut in "
                        f"these programs (a kerf between them), or keep the box off the part")
                    continue
                keep &= ~(inb & (ld > near))
                self.box = m if self.box is None else (self.box | m)
        f = self.frame
        if f is None or f["hold"] == "free" or self.lab is None or self.main == 0 or not len(li):
            return keep
        res, g = self.res, self.grid
        n = bridge_voxels(f["thickness"], res)
        sl = self.sl
        o = np.array([s.start for s in sl])
        Mm = self.lab == self.main
        Pm = self.P[sl] & Mm
        Nm = Mm & ~Pm
        thin = np.zeros(Nm.shape, bool)
        for ax in range(3):
            thin |= Nm & ~_open_line(Nm, n + 1, ax)
        q = li - o
        qi = (q[:, 0], q[:, 1], q[:, 2])
        in_m = Mm[qi]
        thr = tol_left + n * res
        row_thin = in_m & thin[qi]
        hug = row_thin & (ld <= thr)            # thin material lying on the part: never a bridge
        gap = row_thin & (ld > thr)             # thin material away from the part: a bridge if it joins the two
        H = np.zeros(Nm.shape, bool)
        H[qi[0][hug], qi[1][hug], qi[2][hug]] = True
        Tg = np.zeros(Nm.shape, bool)
        Tg[qi[0][gap], qi[1][gap], qi[2][gap]] = True
        K = Nm & ~thin
        labK, nk = ndimage.label(K, structure=_S26, output=np.int32)
        if nk == 0:
            return keep
        on = np.zeros(nk + 1, bool)
        on[np.unique(labK[_dilate(Pm | H) & K])] = True
        on[0] = False
        Kon = on[labK]
        Kfree = K & ~Kon
        if not Kfree.any():
            return keep
        labT, nt = ndimage.label(Tg, structure=_S26, output=np.int32)
        to_f = np.zeros(nt + 1, bool)
        to_f[np.unique(labT[_dilate(Kfree) & Tg])] = True
        to_p = np.zeros(nt + 1, bool)
        to_p[np.unique(labT[_dilate(Pm | H | Kon) & Tg])] = True
        to_f[0] = to_p[0] = False
        is_bridge, is_scrap = to_f & to_p, to_f & ~to_p
        # bridges: size, place, width where they meet the part
        rows_g = np.nonzero(gap)[0]
        tl = labT[qi[0][rows_g], qi[1][rows_g], qi[2][rows_g]]
        limit_w = None
        if f["hold"] == "tabs":
            limit_w = f["width"] * (1 + TAB_WIDTH_MARGIN_PCT / 100) + TAB_WIDTH_MARGIN_VOXELS * res
        bridges = []
        for b in np.nonzero(is_bridge)[0]:
            rr = rows_g[tl == b]
            ids, d = li[rr], ld[rr]
            # width: across the middle third of the gap between part and frame, layer by layer of distance from
            # the part (the neck; at the walls a tab cut with a round tool is wider by up to the tool diameter)
            lay = np.floor((d - d.min()) / res + 1e-6).astype(np.int64)
            nl = int(lay.max()) + 1
            wl = np.array([_layer_width(ids[lay == k], res) for k in range(nl)])
            mid = wl[nl // 3: max(nl // 3 + 1, nl - nl // 3)]
            width, width_max = float(mid.max()), float(wl.max())
            vox_thick = int(min((ids.max(axis=0) - ids.min(axis=0) + 1).min(), n))
            bridges.append({"voxels": int(len(rr)), "volume": round(len(rr) * res ** 3, 6),
                            "bbox_min": _r(g.o + ids.min(axis=0) * res), "bbox_max": _r(g.o + (ids.max(axis=0) + 1) * res),
                            "width": round(width, 4), "width_max": round(width_max, 4), "thickness_voxels": vox_thick,
                            "thickness_under": round((vox_thick + 1) * res, 5), "ok": True, "_rows": rr,
                            "_first": rr[d <= d.min() + res]})
        bridges.sort(key=lambda x: (x["bbox_min"][1], x["bbox_min"][0], x["bbox_min"][2]))
        u = self.u
        if f["hold"] == "tabs":
            many = len(bridges) > f["count"]
            if many:
                self.failures.append(
                    f"scrap frame: {len(bridges)} bridges join the frame to the part, {f['count']} tab(s) declared. "
                    f"None is waived: " + "; ".join(f"at {_box_txt(x['bbox_min'], x['bbox_max'])}" for x in bridges[:8])
                    + (", ..." if len(bridges) > 8 else ""))
            for x in bridges:
                if x["width"] > limit_w:
                    x["ok"] = False
                    self.failures.append(
                        f"scrap frame: the bridge at {_box_txt(x['bbox_min'], x['bbox_max'])} is {x['width']:.4g} {u} "
                        f"wide at the middle of the gap between part and frame, declared tab width {f['width']:g} (limit {limit_w:.4g} with "
                        f"the margin of {TAB_WIDTH_MARGIN_PCT:g}% + {TAB_WIDTH_MARGIN_VOXELS} voxels): not a tab, "
                        f"it stays leftover")
                elif many:
                    x["ok"] = False
        # what is waived: the pieces held by bridges, their thin edges, and the accepted bridges
        waive_rows = in_m & Kfree[qi]
        waive_rows |= gap & is_scrap[labT[qi]]
        self.held_vox = int(waive_rows.sum())
        F = np.zeros(Nm.shape, bool)
        for x in bridges:
            rr, fr = x.pop("_rows"), x.pop("_first")
            if x["ok"]:
                waive_rows[rr] = True
                self.bridge_vox += len(rr)
                F[qi[0][fr], qi[1][fr], qi[2][fr]] = True
        if F.any():
            # the root of an accepted bridge: its thin voxels between the measured gap and the part surface
            for _ in range(n + 1):
                F = _dilate(F)
            root = hug & F[qi] & ~waive_rows
            waive_rows |= root
            self.bridge_vox += int(root.sum())
        self.bridges = bridges
        labF, nf = ndimage.label(Kfree, structure=_S26, output=np.int32)
        sizes = np.bincount(labF.ravel(), minlength=nf + 1)
        objs = ndimage.find_objects(labF)
        for i in sorted(range(1, nf + 1), key=lambda k: -sizes[k])[:8]:
            self.held.append(self._piece_row(sl, objs[i - 1], sizes[i], free=False))
        self.held_total = nf
        return keep & ~waive_rows

    # -- report
    def _joined(self, l_idx, l_val, l_lid, regions, tol_left, leftover_max):
        """Where the worst failing leftover regions meet the part: contact patches (voxels within about two
        voxels of the part surface)."""
        from .voxel_sim import _label
        g, res = self.grid, self.res
        for r in regions[:3]:
            if r["max"] <= leftover_max:
                continue
            idx = np.rint((np.array(r["worst_xyz"]) - g.o) / res - 0.5).astype(np.int64)
            hit = np.nonzero((l_idx == idx).all(axis=1))[0]
            if not len(hit):
                continue
            sel = l_lid == l_lid[hit[0]]
            near = sel & (l_val <= tol_left + 2 * res)
            if not near.any():
                near = sel & (l_val <= l_val[sel].min() + res)
            ids = l_idx[near]
            pl = _label(ids)
            cnt = np.bincount(pl)
            big = ids[pl == int(cnt.argmax())]
            r["joined"] = {"places": int(len(cnt)), "voxels": int(len(ids)),
                           "bbox_min": _r(g.o + big.min(axis=0) * res), "bbox_max": _r(g.o + (big.max(axis=0) + 1) * res)}

    def finish(self, l_idx, l_val, l_lid, left_res, tol_left, cfg) -> dict:
        res, u, f = self.res, self.u, self.frame
        vox3 = res ** 3
        big = [x for x in left_res["regions"] if x["max"] > cfg["leftover_max"]
               and x["voxels"] >= int(cfg["leftover_min_region_voxels"])]
        failing = bool(big or left_res["volume_pct"] > cfg["leftover_volume_pct_max"])
        off_vox = sum(o["waived_voxels"] for o in self.offcuts)
        frame_vox = self.pieces_vox + self.held_vox + self.bridge_vox
        rep = {"status": "pass", "failures": self.failures, "warnings": self.warnings, "lines": self.lines,
               "sheet": self.sheet, "voxel": res, "units": u,
               "declared": [{k: (_r(v, 5) if isinstance(v, np.ndarray) else v) for k, v in e.items()}
                            for e in self.entries],
               "waived_voxels": int(frame_vox + off_vox), "waived_volume": round((frame_vox + off_vox) * vox3, 6),
               "frame": None, "offcuts": self.offcuts, "leftover_fails": failing}
        if f is not None:
            note = f" ({f['note']})" if f["note"] else ""
            fr = {"note": f["note"], "hold": f["hold"], "state": "none", "free_pieces": self.pieces,
                  "free_pieces_total": self.pieces_total, "free_volume": round(self.pieces_vox * vox3, 6),
                  "held_pieces": self.held, "held_volume": round(self.held_vox * vox3, 6),
                  "bridges": self.bridges, "bridges_ok": sum(1 for b in self.bridges if b["ok"]),
                  "part_pieces": self.part_pieces, "volume": round(frame_vox * vox3, 6),
                  "stock_pct": round(100 * frame_vox * vox3 / self.stock_vol, 2)}
            rep["frame"] = fr
            if f["hold"] == "free":
                fr["can_tell"] = (f"free = no voxel of the piece touches a voxel of the part's piece (voxel {res:g} "
                                  f"{u}, corners count as touching). A web or skin {res:g} or thicker always shows; "
                                  f"a thinner one may fall between voxel centres and not show")
            else:
                n = bridge_voxels(f["thickness"], res)
                fr["declared"] = {k: f[k] for k in ("count", "width", "thickness") if k in f}
                fr["bridge_voxels"] = n
                fr["passes_up_to"], fr["fails_from"] = round(n * res, 5), round((n + 1) * res, 5)
                fr["can_tell"] = (
                    f"a bridge shows as whole voxels of {res:g} {u}: the declared {f['thickness']:g} is accepted as "
                    f"up to {n} voxel(s). A true thickness up to {n * res:g} always passes, {(n + 1) * res:g} or more "
                    f"always fails as attached, in between it depends on where the grid falls; a bridge under "
                    f"{res:g} may not show at all (the frame then shows as free)")
            if self.pieces_vox:
                p0 = self.pieces[0]
                self.lines.append(
                    f"frame{note}: {self.pieces_total} piece(s) of the final stock, {fr['free_volume']:.4g} {u}3, "
                    f"hold no part material and are FREE of the part's piece: their leftover is not judged. Biggest "
                    f"{p0['volume']:.4g} {u}3 at {_box_txt(p0['bbox_min'], p0['bbox_max'])}"
                    + "".join(f"; {p['volume']:.4g} {u}3 at {_box_txt(p['bbox_min'], p['bbox_max'])}"
                              for p in self.pieces[1:4]) + (", ..." if self.pieces_total > 4 else ""))
                self.sheet.append(
                    f"- scrap frame{note}: {fr['free_volume']:.4g} {u}3 in {self.pieces_total} piece(s) is cut FREE "
                    f"of the part by these programs (biggest at part min {p0['bbox_min']} max {p0['bbox_max']}): it "
                    f"comes loose in the cut and is not checked as leftover")
            if self.held_vox:
                h0 = self.held[0]
                ok = [b for b in self.bridges if b["ok"]]
                what = "tab(s)" if f["hold"] == "tabs" else "skin bridge(s)"
                self.lines.append(
                    f"frame{note}: {self.held_total} piece(s), {fr['held_volume']:.4g} {u}3, stay joined to the part "
                    f"only through {len(self.bridges)} thin {what} (declared {f['hold']} {fr['declared']}): their "
                    f"leftover is not judged. Biggest {h0['volume']:.4g} {u}3 at "
                    f"{_box_txt(h0['bbox_min'], h0['bbox_max'])}")
                for b in self.bridges:
                    self.lines.append(
                        f"{'bridge' if b['ok'] else 'bridge NOT waived'}: at {_box_txt(b['bbox_min'], b['bbox_max'])}, "
                        f"{b['width']:.4g} {u} wide at mid gap ({b['width_max']:.4g} at its widest), shows {b['thickness_voxels']} voxel(s) thick (true "
                        f"thickness under {b['thickness_under']:g} {u}), {b['volume']:.4g} {u}3")
                if ok and f["hold"] == "tabs":
                    self.sheet.append(
                        f"- bench: break {len(ok)} tab(s) and file the witness{note}: " + "; ".join(
                            f"at part min {b['bbox_min']} max {b['bbox_max']} ({b['width']:.3g} wide)" for b in ok[:8])
                        + (", ..." if len(ok) > 8 else "")
                        + f". Declared {f['count']} x {f['width']:g} wide x {f['thickness']:g} thick")
                    if len(ok) < f["count"]:
                        self.warnings.append(
                            f"scrap frame: {len(ok)} of {f['count']} declared tab(s) seen. {fr['can_tell']}")
                elif ok:
                    lo = np.min([b["bbox_min"] for b in ok], axis=0)
                    hi = np.max([b["bbox_max"] for b in ok], axis=0)
                    self.sheet.append(
                        f"- bench: cut the skin and deburr the edge{note}: skin under "
                        f"{max(b['thickness_under'] for b in ok):g} {u} thick (declared {f['thickness']:g}) between "
                        f"part and frame, {_box_txt(lo, hi)}")
                self.warnings.append(f"scrap frame held by {f['hold']}: {fr['can_tell']}")
            elif f["hold"] != "free" and self.pieces_vox:
                # declared tabs / skin, but the frame shows as cut free
                fr_txt = (f"{f['count']} tab(s) {f['width']:g} wide x {f['thickness']:g} thick" if f["hold"] == "tabs"
                          else f"a skin {f['thickness']:g} thick")
                self.warnings.append(
                    f"scrap frame: {fr_txt} declared, but NO bridge is seen: the frame shows as cut free. "
                    f"{fr['can_tell']}. Check the tab / skin height of the program by its numbers")
                self.sheet.append(
                    f"- bench: {'break the tabs and file the witnesses' if f['hold'] == 'tabs' else 'cut the skin and deburr the edge'}"
                    f"{note}: declared {fr_txt}, thinner than the {res:g} voxel can show")
            fr["state"] = ("held" if self.held_vox else "free") if frame_vox else "none"
            if frame_vox and f["hold"] == "free":
                self.lines.append(fr["can_tell"])
            if not frame_vox:
                if failing:
                    fr["state"] = "attached"
                    self.failures.append(
                        f"scrap frame{note}: declared, but no piece of the final stock is free of the part"
                        + ("" if f["hold"] == "free" else f" or held only by the declared {f['hold']}")
                        + ": the frame is STILL ATTACHED, nothing was waived (see the leftover failure for the place)")
                else:
                    self.warnings.append(
                        f"scrap frame{note}: declared, but no piece of the final stock is free of the part and no "
                        f"leftover fails: nothing was waived")
        for o in self.offcuts:
            if not o["accepted"]:
                continue
            box = _box_txt(o["min"], o["max"])
            self.lines.append(
                f"offcut ({o['how']}): box at {box}, {o['volume']:.4g} {u}3 ({o['stock_pct']:g}% of the stock box), no "
                f"part material in it. {o['waived_volume']:.4g} {u}3 of the final stock in it is not judged as "
                f"leftover (it stays in the simulation: a rapid or holder into it is still a crash)")
            sheet = (f"- offcut ({o['how']}): the blank at part min {o['min']} max {o['max']}, {o['waived_volume']:.4g} "
                     f"{u}3, is NOT removed by these programs")
            if o["touch_area"]:
                tb = _box_txt(o["touch_bbox_min"], o["touch_bbox_max"])
                self.warnings.append(
                    f"scrap offcut ({o['how']}): the material in the box lies against the part surface over about "
                    f"{o['touch_area']:.4g} {u}2 (voxel faces) at {tb}. That part face is NOT made by these programs: "
                    f"it is made by the cut that takes the offcut away")
                sheet += (f"; the part face at {tb} (about {o['touch_area']:.4g} {u}2) is made by that cut, not by "
                          f"these programs")
            self.sheet.append(sheet)
        if failing and f is not None:
            self._joined(l_idx, l_val, l_lid, left_res["regions"], tol_left, cfg["leftover_max"])
            r0 = left_res["regions"][0] if left_res["regions"] else {}
            j = r0.get("joined")
            where = (f"joined to the part at {_box_txt(j['bbox_min'], j['bbox_max'])}"
                     + (f" (the biggest of {j['places']} places)" if j["places"] > 1 else "")) if j else "on the part's piece"
            if frame_vox:
                left_res["scrap_note"] = (
                    f". Declared scrap is not in these numbers ({frame_vox * vox3:.4g} {u}3 of frame not judged). This "
                    f"leftover is not free: it is {where}. If it is frame, the frame is still attached there")
            else:
                thick = "" if f["hold"] == "free" else (
                    f", thicker than the declared {f['thickness']:g} {f['hold']} may show "
                    f"({bridge_voxels(f['thickness'], res)} voxel(s) of {res:g})")
                left_res["scrap_note"] = (
                    f". Scrap frame declared, but the frame is STILL ATTACHED: no piece of the final stock is free "
                    f"of the part. The worst region is {where}{thick}: the cut does not go through there, or a web "
                    f"or skin still joins it. Nothing was waived")
        rep["status"] = "fail" if self.failures else "pass"
        rep["summary"] = (f"scrap: {rep['waived_volume']:.4g} {u}3 of the final stock is declared scrap and NOT judged "
                          f"as leftover" + (f" (frame {frame_vox * vox3:.4g}" + (f", offcut {off_vox * vox3:.4g}" if off_vox else "") + ")"
                                            if frame_vox else f" (offcut {off_vox * vox3:.4g})" if off_vox else "")
                          + "; listed under scrap")
        return rep


def free_hint(grid, P, V, left_res: dict, cfg: dict, units: str) -> None:
    """No scrap declared and the leftover fails: when failing regions are pieces of the final stock that are not
    joined to the part's piece, say so (left_res["free_hint"]) with how to declare them."""
    regions = left_res.get("regions") or []
    big = [x for x in regions if x["max"] > cfg["leftover_max"] and x["voxels"] >= int(cfg["leftover_min_region_voxels"])]
    if not (big or left_res["volume_pct"] > cfg["leftover_volume_pct_max"]) or not regions:
        return
    lab, sl, pc, size, main = label_pieces(V, P)
    if main == 0:
        return
    o = np.array([s.start for s in sl])
    free = []
    for r in regions:
        idx = np.rint((np.array(r["worst_xyz"]) - grid.o) / grid.res - 0.5).astype(np.int64) - o
        if (idx < 0).any() or (idx >= np.array(lab.shape)).any():
            continue
        k = int(lab[idx[0], idx[1], idx[2]])
        if k and pc[k] == 0:
            r["free_piece"] = True
            free.append(r)
    if not free:
        return
    vol = sum(r["volume"] for r in free)
    r0 = max(free, key=lambda r: r["volume"])
    left_res["free_regions"] = len(free)
    left_res["free_hint"] = (
        f". Hint: {len(free)} of the listed region(s), {vol:.4g} {units}3, lie in pieces of the final stock that are "
        f"FREE (not joined to the part's piece; biggest at {_box_txt(r0['bbox_min'], r0['bbox_max'])}). If that is "
        f"scrap the programs cut free (a frame that falls away), declare it in job.json: \"scrap\": [{{\"kind\": "
        f"\"frame\", \"note\": \"...\"}}]; the leftover is then judged on the part alone and the free pieces are "
        f"listed in the report")


def not_judged(job, why: str) -> dict:
    """report["scrap"] when the job declares scrap but the 3D comparison that judges it did not run."""
    return {"status": "not_judged", "failures": [], "lines": [], "sheet": [],
            "warnings": [f"job.json scrap is declared ({', '.join(e['kind'] for e in job.scrap)}) but was NOT judged: "
                         f"{why}. Nothing was waived"],
            "declared": [{k: (_r(v, 5) if isinstance(v, np.ndarray) else v) for k, v in e.items()} for e in job.scrap],
            "waived_voxels": 0, "waived_volume": 0.0, "frame": None, "offcuts": []}


# ---- tabs / skin thinner than the voxel: measured on the cut heights
HEIGHT_EPS_INCH = 2e-4           # a floor thinner than this is no floor (job units: x 25.4 in mm)
WALL_CELLS = 1.5                 # cells next to the part or to the frame are left out: what a corner radius leaves
REACH_CELLS = 0.8                # a floor joins a side when it comes this near the first cells judged beside it


def floors_by_height(job, column, tris) -> dict | None:
    """Thin floors that join the part to the rest of the stock, measured on the heights the Z-map carries between
    setups (checks.stock_sim.ColumnStock): exact along the tool axis, cells of the Z-map across. The voxel check
    sees a floor only where it holds a voxel centre, so a tab or a skin thinner than one voxel may not show there
    at all, and then it cannot tell a tab from a cut that goes through. This can: per column of the stock outside
    the part's outline, the material left is the last cut height less the far face.

    A bridge here: connected columns with a floor of HEIGHT_EPS..hard limit (0.03 in), more than WALL_CELLS cells
    from the part's outline and from the thick stock (so not the fillet a corner radius leaves along a wall), that
    reach both. `open_cells`: columns cut through at that distance from both, which is how the caller knows the
    kerf was wide enough to be judged. `stubs`: thin floors that stand on the frame and stop short of the part.
    `joined_cells`: columns of any thickness that hang on the part's outline and reach beyond the cells beside it.
    None: the columns were not carried (no Z-map run)."""
    from . import stock_sim, zmap
    if column is None or tris is None:
        return None
    f_in = 1.0 if job.units == "inch" else 25.4
    lim, eps, res = hard_limits(job.units)["thickness"], HEIGHT_EPS_INCH * f_in, float(column.res)
    out = {"cell": res, "limit": lim, "bridges": [], "stubs": [], "open_cells": 0, "frame_cells": 0, "thin_cells": 0,
           "joined_cells": 0}
    for a in (2, 0, 1):
        if a != 2 and not column.cut[a]:
            continue
        vs = stock_sim.view_setup(a, 1)
        lo, hi = job.stock_box_wcs(vs)
        m = job.sim["margin"]
        g = zmap.Grid(lo[0] - m, lo[1] - m, hi[0] + m, hi[1] + m, res)
        H, far, quant = column.start(vs, g)
        P = g.empty()
        zmap.raster_top(P, g.x0, g.y0, g.res, np.ascontiguousarray(vs.to_wcs(tris.reshape(-1, 3)).reshape(-1, 3, 3)))
        part = P > zmap.AIR * 0.5
        if not part.any():
            continue
        xs, ys = g.centers()
        inbox = (xs[None, :] >= lo[0]) & (xs[None, :] <= hi[0]) & (ys[:, None] >= lo[1]) & (ys[:, None] <= hi[1])
        with np.errstate(invalid="ignore"):
            th = np.where((H > zmap.AIR * 0.5) & np.isfinite(far), H - far, 0.0)
        material = th > eps
        thin = material & ~part & ~quant & (th <= lim + eps)
        thick = material & ~part & ~thin
        out["thin_cells"] += int(thin.sum())
        out["frame_cells"] += int(thick.sum())
        if not thick.any():
            continue
        dp = ndimage.distance_transform_edt(~part)
        dk = ndimage.distance_transform_edt(~thick)
        mid = inbox & ~part & ~thick & (dp > WALL_CELLS) & (dk > WALL_CELLS)
        out["open_cells"] += int((mid & ~material).sum())
        # columns of stock that hang on the part's outline and reach out of the cells beside it: with them the kerf is
        # not cut through, whatever their thickness (a tab over the limit with a thin neck)
        lj, _ = ndimage.label(material | part)
        out["joined_cells"] += int((np.isin(lj, np.unique(lj[part])) & ~part & inbox & (dp > WALL_CELLS + REACH_CELLS)).sum())
        lab, n = ndimage.label(mid & thin, structure=np.ones((3, 3), bool))
        Rm, t = vs.matrix[:3, :3], vs.matrix[:3, 3]
        for i in range(1, n + 1):
            iy, ix = np.nonzero(lab == i)
            d = dp[iy, ix]
            at_part, at_frame = d.min() <= WALL_CELLS + REACH_CELLS, dk[iy, ix].min() <= WALL_CELLS + REACH_CELLS
            if not (at_part and at_frame):   # reaches only one of the two: not a bridge
                if at_frame and len(ix) >= 4:
                    c = np.array([[g.x0 + (ix.min() if p else ix.max() + 1) * res, g.y0 + (iy.min() if q else iy.max() + 1) * res, z]
                                  for p in (0, 1) for q in (0, 1) for z in (float(far[iy, ix].min()), float(H[iy, ix].max()))])
                    c = (c - t) @ Rm
                    out["stubs"].append({"cells": int(len(ix)), "thickness": round(float(th[iy, ix].max()), 5),
                                         "gap": round(float((d.min() - 0.5) * res), 4),
                                         "bbox_min": _r(c.min(axis=0)), "bbox_max": _r(c.max(axis=0))})
                continue
            ids = np.stack([iy, ix, np.zeros_like(ix)], axis=1)
            lay = np.floor(d - d.min() + 1e-6).astype(np.int64)
            nl = int(lay.max()) + 1
            wl = np.array([_layer_width(ids[lay == k], res) for k in range(nl)])
            midw = wl[nl // 3: max(nl // 3 + 1, nl - nl // 3)]
            tv = th[iy, ix]
            c = np.array([[g.x0 + (ix.min() if p else ix.max() + 1) * res, g.y0 + (iy.min() if q else iy.max() + 1) * res, z]
                          for p in (0, 1) for q in (0, 1) for z in (float(far[iy, ix].min()), float(H[iy, ix].max()))])
            c = (c - t) @ Rm
            k = int(np.argmin(tv))      # where the floor is thinnest: its two faces there, in part coordinates (one of
            #                             them is the face the release pass cut)
            thin = [float(((np.array([g.x0 + (ix[k] + 0.5) * res, g.y0 + (iy[k] + 0.5) * res, float(z)]) - t) @ Rm)[a])
                    for z in (H[iy[k], ix[k]], far[iy[k], ix[k]])]
            out["bridges"].append({"cells": int(len(ix)), "thickness": round(float(tv.max()), 5),
                                   "thickness_min": round(float(tv.min()), 5), "width": round(float(midw.max()), 4),
                                   "width_max": round(float(wl.max()), 4), "axis": "XYZ"[a],
                                   "thin_faces": [round(z, 5) for z in sorted(thin)],
                                   "bbox_min": _r(c.min(axis=0)), "bbox_max": _r(c.max(axis=0))})
    out["bridges"].sort(key=lambda x: (x["bbox_min"][1], x["bbox_min"][0], x["bbox_min"][2]))
    out["stubs"].sort(key=lambda x: -x["cells"])
    out["hold"] = hold_of(job, out["bridges"])
    return out


# ---- how thick a tab or a skin must be: what must still be there at worst, plus what
# moves its two faces against each other. Inches; x 25.4 in a mm job.
HOLD_INCH = {
    "last": 0.005,     # left at worst when the outline is the last cut on the part: it only carries the part's weight
    #                    and the outline pass's own force [judgment]
    "after": 0.015,    # left at worst when any operation still cuts after it: three times as thick is 27 times as
    #                    stiff (bending goes with the thickness cubed) [judgment, from a machinist's limit of .020]
    "tool": 0.002,     # the length of the tool that leaves it, against the seat (shop practice: a depth closer than
    #                    about +/-.002 from the seat needs a measuring stop)
    "seat": 0.0015,    # the part not down on what it lies on: the shop's smallest feeler
    "flat": 0.0015,    # the face the part lies on, out of flat over the part [judgment]
}
HOLD_Z_TOL_INCH = 0.003      # a pass this near a face of the tab, over it, is the pass that left that face


def hold_need(units: str, after: bool) -> tuple[float, str]:
    """Least thickness of a tab or a skin (job units) and the sum in words. `after`: an operation still cuts after
    the one that leaves it. Not in it, because the programs do not show them: a seat that a tool cut (a fixture
    plate, soft jaws: that tool's length again), a fixture taken out and refitted, a Z zero that is not on the
    face the part lies on. `apply_heights` says those as warnings with their numbers."""
    f = 1.0 if units.startswith("in") else 25.4
    h = HOLD_INCH
    parts = [(h["after"] if after else h["last"], "left at worst" + (" for a cut that follows" if after else "")),
             (h["tool"], "tool length"), (h["seat"], "seat"), (h["flat"], "flatness")]
    return sum(v for v, _ in parts) * f, " + ".join(f"{v * f:g} {w}" for v, w in parts)


def hold_of(job, bridges: list) -> dict:
    """Which operation leaves the tabs or the skin, and which operations cut after it, read from the programs.
    The one that leaves them: the LAST operation with a cutting move over a bridge (tool centre within its radius
    of the bridge's box) whose tip is level with a face of that bridge, or with the cut face where the bridge is
    THINNEST (`thin_faces`: a floor two tools cut to two heights is left by the one that cut it thinnest, and the
    box of the bridge ends at the thicker one). {"release": {"setup", "op", "file", "line", "tool", "last_cut_line"}
    | None, "after": [same keys], "z0_off": height of that setup's Z zero above the bridge's lower face
    (None when it is on it), "seat": "fixture" | "soft_jaws" | "not said" | None from that setup's holding, "why": words
    when no operation was found, "proof": release_proof()}."""
    from .gcode import parse_files
    from .segments import segment_nc, RAPID_FEED
    out = {"release": None, "after": [], "z0_off": None, "seat": None, "why": ""}
    if not bridges:
        out["why"] = "no floor between part and frame in the cut heights"
        return out
    f_in = 1.0 if job.units == "inch" else 25.4
    tz, ops = HOLD_Z_TOL_INCH * f_in, []
    B = [(np.asarray(b["bbox_min"], float), np.asarray(b["bbox_max"], float), "XYZ".index(b.get("axis", "Z")),
          b.get("thin_faces") or []) for b in bridges]
    for si, st in enumerate(job.setups):
        R, t = st.matrix[:3, :3], st.matrix[:3, 3]
        for f in st.nc_files:
            try:
                prog, segs = parse_files([f], job_units=job.units), segment_nc(f)
            except (OSError, ValueError) as e:
                out["why"] = f"{getattr(f, 'name', f)} could not be read ({e})"
                return out
            for seg in segs:
                mv = [m for m in prog.moves if seg["first_line"] <= m.line <= seg["last_line"]
                      and m.kind in ("feed", "arc") and 0 < m.feed < RAPID_FEED * f_in]
                if not mv:
                    continue
                W = np.array([x for m in mv for x in (m.start, tuple((a + b) / 2 for a, b in zip(m.start, m.end)), m.end)], float)
                P = (W - t) @ R                      # work coordinates -> part coordinates
                rad = max((job.tools[m.tool].radius for m in mv if m.tool in job.tools), default=0.0)
                at = False
                for lo, hi, a, thin in B:
                    lat = [k for k in (0, 1, 2) if k != a]
                    over = np.all((P[:, lat] >= lo[lat] - rad) & (P[:, lat] <= hi[lat] + rad), axis=1)
                    level = (np.abs(P[:, a] - lo[a]) <= tz) | (np.abs(P[:, a] - hi[a]) <= tz)
                    for z in thin:
                        level |= np.abs(P[:, a] - float(z)) <= tz
                    at = at or bool((over & level).any())
                ops.append({"setup": st.name, "op": seg["name"], "file": seg["file"], "line": seg["first_line"],
                            "tool": next((m.tool for m in mv), None), "last_cut_line": int(mv[-1].line),
                            "_at": at, "_si": si})
    last = max((i for i, o in enumerate(ops) if o["_at"]), default=None)
    if last is None:
        out["why"] = "no operation has a cutting pass level with a face of the tabs or the skin, over them"
        return out
    pub = lambda o: {k: v for k, v in o.items() if not k.startswith("_")}
    out["release"], out["after"] = pub(ops[last]), [pub(o) for o in ops[last + 1:]]
    st = job.setups[ops[last]["_si"]]
    z = np.concatenate([st.to_wcs(np.array([lo, hi]))[:, 2] for lo, hi, _, _ in B])
    out["z0_off"] = None if abs(float(z.min())) <= tz else round(float(-z.min()), 4)
    hd = st.holding
    out["seat"] = "not said" if hd is None else "fixture" if hd.get("fixture") else "soft_jaws" if hd.get("soft_jaws") else None
    try:
        out["proof"] = release_proof(job, out["release"])
    except Exception as exc:        # never lose the hold check: the proof is then not checked, and says so
        out["proof"] = {"status": "crashed", "stops": [], "why": f"{type(exc).__name__}: {exc}"}
    return out


# ---- which tool a measuring stop proves, against the tool that leaves the tabs or the skin (shop practice
# 7i). The thickness left is one programmed Z of ONE tool against the face the part lies on. A stop where the
# operator measures a cut proves the tool that made that cut. When the work offset is corrected there, every tool
# moves by that tool's length error: a release pass by another tool is then off by it, and no term of `hold_need`
# covers that. What is read: the M0 / M1 of the release setup's programs that carry a message for the operator
# (comment lines directly ahead of the stop; M9, M5 and a retract may stand between; the comment that names an
# operation is not a message), the tool whose cutting move comes last before each, and what the message says is
# corrected (a work offset, or a tool length).
STOP_OFFSET_RE = re.compile(r"\bG5[4-9]\b|\bG154\b|\bG11[0-9]\b|\bG12[0-9]\b|WORK\s*(?:OFFSET|ZERO|Z\b)|\bWCS\b|"
                            r"FIXTURE\s*OFFSET|\bZ\s*(?:ZERO|OFFSET)", re.I)
STOP_LENGTH_RE = re.compile(r"\bH\s*\d+\b|TOOL\s*(?:LENGTH|OFFSET)|LENGTH\s*(?:OFFSET|WEAR)|\bWEAR\b", re.I)
# A stop proves a tool's length only when its message says that a height that tool cut is measured: a measuring
# word and a word for a dimension along the tool axis. "CLEAR THE CHIPS", "CHECK PART" or a measured width after
# the release tool's own cut prove nothing of its length [judgment: the words a stop message uses for it].
STOP_MEASURES_RE = re.compile(r"MEASUR|\bMIC\b|MICROMET|\bGAU?GE|CALIPER|INDICAT|\bPROBE|\bCHECK\b|EXPECT|"
                              r"\bPROVES\s+T\s*\d+", re.I)
STOP_HEIGHT_RE = re.compile(r"FLOOR|DEPTH|\bDEEP\b|THICK|\bSTEP\b|HEIGHT|\bSKIN\b|\bTABS?\b|\bWEB\b|\bTALL\b|\bLEVEL\b", re.I)
_STOP_NAMES_RE = re.compile(r"\b[HT]\s*(\d+)\b", re.I)
_STOP_BETWEEN_RE = re.compile(r"(?:N\d+\s*)?(?:(?:M0?[59]|M0?8|G53|G28|G91|G90|G0?0|[XYZ]-?[\d.]+)\s*)+", re.I)


def nc_stops(path, moves=None, units: str = "inch") -> list[dict]:
    """The stops of one posted program that carry a message: [{"file", "line", "code", "message", "tool": the tool
    whose cutting move comes last before the stop (None: nothing has cut yet), "cut_line", "corrects": "offset" |
    "length" | None from the words of the message, "names": the tool and length-offset numbers the message names
    (T2, H2), "measures": whether the message says that a height a tool cut is measured}]. A bare M1 ahead of a
    tool change has no message and is not listed."""
    from .gcode import parse_files
    from .segments import RAPID_FEED
    path = Path(path)
    lines = path.read_text(errors="replace").splitlines()
    if moves is None:
        moves = parse_files([path], job_units=units).moves
    f_in = 1.0 if units == "inch" else 25.4
    cuts = [(m.line, m.tool) for m in moves if m.kind in ("feed", "arc") and 0 < m.feed < RAPID_FEED * f_in]
    out = []
    for i, raw in enumerate(lines):
        code = re.sub(r"\([^)]*\)", " ", raw).upper()
        m = re.search(r"\bM0?([01])\b(?!\d)", code)
        if not m or re.search(r"\bM0?6\b", code):
            continue
        msg = [x.strip() for x in re.findall(r"\(([^)]*)\)", raw)]
        k = i - 1
        while k >= 0:
            s = lines[k].strip()
            if not s:
                break
            if re.fullmatch(r"\([^)]*\)", s):
                if k == 0 or not lines[k - 1].strip():
                    break                           # the comment that names the operation
                msg.insert(0, s[1:-1].strip())
            elif not _STOP_BETWEEN_RE.fullmatch(s):
                break
            k -= 1
        msg = [x for x in msg if x]
        if not msg:
            continue
        before = [c for c in cuts if c[0] < i + 1]
        text = " / ".join(msg)
        out.append({"file": path.name, "line": i + 1, "code": "M0" + m.group(1), "message": text,
                    "tool": before[-1][1] if before else None, "cut_line": before[-1][0] if before else None,
                    "corrects": "offset" if STOP_OFFSET_RE.search(text) else "length" if STOP_LENGTH_RE.search(text) else None,
                    "names": sorted({int(n) for n in _STOP_NAMES_RE.findall(text)}),
                    "measures": bool(STOP_MEASURES_RE.search(text) and STOP_HEIGHT_RE.search(text))})
    return out


def release_proof(job, rel: dict | None) -> dict:
    """Whether a stop ahead of the pass that leaves the tabs or the skin proves the tool that makes it.
    {"status": "proven" (a stop whose message says a height is measured follows a cut of that tool, before its last
    pass, and no stop of another tool after it moves that tool) | "other_tool_offset" (a stop after another
    tool's cut corrects the work offset, or the release tool's own length, with no proof of the release tool
    after it: FAIL) | "other_tool_length" (the other tools' stops correct their own tool's length) | "not_said"
    (what is corrected at a stop of another tool, or which tool's length, is not in its message: NOT CHECKED) |
    "own_not_said" (a stop follows the release tool's own cut and its message does not say that a height it cut
    is measured: NOT CHECKED) | "no_stop" | "no_release", "stops": nc_stops() rows ahead of the release, "by":
    the stop that decides, "moves": "offset" | "length" for other_tool_offset}."""
    from .gcode import parse_files
    if not rel:
        return {"status": "no_release", "stops": []}
    st = next((s for s in job.setups if s.name == rel["setup"]), None)
    stops = []
    for f in (st.nc_files if st else []):
        rows = nc_stops(f, parse_files([f], job_units=job.units).moves, job.units)
        if Path(f).name == rel["file"]:
            stops += [r for r in rows if r["line"] < int(rel.get("last_cut_line") or rel["line"])]
            break
        stops += rows
    out = {"status": "no_stop", "stops": stops, "by": None}
    if not stops:
        return out
    T = rel["tool"]

    def moved(r):
        """What a correction at a stop after ANOTHER tool's cut does to the release tool."""
        if r["tool"] == T:
            return None
        if r["corrects"] == "offset":
            return "offset"                      # every tool moves by that tool's length error
        if r["corrects"] == "length":
            if T in r["names"]:
                return "length"                  # the release tool's own length set from another tool's cut
            return None if r["tool"] in r["names"] else "not_said"      # its own length; or whose is not said
        return "not_said"
    own = [i for i, r in enumerate(stops) if r["tool"] == T]
    proving = [i for i in own if stops[i]["measures"]]
    # a proof holds from its stop on: what another tool's stop corrects AFTER it moves the proven tool again
    later = [(moved(r), r) for r in (stops[proving[-1] + 1:] if proving else stops)]
    hit = [(how, r) for how, r in later if how in ("offset", "length")]
    if hit:
        return dict(out, status="other_tool_offset", by=hit[-1][1], moves=hit[-1][0])
    unsaid = [r for how, r in later if how == "not_said"]
    if proving:
        if unsaid:
            return dict(out, status="not_said", by=unsaid[-1], after_proof=stops[proving[-1]])
        return dict(out, status="proven", by=stops[proving[-1]])
    if unsaid:
        return dict(out, status="not_said", by=unsaid[-1])
    if own:
        return dict(out, status="own_not_said", by=stops[own[-1]])
    return dict(out, status="other_tool_length", by=stops[-1])


def _hold_findings(sc: dict, fl: dict) -> None:
    """The thickness of declared tabs or a skin against `hold_need`: failures and warnings with the numbers."""
    fr, hd = sc["frame"], fl.get("hold") or {}
    u, d, br = sc.get("units", ""), fr.get("declared") or {}, fl["bridges"]
    f = 1.0 if u.startswith("in") else 25.4
    dt = d.get("thickness")
    if dt is None:
        return
    t = min([dt] + [b["thickness"] for b in br])
    aft, rel = hd.get("after") or [], hd.get("release")
    tabs = fr["hold"] == "tabs"
    need, words = hold_need(u, bool(aft) and tabs)      # a skin holds all round: a cut after it is a warning below
    what, are = ("tabs", "are") if tabs else ("skin", "is")
    fr["hold_check"] = {"thickness": t, "need": round(need, 5), "sum": words, "release": rel, "after": aft,
                        "z0_off": hd.get("z0_off"), "seat": hd.get("seat"), "why": hd.get("why", "")}
    name = lambda o: f"'{o['op']}' (T{o['tool']}, {o['setup']}, {o['file']} line {o['line']})"
    if aft and tabs and t < need - 1e-4 * f:
        last, _ = hold_need(u, False)
        sc["failures"].append(
            f"scrap frame: {len(aft)} operation(s) STILL CUT AFTER THE PART IS ON ITS {what.upper()}: "
            + "; ".join(name(o) for o in aft[:4]) + (", ..." if len(aft) > 4 else "")
            + f". The tabs are {t:g} {u} thick, left by {name(rel)}; a part that is still cut needs {need:g} "
              f"({words}): at {t:g} it is {(t / need) ** 3:.2f} times as stiff (thickness cubed) and a tab torn by a chip "
              f"leaves it loose under the cutter. Put the outline last (the edge it leaves is broken before it, in the "
              f"solid frame: shop practice), or leave {need:g}; with nothing after, {last:g} holds")
    elif t < need - 1e-4 * f:
        sc["failures"].append(
            f"scrap frame: the {what} {are} {t:g} {u} thick, under what the sum allows: {need:g} = {words} "
            f". The thickness is a Z of one tool against the face the part lies on, and "
            f"those errors come off it: at {t:g} a part can come loose under the outline pass. Leave {need:g} or more")
    if aft and not tabs:
        sc["warnings"].append(f"scrap frame: {len(aft)} operation(s) cut after the skin is all that holds the part: "
                              + "; ".join(name(o) for o in aft[:4]) + (", ..." if len(aft) > 4 else "")
                              + ". A skin backed all round carries an edge break; anything heavier belongs before the outline "
                                "")
    pf = hd.get("proof") or {}
    fr["release_proof"] = pf
    if rel is not None and pf.get("status") not in (None, "no_release"):
        by = pf.get("by") or {}
        the = f"the {what} ({t:g} {u})"
        left = f"T{rel['tool']} ('{rel['op']}', {rel['file']}:{rel['line']})"
        stop = (f"the stop at {by.get('file')}:{by.get('line')} ({by.get('code')}: {str(by.get('message'))[:90]})"
                if by else "")
        cut = f"a cut of T{by.get('tool')}" if by.get("tool") is not None else "no cut"
        how = (f"a first release pass by T{rel['tool']} left high with the stop after it (measure the floor it leaves, "
               f"then the final pass), or T{rel['tool']} touched on a gauge block standing on the seat before part 1 and "
               f"after every refit")
        if pf["status"] == "proven":
            sc["sheet"].append(f"- {the} is left by {left}; {stop} follows T{rel['tool']}'s own cut: what is "
                               f"measured there proves the tool that makes the release")
        elif pf["status"] == "other_tool_offset":
            what_moves = (f"corrects the length of T{rel['tool']} from it" if pf.get("moves") == "length"
                          else "corrects the work offset")
            why = (f"T{rel['tool']}'s length set from a floor T{by.get('tool')} cut carries T{by.get('tool')}'s length "
                   f"error into the release pass" if pf.get("moves") == "length" else
                   f"A work offset moved for T{by.get('tool')}'s length error moves the release pass of "
                   f"T{rel['tool']} by the same amount")
            sc["failures"].append(
                f"scrap frame: {stop} follows {cut} and {what_moves}; {the} is left by {left}, which no "
                f"stop proves after it. {why}: that comes off the {what} on top of the {HOLD_INCH['tool'] * f:g} the "
                f"sum allows for T{rel['tool']}'s own length. Prove the tool that makes the release: {how}; or correct "
                f"the length of T{by.get('tool')} at that stop (as 'H{by.get('tool')}'), not the work offset and not "
                f"another tool's length")
        elif pf["status"] == "not_said":
            unsaid = ("which tool's length is corrected" if by.get("corrects") == "length" else "what is corrected")
            sc.setdefault("not_checked", []).append(
                f"scrap frame: {stop} follows {cut}; {the} is left by {left}. Whether a correction made at that stop "
                f"moves the release pass was NOT CHECKED: its message does not say {unsaid}. Say it in the "
                f"stop message (the work offset, as 'G54 Z', or the tool's own length, as 'H{by.get('tool')}'), or prove "
                f"T{rel['tool']}" + (" after it" if pf.get("after_proof") else "") + f": {how}")
        elif pf["status"] == "own_not_said":
            sc.setdefault("not_checked", []).append(
                f"scrap frame: {stop} follows T{rel['tool']}'s own cut; {the} is left by {left}. Whether that stop "
                f"proves T{rel['tool']} was NOT CHECKED: its message does not say that a height T{rel['tool']} cut is "
                f"measured (a floor, a depth, a step, a thickness). Say what is measured and the number to expect in "
                f"the stop message (as 'MEASURE THE FLOOR THIS TOOL LEFT - EXPECT .030'), or prove T{rel['tool']}: {how}")
        elif pf["status"] == "crashed":
            sc.setdefault("not_checked", []).append(
                f"scrap frame: which tool the stops ahead of the release pass prove was NOT CHECKED "
                f"({pf.get('why')}); {the} is left by {left}")
        else:
            said = (f"{stop} follows {cut} and proves that tool only" if by else "no stop in the program measures a cut ahead of it")
            sc["sheet"].append(
                f"- {the} is left by {left}; {said}. The length of T{rel['tool']} is not proven by the program: the "
                f"thickness allows {HOLD_INCH['tool'] * f:g} for it. Thinner than that sum needs {how}")
    if rel is None and hd.get("why") and br:
        sc["warnings"].append(f"scrap frame: WHICH OPERATION LEAVES THE {what.upper()} WAS NOT FOUND ({hd['why']}): whether "
                              f"anything cuts after it is NOT JUDGED. With a cut after it they need {hold_need(u, True)[0]:g} {u}")
    if hd.get("z0_off") is not None:
        sc["warnings"].append(
            f"scrap frame: Z zero of '{rel['setup']}' is {hd['z0_off']:g} {u} above the lower face of the {what}, so "
            f"the thickness left is that height less a programmed Z: a work offset or a tool length moved to bring the "
            f"part's thickness in moves it by the same amount, and at the low limit of the part's thickness nothing may be left. "
            f"Add the thickness tolerance band to {need:g}, or put Z zero on the face the part lies on")
    if hd.get("seat"):
        h = HOLD_INCH
        on = (f"the holding of '{rel['setup']}' is not described; if the part lies on a seat a tool cut (a fixture plate, soft jaws)"
              if hd["seat"] == "not said" else f"the part lies on a seat a tool cut ({hd['seat'].replace('_', ' ')})")
        sc["warnings"].append(
            f"scrap frame: {on}: add that tool's length, "
            f"{h['tool'] * f:g}, and for a fixture that left the vise since its seat was cut {h['seat'] * f:g} more "
            f"({need + (h['tool'] + h['seat']) * f:g} {u} in all), unless Z zero is touched off on the seat itself after "
            f"the fixture is in and the sheet says so")


def apply_heights(sc: dict | None, fl: dict | None) -> None:
    """`floors_by_height` into the scrap report of a frame declared on tabs or a skin (`_heights`), then the thickness
    of those tabs or that skin against what it must be (`_hold_findings`). A cut that goes through is the failure
    there; the thickness of what is not left is not judged on top of it."""
    fr = (sc or {}).get("frame")
    if not fr or fr.get("hold") in (None, "free") or fl is None or sc.get("status") == "not_judged":
        return
    _heights(sc, fl)
    if fr.get("state") != "cut_through":
        _hold_findings(sc, fl)
    sc["status"] = "fail" if sc["failures"] else sc["status"]


def _heights(sc: dict, fl: dict) -> None:
    """Put `floors_by_height` into the scrap report of a frame declared on tabs or a skin.
    - The voxel check saw the bridges: one line with the thickness the heights give.
    - It saw none and the frame shows as free (a tab under one voxel that holds no voxel centre, or no tab at all):
      the heights decide. Bridges there: listed and judged (count, width; thicker than declared is a warning),
      the "NO bridge is seen" warning goes. None, in a kerf wide enough to judge: FAIL, the cut goes through and
      nothing declared holds the part. A kerf too narrow to judge: the warning stays, with that reason."""
    fr = (sc or {}).get("frame")
    if not fr or fr.get("hold") in (None, "free") or fl is None or sc.get("status") == "not_judged":
        return
    u, cell, d, br = sc.get("units", ""), fl["cell"], fr.get("declared") or {}, fl["bridges"]
    fr["by_height"] = fl
    tabs = fr["hold"] == "tabs"
    how = f"the cut heights of the Z-map (exact along the tool axis, cells of {cell:g} {u} across)"
    where = "; ".join(f"at {_box_txt(b['bbox_min'], b['bbox_max'])} {b['width']:.3g} wide, {b['thickness']:.4g} thick"
                      for b in br[:8]) + (", ..." if len(br) > 8 else "")
    if fr.get("bridges"):
        if br:
            sc["lines"].append(f"by {how}: {len(br)} floor(s) between part and frame, {where}")
        return
    if fr.get("state") != "free":
        return
    said = [w for w in sc["warnings"] if "NO bridge is seen" in w]
    fr_txt = (f"{d.get('count')} tab(s) {d.get('width'):g} wide x {d.get('thickness'):g} thick" if tabs
              else f"a skin {d.get('thickness'):g} thick")
    note = f" ({fr['note']})" if fr.get("note") else ""
    if br:
        sc["warnings"] = [w for w in sc["warnings"] if w not in said]
        sc["sheet"] = [x for x in sc["sheet"] if "thinner than the" not in x]
        sc["lines"].append(
            f"frame{note}: the declared {fr['hold']} are thinner than the {sc.get('voxel', cell):g} voxel and do not "
            f"show in the 3D check, where the frame looks free. By {how} the frame is held: {len(br)} floor(s) "
            f"between part and frame, {where}")
        fr["state"] = "held"
        thick = max(b["thickness"] for b in br)
        if thick > d.get("thickness", 0) + 0.001 * (1.0 if u.startswith("in") else 25.4):
            sc["warnings"].append(f"scrap frame: the {fr['hold']} are {thick:.4g} {u} thick by the cut heights, "
                                  f"declared {d.get('thickness'):g}: declare what the program leaves")
        if tabs:
            limit_w = d["width"] * (1 + TAB_WIDTH_MARGIN_PCT / 100) + TAB_WIDTH_MARGIN_VOXELS * cell
            if len(br) > d["count"]:
                sc["failures"].append(f"scrap frame: {len(br)} floors join the frame to the part by the cut heights, "
                                      f"{d['count']} tab(s) declared: {where}")
            for b in br:
                if b["width"] > limit_w:
                    sc["failures"].append(
                        f"scrap frame: the floor at {_box_txt(b['bbox_min'], b['bbox_max'])} is {b['width']:.4g} {u} "
                        f"wide at the middle of the gap between part and frame, declared tab width {d['width']:g} "
                        f"(limit {limit_w:.4g}): not a tab")
            if len(br) < d["count"]:
                sc["warnings"].append(f"scrap frame: {len(br)} of {d['count']} declared tab(s) are in the cut heights: {where}")
            sc["sheet"].append(f"- bench: break {len(br)} tab(s) and file the witness{note}: {where}. Declared "
                               f"{d['count']} x {d['width']:g} wide x {d['thickness']:g} thick")
        else:
            sc["sheet"].append(f"- bench: cut the skin and deburr the edge{note}: skin {thick:.4g} {u} thick "
                               f"(declared {d.get('thickness'):g}) between part and frame")
    elif fl.get("joined_cells"):
        sc["warnings"] = [w + f" By {how} stock does join the part to the rest ({fl['joined_cells']} columns beyond "
                          f"the part's outline hang on it), but not as a floor of {fl['limit']:g} {u} or less from "
                          f"part to frame that could be measured: the part is not shown cut free, and the {fr['hold']} "
                          f"as declared are not shown either. Look at the pass heights" if w in said else w
                          for w in sc["warnings"]]
    elif fl["open_cells"] and fl["frame_cells"]:
        sc["warnings"] = [w for w in sc["warnings"] if w not in said]
        sc["sheet"] = [x for x in sc["sheet"] if "thinner than the" not in x]
        st = fl.get("stubs") or []
        if st:
            gaps = sorted(b["gap"] for b in st)
            why = (f"the floors the program leaves stand on the frame and STOP SHORT OF THE PART, cut through for "
                   f"{gaps[0]:.3g}{'' if gaps[-1] - gaps[0] < cell else f'..{gaps[-1]:.3g}'} {u} beside it (an edge "
                   f"break cut along the outline from the other side makes a groove as deep as its width + tip "
                   f"offset; an outline pass can do it too). By {how}: {len(st)} thin floor(s), "
                   + "; ".join(f"at {_box_txt(b['bbox_min'], b['bbox_max'])} {b['thickness']:.4g} thick, {b['gap']:.3g} "
                               f"from the part" for b in st[:6]) + (", ..." if len(st) > 6 else ""))
        else:
            why = (f"by {how} no floor is left between the part and the frame anywhere ({fl['open_cells']} columns of "
                   f"the kerf are cut through, none holds "
                   f"{HEIGHT_EPS_INCH if u.startswith('in') else HEIGHT_EPS_INCH * 25.4:g} or more)")
        sc["failures"].append(
            f"scrap frame{note}: {fr_txt} declared, but THE CUT GOES THROUGH: {why}. Nothing declared holds the part "
            f"when the outline comes free: leave the {fr['hold']} joined to the part (check the heights of the passes "
            f"by their numbers), or declare the frame without them and say what holds the part")
        fr["state"] = "cut_through"
    else:
        sc["warnings"] = [w + f" The cut heights of the Z-map could not settle it either: the kerf is under "
                          f"{2 * WALL_CELLS + 1:g} cells of {cell:g} {u} wide" if w in said else w for w in sc["warnings"]]
    sc["status"] = "fail" if sc["failures"] else sc["status"]


def markdown_lines(sc: dict | None) -> list[str]:
    if not sc:
        return []
    L = ["## Declared scrap (job.json `scrap`: not judged as leftover; "
         + ("NOT JUDGED" if sc.get("status") == "not_judged" else f"{sc.get('waived_volume', 0):.4g} {sc.get('units', '')}3 waived") + ")"]
    L += [f"- FAIL: {x}" for x in sc.get("failures") or []]
    L += [f"- {x}" for x in sc.get("lines") or []]
    L += [f"- warning: {x}" for x in sc.get("warnings") or []]
    return L + [""]


# ---- faces of the carried stock that a later setup sits on, is clamped on or is located by
# Scrap is "not judged as leftover". That is right for metal nobody touches again and wrong for a face of it that
# the next setup uses: a frame top with ridges on it is the seat of the flipped slab. So every setup after the first
# has the faces of the stock it is loaded on judged as faces the cut left, declared scrap or not: the lowest face
# (the seat), the two faces across the vise jaws inside the grip, the face at the stop. On each: what the stock
# bears on is its outermost level. Where that holds a face of the part (3 x 3 cells or more), the part carries and
# the comparison with the model judges it. Else it is stock that is not the part, and it FAILS with place, height
# and area when it stands proud of a face: when a level with more area lies within SEAT_BAND behind it (ridges, a
# step, cusps, a raw strip a face pass missed), or when it is nothing but slivers under 3 cells wide. Measured on the
# heights the Z-map carries (exact along the axis a setup cut; one cell across). Faces nothing later touches stay
# scrap. Where the stock sits: on a fixture plate at its top_z when the holding has one (stock that reaches lower
# hangs in its reliefs), at holding seat_z when the stock has a face there, else on its lowest face. When that
# lowest face is under SEAT_SMALL of the biggest face that looks down, the stock cannot rest on it alone (fins in a
# relief, a boss between the parallels): the biggest face is judged as the seat too.
SEAT_BAND_INCH = 0.1             # a bigger face up to this far behind what the stock bears on: that is the face
SEAT_PROUD_INCH = 0.001          # levels closer than this are one plane
SEAT_MIN_CELLS = 2               # a single proud cell does not fail
SEAT_SMALL = 0.1                 # a lowest face under this share of the biggest downward face does not carry alone
VISE_INCH = {"jaw_height": 1.75, "jaw_width": 6.0, "stop_size": 0.5}     # used when the job's holding does not say
_WAX = "XYZ"


def _plane(h: np.ndarray, eps: float):
    """(lo, hi) of the level that holds the most cells: heights within eps of their neighbour are one level."""
    v = np.sort(h)
    cuts = np.nonzero(np.diff(v) > eps)[0]
    st, en = np.r_[0, cuts + 1], np.r_[cuts + 1, len(v)]
    k = int(np.argmax(en - st))
    return float(v[st[k]]), float(v[en[k] - 1])


def _judge_face(job, column, setup, tris, name, d, x1, region=None, ceil=None, skip=None, plane=None) -> dict:
    """One face of the stock as loaded in `setup`, seen from outside along WCS direction d (unit axis vector that
    points from the stock to what it bears on). region: list of {wcs axis: (lo, hi)} boxes on the face, None = all
    of it. ceil: stock that reaches further out along d than this is left out (it hangs beside what the stock
    bears on). skip: reliefs of a fixture plate, [{"box": [x0, x1, y0, y1, ..]} | {"cyl": [x, y, r, ..]}] in WCS:
    the cells over them bear on nothing. "big" = the level that holds the most cells (view height, area).
    plane: (lo, hi) view heights: the stock sits on the level with the most cells in that range, not on its
    outermost level. Stock that is not the part and stands up to SEAT_BAND proud of that level FAILS; faces of the
    part proud of it carry the stock when they are SEAT_SMALL of the level or more (stock below them does not
    touch), else they hang beside it; stock further out than SEAT_BAND hangs beside it ("beyond"). Returns {"face", "state": none | part | ok | fail, "at" (WCS coordinate of the plane), areas, "proud"}."""
    from . import stock_sim, zmap
    from .job import Setup
    f_in = 1.0 if job.units == "inch" else 25.4
    band, thr, eps, res, u = SEAT_BAND_INCH * f_in, SEAT_PROUD_INCH * f_in, HEIGHT_EPS_INCH * f_in, float(column.res), job.units
    d, x1 = np.array(d, float), np.array(x1, float)
    Q = np.eye(4)
    Q[:3, :3] = np.array([x1, np.cross(d, x1), d])
    vs = Setup(name=f"{setup.name} {name}", nc_files=[], matrix=Q @ setup.matrix)
    lo, hi = job.stock_box_wcs(vs)
    m = job.sim["margin"]
    g = zmap.Grid(lo[0] - m, lo[1] - m, hi[0] + m, hi[1] + m, res)
    H, far, quant = column.start(vs, g)
    with np.errstate(invalid="ignore"):
        mat = (H > zmap.AIR * 0.5) & (H > far + 1e-9)
    xs, ys = g.centers()
    X, Y = np.meshgrid(xs, ys)
    W = X[..., None] * Q[0, :3] + Y[..., None] * Q[1, :3]          # WCS coordinates of the cells (the two in the face)
    ia = int(np.argmax(np.abs(d)))
    sd = float(d[ia])
    out = {"face": name, "dir": ("+" if sd > 0 else "-") + _WAX[ia], "state": "none", "cell": res}
    if mat.any():
        out["outer"] = round(sd * float(H[mat].max()), 5)
    reg = np.ones(H.shape, bool)
    if region:
        reg[:] = False
        for box in region:
            one = np.ones(H.shape, bool)
            for ax, (a, b) in box.items():
                one &= (W[..., ax] >= a) & (W[..., ax] <= b)
            reg |= one
    for q in skip or []:
        try:
            if "box" in q:
                b = [float(v) for v in q["box"][:4]]
                reg &= ~((W[..., 0] >= b[0]) & (W[..., 0] <= b[1]) & (W[..., 1] >= b[2]) & (W[..., 1] <= b[3]))
            elif "cyl" in q:
                c = [float(v) for v in q["cyl"][:3]]
                reg &= ~((W[..., 0] - c[0]) ** 2 + (W[..., 1] - c[1]) ** 2 <= c[2] ** 2)
        except (TypeError, ValueError, IndexError):
            pass
    sel = mat & reg
    a2 = res * res
    if ceil is not None:
        out["beyond"] = {"area": round(float((sel & (H > ceil)).sum()) * a2, 4),
                         "to": round(sd * float(H[sel].max()), 5) if sel.any() else None}
        sel &= H <= ceil
    if not sel.any():
        return out
    z1 = float(H[sel].max())                       # the outermost level: what the stock bears on
    out["outer"] = round(sd * z1, 5)
    b_lo, b_hi = _plane(H[sel], eps)
    out["big"] = {"h": b_hi, "at": round(sd * b_hi, 5),
                  "area": round(float((sel & (H >= b_lo - eps) & (H <= b_hi + eps)).sum()) * a2, 4)}
    is_part = np.zeros(H.shape, bool)
    if tris is not None:
        P = g.empty()
        zmap.raster_top(P, g.x0, g.y0, g.res, np.ascontiguousarray(vs.to_wcs(tris.reshape(-1, 3)).reshape(-1, 3, 3)))
        is_part = (P > zmap.AIR * 0.5) & (H - P <= job.tol["leftover"])
    raw = np.abs(H - hi[2]) < 1e-7
    k3 = np.ones((3, 3), bool)

    def failed(stock, p_hi, on, over, sliver, coarse):
        lab, n = ndimage.label(stock, structure=k3)
        cnt = np.bincount(lab.ravel())[1:]
        iy, ix = np.nonzero(lab == int(cnt.argmax()) + 1)
        Rm, t = setup.matrix[:3, :3], setup.matrix[:3, 3]
        c = np.array([[g.x0 + (ix.min() if p else ix.max() + 1) * res, g.y0 + (iy.min() if q else iy.max() + 1) * res, z]
                      for p in (0, 1) for q in (0, 1) for z in (p_hi, float(H[iy, ix].max()))]) @ Q[:3, :3]
        cp = (c - t) @ Rm
        out.update(state="fail", at=round(sd * p_hi, 5), area=round(float(on.sum()) * a2, 4),
                   part_area=round(float((on & is_part).sum()) * a2, 4))
        out["stock_area"] = round(out["area"] - out["part_area"], 4)
        out["raw_area"] = round(float((on & raw & ~is_part).sum()) * a2, 4)
        out["proud"] = {"cells": int(stock.sum()), "area": round(float(stock.sum()) * a2, 4), "places": int(n),
                        "max": round(float(over), 5), "raw": bool(raw[stock].all()), "sliver": bool(sliver),
                        "known_to_cell": coarse, "wcs_min": _r(c.min(axis=0)), "wcs_max": _r(c.max(axis=0)),
                        "part_min": _r(cp.min(axis=0)), "part_max": _r(cp.max(axis=0))}
        return out

    if plane is not None:
        inb = sel & (H >= plane[0]) & (H <= plane[1])
        if not inb.any():
            return out
        p_lo, p_hi = _plane(H[inb], eps)
        on = sel & (H >= p_lo - eps) & (H <= p_hi + thr)
        cand = sel & (H > p_hi + thr) & (H <= p_hi + band)
        off = sel & (H > p_hi + band)
        out["beyond"] = {"area": round(float(off.sum()) * a2, 4), "to": round(sd * float(H[off].max()), 5) if off.any() else None}
        pp = cand & is_part
        carries = bool(pp.any()) and float(pp.sum()) >= SEAT_SMALL * float(on.sum())
        z_c = float(H[pp].max()) if carries else p_hi
        # a cell beside a proud face of the part is that face's own edge (the two rasters differ by a cell there)
        stock = cand & ~is_part & ~ndimage.binary_dilation(pp, structure=k3) & (H > z_c + thr)
        out.update(at=round(sd * p_hi, 5), area=round(float(on.sum()) * a2, 4),
                   part_area=round(float((on & is_part).sum()) * a2, 4), stock_area=round(float((on & ~is_part).sum()) * a2, 4),
                   raw_area=round(float((on & ~is_part & raw).sum()) * a2, 4),
                   known_to_cell_pct=round(100.0 * float((on & quant).sum()) / max(1, int(on.sum())), 1), state="ok")
        if pp.any():
            out["part_proud"] = {"area": round(float(pp.sum()) * a2, 4), "max": round(float(H[pp].max()) - p_hi, 5),
                                 "carries": carries}
        if int(stock.sum()) < SEAT_MIN_CELLS:
            if out["stock_area"] <= 0:
                out["state"] = "part"
            return out
        over = float(H[stock].max()) - p_hi
        coarse = bool(quant[stock].any() or quant[on].any())
        if coarse and over < 2 * res - 1e-9:
            out["not_told"] = {"area": round(float(stock.sum()) * a2, 4), "max": round(over, 5)}
            return out
        return failed(stock, p_hi, on, over, False, coarse)
    C = sel & (H >= z1 - thr + 1e-12)              # the contact: everything within SEAT_PROUD of the outermost level
    stock = C & ~is_part
    out.update(at=round(sd * z1, 5), area=round(float(C.sum()) * a2, 4), part_area=round(float((C & is_part).sum()) * a2, 4),
               stock_area=round(float(stock.sum()) * a2, 4), raw_area=round(float((stock & raw).sum()) * a2, 4),
               known_to_cell_pct=round(100.0 * float((C & quant).sum()) / max(1, int(C.sum())), 1), state="ok")
    wide = min(int(reg.any(axis=0).sum()), int(reg.any(axis=1).sum())) >= 5      # room for the sliver test
    if not stock.any():
        out["state"] = "part"
        return out
    if wide and ndimage.binary_opening(C & is_part, structure=k3).any():
        return out                                  # the part's own face carries; stock in the same plane is flush
    # the stock bears on material that is not a face of the part: is it a face, or something proud of one?
    behind = sel & ~C
    below = behind & (H >= z1 - band)
    plane = None                                    # the level behind the contact that holds the most cells
    if below.any():
        p_lo, p_hi = _plane(H[below], eps)
        on = below & (H >= p_lo - eps) & (H <= p_hi + eps)
        plane = (p_hi, on)
    sliver = wide and not ndimage.binary_opening(C, structure=k3).any()
    if plane is None and sliver and behind.any():   # slivers with nothing near behind them: the next face, however far
        p_lo, p_hi = _plane(H[behind], eps)
        plane = (p_hi, behind & (H >= p_lo - eps) & (H <= p_hi + eps))
    if plane is None:
        return out
    p_hi, on = plane
    over = z1 - p_hi
    coarse = bool(quant[stock].any() or quant[on].any())
    if not (sliver or int(on.sum()) > int(C.sum())) or int(stock.sum()) < SEAT_MIN_CELLS:
        return out
    if coarse and over < 2 * res - 1e-9:
        out["not_told"] = {"area": out["stock_area"], "max": round(over, 5)}
        return out
    return failed(stock, p_hi, on, over, sliver, coarse)


def _face_words(f: dict, u: str) -> str:
    """What the plane of a judged face is made of."""
    if f["stock_area"] <= 0:
        return f"the part's own face ({f['area']:.4g} {u}2): judged with the part against the model"
    kind = ("the RAW face of the blank, as it arrived" if f["raw_area"] >= 0.5 * f["stock_area"] else
            "a face an earlier setup cut that is NOT a face of the part (frame, skin or stock that comes off later)")
    return (f"{kind}, {f['stock_area']:.4g} {u}2"
            + (f", with {f['part_area']:.4g} {u}2 of the part's own face in the same plane" if f["part_area"] > 0 else ""))


def seat_faces(job, column, setup, tris) -> dict:
    """The faces of the carried stock that `setup` sits on, is clamped on and is stopped against, judged BEFORE the
    setup cuts (the column stock then holds what the setups before it left). See the block comment above.
    setup.holding (job.json setups[i].holding, WCS): parallel_y [[y0, y1], ..] = the stock rests only there;
    seat_z = said seat (compared); parallels / jaw_height / jaw_width / jaw_centre_x = the grip of the vise jaws;
    stop "-X" | "+X" | {side, y, top_z} with stop_size; soft_jaws or fixture: no vise jaws to judge."""
    f_in = 1.0 if job.units == "inch" else 25.4
    u, res, thr, band = job.units, float(column.res), SEAT_PROUD_INCH * f_in, SEAT_BAND_INCH * f_in
    h = setup.holding or {}
    n = lambda v: f"{0.0 if abs(v) < 5e-5 else v:.4f}"
    row = {"setup": setup.name, "faces": [], "failures": [], "warnings": [], "lines": [], "sheet": [], "not_judged": []}
    bears = {"seat": ("The stock bears on that, not on the face: everything this setup cuts is off by it and the stock "
                      "can rock", "Cut the face to one plane in the setup that makes it (passes that overlap on the "
                      "flat of the tool), or load the stock on something else and say where (holding parallel_y)"),
             "clamp": ("The jaw closes on that, not on the face: it grips on a line and the stock can tip or shift",
                       "Mill that side to one plane in the setup that makes it, or set the stock so the jaws close on "
                       "one face only (holding parallels: the grip is the jaw height less the parallels)"),
             "stop": ("The stop touches that, not the face: X is off by it",
                      "Put the stop on one face (holding stop: y, top_z) or cut that end to one plane")}

    def say(f, role, where):
        row["faces"].append(f)
        if f["state"] == "none":
            row["not_judged"].append(f"{role}: no stock found {where}")
            return
        txt = f"{setup.name} {role} ({where}, WCS {f['dir'][1]}{n(f['at'])}): {_face_words(f, u)}"
        if f["state"] == "fail":
            p = f["proud"]
            what = ("RAW stock the earlier setups did not cut" if p["raw"] else "ridges, a step or cusps an earlier setup left")
            row["failures"].append(
                f"{setup.name} {role}: {p['area']:.4g} {u}2 of the carried stock in {p['places']} place(s) stands "
                f"{p['max']:.4f} {u} PROUD of the face ({where}, WCS {f['dir'][1]}{n(f['at'])}, {f['area']:.4g} {u}2): {what}"
                + (", narrower than 3 cells" if p["sliver"] else "")
                + f". Biggest at WCS X {p['wcs_min'][0]:.4g}..{p['wcs_max'][0]:.4g} Y {p['wcs_min'][1]:.4g}..{p['wcs_max'][1]:.4g} "
                f"Z {p['wcs_min'][2]:.4g}..{p['wcs_max'][2]:.4g} ({_box_txt(p['part_min'], p['part_max'])}). "
                f"{bears[role.split()[0]][0]}. "
                + ("Declared scrap does not cover a face a later setup uses. " if job.scrap else "")
                + bears[role.split()[0]][1]
                + (f". Known to one cell there: the height is {p['max']:.4f} within {res:g}" if p["known_to_cell"] else ""))
            txt += f": FAIL, {p['area']:.4g} {u}2 stands {p['max']:.4f} proud of it"
        elif f["state"] == "ok":
            txt += (f": nothing but it at that level, and no bigger face within {band:g} {u} behind it"
                    if f["part_area"] <= 0 else ": one plane with the part's face, nothing stands proud of it")
            if f["raw_area"] < 0.5 * f["stock_area"]:
                row["sheet"].append(f"- {setup.name} {role}: a cut face of the stock that is not a face of the part "
                                    f"({f['stock_area']:.4g} {u}2 at WCS {f['dir'][1]}{n(f['at'])}). The check found nothing "
                                    f"proud of it; burrs and chips on it are NOT judged: deburr and wipe it before loading")
        if f.get("not_told"):
            x = f["not_told"]
            txt += (f"; it stands {x['max']:.4f} proud of a bigger face that is KNOWN ONLY TO ONE CELL of {res:g} {u} "
                    f"(made by a setup along another axis): A STEP UNDER {2 * res:g} IS NOT JUDGED there")
        if f.get("known_to_cell_pct", 0) > 0 and f["state"] != "part":
            txt += f"; {f['known_to_cell_pct']:g}% of the face was made by a setup along another axis and is known to one cell only"
        row["lines"].append(txt)

    # the seat: the lowest face of the stock as loaded, or what stands on the parallels when their place is given
    py = h.get("parallel_y")
    region, where = None, "the lowest face of the stock as loaded"
    if isinstance(py, list) and py and all(isinstance(q, (list, tuple)) and len(q) == 2 for q in py):
        region = [{1: (float(min(q)), float(max(q)))} for q in py]
        where = "the lowest face over the parallels at Y " + ", ".join(f"{min(q):g}..{max(q):g}" for q in py)
    # a fixture plate: the stock lies on its top (holding seat_z is then the plate's own seat, as in the kit)
    fx = h.get("fixture") if isinstance(h.get("fixture"), dict) else None
    skip = [q for q in (fx or {}).get("reliefs") or [] if isinstance(q, dict)]
    if fx and isinstance(fx.get("box"), list) and len(fx["box"]) == 4 and region is None:
        region = [{0: (float(fx["box"][0]), float(fx["box"][1])), 1: (float(fx["box"][2]), float(fx["box"][3]))}]
    try:
        said = float(fx.get("top_z", 0.0)) if fx else float(h["seat_z"]) if "seat_z" in h else None
    except (TypeError, ValueError):
        said = None
    said_by = "the top of the fixture plate" if fx else "the said seat"
    judge = lambda **kw: _judge_face(job, column, setup, tris, "seat", (0, 0, -1), (1, 0, 0), region, skip=skip, **kw)
    seat = judge()
    hang = said is not None and seat["state"] != "none" and float(seat["outer"]) < said - band
    if hang:
        # stock reaches more than SEAT_BAND below the said seat: it hangs beside what the stock sits on (between
        # the parallels, in a relief). The face AT the said seat is judged; what stands up to SEAT_BAND proud of it
        # is judged with it, so a ridge cannot be declared away
        seat = judge(plane=(-said - band, -said + band))
        where = f"the face at {said_by} Z{n(said)}" + (where[len("the lowest face"):] if py and region else "")
        b = seat.get("beyond")
        if seat["state"] == "none":
            row["failures"].append(
                f"{setup.name} seat: the holding says the stock sits at Z{n(said)} ({said_by}), but the stock the "
                f"earlier setups left has no face within {band:g} {u} of that; its lowest face is at Z{n(seat['outer'])}. The "
                f"seat was NOT judged. Give the Z the stock really sits on (holding seat_z, fixture top_z, or leave "
                f"it out: the lowest face)")
        elif b and b["to"] is not None:
            row["lines"].append(
                f"{setup.name}: {b['area']:.4g} {u}2 of the stock reaches down to Z{n(b['to'])}, more than {band:g} {u} "
                f"below {said_by} Z{n(said)}: taken as hanging beside what the stock sits on. Whether it "
                f"clears the parallels, the vise or the reliefs of a plate is NOT JUDGED here")
    def proud_part(f):
        x = f.get("part_proud")
        if x and f["state"] != "none":
            row["lines"][-1] += (
                f". {x['area']:.4g} {u}2 of the part's own faces stand up to {x['max']:.4f} proud of it: "
                + ("the part carries the stock there, and stock that does not reach as far does not touch" if x["carries"] else
                   f"under {SEAT_SMALL:.0%} of the face, so taken as hanging beside what the stock sits on (in a relief, "
                   f"between the parallels). THAT THEY CLEAR IT IS NOT JUDGED"))

    say(seat, "seat", where)
    if seat["state"] == "none":
        return row
    proud_part(seat)
    zs = float(seat["at"])
    if seat["state"] == "fail" and fx:
        row["failures"][-1] += (". Stock over a relief of the plate bears on nothing: when the plate is relieved "
                                "there, give the reliefs (holding fixture reliefs)")
    elif region is None and seat["state"] == "fail":
        row["failures"][-1] += ". The whole lowest face was judged: holding parallel_y was not given"
    if said is not None and not hang and abs(said - zs) > thr:
        row["warnings"].append(
            f"{setup.name} seat: the holding says the stock sits at Z{n(said)} ({said_by}), the lowest face of the "
            f"stock as the earlier setups left it is at Z{n(zs)}: one of the two is not the seat"
            + (". Something stands between them: when the stock lies on a plate, say it (holding fixture: top_z)"
               if zs > said + band and not fx else ""))
    big = seat.get("big")
    if not hang and not (py and region) and seat["state"] != "fail" and big and big["h"] < -zs - band \
            and seat["area"] < SEAT_SMALL * big["area"] and h.get("soft_jaws") in (None, False):
        # the lowest face is a small share of the biggest face that looks down, which lies further back than
        # SEAT_BAND: the stock does not rest on the small one alone. The biggest face is judged as the seat too
        low_z, low_a = zs, seat["area"]
        alt = judge(plane=(big["h"] - thr, big["h"] + thr))
        alt["face"] = "seat, biggest face"
        nf = len(row["failures"])
        say(alt, "seat", "the biggest face of the stock that looks down")
        proud_part(alt)
        row["lines"][-1] += (f". The lowest face (Z{n(low_z)}, {low_a:.4g} {u}2) is under {SEAT_SMALL:.0%} of it and "
                             f"cannot carry the stock alone, so this face is judged as the seat as well. WHICH OF THE "
                             f"TWO THE STOCK SITS ON IS NOT KNOWN to the check: say it (holding fixture top_z, or "
                             f"parallel_y)")
        if len(row["failures"]) > nf:
            row["failures"][-1] += (
                f". The lowest face of the stock (Z{n(low_z)}, {low_a:.4g} {u}2) is under {SEAT_SMALL:.0%} of this "
                f"face, so the stock is taken to sit on this face (on a plate with the rest in its reliefs, or on "
                f"parallels with the rest between them). If it does not, say where it sits: holding fixture top_z, "
                f"or parallel_y")
        if alt["state"] != "none":
            zs = float(alt["at"])
    soft, fixture = h.get("soft_jaws") not in (None, False), h.get("fixture") not in (None, False)
    if not h:
        row["not_judged"].append("the faces the jaws close on and the face at the stop: how this setup is held is not in "
                                 "the checks job (job_extra holding: parallels, stop)")
        return row
    V = {k: float(h.get(k, VISE_INCH[k] * f_in)) for k in VISE_INCH}
    grip = V["jaw_height"] - float(h.get("parallels") or 0.0)
    if soft or fixture:
        row["not_judged"].append("the faces it is clamped on: " + ("soft jaws are cut to the model's outline, so stock "
                                 "left proud of the part there does not fit them" if soft else "held on a fixture, the "
                                 "check does not know where its clamps or screws bear"))
    elif grip <= 0:
        row["not_judged"].append("the faces the jaws close on: no grip (parallels as high as the jaws)")
    else:
        jc = h.get("jaw_centre_x")              # given: only what lies between the jaws along X is judged
        box = {2: (zs, zs + grip)}
        if jc is not None:
            box[0] = (float(jc) - V["jaw_width"] / 2, float(jc) + V["jaw_width"] / 2)
        for nm, d in (("jaw -Y", (0, -1, 0)), ("jaw +Y", (0, 1, 0))):
            f = _judge_face(job, column, setup, tris, nm, d, (1, 0, 0), [box])
            say(f, f"clamp face {f['dir']}", f"what the jaw closes on between Z{n(zs)} and Z{n(zs + grip)}")
    st = h.get("stop")
    if st and fixture:
        row["not_judged"].append("the face at the stop: the stop locates the fixture plate; what locates the stock on "
                                 "the plate (pins, an edge, screws) the check does not know")
    elif st:
        st = {"side": st} if isinstance(st, str) else dict(st) if isinstance(st, dict) else {}
        sd = str(st.get("side", "")).upper().replace(" ", "")
        if sd not in ("-X", "+X"):
            row["not_judged"].append("the face that locates X: " + (f"no stop, X is located by: {st['by']}" if st.get("by")
                                     else f"stop side {sd!r} is not -X or +X"))
        else:
            b = V["stop_size"]
            box = {}
            if "top_z" in st or (grip > 0 and not fixture):
                zt = float(st.get("top_z", zs + max(grip, 0.0)))
                box[2] = (zt - b, zt)
            if "y" in st:
                box[1] = (float(st["y"]) - b / 2, float(st["y"]) + b / 2)
            f = _judge_face(job, column, setup, tris, "stop " + sd, (-1, 0, 0) if sd == "-X" else (1, 0, 0), (0, 1, 0),
                            [box] if box else None)
            say(f, f"stop face {sd}", "what the stop touches" + ("" if "y" in st else " (its Y is not given: the whole "
                                                                 "face at that height)"))
    elif not fixture:
        row["not_judged"].append("the face at a stop: no stop given")
    return row


def seats_skipped(setup, why: str) -> dict:
    return {"setup": setup.name, "faces": [], "failures": [], "warnings": [], "lines": [], "sheet": [],
            "not_judged": [why], "skipped": True}


SEATS_NOT = ("NOT JUDGED on these faces: a step under {thr:g} {u}, a ridge narrower than one cell ({res:g} {u}), "
             "burrs, chips, and whether the face is square to the others. NOT JUDGED at all: faces of the frame or of "
             "other stock that no later setup sits on, is clamped on or is stopped against (they stay scrap), and the "
             "first setup's faces (the blank as it arrived)")


def seats_report(job, rows: list, res: float) -> dict | None:
    """report["seats"]: every setup after the first with the faces of the carried stock it uses."""
    if not rows:
        return None
    f_in = 1.0 if job.units == "inch" else 25.4
    rep = {"status": "pass", "failures": [], "warnings": [], "lines": [], "sheet": [], "setups": rows, "units": job.units}
    rep["how"] = (f"judged on the cut heights of the Z-map (exact along the axis a setup cut, cells of {res:g} "
                  f"{job.units} across), declared scrap or not")
    for r in rows:
        rep["failures"] += r["failures"]
        rep["warnings"] += r["warnings"]
        rep["lines"] += r["lines"]
        rep["sheet"] += r["sheet"]
        rep["lines"] += [f"{r['setup']}: NOT JUDGED: {x}" for x in r["not_judged"]]
    rep["lines"].append(SEATS_NOT.format(thr=SEAT_PROUD_INCH * f_in, u=job.units, res=res))
    rep["status"] = "fail" if rep["failures"] else "pass"
    return rep


def apply_seats(sc: dict | None, seats: dict | None) -> None:
    """Declared scrap never covers a face a later setup uses: say in the scrap report which faces of the stock are
    seats, clamp faces and stop faces of which setup and how each was judged; their failures fail the scrap."""
    if not sc or not seats:
        return
    sc["lines"] += ["faces of the stock that a later setup sits on, is clamped on or is stopped against are "
                    + seats["how"] + ":"] + seats["lines"]
    sc["failures"] += ["a face a later setup uses is not covered by declared scrap: " + x for x in seats["failures"]]
    if seats["failures"] and sc.get("status") == "pass":
        sc["status"] = "fail"


def seats_markdown(seats: dict | None) -> list[str]:
    if not seats:
        return []
    L = [f"## What each later setup sits on, is clamped on and is stopped against (faces of the carried stock): {seats['status'].upper()}",
         seats["how"][0].upper() + seats["how"][1:] + "."]
    L += [f"- FAIL: {x}" for x in seats["failures"]] + [f"- {x}" for x in seats["lines"]]
    L += [f"- warning: {x}" for x in seats["warnings"]]
    return L + [""]
