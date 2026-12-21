"""A modelled cut that is deliberately NOT made (job.json "not_cut"): declared, narrow, reported.

The final 3D comparison calls stock that fills a void of the model "leftover" and fails. Sometimes the programmer
leaves a modelled cut out on purpose (letters modelled through a plate that the customer accepts engraved, a relief
the shop grinds later). Then the check would fail for ever and a real failure would look the same. A job declares it:

  "not_cut": [{"min": [x, y, z], "max": [x, y, z], "why": "customer accepts the text engraved", "instead": "engraved .005 deep"}]

Boxes in part coordinates, job units. `why` is required, `instead` (what is done there instead) is optional.

What a box waives, and what it never does:
- Only LEFTOVER (stock where the model has a void), and only a connected region of it that lies WHOLLY inside the box.
  A region that reaches out of the box is not waived at all, also not its part inside: leftover on a part face that
  runs on beyond the box is not what the box explains. The report says how far it reaches out.
- Never a gouge: the gouge comparison does not know the declaration.
- Never leftover outside the box.
- Never stock outside the part's bounding box: a void of the model lies inside it, and stock beyond it stands on
  an outer face of the part (a face not machined at all). A region with any of it is not waived, none of it.
- Hard limits (a box that is not narrow is refused and waives nothing): the box as declared, also where it
  stands out of the part, may be at most BOX_SHARE_MAX of the part's bounding box (so it can never swallow the
  part, nor lie as a slab over a whole face), and all boxes together may waive at most WAIVED_PCT_MAX % of the
  part's volume.
- A box that covers nothing is said in capitals.
Every box is listed with the volume it covered; the job's verdict then reads "pass WITH n MODELLED CUT(S) NOT MADE".
"""
from __future__ import annotations

import numpy as np

BOX_SHARE_MAX = 0.25             # largest share of the part's bounding box one box may hold
WAIVED_PCT_MAX = 10.0            # largest share of the part's volume all boxes together may waive (%)
_KEYS = {"min", "max", "why", "instead"}


def parse(raw, units: str) -> list[dict]:
    """job.json "not_cut" -> validated entries. ValueError on anything malformed: a waiver is never guessed at."""
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise ValueError('job.json not_cut must be a list of {"min": [x, y, z], "max": [x, y, z], "why": "..."} entries')
    out = []
    for i, e in enumerate(raw):
        tag = f"not_cut[{i}]"
        if not isinstance(e, dict):
            raise ValueError(f"job.json {tag}: needs {{\"min\": [x, y, z], \"max\": [x, y, z], \"why\": \"...\"}}, got {e!r}")
        bad = sorted(set(e) - _KEYS)
        if bad:
            raise ValueError(f"job.json {tag}: unknown key(s) {bad}; known: {sorted(_KEYS)}")
        why = e.get("why")
        if not isinstance(why, str) or not why.strip():
            raise ValueError(f"job.json {tag}: \"why\" is required: say why this modelled cut is not made and who "
                             f"accepted it (\"customer accepts the text engraved, mail of 3 May\")")
        try:
            lo, hi = np.array(e["min"], float), np.array(e["max"], float)
        except (KeyError, TypeError, ValueError):
            raise ValueError(f"job.json {tag}: needs \"min\": [x, y, z] and \"max\": [x, y, z] in part coordinates") from None
        if lo.shape != (3,) or hi.shape != (3,) or not (np.isfinite(lo).all() and np.isfinite(hi).all()) or (hi - lo <= 0).any():
            raise ValueError(f"job.json {tag}: min {e.get('min')} / max {e.get('max')} is not a box (three numbers "
                             f"each, max over min on every axis)")
        out.append({"min": lo, "max": hi, "why": why.strip(), "instead": str(e.get("instead") or "").strip()})
    return out


def _r(v, nd=4):
    return [round(float(x), nd) for x in v]


def _box(lo, hi) -> str:
    return f"part X {lo[0]:.4g}..{hi[0]:.4g}, Y {lo[1]:.4g}..{hi[1]:.4g}, Z {lo[2]:.4g}..{hi[2]:.4g}"


def judge(job, grid, tris, li, lreal, part_vol: float):
    """li (N, 3): voxels of the final stock outside the part that are still judged; lreal: which of them are
    leftover (beyond the tolerance). Returns (report, waive): waive marks the rows of li that are not judged."""
    from .voxel_sim import _label
    u, res = job.units, float(grid.res)
    v3 = res ** 3
    waive = np.zeros(len(li), bool)
    rep = {"status": "nothing", "failures": [], "warnings": [], "lines": [], "sheet": [], "boxes": [], "units": u,
           "voxel": res, "limits": {"box_share_max": BOX_SHARE_MAX, "waived_pct_max": WAIVED_PCT_MAX}}
    pts = np.asarray(tris, float).reshape(-1, 3)
    pmin, pmax = pts.min(axis=0), pts.max(axis=0)
    pbox_vol = float(np.prod(pmax - pmin))
    rows = np.nonzero(lreal)[0]
    lid = _label(li[rows]) if len(rows) else np.zeros(0, np.int64)
    cen = grid.centers(li[rows]) if len(rows) else np.zeros((0, 3))
    nreg = int(lid.max()) + 1 if len(lid) else 0
    for i, e in enumerate(job.not_cut):
        lo, hi = e["min"], e["max"]
        tag = f"not_cut {i + 1} ({e['why']})"
        # the box as declared, not its part inside the part: a box drawn over an outer face has no volume inside
        # the part's bounding box and would hold "0 %" of it whatever its size
        share = float(np.prod(hi - lo)) / pbox_vol if pbox_vol > 0 else 1.0
        row = {"min": _r(lo, 5), "max": _r(hi, 5), "why": e["why"], "instead": e["instead"], "accepted": False,
               "part_box_share_pct": round(100 * share, 2), "waived_voxels": 0, "waived_volume": 0.0, "regions": 0,
               "reach_out": []}
        rep["boxes"].append(row)
        if share > BOX_SHARE_MAX + 1e-9:
            rep["failures"].append(
                f"{tag}: the box at {_box(lo, hi)} is REFUSED: it is {100 * share:.3g}% of the part's bounding box "
                f"({_box(pmin, pmax)}) in volume (the box as declared, also where it stands out of the part), the "
                f"hard limit is {100 * BOX_SHARE_MAX:g}%. A cut that is not made is one "
                f"feature: draw the box around that feature. Nothing in this box is waived")
            continue
        row["accepted"] = True
        if not len(rows):
            continue
        inb = ((cen >= lo) & (cen <= hi)).all(axis=1)
        # a void of the model lies inside the part's bounding box: stock in the box beyond it stands on an outer
        # face of the part and is never a modelled cut that is not made
        ins = inb & ((cen >= pmin) & (cen <= pmax)).all(axis=1)
        n_in = np.bincount(lid[ins], minlength=nreg)
        n_all = np.bincount(lid, minlength=nreg)
        n_out = np.bincount(lid[inb & ~ins], minlength=nreg)
        whole = (n_in > 0) & (n_in == n_all)
        part = ((n_in > 0) & (n_in < n_all)) | ((n_in == 0) & (n_out > 0))
        sel = whole[lid]
        waive[rows[sel]] = True
        row["regions"] = int(whole.sum())
        row["waived_voxels"] = int(sel.sum())
        row["waived_volume"] = round(float(sel.sum()) * v3, 6)
        if sel.any():
            c = cen[sel]
            row["covered_min"], row["covered_max"] = _r(c.min(axis=0) - res / 2), _r(c.max(axis=0) + res / 2)
        for k in np.nonzero(part)[0][:6]:
            c = cen[lid == k]
            row["reach_out"].append({"inside_volume": round(float(n_in[k]) * v3, 6),
                                     "outside_volume": round(float(n_all[k] - n_in[k]) * v3, 6),
                                     "on_outer_face_volume": round(float(n_out[k]) * v3, 6),
                                     "bbox_min": _r(c.min(axis=0) - res / 2), "bbox_max": _r(c.max(axis=0) + res / 2)})
        row["reach_out_total"] = int(part.sum())
    total = int(waive.sum())
    pct = 100.0 * total * v3 / max(part_vol, 1e-12)
    if pct > WAIVED_PCT_MAX:
        rep["failures"].append(
            f"not_cut: the boxes together would waive {total * v3:.4g} {u}3 of leftover, {pct:.3g}% of the part's "
            f"volume; the hard limit is {WAIVED_PCT_MAX:g}%. That is not a cut left out, it is a part not made: "
            f"NOTHING is waived")
        waive[:] = False
        total, pct = 0, 0.0
        for row in rep["boxes"]:
            row.update(accepted=False, waived_voxels=0, waived_volume=0.0, regions=0)
    for i, row in enumerate(rep["boxes"]):
        e = job.not_cut[i]
        tag = f"not_cut {i + 1} ({e['why']})"
        if not row["accepted"]:
            continue
        box = _box(e["min"], e["max"])
        ins = f"; instead: {e['instead']}" if e["instead"] else ""
        if row["waived_voxels"]:
            rep["lines"].append(
                f"{tag}: box at {box} ({row['part_box_share_pct']:g}% of the part's bounding box). "
                f"{row['waived_volume']:.4g} {u}3 of stock in {row['regions']} region(s) fills a void of the model "
                f"wholly inside it (at {_box(row['covered_min'], row['covered_max'])}) and is NOT judged as "
                f"leftover{ins}. A gouge in the box is still a gouge, and leftover that reaches out of it still fails")
            rep["sheet"].append(
                f"- MODELLED CUT NOT MADE at part min {row['min']} max {row['max']}: {row['waived_volume']:.4g} {u}3 "
                f"of the model's void there stays metal. Why: {e['why']}{ins}. The part does not match the model "
                f"there: the drawing or the customer must cover it")
        else:
            rep["warnings"].append(
                f"{tag}: the box at {box} COVERS NOTHING: no leftover lies wholly inside it"
                + ("" if row["reach_out"] else ". The cut it names is made (or lies elsewhere): take the entry out"))
        for x in row["reach_out"]:
            if x.get("on_outer_face_volume") and not x["inside_volume"]:
                rep["warnings"].append(
                    f"{tag}: {x['on_outer_face_volume']:.4g} {u}3 of the stock in the box, at "
                    f"{_box(x['bbox_min'], x['bbox_max'])}, lies OUTSIDE THE PART'S BOUNDING BOX: it stands on an "
                    f"outer face of the part, which is a face not machined, not a modelled cut that is not made. "
                    f"It is not waived, none of that region. Stock the drawing allows on one face is declared as "
                    f"left_on_face with its limit; anything else is cut")
                continue
            rep["warnings"].append(
                f"{tag}: leftover at {_box(x['bbox_min'], x['bbox_max'])} lies partly in the box "
                f"({x['inside_volume']:.4g} {u}3 inside, {x['outside_volume']:.4g} outside): it REACHES OUT OF THE BOX "
                f"and is not waived, none of it. If all of it is the cut that is not made, the box must hold all of "
                f"it (also the stock left under or over the void); if it is leftover on a face that runs on, it is a "
                f"failure of its own")
        if row.get("reach_out_total", 0) > len(row["reach_out"]):
            rep["warnings"].append(f"{tag}: {row['reach_out_total'] - len(row['reach_out'])} more region(s) reach out of the box")
    rep["waived_voxels"], rep["waived_volume"], rep["waived_pct"] = total, round(total * v3, 6), round(pct, 3)
    rep["cuts_not_made"] = sum(1 for r in rep["boxes"] if r["waived_voxels"])
    rep["status"] = "fail" if rep["failures"] else "waived" if total else "nothing"
    rep["summary"] = (f"not_cut: {rep['waived_volume']:.4g} {u}3 ({rep['waived_pct']:g}% of the part's volume) of the "
                      f"model's void in {rep['cuts_not_made']} declared box(es) stays metal and is NOT judged as "
                      f"leftover; listed under 'Modelled cuts not made'")
    return rep, waive


def not_judged(job, why: str) -> dict:
    return {"status": "not_judged", "failures": [], "lines": [], "sheet": [], "boxes": [], "waived_voxels": 0,
            "waived_volume": 0.0, "cuts_not_made": 0, "units": job.units,
            "warnings": [f"job.json not_cut is declared ({len(job.not_cut)} box(es)) but was NOT judged: {why}. "
                         f"Nothing was waived"]}


def verdict(nc: dict | None) -> str:
    """Words for the verdict line of a job that passes with a waiver in use ("" otherwise)."""
    if not nc or not nc.get("cuts_not_made"):
        return ""
    return (f"WITH {nc['cuts_not_made']} MODELLED CUT(S) NOT MADE (declared not_cut, {nc['waived_volume']:.4g} "
            f"{nc.get('units', '')}3 of the model's void stays metal)")


def markdown_lines(nc: dict | None) -> list[str]:
    if not nc:
        return []
    head = {"waived": f"{nc.get('waived_volume', 0):.4g} {nc.get('units', '')}3 of the model's void stays metal, not judged as leftover",
            "nothing": "NOTHING COVERED", "not_judged": "NOT JUDGED", "fail": "FAIL"}.get(nc.get("status"), str(nc.get("status")))
    L = [f"## Modelled cuts not made (job.json `not_cut`: {head})"]
    L += [f"- FAIL: {x}" for x in nc.get("failures") or []]
    L += [f"- {x}" for x in nc.get("lines") or []]
    L += [f"- warning: {x}" for x in nc.get("warnings") or []]
    return L + [""]


# ------------------------------------------------------------------------------------------------------------
# A one-sided limit on ONE face (job.json "left_on_face"): the drawing allows more stock on one face than the
# model shows (a thickness of 5.0 to 6.0 modelled at 5.0, the extra left on the lower face). Without it the
# programmer loosens tolerances.leftover for the whole part. A job declares the face and its own limit:
#
#   "left_on_face": [{"min": [x, y, z], "max": [x, y, z], "leftover": 0.0105, "why": "thickness 5.0 to 6.0, model 5.0"}]
#
# The box (part coordinates, job units) is a thin slab that holds the stock on that face. Inside it, stock standing
# on a face of the part that is square to the slab's thin axis is leftover only when it is further from the part
# than `leftover` (same measure as tolerances.leftover). Narrow by construction:
# - `leftover` is at most LEFT_MAX_INCH; more is another part: change the model.
# - the slab is at most 2 x leftover + 2 voxels thick along its thinnest axis: it holds one face's layer.
# - stock in the slab that stands on another face (a wall beside it) keeps the job's own tolerance, and so does
#   everything outside the slab. Stock thicker than the declared limit fails as leftover, as before.
# - gouge is not touched. Every use is listed with what it covered; a slab that covers nothing is said in capitals.
LEFT_MAX_INCH = 0.04
_LKEYS = {"min", "max", "leftover", "why"}


def parse_left(raw, units: str) -> list[dict]:
    """job.json "left_on_face" -> validated entries (ValueError on anything malformed)."""
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise ValueError('job.json left_on_face must be a list of {"min": [x, y, z], "max": [x, y, z], "leftover": t, "why": "..."} entries')
    f_in = 1.0 if units == "inch" else 25.4
    out = []
    for i, e in enumerate(raw):
        tag = f"left_on_face[{i}]"
        if not isinstance(e, dict):
            raise ValueError(f"job.json {tag}: needs {{\"min\": [x, y, z], \"max\": [x, y, z], \"leftover\": t, \"why\": \"...\"}}, got {e!r}")
        bad = sorted(set(e) - _LKEYS)
        if bad:
            raise ValueError(f"job.json {tag}: unknown key(s) {bad}; known: {sorted(_LKEYS)}")
        why = e.get("why")
        if not isinstance(why, str) or not why.strip():
            raise ValueError(f"job.json {tag}: \"why\" is required: the drawing limit that allows the extra stock "
                             f"(\"thickness 5.0 to 6.0, model at 5.0\")")
        try:
            lo, hi, t = np.array(e["min"], float), np.array(e["max"], float), float(e["leftover"])
        except (KeyError, TypeError, ValueError):
            raise ValueError(f"job.json {tag}: needs \"min\": [x, y, z], \"max\": [x, y, z] (part coordinates) and "
                             f"\"leftover\": the most stock allowed on that face") from None
        if lo.shape != (3,) or hi.shape != (3,) or not (np.isfinite(lo).all() and np.isfinite(hi).all()) or (hi - lo <= 0).any():
            raise ValueError(f"job.json {tag}: min {e.get('min')} / max {e.get('max')} is not a box (three numbers "
                             f"each, max over min on every axis)")
        if not (0 < t <= LEFT_MAX_INCH * f_in + 1e-12):
            raise ValueError(f"job.json {tag}: leftover {t:g} is REFUSED: the hard limit for stock left on one face "
                             f"is {LEFT_MAX_INCH * f_in:g} {units} (and it must be over 0). More than that is another "
                             f"part: change the model")
        out.append({"min": lo, "max": hi, "leftover": t, "why": why.strip()})
    return out


def left_on(job, grid, Pb, li, ld, tol_left: float):
    """Per-voxel leftover tolerance for the rows of li (voxels of the final stock outside the part, ld = their
    distance to the part): tol_left everywhere, the declared limit where a declared slab holds stock that stands on
    a face square to the slab's thin axis. Returns (report, tol per row)."""
    u, res = job.units, float(grid.res)
    v3 = res ** 3
    tolv = np.full(len(li), float(tol_left))
    rep = {"status": "nothing", "failures": [], "warnings": [], "lines": [], "sheet": [], "faces": [], "units": u}
    cen = grid.centers(li) if len(li) else np.zeros((0, 3))
    n = np.array(Pb.shape)
    for i, e in enumerate(job.left_on_face):
        lo, hi, t = e["min"], e["max"], e["leftover"]
        tag = f"left_on_face {i + 1} ({e['why']})"
        a = int(np.argmin(hi - lo))
        row = {"min": _r(lo, 5), "max": _r(hi, 5), "leftover": t, "why": e["why"], "axis": "XYZ"[a], "accepted": False,
               "covered_voxels": 0, "covered_volume": 0.0, "max_found": 0.0, "over_voxels": 0, "beside_voxels": 0}
        rep["faces"].append(row)
        thick = float(hi[a] - lo[a])
        if thick > 2 * t + 2 * res + 1e-9:
            rep["failures"].append(
                f"{tag}: the box at {_box(lo, hi)} is REFUSED: it is {thick:.4g} {u} thick along {'XYZ'[a]}, its thinnest "
                f"axis; a slab that holds the stock on one face is at most 2 x leftover + 2 voxels = "
                f"{2 * t + 2 * res:.4g} {u} thick. Nothing in it gets the declared limit")
            continue
        if t <= tol_left:
            rep["warnings"].append(f"{tag}: the declared limit {t:g} is not over the job's own leftover tolerance "
                                   f"{tol_left:g}: it changes NOTHING")
            continue
        row["accepted"] = True
        ins = ((cen >= lo) & (cen <= hi)).all(axis=1) if len(li) else np.zeros(0, bool)
        if not ins.any():
            continue
        # stands on a face square to the thin axis: the part is straight under (or over) the voxel along that axis
        k = np.maximum(np.ceil((ld[ins] + res / 2) / res).astype(np.int64), 1)
        on = np.zeros(int(ins.sum()), bool)
        for sgn in (-1, 1):
            j = li[ins].copy()
            j[:, a] += sgn * k
            ok = (j[:, a] >= 0) & (j[:, a] < n[a])
            hit = np.zeros(len(j), bool)
            hit[ok] = Pb[j[ok, 0], j[ok, 1], j[ok, 2]] > 0
            on |= hit
        rows = np.nonzero(ins)[0]
        sel = rows[on]
        tolv[sel] = np.maximum(tolv[sel], t)
        cov = sel[(ld[sel] > tol_left) & (ld[sel] <= t)]
        over = sel[ld[sel] > t]
        beside = rows[~on][ld[rows[~on]] > tol_left]
        row.update(covered_voxels=int(len(cov)), covered_volume=round(len(cov) * v3, 6), over_voxels=int(len(over)),
                   beside_voxels=int(len(beside)),
                   max_found=round(float((ld[sel] + res / 2).max(initial=0.0)), 5))
    for i, row in enumerate(rep["faces"]):
        e = job.left_on_face[i]
        tag = f"left_on_face {i + 1} ({e['why']})"
        if not row["accepted"]:
            continue
        box = _box(e["min"], e["max"])
        if row["covered_voxels"]:
            rep["lines"].append(
                f"{tag}: slab at {box}. {row['covered_volume']:.4g} {u}3 of stock stands on the part's face square to "
                f"{row['axis']} there, up to {row['max_found']:.4f} {u} from it (to the voxel of {res:g}); the declared "
                f"limit for that face is {row['leftover']:g}, the job's own {tol_left:g}. It is NOT leftover. Stock on "
                f"any other face, and stock further than {row['leftover']:g} from this one, is judged as before")
            rep["sheet"].append(
                f"- STOCK LEFT ON ONE FACE on purpose, at part min {row['min']} max {row['max']}: up to "
                f"{row['max_found']:.4f} {u} (limit declared {row['leftover']:g}). Why: {e['why']}. Measure that "
                f"dimension on the first part: the model is the low end of it")
        else:
            rep["warnings"].append(f"{tag}: the slab at {box} COVERS NOTHING: no stock stands on a face square to "
                                   f"{row['axis']} in it beyond the job's own tolerance")
        if row["over_voxels"]:
            rep["warnings"].append(f"{tag}: {row['over_voxels'] * v3:.4g} {u}3 of the stock in the slab stands further "
                                   f"than the declared {row['leftover']:g} from the face: that FAILS as leftover")
        if row["beside_voxels"]:
            rep["warnings"].append(f"{tag}: {row['beside_voxels'] * v3:.4g} {u}3 of the stock in the slab stands on "
                                   f"ANOTHER face (a wall beside it): the declared limit is not for it")
    rep["covered_volume"] = round(sum(r["covered_volume"] for r in rep["faces"]), 6)
    rep["status"] = "fail" if rep["failures"] else "used" if rep["covered_volume"] else "nothing"
    return rep, tolv


def left_markdown(lo: dict | None) -> list[str]:
    if not lo:
        return []
    head = {"used": f"{lo.get('covered_volume', 0):.4g} {lo.get('units', '')}3 of stock on the declared face(s) is not leftover",
            "nothing": "NOTHING COVERED", "not_judged": "NOT JUDGED", "fail": "FAIL"}.get(lo.get("status"), str(lo.get("status")))
    L = [f"## Stock left on one face on purpose (job.json `left_on_face`: {head})"]
    L += [f"- FAIL: {x}" for x in lo.get("failures") or []]
    L += [f"- {x}" for x in lo.get("lines") or []]
    L += [f"- warning: {x}" for x in lo.get("warnings") or []]
    return L + [""]


# ---- a cut PAST the model inside a toleranced drawing callout (job.json "past_model"): the mirror of not_cut ---------
# The model is drawn at the nominal; the drawing allows more. A floor milled .025 deeper than a modelled .375 hole
# depth on a callout of DEPTH .3750 +/-.030 is to the drawing, and the gouge checks call it a gouge. A job declares it:
#
#   "past_model": [{"min": [x, y, z], "max": [x, y, z], "depth": 0.025, "callout": "C32",
#                   "drawing": "DIA .2500 DEPTH .3750 +/-.030", "tol": 0.030, "what": "dowel floor flat at .400"}]
#
# Boxes in part coordinates, job units. What a box waives, and what it never does:
# - Only a GOUGE cell (stock_sim) or voxel (voxel_sim) whose cut point lies inside the box AND that is no deeper in
#   the part than `depth` (checks.intended rule 7). Deeper, or outside the box, stays a gouge; a connected gouge that
#   reaches out of the box is not waived at all (the regions rule of checks.intended).
# - Never leftover.
# - Hard limits (refused when the job is read): `depth` over 0 and at most `tol`, the callout's own tolerance on the
#   side the cut goes; `tol` at most PAST_TOL_MAX_INCH; `callout` and `drawing` are required, and the callout must be
#   a key of job.json "callouts" when the job has them. A box over BOX_SHARE_MAX of the part's bounding box is
#   refused when the checks run (it waives nothing and the check fails).
# - What each box covered is reported; checks.run puts one plain line for it on the sheet and the hand-over.
PAST_TOL_MAX_INCH = 0.06         # a callout tolerance more than this is not a "past the model": change the model
_PKEYS = {"min", "max", "depth", "callout", "drawing", "tol", "what"}


def parse_past(raw, units: str, callouts=None) -> list[dict]:
    """job.json "past_model" -> validated entries. ValueError on anything malformed: a waiver is never guessed at."""
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise ValueError('job.json past_model must be a list of {"min", "max", "depth", "callout", "drawing", "tol", "what"} entries')
    f_in = 1.0 if units == "inch" else 25.4
    out = []
    for i, e in enumerate(raw):
        tag = f"past_model[{i}]"
        if not isinstance(e, dict):
            raise ValueError(f"job.json {tag}: needs {{\"min\", \"max\", \"depth\", \"callout\", \"drawing\", \"tol\", \"what\"}}, got {e!r}")
        bad = sorted(set(e) - _PKEYS)
        if bad:
            raise ValueError(f"job.json {tag}: unknown key(s) {bad}; known: {sorted(_PKEYS)}")
        for k in ("what", "callout", "drawing"):
            if not isinstance(e.get(k), str) or not e[k].strip():
                raise ValueError(f"job.json {tag}: \"{k}\" is required (what is cut past the model, the callout id and "
                                 f"the callout's words with its tolerance as the drawing gives them)")
        if callouts and e["callout"].strip() not in callouts:
            raise ValueError(f"job.json {tag}: callout {e['callout']!r} is not one of job.json callouts")
        try:
            lo, hi = np.array(e["min"], float), np.array(e["max"], float)
            d, t = float(e["depth"]), float(e["tol"])
        except (KeyError, TypeError, ValueError):
            raise ValueError(f"job.json {tag}: needs \"min\": [x, y, z], \"max\": [x, y, z] (part coordinates), "
                             f"\"depth\" (how far past the model at most) and \"tol\" (the callout's tolerance)") from None
        if lo.shape != (3,) or hi.shape != (3,) or not (np.isfinite(lo).all() and np.isfinite(hi).all()) or (hi - lo <= 0).any():
            raise ValueError(f"job.json {tag}: min {e.get('min')} / max {e.get('max')} is not a box (three numbers "
                             f"each, max over min on every axis)")
        if not (0 < t <= PAST_TOL_MAX_INCH * f_in + 1e-12):
            raise ValueError(f"job.json {tag}: tol {t:g} is REFUSED: over 0 and at most {PAST_TOL_MAX_INCH * f_in:g} {units}")
        if not (0 < d <= t + 1e-12):
            raise ValueError(f"job.json {tag}: depth {d:g} is REFUSED: over 0 and at most the callout's tolerance {t:g}")
        out.append({"min": lo, "max": hi, "depth": d, "tol": t, "callout": e["callout"].strip(),
                    "drawing": e["drawing"].strip(), "what": e["what"].strip()})
    return out


def past_report(job, rows_by_check: dict, refused: dict) -> dict | None:
    """report["past_model"] from the waived rows (rule past_model) of each gouge check: {"zmap": [...], "voxel": [...]}
    and the boxes refused when the checks ran ({index: reason})."""
    P = list(getattr(job, "past_model", None) or [])
    if not P:
        return None
    u = job.units
    rep = {"status": "nothing", "failures": [], "warnings": [], "lines": [], "sheet": [], "handover": [], "boxes": [],
           "units": u}
    groups = {}
    for i, e in enumerate(P):
        key = f"past_model[{i}]"
        got = {c: [r for r in rows if r.get("hole") == key] for c, rows in rows_by_check.items()}
        mx = {c: max((float(r.get("max") or 0) for r in rs), default=0.0) for c, rs in got.items()}
        row = {"min": _r(e["min"], 5), "max": _r(e["max"], 5), "depth": e["depth"], "tol": e["tol"],
               "callout": e["callout"], "drawing": e["drawing"], "what": e["what"], "accepted": i not in refused,
               "found": {c: round(v, 5) for c, v in mx.items()}}
        rep["boxes"].append(row)
        tag = f"past_model {i + 1} ({e['what']})"
        if i in refused:
            rep["failures"].append(f"{tag}: {refused[i]}")
            continue
        deepest = max(mx.values(), default=0.0)
        if deepest <= 0:
            rep["warnings"].append(f"{tag}: the box at {_box(e['min'], e['max'])} COVERS NOTHING: no gouge in it")
            continue
        seen = ", ".join(f"{c} {v:.4f}" for c, v in mx.items() if v > 0)
        rep["lines"].append(f"{tag}: box at {_box(e['min'], e['max'])}: cut up to {deepest:.4f} {u} past the model "
                            f"({seen}), declared at most {e['depth']:g}, inside callout {e['callout']} "
                            f"{e['drawing']} (tolerance {e['tol']:g}). Not a gouge; outside the box or deeper it is")
        rep["sheet"].append(f"- CUT PAST THE MODEL, INSIDE THE DRAWING, at part min {row['min']} max {row['max']}: "
                            f"{e['what']}: up to {deepest:.4f} {u} past the model (declared {e['depth']:g}), callout "
                            f"{e['callout']} {e['drawing']}. Measure it on the first part")
        g = groups.setdefault((e["what"], e["callout"], e["drawing"]), [0, 0.0])
        g[0] += 1
        g[1] = max(g[1], deepest)
    for (what, co, dr), (n, deepest) in groups.items():      # one plain line per callout, however many boxes
        rep["handover"].append(f"{what}{f' ({n} places)' if n > 1 else ''}: up to {deepest:.3f} {u} deeper than the "
                               f"model, inside drawing callout {co} {dr}")
    rep["status"] = "fail" if rep["failures"] else "used" if rep["lines"] else "nothing"
    return rep
