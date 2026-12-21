"""Run nc_lint, stock_sim and voxel_sim on a job folder and write report.json + report.md.

Order: the 3D voxel simulation runs first (all setups, part frame). It hands the stock at the start of a tilted
setup, and of every setup after one, to that setup's Z-map (the column stock cannot carry a tilted cut), then
the Z-map runs per setup, then the verdicts are combined. A stage that cannot run (an exception in the lint of
a file, in a setup's Z-map or in the voxel simulation) is a FAIL of the whole check with the reason: the other
stages still run and report, but the job never passes with a check missing."""
from __future__ import annotations

import json
import time
from pathlib import Path

from . import nc_lint, stock_sim
from .gcode import Interpreter
from .job import Job, load_job


def _home_z(job: Job, setup) -> float:
    lo, hi = job.stock_box_wcs(setup)
    return float(hi[2] + job.machine["home_z_above_stock"])


def check_setup(job: Job, setup, *, sim=True, res=None, out_dir=None, png=False, column=None,
                expect_finish=True) -> dict:
    lo, hi = job.stock_box_wcs(setup)
    home_z = _home_z(job, setup)
    min_z = setup.min_tool_z
    lint_res, moves = [], []
    crashed = []        # stages that could not run: each one fails the setup, with the reason
    stock_at = (lambda f, ln: setup.stock_box_at(Path(f).name, ln)) if setup.stock_boxes else None
    for f in setup.nc_files:
        try:
            prog = Interpreter(job.units, home_z).run_file(f).program()
            r = nc_lint.lint(prog, units=job.units, tools=job.tools, machine=job.machine, tol=job.tol,
                             lint_cfg=job.lint, stock_box_wcs=(lo, hi), min_tool_z=min_z, home_z=home_z,
                             stock_at=stock_at)
        except Exception as exc:
            crashed.append(f"CHECK DID NOT RUN: nc_lint crashed on {f.name} ({type(exc).__name__}: {exc}). The "
                           f"file was not linted and this setup was not simulated")
            lint_res.append({"file": f.name, "findings": [], "crashed": f"{type(exc).__name__}: {exc}",
                             "stats": {"moves": 0, "tools_used": [], "cycle_time_min_est": 0}})
            continue
        # the setup's WCS must match what the program selects
        wcs_events = {e.data["wcs"] for e in prog.events if e.kind == "wcs"}
        if wcs_events and setup.wcs not in wcs_events:
            r["findings"].insert(0, {"severity": "error", "rule": "wcs", "file": f.name, "line": 0, "count": 1,
                                     "lines": [], "message": f"program uses {sorted(wcs_events)}, job setup "
                                     f"expects {setup.wcs}"})
        lint_res.append({"file": f.name, **r})
        moves.extend(prog.moves)

    sim_res = None
    if sim and not crashed:
        try:
            sim_res = stock_sim.simulate_setup(job, setup, moves, res=res, save_dir=out_dir, png=png, column=column)
        except Exception as exc:
            crashed.append(f"CHECK DID NOT RUN: stock_sim (Z-map) crashed ({type(exc).__name__}: {exc}). Rapids "
                           f"into stock, shank and holder hits, flute length, gouge and leftover of this setup "
                           f"were not checked by it")
    # The clearance-plane rule of nc_lint knows only the raw blank box. When the simulation judged the rapids
    # against the stock as it really is at each move, its findings (rapid_through_stock, rapid_near_stock,
    # restart_needs_earlier_tool) replace the lint lines that carry the raw-blank assumption.
    judged = bool(sim_res and sim_res.get("stock_judged"))
    failures, warnings = list(crashed), []
    for lr in lint_res:
        for fd in lr["findings"]:
            if fd["rule"] == "cutter_comp":
                continue                    # one line for the whole job (run_job), not one per setup
            if judged and fd["rule"] == "rapid_below_clearance" and nc_lint.RAW_BLANK_NOTE in fd["message"]:
                fd["superseded_by"] = "stock_sim rapid_near_stock / restart_needs_earlier_tool"
                continue
            tgt = failures if fd["severity"] == "error" else warnings if fd["severity"] == "warning" else None
            if tgt is not None:
                tgt.append(f"nc_lint {fd['rule']}: {fd['message']} ({fd['file']}:{fd['line']}"
                           + (f", x{fd['count']}" if fd["count"] > 1 else "") + ")")

    if sim_res is not None:
        u = job.units
        if not judged:
            warnings.append("stock_sim: this setup starts from the finished part (job.json initial_stock: part), so "
                            "its stock is NOT judged: no leftover, no rapid into stock, no air cutting. Take the key "
                            "out to start from what the setups before it left (any top / flip / side order)")
        else:
            sev = job.lint.get("rapid_below_clearance", "warning")
            tgt = failures if sev == "error" else warnings if sev == "warning" else None
            by_tool = {}
            for r in sim_res["rapid_near_stock"]["worst"]:
                by_tool.setdefault(r["tool"], []).append(r)
            for t, rows in sorted(by_tool.items()) if tgt is not None else []:
                w = min(rows, key=lambda r: r["clear"])
                tgt.append(f"stock_sim rapid_near_stock: T{t} G0 comes within {w['clear']:.4f} {u} of the stock left "
                           f"at that moment (rapid_clearance {sim_res['rapid_near_stock']['limit']:g}); closest at "
                           f"{w['file']}:{w['line']} `{w['text']}`"
                           + (f", {len(rows)} lines: " + ", ".join(str(r['line']) for r in rows[:8]) if len(rows) > 1 else ""))
            by_tool = {}
            for r in (sim_res.get("rapid_beside_wall") or {}).get("worst") or []:
                by_tool.setdefault(r["tool"], []).append(r)
            for t, rows in sorted(by_tool.items()) if tgt is not None else []:
                w = min(rows, key=lambda r: r["margin"])
                bw = sim_res["rapid_beside_wall"]
                tgt.append(f"stock_sim rapid_beside_wall: T{t} G0 runs to Z{w['to_z']:.4f}, {w['depth']:.4f} {u} below the "
                           f"top of stock that stands {w['gap']:.4f} {u} beside it (at X{w['at'][0]:g} Y{w['at'][1]:g}, "
                           f"left by another tool or uncut); a rapid needs {w['need']:.4f} there (rapid_clearance "
                           f"{bw['limit']:g} + {bw['per_depth']:g} per {u} of depth beside the wall). Closest at "
                           f"{w['file']}:{w['line']} `{w['text']}`"
                           + (", the cycle's own rapid to R" if w.get("cycle") else "")
                           + (f", {len(rows)} lines: " + ", ".join(str(r['line']) for r in rows[:8]) if len(rows) > 1 else "")
                           + ". Move the entry away from the wall, or feed down beside it (R above that stock)")
            for r in sim_res["restart_needs_earlier_tool"]["rows"]:
                who = (", ".join(f"T{t}" for t in r["needs"]) or "an earlier operation of the same tool")
                warnings.append(
                    f"stock_sim restart_needs_earlier_tool: T{r['tool']} rapids to Z{r['to_z']:.4f} into room that "
                    f"{who} cut earlier in this setup ({', '.join(r['lines'])}"
                    + (f", {r['count']} lines" if r["count"] > len(r["lines"]) else "")
                    + f"): clear in sequence, but {r['depth']:.4f} {u} into the stock the setup starts with. A restart "
                    f"at T{r['tool']}'s block is safe only when that cut is there: say so at the restart block on the "
                    f"sheet, or rapid to above the stock and feed in")
        bf, bw = _blank_move_lines(sim_res.get("blank"), u)
        failures.extend(bf)
        warnings.extend(bw)
        if sim_res["missing_tools"]:
            failures.append(f"stock_sim: tools missing from the tool list: {sim_res['missing_tools']}")
        if sim_res["undercut_in_voxel_only"]:
            # what is swept is said per cutter from its own data (job.Tool.undercut_body): never "neck and shank"
            # for a cutter whose row has neither
            body = {t: job.tools[int(t[1:])].undercut_body for t in sim_res["undercut_in_voxel_only"]}
            for t, (how, what) in body.items():
                if how == "missing":
                    failures.append(
                        f"stock_sim undercut_body_unknown: {t} is an undercut cutter whose tool row has {what}. "
                        f"Only its head is swept: NOTHING above the head is checked against the material, so a "
                        f"neck or shank through solid would pass. Give the row neck_diameter with neck_length, or "
                        f"shaft_segments, or at least shank_diameter (the shank is then taken from the head up)")
            said = "; ".join(f"{t}: head" + (" ONLY, no body above it" if how == "missing" else f" and body above it "
                             f"({what})") for t, (how, what) in body.items())
            warnings.append(f"stock_sim: undercut cutters {sim_res['undercut_in_voxel_only']} are swept by the 3D "
                            f"voxel check only. Swept there: {said}. This Z-map leaves their cut in the stock: "
                            f"leftover there is judged by the voxel check; the body sections named above and the "
                            f"holder are checked here against the stock seen from above")
        if sim_res["undercut_not_simulated"]:
            warnings.append(f"stock_sim: undercut tools NOT simulated by any check: "
                            f"{sim_res['undercut_not_simulated']} (a dovetail, back-chamfer or double-angle "
                            f"cutter with no angle, a lollipop shorter than its ball radius): their cut stays in "
                            f"the stock. The 3D voxel check has one 'verified by' line per tool (checks.forms)")
        if sim_res["tools_without_holder"]:
            warnings.append(f"stock_sim: no holder data, holder collisions not checked: "
                            f"{sim_res['tools_without_holder']}")
        for key in ("rapid_through_stock", "holder_collision", "beyond_flute_length", "thread_tool_in_solid",
                    "boring_bar_in_solid"):
            r = sim_res[key]
            if r["count"]:
                w = r["worst"][0]
                failures.append(f"stock_sim {key}: {r['count']} line(s); worst {w['max']:.4f} {u} at "
                                f"{w['file']}:{w['line']} T{w['tool']}"
                                + (f" ({w['part']})" if w.get("part") else "") + f" `{w['text']}`"
                                + _stock_words(w.get("stock"), sim_res, u))
        if "gouge" in sim_res:
            g = sim_res["gouge"]
            if g["cells"]:
                where = g["regions"][0]["worst_xy"] if g["regions"] else None
                lines = ", ".join(f"{x['file']}:{x['line']}" for x in g["lines"][:3])
                why = g["regions"][0].get("not_waived") if g["regions"] else ""
                failures.append(f"stock_sim gouge: max {g['max']:.4f} {u}, {g['area_pct']}% of part area, "
                                f"worst at XY {where}; lines {lines}" + (f". Not waived: {why}" if why else ""))
            it = sim_res.get("intended") or {}
            if it.get("cells"):
                rules = sorted({r["rule"] for r in it["regions"]})
                warnings.append(f"stock_sim intended, not in the model: {it['cells']} cells, max {it['max']:.4f} {u}, "
                                f"{it['regions_total']} region(s) ({', '.join(rules)}); listed below")
            lf = sim_res["leftover"]
            t = job.tol
            big = [r for r in lf["regions"] if r["max"] > t.get("leftover_max", 4 * t["leftover"])
                   and r["cells"] >= t.get("leftover_min_region_cells", 9)]
            if lf["cells"]:
                msg = (f"stock_sim leftover: max {lf['max']:.4f} {u}, {lf['area_pct']}% of part area, "
                       f"worst at XY {lf['regions'][0]['worst_xy'] if lf['regions'] else None}")
                if expect_finish and (lf["area_pct"] > t["leftover_area_pct_max"] or big):
                    failures.append(msg)
                else:
                    warnings.append(msg)
    return {"setup": setup.name, "wcs": setup.wcs, "nc_files": [f.name for f in setup.nc_files],
            "status": "fail" if failures else "pass", "failures": failures, "warnings": warnings,
            "nc_lint": lint_res, "stock_sim": sim_res, "check_crashed": crashed}


def blank_row_fails(r: dict) -> bool:
    """A rapid of stock_sim.BlankWatch fails when it is inside the largest blank, or closer than rapid_clearance
    to it at a face that arrives raw (sawn, plate, bar, extrusion, hot-rolled: rough, not square, as large as the
    limit). Beside a face the supplier milled ("machined") and outside the largest blank it is a warning: that
    face is where the limit says, as a face the program cut is."""
    return r["largest"] < -5e-5 or r["kind"] != "machined"


def _line_runs(rows: list, most: int = 6) -> str:
    """NC lines of the rows in program order, runs of following lines as one: 59-77, 6178-6179."""
    by_file = {}
    for r in rows:
        by_file.setdefault(r["file"], set()).add(int(r["line"]))
    one = len(by_file) == 1
    runs = []
    for f, ls in by_file.items():
        ls = sorted(ls)
        a = b = ls[0]
        for n in ls[1:] + [None]:
            if n is not None and n == b + 1:
                b = n
                continue
            runs.append(("" if one else f"{f}:") + (str(a) if a == b else f"{a}-{b}"))
            a = b = n
    return ", ".join(runs[:most]) + (f", ... ({len(runs) - most} more places)" if len(runs) > most else "")


def _blank_move_lines(bl: dict | None, u: str) -> tuple[list[str], list[str]]:
    """(failures, warnings) for the rapids and entries of one setup that the largest blank is in the way of
    (stock_sim.BlankWatch rows): one line per tool, face and kind of move, the closest first."""
    if not bl or not bl.get("judged"):
        return [], []
    from .job import _f
    lim = bl["limit"]
    fails, warns = [], []
    for rows, entry in ((bl["rapids"], False), (bl["entries"], True)):
        groups = {}
        for r in rows:
            groups.setdefault((r["tool"], r["face"], r["what"]), []).append(r)
        for (tool, _, what), g in sorted(groups.items(), key=lambda kv: kv[1][0]["largest"]):
            w = g[0]
            out = fails if entry or blank_row_fails(w) else warns

            def gap(v):
                return f"{_f(-v)} {u} INSIDE" if v < -5e-5 else f"{_f(max(v, 0.0))} {u} from"
            face = f"{w['face_words']}, which is {w['kind'].replace('_', '-')}: +{_f(w['plus'])} allowed"
            lines = f"{w['file']}:{w['line']} `{w['text']}`" + (
                f", {len(g)} lines: {_line_runs(g)}" if len(g) > 1 else "")
            if entry:
                out.append(f"blank entry: T{tool} feeds down in air {gap(w['nominal'])} the nominal blank and "
                           f"{gap(w['largest'])} the largest one the sheet allows (metal the program takes for air), "
                           f"beside its {face}: {lines}. Wanted: {_f(-w['largest'])} {u} or more further out, or the "
                           f"stock box set to the largest blank")
            elif what == "beside":
                out.append(f"blank rapid: T{tool} G0 comes down {gap(w['nominal'])} the nominal blank and "
                           f"{gap(w['largest'])} the largest one the sheet allows, beside its {face}: {lines}. "
                           f"Wanted: {_f(lim)} (rapid_clearance) from the largest blank, {_f(lim - w['largest'])} "
                           f"{u} further out, or feed down")
            else:
                out.append(f"blank rapid: T{tool} G0 passes {gap(w['nominal'])} the top of the nominal blank and "
                           f"{gap(w['largest'])} the top of the largest one the sheet allows (its {face}), over "
                           f"top that is not yet cut: {lines}. Wanted: {_f(lim)} (rapid_clearance) above the largest "
                           f"blank, Z{_f(w['to_z'] + lim - w['largest'])} or higher")
    return fails, warns


BLANK_NOT_DECLARED = ('BLANK SIZES NOT DECLARED: rapids and entries were judged on the stock box only '
                      '(job_extra "blank")')


def blank_report(job: Job, setups: list) -> dict:
    """job.json "blank" (checks.job.blank_boxes): what the three blanks the sheet allows are judged on.

      largest   every rapid and every entry of every setup (stock_sim.BlankWatch; the lines are failures of their
                setup), and the CAM stock: job.json "stock" must contain the largest blank
      nominal   the simulation on the stock box, as without the key
      smallest  every face of the part that has stock on it at nominal still has the least clean-up of
                shop practice on it, and the first setup's jaws and parallels still have the blank
      limits    a "tol" closer than the material arrives fails unless "source" says how the
                blank is made or sorted to that size; that never touches the rapids and entries
    No "blank": one capital line, nothing judged, nothing fails. A "blank" that does not read fails."""
    import numpy as np
    from . import job as J
    t0 = time.perf_counter()
    u = job.units
    out = {"status": "pass", "failures": [], "warnings": [], "lines": [], "sheet": [], "not_checked": [],
           "judged_on": {}, "seconds": 0.0}
    if not job.blank_declared:
        out.update(status="not_declared", not_checked=[BLANK_NOT_DECLARED])
        return out
    if job.blank is None or job.blank_errors:
        out["failures"] += [f"job.json blank NOT READ: {e}" for e in job.blank_errors]
        if job.blank is None:
            out["not_checked"].append("BLANK SIZES NOT JUDGED: the declaration does not read; rapids and entries were "
                                      "judged on the stock box only")
            out["status"] = "fail"
            return out
    b = job.blank
    f, eps = J._f, 1e-4 * J.unit_factor("inch", u)
    out["boxes"] = {k: b[k] for k in ("smallest", "nominal", "largest", "tol", "table", "faces", "located", "size",
                                      "limits", "sources", "table_sources", "narrower", "material")}
    out["lines"] += [f"blank {x}" for x in b["lines"]]
    # ---- largest: the CAM stock holds it
    short = []
    want = {"min": list(job.stock_min), "max": list(job.stock_max)}
    for i, a in enumerate("xyz"):
        for side, sgn in (("min", -1), ("max", 1)):
            d = sgn * (b["largest"][side][i] - (job.stock_min if side == "min" else job.stock_max)[i])
            if d > eps:
                short.append(f"{'+' if sgn > 0 else '-'}{a.upper()} by {f(d)} ({b['faces'][a].replace('_', '-')}: "
                             f"+{f(b['tol'][a][1])})")
                want[side][i] = b["largest"][side][i]
    if short:
        size = [want["max"][i] - want["min"][i] for i in range(3)]
        out["failures"].append(
            f"blank: the stock box is smaller than the largest blank the sheet allows on {', '.join(short)} {u}. "
            f"The stock model is the largest blank expected: set the stock to "
            f"{' x '.join(f(v) for v in size)}, part min [{', '.join(f(v) for v in want['min'])}] max "
            f"[{', '.join(f(v) for v in want['max'])}], and post again")
    # ---- largest: rapids and entries, per setup (their lines stand with the setup)
    seen = rap = ent = 0
    for s in setups:
        w = (s.get("stock_sim") or {}).get("blank")
        if w is None:
            out["not_checked"].append(f"BLANK SIZES NOT JUDGED in {s['setup']}: its simulation did not run")
        elif not w["judged"]:
            out["not_checked"].append(w["why"])
        else:
            seen, rap, ent = seen + w["seen"], rap + sum(blank_row_fails(r) for r in w["rapids"]), ent + len(w["entries"])
            out["seconds"] += w["seconds"]
    out["moves"] = {"looked_at": seen, "rapids": rap, "entries": ent}
    out["judged_on"]["largest"] = (
        f"every rapid and every entry (feed down in air) of every setup against the largest box, with the stock as "
        f"it is at that move: {seen} moves near it looked at, {rap} rapid line(s) and {ent} entry line(s) fail"
        f"{' (listed with their setups)' if rap + ent else ''}; and the stock box must hold the largest blank")
    out["judged_on"]["nominal"] = "the simulation on the stock box, as without a declared blank"
    # ---- limits closer than the material arrives
    for a in b["narrower"]:
        i = "xyz".index(a)
        n, (m, p), (tm, tp) = b["size"][i], b["tol"][a], b["table"][a]
        kind = b["faces"][a].replace("_", "-")
        what = (f"the sheet lets in {a.upper()} {f(n + m)} to {f(n + p)} {u}: {kind} of this size arrives "
                f"{f(tm)} / +{f(tp)}, so {f(n + tm)} to {f(n + tp)} ({b['table_sources'][a]})")
        if len(b["source"].split()) >= 3:
            out["warnings"].append(f"blank: {what}. Accepted on the declaration's own word (blank.source): {b['source']}")
            out["sheet"].append(f"- Blank limits closer than the material arrives: {a.upper()} {f(n + m)} to {f(n + p)} "
                                f"{u} (as bought: {f(n + tm)} to {f(n + tp)}). {b['source']}")
        else:
            out["failures"].append(
                f"blank: {what}. Widen the limits and the clean-up, or say in blank.source who measures and sorts "
                f"every blank, or how the blank is made to that size")
    # ---- smallest: clean-up of every face with stock on it, and what the first setup holds
    tris = stock_sim.part_triangles(job) if job.part_path is not None else None
    if tris is None:
        out["not_checked"].append("CLEAN-UP ON THE SMALLEST BLANK NOT CHECKED: the job has no part model")
    else:
        P = tris.reshape(-1, 3)
        pmin, pmax = P.min(axis=0), P.max(axis=0)
        k = J.unit_factor("inch", u)
        as_is, cleaned = [], []
        for i, a in enumerate("xyz"):
            kind = b["faces"][a]
            need = J.BLANK_CLEAN_UP[kind] * k
            for side, sgn in (("max", 1), ("min", -1)):
                name = f"{'+' if sgn > 0 else '-'}{a.upper()}"
                part = (pmax if sgn > 0 else pmin)[i]
                nom, small = sgn * (b["nominal"][side][i] - part), sgn * (b["smallest"][side][i] - part)
                if abs(nom) <= 0.002 * k:
                    as_is.append(name)
                elif small < need - eps:
                    left = f"leaves {f(small)} {u}" if small >= 0 else f"is {f(-small)} {u} SHORT of the part"
                    out["failures"].append(
                        f"blank: the smallest blank the sheet lets in {left} on the {name} face ({kind.replace('_', '-')}, "
                        f"{f(b['tol'][a][0])}; {f(nom)} at nominal). At least {f(need)} is wanted for the cut to clean "
                        f"it up: order or saw the blank {f(need - small)} {u} larger "
                        f"there, or narrow blank.tol with a blank.source that says how")
                else:
                    cleaned.append(f"{name} {f(small)}")
        if as_is:
            out["lines"].append(f"blank faces with no stock on them at nominal, left as they arrive: {', '.join(as_is)} "
                                f"(the part's size there is the blank's own, inside the limits above)")
        out["judged_on"]["smallest"] = (
            "the part's outer faces against the smallest box: stock left to clean up "
            + (", ".join(cleaned) + f" {u}" if cleaned else "on no face")
            + (f"; {', '.join(as_is)} not cut" if as_is else ""))
    s0 = job.setups[0] if job.setups else None
    h = (s0.holding or {}) if s0 is not None else {}
    num = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool)
    if s0 is None or not (num(h.get("jaw_height")) and num(h.get("parallels"))) or stock_sim.axis_sign(s0) is None:
        out["not_checked"].append("GRIP ON THE SMALLEST BLANK NOT CHECKED: the first setup states no holding with "
                                  "jaw_height and parallels (or it is tilted)")
    else:
        j = int(np.argmax(np.abs(s0.matrix[2, :3])))
        a = "xyz"[j]
        t_nom, t_small = b["size"][j], b["size"][j] + b["tol"][a][0]
        jaw = float(h["jaw_height"]) - float(h["parallels"])
        g_nom, g_small = min(jaw, t_nom), min(jaw, t_small)
        words = (f"grip in {s0.name}: jaws {f(jaw)} {u} above the parallels; the blank is {f(t_nom)} high there, "
                 f"{f(t_small)} at its smallest, so {f(g_small)} of it is in the jaws and {f(t_small - g_small)} "
                 f"stands above them")
        if jaw > 0 and t_small - g_small <= eps:
            out["failures"].append(f"blank: {words}. The smallest blank the sheet lets in does not come up to the jaw "
                                   f"tops: nothing on top of it can be cut. Lower parallels or a thicker blank")
        elif jaw <= 0:
            out["failures"].append(f"blank: {words}. The parallels stand as high as the jaws: nothing holds the blank")
        else:
            out["lines"].append(words)
        out["judged_on"]["smallest"] = (out["judged_on"].get("smallest", "") + "; " if out["judged_on"].get("smallest")
                                        else "") + f"the first setup's grip on the smallest thickness ({f(g_small)} {u})"
    out["lines"] += [f"judged on the {k} blank: {v}" for k, v in out["judged_on"].items()]
    out["sheet"].insert(0, "- " + b["sheet_line"])
    out["status"] = "fail" if out["failures"] or rap or ent else "pass"
    out["seconds"] = round(out["seconds"] + time.perf_counter() - t0, 3)
    return out


def blank_markdown(bl: dict | None) -> list[str]:
    if not bl:
        return []
    L = ["## Blank sizes the sheet allows" + (": NOT DECLARED" if bl["status"] == "not_declared" else
                                              f": {bl['status'].upper()}")]
    L += [f"- {x}" for x in bl.get("not_checked") or []] + [f"- FAIL: {x}" for x in bl["failures"]]
    L += [f"- warning: {x}" for x in bl["warnings"]] + [f"- {x}" for x in bl["lines"]]
    if bl.get("seconds"):
        L.append(f"- cost of the blank checks: {bl['seconds']} s")
    return L + [""]


def _cone_words(c: dict, u: str) -> str:
    """One line for a drill whose point angle leaves the modelled bottom cone of a blind hole short
    (checks.intended.Intent.cones_short)."""
    short = []
    if c["tip_short"] > 0:
        short.append(f"the tip stays {c['tip_short']:.4f} {u} short of the modelled cone tip ({c['model_tip_depth']:.4f})")
    if c["full_diameter_short"] > 0:
        short.append(f"the full diameter ends {c['full_diameter_short']:.4f} {u} short of its modelled depth")
    return (f"{c['hole']} drill point: T{c['tool']} is a {c['tool_point_deg']:g} deg drill, the bottom of the "
            f"D{c['diameter']:.4f} hole is modelled as a {c['model_cone_deg']:g} deg cone. With the tip {c['tip_depth']:.4f} "
            f"deep ({c['file']}:{c['line']}) the full diameter ends at {c['full_diameter_depth']:.4f} (model "
            f"{c['model_full_diameter_depth']:.4f}) and " + " and ".join(short) + f". A {c['tool_point_deg']:g} deg point "
            f"cannot cut that cone: the metal left in it is NOT reported as leftover. Which one the drawing means, "
            f"the depth of the full diameter or of the tip, is the programmer's to say")


def _stock_words(st, sim_res, u) -> str:
    """What the Z-map held under a rapid that removed material, so a real hit can be told from the map's limit."""
    if not st:
        return ""
    under = (f"from Z{st['under']:.4f} up to Z{st['top']:.4f}" if st.get("under") is not None
             else f"up to Z{st['top']:.4f}, solid below")
    return (f". The stock this setup starts with ({sim_res.get('initial_stock')}) stands {under} at X{st['x']:.4f} "
            f"Y{st['y']:.4f} ({st['cells']} cell(s) of {sim_res.get('resolution'):g} {u} under the tool), and no cut of "
            f"this setup before that line took it away"
            + ("; its top there was made by a setup along another axis and is KNOWN ONLY TO ONE CELL (taken at "
               "its low end)" if st.get("known_to_cell") else "")
            + ". A column an earlier cut went right through holds no stock and is not counted")


def _segment_in_box(a, b, lo, hi) -> bool:
    """The segment a-b passes through the box lo..hi (slab test)."""
    t0, t1 = 0.0, 1.0
    for k in range(3):
        d = b[k] - a[k]
        if abs(d) < 1e-12:
            if a[k] < lo[k] or a[k] > hi[k]:
                return False
            continue
        x0, x1 = (lo[k] - a[k]) / d, (hi[k] - a[k]) / d
        t0, t1 = max(t0, min(x0, x1)), min(t1, max(x0, x1))
        if t0 > t1:
            return False
    return True


def settings_report(job: Job) -> dict:
    """Limits of this run that job.json sets away from the defaults (tolerances, sim, lint severities, machine,
    drill model, and per setup what is not judged). A job file can widen what passes with them, so each is
    printed with its default: the report never shows a pass under a moved limit without saying so."""
    from . import job as J
    out = []
    for name, have, dflt, keys in (("tolerances", job.tol, J.TOLERANCE_DEFAULTS_INCH, J.LENGTH_TOL),
                                   ("sim", job.sim, J.SIM_DEFAULTS_INCH, J.LENGTH_SIM),
                                   ("lint", job.lint, J.LINT_DEFAULTS, ()),
                                   ("machine", job.machine, J.MACHINE_DEFAULTS_INCH, J.LENGTH_MACHINE)):
        base = J._scaled(dflt, job.units, None, keys)
        for k, v in sorted(have.items()):
            d = base.get(k)
            num = all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in (v, d))
            if (abs(v - d) > 1e-9 * max(1.0, abs(d))) if num else v != d:
                out.append(f"job.json {name}.{k} = {v!r} (default {round(d, 6) if num else d!r})" if k in base else
                           f"job.json {name}.{k} = {v!r} (not a setting the checks know)")
    if job.drill_model != "cone":
        out.append(f"job.json drill_model = {job.drill_model!r} (default 'cone')")
    try:
        st = json.loads((job.root / "job.json").read_text()).get("stock")
    except (OSError, ValueError):
        st = None
    if isinstance(st, dict) and st.get("declared_in"):
        doc = st.get("document") or {}
        out.append(f"stock box {st.get('min')} to {st.get('max')} is from {st['declared_in']}, not the document's first "
                   f"setup ({doc.get('min')} to {doc.get('max')}): rapids and leftover are judged against the declared box")
    for s in job.setups:
        if s.expect_finish is False:
            out.append(f"setup {s.name}: expect_finish false, so material left on the part is NOT a failure in this setup")
        if s.leftover_floor_z is not None:
            out.append(f"setup {s.name}: leftover_floor_z {s.leftover_floor_z:g}, so material left below that Z is not judged")
        if s.initial_stock:
            out.append(f"setup {s.name}: initial_stock {s.initial_stock!r}, so this setup does not start from the blank the "
                       "setups before it leave")
    return {"failures": [], "warnings": out}


def air_report(job: Job) -> dict | None:
    """job.json stock.air (boxes of the stock box that hold no material: the opening between soft-jaw blanks)
    takes stock away before anything is simulated, so it can hide a crash. It is bounded and never silent:
    - a box that holds material of the PART is a FAIL (air cannot be where the part is);
    - every box is reported with its place and volume, and every rapid whose tool enters one is listed: the
      checks see no stock there, a person has to look at the blank.
    None when the job declares no air."""
    if not job.stock_air:
        return None
    import numpy as np
    from . import voxel_sim
    u = job.units
    res = float(voxel_sim.voxel_config(job)["resolution"])
    tris = stock_sim.part_triangles(job)
    stock_vol = float(np.prod(job.stock_max - job.stock_min))
    progs = []
    for s in job.setups:
        for f in s.nc_files:
            try:
                progs.append((s, f, Interpreter(job.units, _home_z(job, s)).run_file(f).program().moves))
            except Exception:      # the lint of that file reports it as a check that did not run
                continue
    out = {"boxes": [], "failures": [], "warnings": []}
    for lo, hi in job.stock_air:
        size = hi - lo
        box = f"part X {lo[0]:.4g}..{hi[0]:.4g}, Y {lo[1]:.4g}..{hi[1]:.4g}, Z {lo[2]:.4g}..{hi[2]:.4g}"
        row = {"min": [round(float(v), 5) for v in lo], "max": [round(float(v), 5) for v in hi],
               "volume": round(float(np.prod(size)), 5), "stock_pct": round(100 * float(np.prod(size)) / stock_vol, 2),
               "part_volume": None, "rapids": []}
        if tris is not None:
            r = min(res, float(size.min()) / 4)
            g = voxel_sim.VGrid(lo, hi, r, 1)
            P, _ = voxel_sim.voxelize_part(tris, g)
            n = int((P & g.box_mask(lo + r / 2, hi - r / 2)).sum())
            row["part_volume"] = round(n * r ** 3, 6)
            if n:
                out["failures"].append(
                    f"stock.air: the box at {box} holds {row['part_volume']:.4g} {u}3 of the PART. Air may be "
                    f"declared only where there is neither stock nor part (the opening between soft-jaw blanks): "
                    f"with it the checks see no stock there and a move into it is not a crash for them")
        for s, f, moves in progs:
            Rm, t = s.matrix[:3, :3], s.matrix[:3, 3]
            axis = np.abs(s.matrix[2, :3])
            along = axis > 0.999                     # the part axis the tool stands along (none: tilted setup)
            for m in moves:
                if m.kind != "rapid":
                    continue
                tl = job.tools.get(m.tool)
                rad = float(tl.diameter) / 2 if tl is not None else 0.0
                grow = np.where(along, 0.0, rad)
                a, b = (np.array(m.start, float) - t) @ Rm, (np.array(m.end, float) - t) @ Rm
                if not (np.isfinite(a).all() and np.isfinite(b).all()):
                    continue                         # position not yet known (the first moves of a program)
                if _segment_in_box(a, b, lo - grow, hi + grow):
                    row["rapids"].append({"setup": s.name, "file": Path(f).name, "line": m.line, "tool": m.tool,
                                          "text": m.text})
        rp = row["rapids"]
        out["warnings"].append(
            f"stock.air: the stock is declared OPEN (no material) at {box}: {row['volume']:.4g} {u}3, "
            f"{row['stock_pct']:g}% of the stock box"
            + (", no part material in it" if row["part_volume"] == 0 else
               ", NOT compared with a part (no model)" if row["part_volume"] is None else "")
            + ". Nothing in it is simulated: look at the blank. "
            + (f"{len(rp)} rapid line(s) run inside it, unchecked against stock: "
               + ", ".join(f"{x['file']}:{x['line']} T{x['tool']} `{x['text']}`" for x in rp[:6])
               + (", ..." if len(rp) > 6 else "") if rp else "No rapid enters it"))
        out["boxes"].append(row)
    return out


def _seat_row(job, setup, si, column, tilted, from_part) -> dict:
    """checks.scrap.seat_faces for setup number si (0-based), or the reason it could not be judged, in capitals."""
    from . import scrap as _scrap
    if column is None:
        return _scrap.seats_skipped(setup, "the simulation did not run")
    if from_part:
        return _scrap.seats_skipped(setup, f"THE FACES THIS SETUP SITS ON AND IS CLAMPED ON: setup {', '.join(from_part)} "
                                    f"starts from the finished part (initial_stock: part), so no stock is carried to judge")
    k0 = min((i for i, s in enumerate(job.setups) if not stock_sim.ColumnStock.carries(s)), default=None)
    if k0 is not None and si >= k0:
        return _scrap.seats_skipped(setup, f"THE FACES THIS SETUP SITS ON AND IS CLAMPED ON: setup {job.setups[k0].name} is "
                                    f"tilted, and the heights the Z-map carries stop there")
    if setup.inprocess_stock is not None or setup.voxel_stock is not None:
        return _scrap.seats_skipped(setup, "THE FACES THIS SETUP SITS ON AND IS CLAMPED ON: its stock comes from a file, "
                                    "not from the heights the Z-map carries")
    try:
        return _scrap.seat_faces(job, column, setup, stock_sim.part_triangles(job))
    except Exception as exc:
        row = _scrap.seats_skipped(setup, "crashed")
        row["failures"].append(f"CHECK DID NOT RUN: the judgement of the faces {setup.name} sits on crashed "
                               f"({type(exc).__name__}: {exc})")
        return row


def _fixture_row(job, setup, si, column, tilted, from_part) -> dict | None:
    """checks.fixture.row for setup number si (0-based): the plate as its own program cuts it against the holding
    record and the stock that goes on it. None when the setup is not held on a plate."""
    from . import fixture as _fixture
    h = setup.holding or {}
    if not isinstance(h.get("fixture"), dict):
        return None
    why = ""
    k0 = min((i for i, s in enumerate(job.setups) if not stock_sim.ColumnStock.carries(s)), default=None)
    if from_part:
        why = f"setup {', '.join(from_part)} starts from the finished part (initial_stock: part), so no stock is carried"
    elif k0 is not None and si >= k0:
        why = f"setup {job.setups[k0].name} is tilted, and the heights the Z-map carries stop there"
    elif setup.inprocess_stock is not None or setup.voxel_stock is not None:
        why = "the stock of this setup comes from a file, not from the heights the Z-map carries"
    try:
        return _fixture.row(job, setup, si, column, why)
    except Exception as exc:
        return {"setup": setup.name, "program": h["fixture"].get("program"), "warnings": [], "lines": [], "sheet": [],
                "not_checked": [], "pins_judged": False, "screws_judged": False, "failures": [
                    f"CHECK DID NOT RUN: {setup.name}, fixture plate: the comparison of the plate's program with the "
                    f"holding record and the stock crashed ({type(exc).__name__}: {exc})"]}


# seat lines that say a limit of the method on every job of that kind, not something this job left unjudged
_SEAT_METHOD = ("the faces it is clamped on: soft jaws", "the face that locates X: no stop, X is located by")
_SETUP_NOT = ("stock_sim: this setup starts from the finished part", "stock_sim: undercut tools NOT simulated by any check",
              "stock_sim: no holder data")


def not_checked_lines(report: dict) -> list[str]:
    """report["not_checked"]: one plain line per thing the checks of this report could NOT judge on this job. None
    of them is a failure and none is a pass: `the gate` carries the list to the hand-over and the head of the
    setup sheet, and is not a pass while one stands. Taken from the places that say it, never by searching text:
    the blank, the seats of every later setup, declared scrap, not_cut, left_on_face, the fixture plate, declared
    marks, the drill cones, and a setup whose stock, undercut cutters or holders no check swept."""
    L = []
    L += list((report.get("blank") or {}).get("not_checked") or [])
    fx = {r.get("setup"): r for r in (report.get("fixture") or {}).get("plates") or []}
    for r in (report.get("seats") or {}).get("setups") or []:
        f = fx.get(r.get("setup")) or {}
        for x in r.get("not_judged") or []:
            if x.startswith(_SEAT_METHOD):
                continue
            if x.startswith("the faces it is clamped on: held on a fixture") and f.get("screws_judged"):
                continue
            if x.startswith("the face at the stop: the stop locates the fixture plate") and f.get("pins_judged"):
                continue
            L.append(f"{r['setup']}: NOT JUDGED: {x}")
    sc = report.get("scrap") or {}
    if sc.get("status") == "not_judged":
        L += list(sc.get("warnings") or [])[:1]
    L += list(sc.get("not_checked") or [])
    L += [x for x in sc.get("warnings") or [] if x.startswith("scrap frame: WHICH OPERATION LEAVES")]
    for k in ("not_cut", "left_on_face"):
        X = report.get(k) or {}
        if X.get("status") == "not_judged":
            L += list(X.get("warnings") or [])[:1]
    L += list((report.get("fixture") or {}).get("not_checked") or [])
    L += list((report.get("marks") or {}).get("not_checked") or [])
    L += [n["message"] for n in report.get("notes") or [] if n.get("rule") == "drill_cones"]
    for s in report.get("setups") or []:
        L += [f"{s['setup']}: {x[len('stock_sim: '):]}" for x in s.get("warnings") or [] if x.startswith(_SETUP_NOT)]
    return list(dict.fromkeys(str(x) for x in L if x))


def marks_report(job, report: dict) -> dict | None:
    """report["marks"]: the marks job.json declares (checks.intended rule 6) with what each was accepted for, and a
    warning for a declared mark that cut nothing below the modelled face. None when the job declares none."""
    from . import intended
    it = job.__dict__.get("_intent")
    if it is None:
        # no simulation built the comparison with the model (it crashed, and says so itself): a job that declares
        # no mark has nothing to say here, and one that does says that its marks were not judged
        _, declared = intended.mark_ops(job)
        if declared is None:
            return None
        try:
            it = intended.for_job(job)
        except Exception as exc:  # noqa: BLE001
            rep = {k: (list(v) if isinstance(v, list) else v) for k, v in declared.items()}
            rep["not_checked"].append(
                f"THE MARKS job.json DECLARES WERE NOT CHECKED: the comparison with the part model did not run "
                f"({type(exc).__name__}: {' '.join(str(exc).split())[:200]}), so no cut was judged as a mark or as a "
                f"gouge. Run the check again when the model reads")
            if rep["status"] == "pass":
                rep["status"] = "not_checked"
            return rep
    if it.marks_rep is None:
        return None
    rep = {k: (list(v) if isinstance(v, list) else v) for k, v in it.marks_rep.items()}
    rows = [r for s in report.get("setups") or [] for r in (((s.get("stock_sim") or {}).get("intended") or {}).get("regions") or [])]
    rows += ((((report.get("voxel") or {}).get("final") or {}).get("intended") or {}).get("regions") or [])
    for k, o in enumerate(it.marks):
        text = it.describe(6, k)
        mine = [r for r in rows if r.get("rule") == "mark" and r.get("allowed") == text]
        if mine:
            rep["lines"].append(f"mark '{o['what']}': cut up to {max(r['max'] for r in mine):.4f} {job.units} below the "
                                f"modelled face ({o['file']}:{o['first']}-{o['last']})")
        else:
            rep["warnings"].append(
                f"job.json marks[{o['index']}] ({o['what']}): operation '{o['op']}' cut NOTHING below the modelled face "
                f"that the checks accepted as the mark: it runs in air or above the face (the mark is then not on the "
                f"part), cuts deeper than declared (then it stands as a gouge above), or the model carries the mark "
                f"(then take the declaration out)")
    return rep


def run_job(job_dir, out_dir=None, *, sim=True, res=None, png=False) -> dict:
    t0 = time.perf_counter()
    job = load_job(job_dir)
    if sim:
        from . import intended
        intended.prepare_job(job)        # adjustable boring heads: dialled diameter from the modelled bore
    out_dir = Path(out_dir) if out_dir else Path(job_dir) / "check_out"
    out_dir.mkdir(parents=True, exist_ok=True)
    multi = len(job.setups) > 1
    from_part = [s.name for s in job.setups if s.initial_stock == "part"]
    tilted = [s.name for s in job.setups if not stock_sim.ColumnStock.carries(s)]
    combined = sim and multi and job.part_path is not None and not tilted and not from_part
    column = stock_sim.ColumnStock(job, res or job.sim["resolution"]) if sim else None
    voxel = {"vx": None, "rep": None}

    def run_voxel(start=None):
        try:
            from . import voxel_sim
            vx = voxel_sim.run_voxel(job_dir, out_dir, res=res, png=png, start_stock=start)
            voxel["vx"] = vx
            voxel["rep"] = {k: vx.get(k) for k in ("status", "failures", "warnings", "final", "runtime_s") if k in vx}
        except Exception as exc:  # never lose the Z-map report because the voxel sim broke: a loud FAIL instead
            voxel["rep"] = {"status": "error", "failures": [
                f"CHECK DID NOT RUN: voxel_sim crashed ({type(exc).__name__}: {exc}). The 3D comparison with the "
                f"part (gouge, leftover, undercut cutters, tilted setups) was not made"]}

    if sim and (job.part_path is not None or tilted):
        # 3D voxel simulation across all setups (side/tilted included); authoritative for the final part. It
        # runs first: a tilted setup, and every setup after it, starts its Z-map from the stock this leaves.
        start = {}
        if tilted:
            k0 = min(i for i, s in enumerate(job.setups) if not stock_sim.ColumnStock.carries(s))
            for i in range(k0, len(job.setups)):
                s = job.setups[i]
                if s.initial_stock != "part" and s.inprocess_stock is None:
                    start[i] = out_dir / f"start_stock_{i + 1}.npz"
        # ... and every later setup's start is written for the lints (checks.productivity judges each cut by the
        # stock that is in front of the tool: metal an earlier setup removed is not there). Only a tilted setup
        # and those after it start their own Z-map from it
        every = dict(start)
        for i in range(1, len(job.setups)):
            s = job.setups[i]
            if s.initial_stock != "part" and s.inprocess_stock is None:
                every.setdefault(i, out_dir / f"start_stock_{i + 1}.npz")
        for old in out_dir.glob("start_stock_*.npz"):
            old.unlink(missing_ok=True)
        run_voxel(every)
        for i, p in start.items():
            if p.exists():
                job.setups[i].voxel_stock = p
    setups = []
    seat_rows = []
    fixture_rows = []
    for si, s in enumerate(job.setups):
        if sim and si > 0:
            # the faces of the carried stock this setup sits on, is clamped on and is stopped against, judged on
            # what the setups before it left (checks.scrap.seat_faces): declared scrap never covers those
            seat_rows.append(_seat_row(job, s, si, column, tilted, from_part))
        if sim:
            # a plate this setup is held on: what the plate's own program cuts, against the holding record and
            # against the stock as it is before this setup cuts it (checks.fixture)
            fixture_rows.append(_fixture_row(job, s, si, column, tilted, from_part))
        # README: leftover in one setup's own view fails only for single-setup jobs unless the job says so;
        # with several setups the final checks decide (later setups remove what this view still shows)
        expect = s.expect_finish if s.expect_finish is not None else not multi
        setups.append(check_setup(job, s, sim=sim, res=res, out_dir=out_dir, png=png, column=column,
                                  expect_finish=expect))
    from . import intended as _intended
    report = {"job": str(Path(job_dir).resolve()), "units": job.units, "status": "pass",
              "runtime_s": 0.0, "intended_limits": _intended.declared_limits(job), "setups": setups,
              "notes": list(job.notes)}
    comp = {}
    for s in setups:
        for lr in s["nc_lint"]:
            for fd in lr["findings"]:
                if fd["rule"] == "cutter_comp":
                    comp[lr["file"]] = comp.get(lr["file"], 0) + fd["count"]
    if comp:
        report["notes"].append({"severity": "info", "rule": "cutter_comp", "message":
                                "cutter compensation (G41 / G42) on " + ", ".join(
                                    f"{f} x{n}" for f, n in sorted(comp.items()))
                                + ": the simulation follows the programmed path, not the compensated one. With "
                                "wear compensation (D holds only the wear) that is the cut, less the wear value; "
                                "with the tool radius in D the simulated tool runs on the part line and shows as a "
                                "gouge of one radius"})
    if combined:
        fin = stock_sim.final_check(job, column, save_dir=out_dir, png=png)
        fin["failures"] = []
        lf, t = fin["leftover"], job.tol
        big = [r for r in lf["regions"] if r["max"] > t["leftover_max"] and r["cells"] >= t["leftover_min_region_cells"]]
        if lf["cells"] and (lf["area_pct"] > t["leftover_area_pct_max"] or big):
            r0 = lf["regions"][0]
            fin["failures"].append(
                f"final leftover after all setups: max {lf['max']:.4f} {job.units}, {lf['area_pct']}% of part "
                f"area, worst at part {'XYZ' if len(r0['worst_xy']) == 3 else 'XY'} {r0['worst_xy']}"
                + (f" seen from {r0['view']}" if r0.get("view") else "")
                + f" (from top {fin['from_top_max']}, from bottom {fin['from_bottom_max']}, outside part "
                f"{fin['outside_part_max']}" + (f"; per view {fin['views']}" if fin.get("views") else "") + ")")
        report["final"] = fin
    elif sim and multi:
        why = (f"setup {', '.join(tilted)} is tilted (its axes are not part axes): each setup from there on is "
               f"judged from the stock the 3D voxel simulation carries, and the 3D voxel check below is the final "
               f"comparison" if tilted else
               f"setup {', '.join(from_part)} starts from the finished part (initial_stock: part)")
        report["final"] = {"note": f"combined Z-map leftover skipped: {why}", "failures": []}
    # undercut cutters: swept by the voxel check only, or by no check (checks.forms: the voxel check judges the
    # leftover of those too; `verified_by` waives only the thread form of a crib tap or thread mill)
    under = sorted({t for s in setups for k in ("undercut_in_voxel_only", "undercut_not_simulated")
                    for t in ((s.get("stock_sim") or {}).get(k) or [])}, key=lambda t: int(t[1:]))
    if sim and under and voxel["rep"] is None:
        run_voxel()                      # no part model and no tilted setup, but cutters only the voxel check sweeps
    if voxel["rep"] is not None:
        report["voxel"] = voxel["rep"]
    vx = voxel["vx"] or {}
    if under and report.get("voxel", {}).get("status") == "fail":
        # The Z-map does not sweep keyseat / T-slot / dovetail cutters, so its leftover where they cut is not a
        # finding: the 3D voxel check (which swept them, and failed for its own reasons listed below) judges
        # leftover for the whole part. Gouge, rapids, holder and flute findings of the Z-map stay.
        note = f"(Z-map does not sweep undercut cutters {', '.join(under)}: leftover is judged by the 3D voxel check) "
        for s in setups:
            moved = [f for f in s["failures"] if f.startswith("stock_sim leftover")]
            if moved:
                s["warnings"].extend(note + f for f in moved)
                s["failures"] = [f for f in s["failures"] if f not in moved]
                s["status"] = "fail" if s["failures"] else "pass"
        if report.get("final", {}).get("failures"):
            report["final"]["warnings"] = [note + f for f in report["final"]["failures"]]
            report["final"]["failures"] = []
    scrap = None
    if job.scrap:
        # job.json "scrap" (checks.scrap) is judged by the 3D voxel check: connectivity of the final stock. The
        # Z-map cannot tell a declared frame or offcut from leftover, so with scrap judged its leftover lines
        # are warnings and the voxel check is the judge of leftover (it failed for its own reasons listed below;
        # a voxel pass is handled next). Gouge, rapids, holder and flute findings of the Z-map stay.
        from . import scrap as _scrap
        scrap = vx.get("scrap") or _scrap.not_judged(job, "the 3D voxel check did not run or has no part model")
        report["scrap"] = scrap
        if column is not None and job.part_path is not None and not tilted and not from_part \
                and (scrap.get("frame") or {}).get("hold") in ("tabs", "skin"):
            # a tab or skin under one voxel may hold no voxel centre: the heights the Z-map carried tell a thin
            # floor from a cut that goes through (checks.scrap.floors_by_height)
            before = len(scrap["failures"])
            _scrap.apply_heights(scrap, _scrap.floors_by_height(job, column, stock_sim.part_triangles(job)))
            if len(scrap["failures"]) > before and report.get("voxel"):
                report["voxel"] = dict(report["voxel"], warnings=list(report["voxel"].get("warnings") or [])
                                       + ["scrap: the frame's tabs / skin were judged on the Z-map's cut heights: see Declared scrap"])
        if scrap["status"] != "not_judged" and report.get("voxel", {}).get("status") == "fail":
            note = "(job.json scrap is declared: the Z-map cannot tell it from leftover, the 3D voxel check judges leftover) "
            for s in setups:
                moved = [f for f in s["failures"] if f.startswith("stock_sim leftover")]
                if moved:
                    s["warnings"].extend(note + f for f in moved)
                    s["failures"] = [f for f in s["failures"] if f not in moved]
                    s["status"] = "fail" if s["failures"] else "pass"
            if report.get("final", {}).get("failures"):
                report["final"]["warnings"] = [note + f for f in report["final"]["failures"]]
                report["final"]["failures"] = []
    if report.get("voxel", {}).get("status") == "pass":
        # The 3D voxel result (all setups, exact final comparison) overrides Z-map gouge/leftover calls, except
        # - a gouge shallower than one voxel: the voxel grid cannot see that, so the finer Z-map stays in charge;
        # - a gouge cut by a chamfer / spot / drill tool: those cuts are judged against the intended-cut limits,
        #   and being a few thousandths over a limit is far below the voxel size (a 0.019 edge break against a
        #   0.015 limit leaves no voxel centre outside the envelope), so a voxel pass says nothing about them.
        vres = float(vx.get("resolution") or 0.0)
        for s in setups:
            g = (s.get("stock_sim") or {}).get("gouge") or {}
            gmax = float(g.get("max") or 0.0)
            bt = g.get("by_intended_tool") or {}
            keep, moved = [], []
            for f in s.get("failures", []):
                if f.startswith("stock_sim gouge") and gmax < vres:
                    keep.append(f + f" [shallower than the {vres:g} voxel: the 3D check cannot refute it]")
                elif f.startswith("stock_sim gouge") and bt.get("cells"):
                    keep.append(f + f" [{bt['cells']} cells, max {bt['max']:.4f}, cut by {', '.join(bt['tools'])} at "
                                    f"XY {bt['worst_xy']}: {bt['not_waived']}. The voxel pass does not override a "
                                    f"gouge by a chamfer / spot / drill tool]")
                elif f.startswith(("stock_sim gouge", "stock_sim leftover")):
                    moved.append(f)
                else:
                    keep.append(f)
            if moved:
                s.setdefault("warnings", []).extend(f"(voxel_sim passed) {f}" for f in moved)
            s["failures"] = keep
            s["status"] = "fail" if keep else "pass"
        if report.get("final", {}).get("failures"):
            report["final"]["warnings"] = report["final"].pop("failures"); report["final"]["failures"] = []
    not_cut = None
    if job.not_cut:
        from . import notcut as _notcut
        not_cut = vx.get("not_cut") or _notcut.not_judged(job, "the 3D voxel check did not run or has no part model")
        report["not_cut"] = not_cut
    if job.left_on_face:    # a one-sided limit on one face: what was declared and what it covered
        report["left_on_face"] = vx.get("left_on_face") or {
            "status": "not_judged", "failures": [], "lines": [], "sheet": [], "faces": [], "units": job.units,
            "warnings": ["job.json left_on_face is declared but was NOT judged: the 3D voxel check did not run or "
                         "has no part model"]}
    from . import scrap as _scrap
    for fr in fixture_rows:     # what the fixture check judged is said once, there: not "the check does not know" here
        for r in seat_rows if fr else []:
            if r["setup"] != fr["setup"]:
                continue
            for key, start, what in (("screws_judged", "the faces it is clamped on: held on a fixture", "its screws"),
                                     ("pins_judged", "the face at the stop: the stop locates the fixture plate", "its pins")):
                if fr.get(key) and any(x.startswith(start) for x in r["not_judged"]):
                    r["not_judged"] = [x for x in r["not_judged"] if not x.startswith(start)]
                    r["lines"].append(f"{r['setup']}: held on a fixture plate: {what} are judged against the plate's "
                                      f"program and the part's holes under 'Fixture plate'")
    seats = _scrap.seats_report(job, seat_rows, column.res) if column is not None else None
    if seats:
        report["seats"] = seats
        _scrap.apply_seats(scrap, seats)
    marks = marks_report(job, report) if sim else None
    if marks:
        report["marks"] = marks
    past = None
    if job.past_model:      # cuts past the model inside a toleranced callout (job.json past_model): what each box covered
        from . import notcut as _notcut
        zrows = [r for s in setups for r in (((s.get("stock_sim") or {}).get("intended") or {}).get("regions") or [])]
        vrows = (((report.get("voxel") or {}).get("final") or {}).get("intended") or {}).get("regions") or []
        refused = _intended.for_job(job).past_refused if sim else {}
        past = _notcut.past_report(job, {"zmap": zrows, "voxel": vrows}, refused)
        report["past_model"] = past
    from . import fixture as _fixture
    fixt = _fixture.report(job, fixture_rows)
    if fixt:
        report["fixture"] = fixt
    air = air_report(job)
    if air:
        report["stock_air"] = air
    try:
        blank = blank_report(job, setups)
    except Exception as exc:        # never lose the report: a loud FAIL instead
        blank = {"status": "fail", "warnings": [], "lines": [], "sheet": [], "not_checked": [], "failures": [
            f"CHECK DID NOT RUN: the blank sizes of job.json blank were not judged ({type(exc).__name__}: {exc})"]}
    if blank:
        report["blank"] = blank
        if blank["status"] == "not_declared":       # said where `the gate` prints it every time
            report["notes"].append({"severity": "info", "rule": "blank_not_declared", "message": BLANK_NOT_DECLARED})
    report["job_settings"] = settings_report(job)
    if vx.get("not_simulated"):          # tools / forms no check sweeps, with their declared check (checks.forms)
        report["not_simulated"] = vx["not_simulated"]
    fails = any(s["status"] == "fail" for s in setups) or bool(report.get("final", {}).get("failures")) \
        or bool(air and air["failures"]) or bool(scrap and scrap["failures"]) or bool(seats and seats["failures"]) \
        or bool(not_cut and not_cut["failures"]) or bool(blank and blank["failures"]) \
        or bool(fixt and fixt["failures"]) or bool(marks and marks["failures"]) or bool(past and past["failures"]) \
        or report.get("voxel", {}).get("status") in ("fail", "error") \
        or any(n["severity"] == "error" for n in report["notes"]) or bool(report["intended_limits"]["errors"])
    # stages that could not run, in one list (the gate prints it first); each is already a failure above
    if sim and job.part_path is not None:   # drills whose point angle leaves a modelled bottom cone short
        try:
            cones = _intended.for_job(job).cones_short()
            if cones:
                report["drill_cones"] = [{**c, "text": _cone_words(c, job.units)} for c in cones]
        except Exception as exc:
            report["notes"].append({"severity": "info", "rule": "drill_cones", "message":
                                    f"drill points were NOT compared with the modelled bottom cones "
                                    f"({type(exc).__name__}: {exc})"})
    mesh = stock_sim.mesh_note(job)         # the mesher dropped a face of the model and a finer mesh healed it
    if mesh:
        report["notes"].append({"severity": "info", "rule": "model_mesh", "message": mesh})
    report["check_crashed"] = [f"{s['setup']}: {x}" for s in setups for x in s.get("check_crashed") or []] + [
        x for x in (report.get("voxel") or {}).get("failures") or [] if x.startswith("CHECK DID NOT RUN")] + [
        x for x in (seats or {}).get("failures") or [] if "CHECK DID NOT RUN" in x] + [
        x for x in (blank or {}).get("failures") or [] if "CHECK DID NOT RUN" in x] + [
        x for x in (fixt or {}).get("failures") or [] if "CHECK DID NOT RUN" in x]
    report["status"] = "fail" if fails or report["check_crashed"] else "pass"
    if not_cut:     # a pass with a declared waiver in use is said as such: "pass WITH 1 MODELLED CUT(S) NOT MADE ..."
        from . import notcut as _notcut
        report["verdict"] = (report["status"] + " " + _notcut.verdict(not_cut)).strip()
    report["runtime_s"] = round(time.perf_counter() - t0, 2)
    report["intended_limits"] = _intended.declared_limits(job)      # again: which holes were cut past the default
    report["not_checked"] = not_checked_lines(report)
    report["sheet"] = sheet_lines(report)
    (out_dir / "report.json").write_text(json.dumps(report, indent=2, default=str))
    (out_dir / "report.md").write_text(markdown(report))
    return report


def limits_markdown(lim: dict | None) -> list[str]:
    """Head of the report: the limits for cuts the model does not show, and which ones the programmer loosened."""
    if not lim:
        return []
    u = lim["units"]
    rows = {r["limit"]: r for r in lim["rows"]}
    loose = [rows[k] for k in lim["loosened"]]
    if loose:
        head = "## Declared limits: LOOSENED BY THE PROGRAMMER (" + ", ".join(
            f"{r['limit']} {r['default']:g} -> {r['value']:g} {u} ({r['value'] - r['default']:+.4g})"
            for r in loose) + ")"
    else:
        head = "## Declared limits: none loosened"
    L = [head, "Cuts the model does not show are waived only inside these limits (job.json `intended`). "
         "hole_chamfer is measured from the thread major diameter where a tap or thread mill of the job cuts the "
         "hole, else from the modelled hole; it can be declared per hole or per thread "
         '(`"hole_chamfer": {"default": 0.015, "H05": 0.03}`).', ""]
    L += [f"- LOOSENED: {x}" for x in lim.get("loosened_detail") or []]
    if lim.get("loosened_detail"):
        L.append("")
    L += [f"| limit | used ({u}) | default | hard limit | source |", "|---|---|---|---|---|"]
    for r in lim["rows"]:
        if r["limit"] in ("drill_point", "tap_drill_room"):
            L.append(f"| {r['limit']} rule | {'on' if r['value'] else 'OFF'} | on | | {r['source']} |")
            continue
        mark = {"loosened": "**LOOSENED in job.json**", "tightened": "job.json (tighter than the default)",
                "off": "job.json (rule OFF)", "declared = default": "job.json (= default)"}.get(r["state"], "default")
        val = f"**{r['value']:g}**" if r["state"] == "loosened" else f"{r['value']:g}"
        name = r["limit"] + (f" ({'; '.join(r['holes'])})" if r.get("holes") else "")
        L.append(f"| {name} | {val} | {r['default']:g} | {r['hard_limit_is']} {r['hard_limit']:g} | {mark} |")
    L.append("")
    if lim.get("programmer_note"):
        L.append(f"Programmer's note (job.json `intended_note`, not checked): {lim['programmer_note']}")
    L += [f"- FAIL: {x}" for x in lim.get("errors", [])]
    L += [f"- {x}" for x in lim.get("notes", [])]
    if L[-1] != "":
        L.append("")
    return L


def markdown(report: dict) -> str:
    from .voxel_sim import intended_markdown
    u = report["units"]
    L = [f"# CNC check: {report['status'].upper()}" + (report.get("verdict") or "")[len(report["status"]):], "",
         f"Job `{report['job']}` ({report['units']}), {report['runtime_s']} s", ""]
    if report.get("check_crashed"):
        L += ["## CHECKS THAT DID NOT RUN (the job fails until they do)"] + [
            f"- {x}" for x in report["check_crashed"]] + [""]
    nk = report.get("not_checked") if "not_checked" in report else not_checked_lines(report)
    if nk:
        L += [f"## NOT CHECKED: {len(nk)} thing(s) no check of this report could judge (none is a pass)"] + [
            f"- {x}" for x in nk] + [""]
    L += limits_markdown(report.get("intended_limits"))
    air = report.get("stock_air")
    if air:
        L += ["## Stock declared as AIR (the checks see no material there: look at the blank)"]
        L += [f"- FAIL: {x}" for x in air["failures"]] + [f"- {x}" for x in air["warnings"]] + [""]
    if report.get("scrap"):
        from . import scrap as _scrap
        L += _scrap.markdown_lines(report["scrap"])
    if report.get("seats"):
        from . import scrap as _scrap
        L += _scrap.seats_markdown(report["seats"])
    if report.get("fixture"):
        from . import fixture as _fixture
        L += _fixture.markdown_lines(report["fixture"])
    mk = report.get("marks")
    if mk:
        L += [f"## Marks the model does not carry (job.json `marks`): {str(mk.get('status')).upper().replace('_', ' ')}"]
        L += [f"- FAIL: {x}" for x in mk["failures"]] + [f"- NOT CHECKED: {x}" for x in mk["not_checked"]]
        L += [f"- {x}" for x in mk["lines"]] + [f"- warning: {x}" for x in mk["warnings"]] + [""]
    if report.get("drill_cones"):
        L += ["## Drill points that leave a modelled bottom cone short (not a failure, not shown as leftover)"]
        L += [f"- {c['text']}" for c in report["drill_cones"]] + [""]
    if report.get("not_cut"):
        from . import notcut as _notcut
        L += _notcut.markdown_lines(report["not_cut"])
    if report.get("left_on_face"):
        from . import notcut as _notcut
        L += _notcut.left_markdown(report["left_on_face"])
    pm = report.get("past_model")
    if pm:
        L += [f"## Cut past the model inside a drawing tolerance (job.json `past_model`): {str(pm.get('status')).upper()}"]
        L += [f"- FAIL: {x}" for x in pm["failures"]] + [f"- {x}" for x in pm["lines"]]
        L += [f"- warning: {x}" for x in pm["warnings"]] + [""]
    L += blank_markdown(report.get("blank"))
    moved = (report.get("job_settings") or {}).get("warnings")
    if moved:
        L += ["## Limits this job sets itself (not the defaults: every pass in this report is a pass under THESE)"]
        L += [f"- {x}" for x in moved] + [""]
    shown = set((report.get("intended_limits") or {}).get("errors") or [])
    notes = [n for n in report.get("notes") or [] if n["message"] not in shown and n.get("rule") != "blank_not_declared"]
    if notes:
        L += ["## Tooling"] + [f"- {'FAIL: ' if n['severity'] == 'error' else ''}{n['message']}" for n in notes] + [""]
    for s in report["setups"]:
        L.append(f"## {s['setup']} ({s['wcs']}): {s['status'].upper()}")
        L.append(f"Files: {', '.join(s['nc_files'])}")
        for lr in s["nc_lint"]:
            st = lr["stats"]
            L.append(f"- `{lr['file']}`: {st['moves']} moves, tools {st['tools_used']}, "
                     f"est. cycle {st['cycle_time_min_est']} min")
        sim = s["stock_sim"]
        if sim:
            part = (f"gouge max {sim['gouge']['max']} ({sim['gouge']['area_pct']}%), leftover max "
                    f"{sim['leftover']['max']} ({sim['leftover']['area_pct']}%), ") if "gouge" in sim else "no part model, "
            cellp = sim.get("stock_known_to_a_cell_pct") or 0
            L.append(f"- stock_sim at {sim['resolution']} ({sim['initial_stock']}"
                     + (f"; {cellp}% of it made by setups along another axis, known to one cell" if cellp else "")
                     + f"): {part}rapids through stock "
                     f"{sim['rapid_through_stock']['count']}, holder hits {sim['holder_collision']['count']}, "
                     f"beyond flute {sim['beyond_flute_length']['count']}, thread tool in solid "
                     f"{sim['thread_tool_in_solid']['count']}, boring bar body in solid "
                     f"{sim.get('boring_bar_in_solid', {}).get('count', 0)}; {sim['timing_s']['total']} s")
            if "gouge" in sim:
                L += intended_markdown(sim.get("intended"), u, "cells")
        if s["failures"]:
            L += ["", "Failures:"] + [f"- {x}" for x in s["failures"]]
        if s["warnings"]:
            L += ["", "Warnings:"] + [f"- {x}" for x in s["warnings"][:20]]
            if len(s["warnings"]) > 20:
                L.append(f"- ... {len(s['warnings']) - 20} more in report.json")
        L.append("")
    fin = report.get("final")
    if fin:
        L.append("## Final (all setups, part frame)")
        if "leftover" in fin:
            lf = fin["leftover"]
            L.append(f"- leftover max {lf['max']} ({lf['area_pct']}%): from top {fin['from_top_max']}, "
                     f"from bottom {fin['from_bottom_max']}, outside part {fin['outside_part_max']}"
                     + (f"; per view {fin['views']}" if fin.get("views") else ""))
        if fin.get("note"):
            L.append(f"- {fin['note']}")
        L += [f"- FAIL: {x}" for x in fin.get("failures", [])]
        L += [f"- warning: {x}" for x in fin.get("warnings", [])]
        L.append("")
    vx = report.get("voxel")
    if vx:
        L.append(f"## 3D voxel check (all setups): {str(vx.get('status')).upper()}")
        vf = vx.get("final") or {}
        if vf:
            g = vf["gouge"]
            L.append(f"- gouge: {g['voxels']} voxels, max depth {g['max_depth']} {u}")
            for r in g["regions"][:5]:
                L.append(f"  - {r['voxels']} vox, max {r['max']} at {r['worst_xyz']}; "
                         + ", ".join(f"{x['setup']} {x['file']}:{x['line']}" for x in r.get("lines", [])[:3])
                         + (f". Not waived: {r['not_waived']}" if r.get("not_waived") else ""))
            L += intended_markdown(vf.get("intended"), u, "voxels")
        L += [f"- FAIL: {x}" for x in vx.get("failures") or []]
        L += [f"- warning: {x}" for x in (vx.get("warnings") or [])[:20]]
        L.append("")
    sheet = report.get("sheet") or sheet_lines(report)
    if sheet:
        L += ["## Say these on the sheet"] + sheet + [""]
    return "\n".join(L)


def sheet_lines(report: dict) -> list[str]:
    """What the setup sheet has to say about cuts the model does not show: the waived (intended) cuts of a
    report (run_job's dict or report.json), one line per hole by hole name (H05: the ids of checks.features),
    then the edge breaks, then restarts that need an earlier tool. Empty when there is nothing to say.
    First line is the heading "say these on the sheet: ..."; `the gate` prints the list last."""
    u = report.get("units", "")
    rows = []
    for s in report.get("setups") or []:
        for r in (((s.get("stock_sim") or {}).get("intended") or {}).get("regions") or []):
            rows.append({**r, "setup": s["setup"]})
    for r in ((((report.get("voxel") or {}).get("final") or {}).get("intended") or {}).get("regions") or []):
        rows.append(dict(r))
    holes, edges = {}, {}
    for r in rows:
        if r.get("rule") == "past_model":       # said once per box by report["past_model"]["sheet"]
            continue
        if r.get("hole"):
            k = (r["hole"], r["rule"], r.get("allowed"))
            if k not in holes or r["max"] > holes[k]["max"]:
                holes[k] = {**r, "where": f"{r.get('setup', '')} {r['file']}:{r['line']}"}
        elif r["rule"] in ("negative_stock", "mark"):
            k = ("", r["rule"], r.get("allowed"))
            if k not in holes or r["max"] > holes[k]["max"]:
                holes[k] = {**r, "where": f"{r.get('setup', '')} {r['file']}:{r['line']}"}
        elif r["rule"] == "edge_break":
            e = edges.setdefault(r["tool"], {"max": 0.0, "n": 0, "at": [], "allowed": r.get("allowed", "")})
            e["max"] = max(e["max"], r["max"])
            e["n"] += 1
            w = f"{r.get('setup', '')} {r['file']}:{r['line']}".strip()
            if w not in e["at"]:
                e["at"].append(w)
    L = []
    for (hole, rule, allowed), r in sorted(holes.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        what = {"hole_chamfer": "mouth chamfer", "drill_point": "drill point below the modelled floor",
                "tap_drill_depth": "tap drill deeper than the modelled floor",
                "negative_stock": "cut past the model on purpose",
                "mark": "declared mark, not in the model"}.get(rule, rule)
        L.append(f"- {hole} {what}: T{r['tool']} {r['where'].strip()}, {r['max']:.4f} {u} past the model. "
                 f"{str(allowed or '').strip()}".replace("-  ", "- "))
    for t, e in sorted(edges.items()):
        L.append(f"- edge breaks: T{t}, up to {e['max']:.4f} {u} past the model in {e['n']} place(s) "
                 f"({', '.join(e['at'][:4])}{', ...' if len(e['at']) > 4 else ''}). {e['allowed']}")
    for s in report.get("setups") or []:
        for r in (((s.get("stock_sim") or {}).get("restart_needs_earlier_tool") or {}).get("rows") or []):
            who = ", ".join(f"T{t}" for t in r["needs"]) or "its own earlier operation"
            L.append(f"- restart at T{r['tool']} in {s['setup']} ({', '.join(r['lines'][:3])}): only after {who} "
                     f"has cut there (the tool rapids to Z{r['to_z']:.4f}, {r['depth']:.4f} {u} into the stock the "
                     f"setup starts with)")
    lim = report.get("intended_limits") or {}
    for x in lim.get("loosened_detail") or []:
        L.append(f"- limit loosened in job.json: {x}")
    for b in (report.get("stock_air") or {}).get("boxes") or []:
        rp = b["rapids"]
        L.append(f"- the blank is open (declared air) at part min {b['min']} max {b['max']}, {b['volume']:.4g} {u}3: "
                 f"the checks see no material there"
                 + (f"; {len(rp)} rapid line(s) run inside it ({', '.join(x['file'] + ':' + str(x['line']) for x in rp[:4])}"
                    f"{', ...' if len(rp) > 4 else ''})" if rp else ""))
    # declared scrap (checks.scrap): the frame that comes loose, tabs / skin for the bench, offcut faces
    L += list((report.get("scrap") or {}).get("sheet") or [])
    L += list((report.get("seats") or {}).get("sheet") or [])
    L += list((report.get("fixture") or {}).get("sheet") or [])
    L += list((report.get("not_cut") or {}).get("sheet") or [])
    L += list((report.get("past_model") or {}).get("sheet") or [])
    L += [f"- {c['text']}" for c in report.get("drill_cones") or []]
    L += list((report.get("left_on_face") or {}).get("sheet") or [])
    L += list((report.get("relations") or {}).get("sheet") or [])
    L += list((report.get("blank") or {}).get("sheet") or [])       # the blank's sizes and limits (job.json blank)
    from . import forms as _forms          # tools the checks do not sweep: "first part: check <verified_by>"
    L += _forms.sheet_lines(report)
    if not L:
        return []
    return ["say these on the sheet: cuts and moves the model does not show, accepted by the checks as intended "
            "(the inspector and the operator see them only if the sheet says so)"] + L
