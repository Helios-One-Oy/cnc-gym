#!/usr/bin/env python3
"""Build and verify the CNC Gym task set.

    python tools/build_tasks.py build --source SRC_PARTS --private PRIV [--generator ENGINE_DIR] [--jobs N]
    python tools/build_tasks.py --verify [--private PRIV]

build: converts the maintainers' source parts (SRC_PARTS/<old id>/{part.step, spec.json, preview.png,
drawing.pdf}) into tasks/<id>/ and keys/<id>.json. The id map, the list of private parts and the text fixes
for private parts live in PRIV (id-map.json, overrides.json); private tasks and keys are written to
PRIV/tasks and PRIV/keys, never into this repo. With --generator, drawings are rendered again from the
scrubbed source spec, with the new id in the title block. Extra word lists and source kinds that apply only
to the maintainers' sources also live in PRIV/overrides.json (_forbidden_public, _forbidden_private, _scrub,
_source_kinds).

--verify: checks every task in tasks/index.json (and in PRIV/tasks/index.json when --private is given):
the STEP loads as one solid, its bounding box matches task.json, the drawing opens, the preview exists,
the key covers every feature, task.json carries no answer-key field, and no internal wording leaks.
Exit 0 when every task passes.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TIERS = {1: "easy", 2: "medium", 3: "hard"}
LICENCE = "CC BY 4.0 (pending)"
ATTRIBUTION = "Helios One"
KEY_FIELDS = ("intended_process", "expected_setups", "stock")
FEATURE_FIELDS = ("feature_id", "type", "qty", "key_dims", "location", "tolerance", "finish")

# Words that must never appear in a published task, key or drawing. PRIV/overrides.json "_forbidden_public"
# adds the maintainers' own list when --private is given.
FORBIDDEN = [r"/home/", r"answer key"]

# Generic scrubs applied to every task and key string (pattern, replacement). PRIV/overrides.json "_scrub"
# adds more pairs for the build.
SCRUB = [
    (r"\s*\(drawing\)", ""),
    (r"\s*Drawing and STEP agree on all (other )?dimensions checked\.", ""),
    (r"\s*Quantity not given on the drawing; \d+ assumed\.", ""),
    (r"the centre of the blank top face", "the centre of the top face"),
    (r"(\d+) mm removed on", r"inset \1 mm on"),
    (r"^Answer key(?: \(judgment\))?:\s*", ""),
]
SOURCE_KINDS = {"t": "synthetic", "c": "catalogue"}

CAT_ENVELOPE = ("The square base 80 x 80 x 16 (Z -70..-54: four sides and bottom) and the top face Z0 carry no "
                "machining requirement; as-supplied finish is acceptable.")
# Note rewrites applied to every task (after SCRUB).
NOTE_MAP = {
    "The square base 80 x 80 x 16 (Z -70..-54: four sides and bottom) and the top face Z0 are the as-supplied faces "
    "of a pre-sized 80 x 80 x 70 blank and stay unmachined; Z0 is the blank top.": CAT_ENVELOPE,
}

# Fixes for public tasks, keyed by task id. "notes" replaces the whole list; "features" patches fields;
# "flags" are the points a good programmer raises (key only).
PUBLIC_FIXES: dict[str, dict] = {
    "e-01-mounting-plate": {"features": {"F01": {"key_dims": "top face, .500 thick"}},
                            "flags": ["Thread callouts govern: tapped holes are modeled at tap-drill size."]},
    "e-02-bracket-block": {"features": {"F01": {"key_dims": "top face, .750 thick"}},
                           "flags": ["The .344 slot is through: the part must sit clear of the slot (parallels placed outside it)."]},
    "e-03-cover-plate": {"features": {"F01": {"key_dims": "top face, .375 thick"}},
                         "flags": ["The .125 floor under a 5 x 4 pocket is thin: it needs full support and light floor passes.",
                                   "82° countersinks need an 82° tool, not a 90° spot drill."]},
    "e-04-delrin-label-plate": {"notes_replace": {"Thickness .500 is sheet stock thickness (±.010 acceptable).":
                                                  "Thickness .500 ±.010."},
                                "flags": ["Acetal: light clamping, sharp tools, no thread-forming taps.",
                                          "Reamed Ø.2500 holes in acetal close up: say how size is held and checked."]},
    "m-01-bearing-block": {"flags": ["Bearing seat Ø1.2598 +.0010/-.0000 needs a finish method that holds .001 (boring head or controlled interpolation) and in-process gauging.",
                                     "Side 1/4-20 holes need a second setup."]},
    "m-02-manifold-block": {"flags": ["Ø.250 passage 2.10 deep (8xD): peck strategy and coolant.",
                                      "Cross holes break into the passage: reduce feed at breakout and deburr the intersections."]},
    "m-03-clamp-jaw": {"features": {"F01": {"key_dims": "back face (-Z), flat"}},
                       "flags": ["Faces parallel within .001 and the step floor within .001: face both sides, finish passes after the flip."]},
    "m-04-dovetail-tslot-base": {"flags": ["The dovetail and the T-slot head need a dovetail cutter and a T-slot cutter; an end mill cannot form them. If the crib lacks one, say so."]},
    "m-05-hydraulic-block-4140": {"features": {"F01": {"key_dims": "main passage Ø.3125 x 2.50 deep along -X"}},
                                  "flags": ["Hydraulic part: passage intersections must be deburred and free of chips; say how.",
                                            "Ø.3125 x 2.50 deep in 28-32 HRC steel: drill choice, coolant and pecks matter.",
                                            "Drill the main passage before the cross holes, or reduce breakout feeds and state it."]},
    "m-06-large-plate-40-holes": {"flags": ["The 12 x 10 plate does not fit the 6 in vise: plan table clamping or a fixture plate.",
                                            "Clamps must move (or the plate be bolted through its own holes) to profile the periphery."]},
    "m-07-tiny-contact-block": {"flags": ["Qty 200 of a .5 in part: one part per vise load is not acceptable; plan bar or multi-part work holding.",
                                          "0-80 taps and Ø.031 tools at an 8,100 rpm spindle: low surface speed and tap breakage risk."]},
    "m-08-actuator-housing": {"notes_replace": {
        "The 80 x 80 x 70 exterior (four side faces, top face, bottom) is the finished blank surface and stays unmachined; the Ø12 islands in the side pockets stay flush with it.":
            "The 80 x 80 x 70 outside faces (four sides, top, bottom) carry no machining requirement; as-supplied finish is acceptable. The Ø12 islands in the side pockets stay flush with the side faces.",
        "Drawing gives the Ø14 blind holes as diameter and depth only; the STEP models them flat-bottomed at Z-8. STEP governs. All other drawing dimensions agree with the STEP.":
            "The Ø14 blind holes are flat-bottomed at Z-8."},
        "features": {"F03": {"key_dims": "Ø14 x 8 deep [Ø0.551 x 0.315], flat bottom"}},
        "flags": ["Ø14 holes are flat-bottomed: a pointed drill to depth leaves a cone.",
                  "Four side pockets: one setup per side on a 3-axis mill (or a 4th axis); the islands must not be cut."]},
    "m-09-sensor-cube": {"notes_replace": {
        "Only the listed features are cut: no bottom cuts, exterior facing, fillets, chamfers, threads or through holes. The side-pocket islands stay flush with the original side faces.":
            "Only the listed features are required: no bottom cuts, exterior facing, fillets, chamfers, threads or through holes. The side-pocket islands stay flush with the side faces."},
        "flags": ["Ø14 holes are flat-bottomed: a pointed drill to depth leaves a cone.",
                  "Four side pockets: one setup per side on a 3-axis mill (or a 4th axis); the islands must not be cut."]},
    "m-10-finned-support": {"flags": ["6 mm fins 18 mm tall: rough all channels before finishing any fin wall."]},
    "m-11-ribbed-clevis": {"flags": ["4 mm webs beside the side capsules: light radial finishing cuts.",
                                     "The two pin bores are not toleranced for coaxiality; state how they are aligned."]},
    "x-01-thinwall-housing": {"features": {"F01": {"key_dims": "bottom and top faces, 2.000 overall"}},
                              "flags": [".080 side walls 1.75 deep: deflection and chatter; finish in Z steps.",
                                        "Holes through the thin side wall need low thrust; deburr inside.",
                                        "Side features need setups on three faces (or a 4th axis)."]},
    "x-02-ss-flange": {"flags": ["Round part with a coaxial hub and bore: turning on a lathe is a reasonable alternative to state.",
                                 "304 work-hardens: no dwell, steady feed, coolant."]},
    "x-03-ribbed-heatsink": {"features": {"F02": {"key_dims": "9 closed slots .250 wide x 3.500 long x 1.000 deep, corner R.110, flat floor at Z.250"}},
                             "flags": [".060 ribs 1.000 tall (16:1): finish in Z steps while the rib is still supported.",
                                       "Second-side work holding must not clamp across the thin outer walls."]},
    "x-04-blended-cover": {"flags": ["3D blends and the dome need ball or corner-rounding tools; state the stepover for the .0005 scallop."]},
    "x-05-angled-bracket": {"key_replace": [["(30° angle block/parallel under the part in the vise, sine vise, or a dedicated fixture)",
                                              "(30° angle block/parallel under the part in the vise, or a dedicated fixture)"]],
                            "flags": ["The 30° face and the holes normal to it need a tilted setup (the 30° angle block); 3-axis interpolated angled holes are not acceptable."]},
    "x-06-bearing-housing-32h7": {"key_replace": [["clamped in the vise over the -X wall/base or against an angle plate:",
                                                    "clamped in the vise over the -X wall/base (the shop has no angle plate; the fixture plate with clamps and a 1-2-3 block is the listed alternative):"]],
                                  "flags": ["Two Ø32 H7 bores coaxial within .0005 in separate walls: finish both in one setup.",
                                            "DIN 472 grooves need a groove (keyseat-type) cutter, not an end mill or a thread mill."]},
    "x-07-octagonal-housing": {
        "features": {"F01": {"key_dims": "regular octagon 74 A/F [2.913], Z -54..0 (54 [2.126] tall), sharp vertical corners; the X/Y facets sit 3 mm inside the base edges"}},
        "flags": ["Eight facet slots: eight vise setups or a 4th axis; state the choice and its time cost.",
                  "Long reach to Z-54 from the top: check holder clearance."]},
}

def scrub(s: str) -> str:
    for pat, rep in SCRUB:
        s = re.sub(pat, rep, s, flags=re.I)
    return re.sub(r"\s{2,}", " ", s).strip()


def scrub_tree(o):
    if isinstance(o, str):
        return scrub(o)
    if isinstance(o, list):
        return [scrub_tree(x) for x in o]
    if isinstance(o, dict):
        return {k: scrub_tree(v) for k, v in o.items()}
    return o


def apply_replace(o, pairs):
    if not pairs:
        return o
    if isinstance(o, str):
        for a, b in pairs:
            o = o.replace(a, b)
        return o
    if isinstance(o, list):
        return [apply_replace(x, pairs) for x in o]
    if isinstance(o, dict):
        return {k: apply_replace(v, pairs) for k, v in o.items()}
    return o


# --------------------------------------------------------------------------------------------- geometry
def step_info(path: Path) -> dict:
    """Load a STEP with OCP: number of solids and the tight bounding box in mm."""
    from OCP.STEPControl import STEPControl_Reader
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopAbs import TopAbs_SOLID
    from OCP.Bnd import Bnd_Box
    from OCP.BRepBndLib import BRepBndLib
    r = STEPControl_Reader()
    if r.ReadFile(str(path)) != IFSelect_RetDone:
        return {"ok": False, "error": "STEP read failed"}
    r.TransferRoots()
    shape = r.OneShape()
    n, ex = 0, TopExp_Explorer(shape, TopAbs_SOLID)
    while ex.More():
        n += 1
        ex.Next()
    box = Bnd_Box()
    BRepBndLib.AddOptimal_s(shape, box, False, False)
    x0, y0, z0, x1, y1, z1 = box.Get()
    return {"ok": True, "solids": n, "bbox_mm": [round(x1 - x0, 3), round(y1 - y0, 3), round(z1 - z0, 3)],
            "min_mm": [round(x0, 3), round(y0, 3), round(z0, 3)]}


def pdf_pages(path: Path) -> int:
    try:
        out = subprocess.run(["pdfinfo", str(path)], capture_output=True, text=True, timeout=60).stdout
        m = re.search(r"^Pages:\s+(\d+)", out, re.M)
        if m:
            return int(m.group(1))
    except FileNotFoundError:
        pass
    from pypdf import PdfReader  # fallback
    return len(PdfReader(str(path)).pages)


def pdf_text(path: Path) -> str:
    try:
        return subprocess.run(["pdftotext", "-layout", str(path), "-"], capture_output=True, text=True,
                              timeout=60).stdout
    except FileNotFoundError:
        return ""


def clean_step_header(src: Path, dst: Path) -> None:
    """Copy the STEP with its metadata blanked and the geometry byte for byte.

    The header FILE_NAME gets the name part.step and empty time stamp, author, organisation, preprocessor,
    originating system and authorisation; comments in the header go. PRODUCT and PRODUCT_DEFINITION
    names (exporters write file names or dates there) become 'part' and 'design'; so does the product
    category name.
    """
    data = src.read_bytes()
    head_end = data.index(b"ENDSEC;")
    head, rest = data[:head_end], data[head_end:]
    head = re.sub(rb"/\*.*?\*/\s*", b"", head, flags=re.S)
    head = re.sub(rb"FILE_NAME\s*\(.*?\)\s*;", b"FILE_NAME('part.step','',(''),(''),'','','');", head,
                  count=1, flags=re.S)
    rest = re.sub(rb"(=\s*PRODUCT\s*\(\s*)'[^']*'\s*,\s*'[^']*'", rb"\1'part','part'", rest)
    rest = re.sub(rb"(=\s*PRODUCT_DEFINITION\s*\(\s*)'[^']*'\s*,\s*'[^']*'", rb"\1'design',''", rest)
    rest = re.sub(rb"(=\s*PRODUCT_RELATED_PRODUCT_CATEGORY\s*\(\s*)'[^']*'\s*,\s*'[^']*'", rb"\1'part',''", rest)
    dst.write_bytes(head + rest)


def relabel_preview(src: Path, dst: Path, title: str, sub: str) -> None:
    """Copy the preview and repaint its title band with the new id (the source band names the old id)."""
    from PIL import Image, ImageDraw, ImageFont
    import matplotlib
    im = Image.open(src).convert("RGB")
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, im.width, 80], fill=(255, 255, 255))
    fdir = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    big = ImageFont.truetype(str(fdir / "DejaVuSans.ttf"), 22)
    small = ImageFont.truetype(str(fdir / "DejaVuSans.ttf"), 16)
    d.text((16, 10), title, fill=(30, 30, 30), font=big)
    d.text((16, 48), sub, fill=(80, 80, 80), font=small)
    im.save(dst, optimize=True)


# --------------------------------------------------------------------------------------------- conversion
def split_process(text: str) -> tuple[list[str], list[str]]:
    """Pull 'also acceptable' and 'not acceptable' clauses out of an intended-process string."""
    alts, nots = [], []
    for c in re.split(r"(?<=[.;])\s+", text):
        c = c.strip().rstrip(";.")
        if not c:
            continue
        if re.match(r"(not acceptable|not accepted|not a )", c, re.I):
            nots.append(c)
        elif re.search(r"also acceptable|also accepted|is acceptable|are acceptable|accepted:|acceptable:", c, re.I):
            alts.append(c)
    return alts, nots


def make_task(new_id: str, src_spec: dict, source: str, fix: dict, has_drawing: bool, step: dict) -> dict:
    s = scrub_tree(copy.deepcopy(src_spec))
    s = apply_replace(s, fix.get("replace"))
    notes = [NOTE_MAP.get(n, n) for n in s.get("notes") or []]
    for a, b in (fix.get("notes_replace") or {}).items():
        a, b = scrub(a), b
        notes = [b if n == a else n for n in notes]
    if "notes" in fix:
        notes = list(fix["notes"])
    notes = [n for n in notes if n.strip()]
    feats = []
    for f in s.get("features") or []:
        g = {k: f[k] for k in FEATURE_FIELDS if k in f}
        g.update((fix.get("features") or {}).get(f["feature_id"], {}))
        feats.append(g)
    t = {
        "id": new_id,
        "name": fix.get("name", s.get("name")),
        "tier": TIERS[int(s["tier"])],
        "source": source,
        "material": fix.get("material", s.get("material")),
        "quantity": s.get("quantity"),
        "units": fix.get("units", s.get("units")),
        "size": fix.get("size", s.get("size_in")),
        "bounding_box_in": s.get("bounding_box_in"),
        "bounding_box_mm": step["bbox_mm"],
        "default_tolerance": fix.get("default_tolerance", s.get("default_tolerance")),
        "notes": notes,
        "features": feats,
        "drawing": "drawing.pdf" if has_drawing else None,
        "licence": LICENCE,
        "attribution": ATTRIBUTION,
    }
    return t


def make_key(new_id: str, src_spec: dict, source: str, fix: dict) -> dict:
    s = scrub_tree(copy.deepcopy(src_spec))
    s = apply_replace(s, fix.get("key_replace"))
    s = apply_replace(s, fix.get("replace"))
    setups, setup_notes = [], []
    for line in s.get("expected_setups") or []:
        (setups if re.match(r"Op\s?\d", line) else setup_notes).append(line)
    if not setups:  # setups written as judgment text (e.g. "this is a lathe part ...")
        setups, setup_notes = setup_notes, []
    feats = []
    for f in s.get("features") or []:
        ip = f.get("intended_process", "")
        alts, nots = split_process(ip)
        feats.append({"feature_id": f["feature_id"], "type": f.get("type"), "intended_process": ip,
                      "acceptable_alternatives": alts, "not_acceptable": nots})
    return {"id": new_id, "tier": TIERS[int(s["tier"])], "source": source, "stock": s.get("stock"),
            "expected_setups": setups, "setup_notes": setup_notes, "features": feats,
            "flags": list(fix.get("flags") or []), "licence": LICENCE, "attribution": ATTRIBUTION}


def source_kind(old_id: str) -> str:
    """Source kind from the first letter of a source id; PRIV/overrides.json "_source_kinds" adds kinds."""
    return SOURCE_KINDS[old_id[0]]


def drawing_job(args) -> tuple[str, str | None]:
    """Render a part's drawing from the scrubbed source spec, with the new id as part number (own process)."""
    generator, module, text_map, old_id, new_id, spec, out_pdf = args
    sys.dont_write_bytecode = True
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    sys.path.insert(0, str(Path(generator)))
    import importlib
    try:
        G = importlib.import_module(module)
        G.check_allowed(old_id)
    except PermissionError:
        return new_id, None
    G.customer_spec = lambda pid: G.D.strip_answer_keys(copy.deepcopy(spec))
    orig_build = G.Builder.build

    def build(self):
        doc = orig_build(self)
        doc["part"] = new_id
        doc["title"]["part_number"] = new_id.upper()
        return doc
    G.Builder.build = build
    orig_text = G.Painter.text

    def text(self, x, y, s, *a, **kw):
        return orig_text(self, x, y, text_map.get(s, s), *a, **kw)
    G.Painter.text = text
    import matplotlib.figure as MF
    orig_save = MF.Figure.savefig

    def savefig(self, *a, **kw):
        md = dict(kw.get("metadata") or {})
        md.update({"Creator": "CNC Gym drawing generator", "Producer": None, "Title": new_id, "Author": None,
                   "Subject": None, "Keywords": None})
        kw["metadata"] = {k: v for k, v in md.items() if k in ("CreationDate", "Creator", "Title", "Producer")}
        return orig_save(self, *a, **kw)
    MF.Figure.savefig = savefig
    with tempfile.TemporaryDirectory() as td:
        G.generate(old_id, Path(td) / "out", Path(td) / "keys", variants=0, png=False)
        shutil.copy(Path(td) / "out" / old_id / "drawing.pdf", out_pdf)
    return new_id, out_pdf


def cmd_build(a) -> int:
    src, priv = Path(a.source), Path(a.private)
    idmap = json.loads((priv / "id-map.json").read_text())
    priv_fix = json.loads((priv / "overrides.json").read_text()) if (priv / "overrides.json").exists() else {}
    SCRUB.extend(tuple(p) for p in priv_fix.get("_scrub", []))
    SOURCE_KINDS.update(priv_fix.get("_source_kinds", {}))
    private = set(idmap["private"])
    out = {"public": (ROOT / "tasks", ROOT / "keys"), "private": (priv / "tasks", priv / "keys")}
    index = {"public": [], "private": []}
    jobs, job_dir = [], {}
    for old_id, new_id in idmap["map"].items():
        side = "private" if old_id in private else "public"
        tdir, kdir = out[side]
        pdir = src / old_id
        spec = json.loads((pdir / "spec.json").read_text())
        fix = (priv_fix if side == "private" else PUBLIC_FIXES).get(new_id, {})
        d = tdir / new_id
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)
        kdir.mkdir(parents=True, exist_ok=True)
        clean_step_header(pdir / "part.step", d / "part.step")
        info = step_info(d / "part.step")
        has_drawing = (pdir / "drawing.pdf").exists()
        task = make_task(new_id, spec, source_kind(old_id), fix, has_drawing, info)
        if has_drawing:  # a source drawing goes as it is
            shutil.copy(pdir / "drawing.pdf", d / "drawing.pdf")
        elif a.generator:
            pub = dict(task, tier=int(spec["tier"]), size_in=task["size"], features=[dict(f) for f in task["features"]])
            jobs.append((a.generator, priv_fix.get("_generator_module", "drawings.generate"),
                         priv_fix.get("_drawing_text", {}), old_id, new_id, pub, str(d / "drawing.pdf")))
            job_dir[new_id] = d
        relabel_preview(pdir / "preview.png", d / "preview.png", f"{new_id}  {task['name']}",
                        f"{task['tier']}, {task['material']}, qty {task['quantity']}, {task['size']}")
        (d / "task.json").write_text(json.dumps(task, indent=1, ensure_ascii=False) + "\n")
        key = make_key(new_id, spec, source_kind(old_id), fix)
        (kdir / f"{new_id}.json").write_text(json.dumps(key, indent=1, ensure_ascii=False) + "\n")
        index[side].append({"id": new_id, "tier": task["tier"], "source": task["source"]})
    if jobs:
        with ProcessPoolExecutor(max_workers=a.jobs) as ex:
            for new_id, pdf in ex.map(drawing_job, jobs):
                tp = job_dir[new_id] / "task.json"
                t = json.loads(tp.read_text())
                t["drawing"] = "drawing.pdf" if pdf else None
                tp.write_text(json.dumps(t, indent=1, ensure_ascii=False) + "\n")
                print("drawing", new_id, "ok" if pdf else "none")
    else:  # no generator: keep only drawings already present
        for side in out:
            for e in index[side]:
                p = out[side][0] / e["id"]
                t = json.loads((p / "task.json").read_text())
                t["drawing"] = "drawing.pdf" if (p / "drawing.pdf").exists() else None
                (p / "task.json").write_text(json.dumps(t, indent=1, ensure_ascii=False) + "\n")
    order = {"easy": 0, "medium": 1, "hard": 2}
    for side in out:
        mine = {e["id"] for e in index[side]}
        ip = out[side][0] / "index.json"
        others = []  # tasks other builders put in the same index (e.g. public real parts) stay
        if ip.exists():
            others = [e for e in json.loads(ip.read_text()).get("tasks", [])
                      if e["id"] not in mine and not re.match(r"^[emx]-\d\d-", e["id"])]
        idx = sorted(index[side] + others, key=lambda e: (order.get(e["tier"], 9), e["id"]))
        (out[side][0] / "index.json").write_text(json.dumps({"tasks": idx}, indent=1) + "\n")
        print(side, len(idx), "tasks")
    return 0


# --------------------------------------------------------------------------------------------- verify
def verify_dir(tdir: Path, kdir: Path, forbidden: list[str]) -> tuple[list[str], int]:
    lines, bad = [], 0
    idx = json.loads((tdir / "index.json").read_text())["tasks"]
    pat = re.compile("|".join(forbidden), re.I) if forbidden else None
    for e in idx:
        tid, errs = e["id"], []
        d = tdir / tid
        try:
            t = json.loads((d / "task.json").read_text())
        except Exception as ex:  # noqa: BLE001
            lines.append(f"FAIL {tid}: task.json: {ex}")
            bad += 1
            continue
        if t.get("id") != tid or t.get("tier") != e["tier"]:
            errs.append("index and task.json disagree")
        if not re.match(r"^[emhxp]-\d\d-[a-z0-9-]+$", tid) or \
                tid[0] in "em" and tid[0] != t["tier"][0] or tid[0] in "hx" and t["tier"] != "hard":
            errs.append("id does not match tier")
        txt = json.dumps(t, ensure_ascii=False)
        for k in KEY_FIELDS:
            if f'"{k}"' in txt:
                errs.append(f"answer-key field {k} in task.json")
        for f in (d.iterdir()):
            if f.name not in ("part.step", "drawing.pdf", "task.json", "preview.png"):
                errs.append(f"unexpected file {f.name}")
        info = step_info(d / "part.step")
        if not info.get("ok") or info["solids"] != 1:
            errs.append(f"STEP: {info.get('error') or str(info['solids']) + ' solids'}")
        else:
            if t.get("bounding_box_mm") and any(abs(a - b) > 0.01 for a, b in zip(info["bbox_mm"], t["bounding_box_mm"])):
                errs.append(f"bbox {info['bbox_mm']} != task {t['bounding_box_mm']}")
            if t.get("bounding_box_in") and any(abs(a - b * 25.4) > 0.05 for a, b in
                                                zip(info["bbox_mm"], t["bounding_box_in"])):
                errs.append(f"bbox {info['bbox_mm']} mm != bounding_box_in {t['bounding_box_in']}")
        pages = 0
        if t.get("drawing"):
            try:
                pages = pdf_pages(d / "drawing.pdf")
            except Exception as ex:  # noqa: BLE001
                errs.append(f"drawing: {ex}")
            if pages < 1:
                errs.append("drawing has no pages")
        elif (d / "drawing.pdf").exists():
            errs.append("drawing.pdf present but task.json says none")
        prev = d / "preview.png"
        if not prev.exists() or prev.read_bytes()[:8] != b"\x89PNG\r\n\x1a\n":
            errs.append("preview.png missing or not a PNG")
        kp = kdir / f"{tid}.json"
        if not kp.exists():
            errs.append("no key")
        else:
            k = json.loads(kp.read_text())
            fids = {f["feature_id"] for f in t["features"]}
            kids = {f["feature_id"] for f in k["features"] if f.get("intended_process")}
            if fids - kids:
                errs.append(f"key misses features {sorted(fids - kids)}")
            if not k.get("stock") or not k.get("expected_setups"):
                errs.append("key has no stock or setups")
            txt += kp.read_text()
        if t.get("drawing") and pages:
            txt += pdf_text(d / "drawing.pdf")
            txt += subprocess.run(["pdfinfo", str(d / "drawing.pdf")], capture_output=True, text=True).stdout
        if pat:
            hits = sorted({m.group(0) for m in pat.finditer(txt)})
            if hits:
                errs.append(f"forbidden wording {hits}")
        if any(not str(n).strip() for n in t.get("notes") or []):
            errs.append("empty note")
        if t.get("source") == "public-real":  # third-party source: its own licence and a credit with a link
            if not t.get("licence") or "http" not in str(t.get("attribution")):
                errs.append("licence/attribution")
        elif t.get("licence") != LICENCE or t.get("attribution") != ATTRIBUTION:
            errs.append("licence/attribution")
        status = "ok  " if not errs else "FAIL"
        bad += bool(errs)
        bb = info.get("bbox_mm")
        lines.append(f"{status} {tid:32s} {t['tier']:6s} solids={info.get('solids')} bbox_mm={bb} "
                     f"drawing_pages={pages if t.get('drawing') else '-'} features={len(t['features'])}"
                     + ("" if not errs else "  " + "; ".join(errs)))
    return lines, bad


def cmd_verify(a) -> int:
    forbidden = list(FORBIDDEN)
    sets = [("public", ROOT / "tasks", ROOT / "keys", forbidden)]
    if a.private:
        priv = Path(a.private)
        idmap = json.loads((priv / "id-map.json").read_text())
        olds = [re.escape(o) for o in idmap["map"]]
        extra = json.loads((priv / "overrides.json").read_text()).get("_forbidden_public", []) \
            if (priv / "overrides.json").exists() else []
        sets[0] = ("public", ROOT / "tasks", ROOT / "keys", forbidden + olds + extra)
        extra_priv = json.loads((priv / "overrides.json").read_text()).get("_forbidden_private", []) \
            if (priv / "overrides.json").exists() else []
        sets.append(("private", priv / "tasks", priv / "keys", [r"/home/"] + extra_priv))
    total_bad = 0
    for name, tdir, kdir, forb in sets:
        lines, bad = verify_dir(tdir, kdir, forb)
        print(f"== {name}: {len(lines)} tasks, {bad} failing")
        print("\n".join(lines))
        total_bad += bad
    if a.private:  # the public tree must not hold a private task or key
        pub = {p.name for p in (ROOT / "tasks").iterdir() if p.is_dir()} | \
              {p.stem for p in (ROOT / "keys").glob("*.json")}
        privs = {e["id"] for e in json.loads((Path(a.private) / "tasks" / "index.json").read_text())["tasks"]}
        if pub & privs:
            print("FAIL private ids in the public tree:", sorted(pub & privs))
            total_bad += 1
    print("verify:", "PASS" if not total_bad else f"FAIL ({total_bad})")
    return 0 if not total_bad else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("cmd", nargs="?", choices=["build"])
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--source", default=os.environ.get("CNCGYM_SOURCE"), help="source parts directory")
    ap.add_argument("--private", default=os.environ.get("CNCGYM_PRIVATE"), help="private task directory")
    ap.add_argument("--generator", help="directory holding the drawing generator package (module name in PRIV/overrides.json)")
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args(argv)
    if a.cmd == "build":
        if not a.source or not a.private:
            ap.error("build needs --source and --private")
        rc = cmd_build(a)
        return rc if not a.verify else cmd_verify(a)
    if a.verify:
        return cmd_verify(a)
    ap.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
