"""Regenerate site/tasks.js and the task table in docs/TASKS.md from tasks/*/task.json.

    python tools/site_tasks.py            # write both
    python tools/site_tasks.py --check    # exit 1 if either file is out of date
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TIER_ORDER = {"easy": 0, "medium": 1, "hard": 2}
PREFIX_ORDER = {"e": 0, "m": 1, "h": 2, "x": 3, "p": 4}
SOURCE_LABEL = {"synthetic": "synthetic", "catalogue": "catalogue", "public-real": "public real"}

# One line per task for docs/TASKS.md: the main thing the task tests.
FOCUS = {
    "e-01-mounting-plate": "Clearance holes, 1/4-20 taps, SHCS counterbores",
    "e-02-bracket-block": "R.188 pocket corners, .344 through slot, 10-32 taps",
    "e-03-cover-plate": "Thin .125 floor pocket, 82° countersinks, edge chamfer",
    "e-04-delrin-label-plate": "Plastic: pocket, reamed holes, 8-32 taps, text engraving",
    "h-01-thinwall-sensor-housing": ".050 ±.002 walls 1.000 deep, R.125 corners; finish order, no clamping on the walls",
    "h-02-lid-mould-cavity": "3D mould surfaces: 3° drafted walls, spherical floor, R.125 blend, .0002 scallop",
    "h-03-camera-knuckle": "30° face with holes normal to it, features on five other faces",
    "h-04-slide-carriage-block": "T-slot, 60° dovetail and internal ring groove, each with its own cutter",
    "h-05-clevis-yoke": "Two coaxial Ø.7500 H7 bores 2.5 in apart in separate ears, finished in one setup",
    "h-06-valve-cover-plate": "Drawing and model disagree on a thread, the overall length and a hole count",
    "h-07-micro-nozzle-block-17-4": "Ø.125 at .600 reach, Ø.040 holes at 6xD, 2-56 taps, slow data in stainless",
    "h-08-hose-saddle-clip-qty500": "Quantity 500 of a small part: many-up or bar-style fixturing, cycle time per part",
    "h-09-stepped-pivot-pin": "A turned part: flag it as a lathe job, then a mill plan in soft jaws and V-blocks",
    "h-10-obround-pump-adapter": "Bottom features within Ø.002 of a top bore on a part with no square edges",
    "m-01-bearing-block": "Bearing seat +.0010/-.0000, reamed dowels, taps on a side face",
    "m-02-manifold-block": "8xD passage, cross holes into it, 1/8 NPT ports, steel",
    "m-03-clamp-jaw": "Faces parallel .001, step, 1/2 SHCS counterbores, dowels",
    "m-04-dovetail-tslot-base": "60° dovetail and T-slot that need special cutters, two sides",
    "m-05-hydraulic-block-4140": "Pre-hard steel, NPT ports, 8xD passage, cross holes, four faces",
    "m-06-large-plate-40-holes": "12 x 10 plate that does not fit the vise, 40 holes",
    "m-07-tiny-contact-block": ".5 in brass part, qty 200, Ø.031 tools, 0-80 taps",
    "m-08-actuator-housing": "Stepped bore, flat-bottom holes, side pockets with islands (metric)",
    "m-09-sensor-cube": "Stepped bore, flat-bottom holes, side pockets with islands (metric)",
    "m-10-finned-support": "6 mm fins, open channels, side obrounds (metric)",
    "m-11-ribbed-clevis": "Clevis ears, pin bores, 4 mm webs, end ports, five faces (metric)",
    "p-01-nist-d2mi-bracket": "Real avionics bracket: bosses, underside fins, counterbores; PMI in the STEP, no drawing",
    "p-02-nist-mtc-plate": "Real plate: through features and engraving; no drawing",
    "p-03-rptu-step-block": "Real part: raised square pad and four blind holes; no drawing",
    "p-04-rptu-freeform-pocket": "Real part: square pocket with a freeform island; no drawing",
    "p-05-rptu-round-pocket-pins": "Real part: Ø75 round pocket, standing pins, freeform islands; no drawing",
    "x-01-thinwall-housing": ".080 walls 1.75 deep, holes through thin walls, three side faces",
    "x-02-ss-flange": "304 stainless, precision bore, face O-ring groove, hub fillet",
    "x-03-ribbed-heatsink": ".060 ribs 1.0 tall, deep narrow slots, second-side hold-down",
    "x-04-blended-cover": "Convex blends, floor fillets, spherical dome: 3D finishing",
    "x-05-angled-bracket": "30° face with holes normal to it: tilted setup",
    "x-06-bearing-housing-32h7": "Two coaxial Ø32 H7 bores in separate walls, ring grooves",
    "x-07-octagonal-housing": "Octagon from the block, cavity, slots on eight facets (metric)",
}

START = "<!-- tasks:start -->"
END = "<!-- tasks:end -->"


def load_tasks(tasks_dir: Path) -> list[dict]:
    out = []
    for p in sorted(tasks_dir.glob("*/task.json")):
        t = json.loads(p.read_text(encoding="utf-8"))
        out.append({
            "id": t["id"],
            "name": t.get("name") or t["id"],
            "tier": t.get("tier"),
            "source": t.get("source"),
            "material": t.get("material"),
            "drawing": (p.parent / "drawing.pdf").exists(),
        })
    out.sort(key=lambda t: (TIER_ORDER.get(t["tier"], 9), PREFIX_ORDER.get(t["id"][0], 9), t["id"]))
    return out


def tasks_js(tasks: list[dict]) -> str:
    head = ("// The public task set: id, name, tier, source, material, drawing.\n"
            "// Generated by tools/site_tasks.py from tasks/*/task.json. Do not edit by hand.\n")
    return head + "window.CNCGYM_TASKS = " + json.dumps(tasks, indent=1, ensure_ascii=False) + ";\n"


def short_material(m: str | None) -> str:
    return re.sub(r"\s*\(.*\)$", "", m or "").strip() or "-"


def counts(tasks: list[dict]) -> dict:
    c = {}
    for t in tasks:
        c.setdefault(t["tier"], {}).setdefault(t["source"], 0)
        c[t["tier"]][t["source"]] += 1
    return c


def tasks_table(tasks: list[dict]) -> str:
    c = counts(tasks)
    tiers = [t for t in ("easy", "medium", "hard") if t in c]
    n_draw = sum(t["drawing"] for t in tasks)
    lines = [f"{len(tasks)} public tasks: " + ", ".join(f"{sum(c[t].values())} {t}" for t in tiers)
             + f". {n_draw} have a drawing.", ""]
    lines += ["| Id | Name | Tier | Source | Material | What it tests | Drawing |",
              "|---|---|---|---|---|---|---|"]
    for t in tasks:
        lines.append("| {id} | {name} | {tier} | {src} | {mat} | {focus} | {d} |".format(
            id=t["id"], name=t["name"], tier=t["tier"], src=SOURCE_LABEL.get(t["source"], t["source"]),
            mat=short_material(t["material"]), focus=FOCUS.get(t["id"], ""), d="yes" if t["drawing"] else "no"))
    return "\n".join(lines)


def replace_block(text: str, block: str) -> str:
    if START not in text or END not in text:
        raise SystemExit(f"docs/TASKS.md lacks the {START} and {END} markers")
    a = text.index(START) + len(START)
    b = text.index(END)
    return text[:a] + "\n" + block + "\n" + text[b:]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tasks-dir", type=Path, default=ROOT / "tasks")
    ap.add_argument("--check", action="store_true", help="only report whether the files are up to date")
    a = ap.parse_args()
    tasks = load_tasks(a.tasks_dir)
    missing = [t["id"] for t in tasks if t["id"] not in FOCUS]
    if missing:
        print("no FOCUS line for: " + ", ".join(missing), file=sys.stderr)
    js_path = ROOT / "site" / "tasks.js"
    md_path = ROOT / "docs" / "TASKS.md"
    new_js = tasks_js(tasks)
    new_md = replace_block(md_path.read_text(encoding="utf-8"), tasks_table(tasks))
    stale = [p for p, s in ((js_path, new_js), (md_path, new_md))
             if not p.exists() or p.read_text(encoding="utf-8") != s]
    if a.check:
        for p in stale:
            print(f"out of date: {p.relative_to(ROOT)}")
        return 1 if stale else 0
    js_path.write_text(new_js, encoding="utf-8")
    md_path.write_text(new_md, encoding="utf-8")
    print(f"wrote site/tasks.js and docs/TASKS.md: {len(tasks)} tasks")
    return 0


if __name__ == "__main__":
    sys.exit(main())
