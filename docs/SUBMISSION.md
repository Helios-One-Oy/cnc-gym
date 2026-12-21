# Submission format

A submission is one folder. The gate reads job.json, tools.json and the NC files. The judge reads all of it.

```
out/
  job.json          # units, stock, setups in machining order
  tools.json        # the tools used, all from shop/crib.json
  nc/O1001.nc ...   # posted programs, Haas (Fanuc-style) G-code
  setup_sheet.md    # for the operator
  process_plan.md   # features, operations, tools, cutting data, order, why
  summary.json      # {task, setups, tools, cycle_time_min, questions[]}
```

## job.json
Lengths are in `units` ("inch" or "mm").
- `stock`: the blank as a box in part (STEP) coordinates: `{"min": [x, y, z], "max": [x, y, z]}` or
  `{"origin": [x, y, z], "size": [x, y, z]}`.
- `setups`: a list in machining order. Each setup has:
  - `name`, `wcs` (the work offset the program selects, for example "G54"),
  - `nc`: the NC files of this setup, paths relative to the folder, run in this order,
  - the transform from part coordinates to this setup's work coordinates, either
    `rotation_deg` [rx, ry, rz] (applied about X, then Y, then Z) and `translation` [tx, ty, tz],
    or `matrix`: a 4 x 4 matrix. A point p of the part is at R p + t in the program's coordinates,
    with the spindle along +Z,
  - optional `min_tool_z`: the lowest Z the tool tip may reach (parallels, vise). Going below it fails.
    The gate does not model the vise, clamps or fixtures beyond this one number. A program that runs into
    the workholding above it can pass the gate.
- optional `intended`: `{"edge_break": 0.015, "hole_chamfer": 0.015}`, the largest chamfer leg the
  checker accepts on modelled sharp edges and hole mouths when cut by a chamfer, spot or countersink tool.
  Each is capped at 0.03 in.
- other keys are ignored by the gate (a warning says so).

## What the gate checks against
- The STEP model only (part.step). Where the drawing and the model disagree (h-06 does on purpose), the gate
  follows the model and the judge reads the drawing. A cut the drawing asks for and the model does not show can
  fail the gate as a gouge, unless one of the waivers of docs/CHECKER.md covers it.
- One part, one station. job.json `stock` and each setup's transform describe one part station. For a many-up
  job (h-08, quantity 500) the gate checks one station. The setup sheet describes the fixture, the number of
  stations and how they repeat. Two ways to write the program:
  - each station under its own work offset (G54, G55, ...), with every station's code written out in full.
    The gate simulates each work offset on the same one station, so the code of every station is checked.
    The setup's `wcs` must be one of them. Subprograms (M97, M98) and G10 fail as unsupported.
  - stations shifted in X or Y under one work offset. Moves outside the one station's stock cut air in the
    simulation and are not checked. Only the station at the transform is.
- Setups at any angle: `rotation_deg` takes any angles, for example [35, 0, 0] for a part on a 35 degree
  angle block.

## tools.json
```json
{"units": "inch", "tools": [{"number": 3, "crib_id": "DR-STB-0.2500", "stickout": 1.5}]}
```
- `number`: the pocket, 1 to 20. The program calls it with `T3 M06` and `G43 H3`.
- `crib_id`: an id of shop/crib.json. Any other tool fails the gate.
- `stickout`: tip to holder nose, in `units`. Optional; the default grips the shank about 1.2 x its
  diameter. It must keep the flutes out of the collet and grip at least half a shank diameter.
- `holder`: optional, a holder id of the crib. The default is the row's holder.
- boring heads: `set_diameter`, the bore you dial. Without it the gate takes the modelled bore the cycle runs in.
- single-profile thread mills: `pitch` and `thread` (for example "M8x1.25").

## NC programs
Haas NGC, Fanuc-style. Each program must: set G20 or G21, G90 and a work offset before the first move;
change tools with `Tn M06`; apply `G43 Hn` with the same n before moving down; start the spindle with an
S word; set a feed before cutting; end with M30. Canned cycles G73, G76, G81 to G89 are read.
Macros, subprograms (M97, M98), G10, G12/G13, G47, G68, G51 and G93/G95 are not read and fail as
"unsupported". Cutter compensation (G41/G42) is accepted but simulated on the programmed path, so use it
for wear only.

## Worked example
tests/checks/fixtures/plate2 is a complete passing example: a 3 x 2 x 0.5 in plate with two 1/4 in
through holes, cut from a 3 x 2 x 0.55 in blank in one setup.

job.json:
```json
{"units": "inch", "material": "6061-T6",
 "stock": {"min": [0, 0, 0], "max": [3.0, 2.0, 0.55]},
 "setups": [{"name": "OP1", "wcs": "G54", "nc": ["nc/O1001.nc"], "rotation_deg": [0, 0, 0],
             "translation": [0, 0, -0.5], "min_tool_z": -0.75}]}
```
Work zero is the lower left corner of the finished top face, so the translation is [0, 0, -0.5].

tools.json:
```json
{"units": "inch", "tools": [
  {"number": 1, "crib_id": "FM-2.00-90", "use": "face top"},
  {"number": 2, "crib_id": "SPOT-0.375-90", "stickout": 1.25, "use": "spot holes"},
  {"number": 3, "crib_id": "DR-STB-0.2500", "stickout": 1.5, "use": "drill 1/4 through"}]}
```

nc/O1001.nc:
```
%
O1001 (PLATE2 OP1)
(T1 FM-2.00-90 2 IN FACE MILL)
(T2 SPOT-0.375-90 3/8 SPOT DRILL)
(T3 DR-STB-0.2500 1/4 STUB DRILL)
G20
G0 G17 G40 G49 G80 G90

(FACE TOP)
T1 M06
G0 G90 G54 X-1.2 Y0.5 S6000 M03
G43 H1 Z1. M08
Z0.1
G1 Z0. F30.
X4.2 F60.
Y1.5
X-1.2
G0 Z1.
M09
M05
G91 G28 Z0.
G90

(SPOT HOLES)
T2 M06
G0 G90 G54 X1. Y1. S5000 M03
G43 H2 Z1. M08
G98 G81 Z-0.08 R0.1 F15.
X2.
G80
M09
M05
G91 G28 Z0.
G90

(DRILL 1/4 THROUGH)
T3 M06
G0 G90 G54 X1. Y1. S4500 M03
G43 H3 Z1. M08
G98 G83 Z-0.6 R0.1 Q0.15 F18.
X2.
G80
M09
M05
G91 G28 Z0.
G28 Y0.
M30
%
```

Check it:
```sh
python -m cncgym check tests/checks/fixtures/plate2/task tests/checks/fixtures/plate2/out --json gate.json
# GATE PASS: 0 failure(s), 0 warning(s)
```
