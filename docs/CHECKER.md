# The gate

`python -m cncgym check TASK_DIR OUT_DIR [--json PATH] [--png] [--res R] [--machine FILE]`

`--machine FILE` judges against another machine definition instead of shop/machine.json: spindle speed, feed,
travels, tool numbers and tool size limits come from that file. It exists for the human reference programs
(reference/p-*/), which ran on other machines (reference/machines/*.json). Benchmark runs never use it.
`python -m cncgym lint FILE --machine FILE` does the same for the lint alone.

Exit 0: pass. Exit 1: fail. Exit 2: invalid submission (missing or unreadable job.json or tools.json, an NC
file that does not exist, no part.step). The JSON report is
`{gate, passed, failures[{code, severity, setup, file, line, message}], warnings[...], stats{...}}`.
A failure names the NC file and line where the checker can tie it to one. `--png` writes gouge and leftover
maps per setup to OUT_DIR/gate_png/.

## What it does
1. Reads the submission (docs/SUBMISSION.md) and resolves every tool to its row in shop/crib.json and its holder.
2. Lints every NC file without geometry (cncgym/checks/nc_lint.py).
3. Simulates material removal on a Z-map (height field) per setup, seen along the spindle, with the real tool
   shapes (flat, ball, bull nose, drill, spot and chamfer cones), and carries the stock from setup to setup
   (cncgym/checks/stock_sim.py, zmap.py).
4. Runs a 3D voxel simulation of all setups and compares the final stock with the part
   (cncgym/checks/voxel_sim.py). It also sweeps keyseat, T-slot and dovetail cutters, which the Z-map cannot.
5. Waives cuts the model does not show but a shop makes on purpose, only when tool and place both fit
   (cncgym/checks/intended.py): edge breaks by chamfer tools on sharp edges, hole chamfers, drill points below
   blind holes, tap drill depth under tapped holes.

## Failure codes
| code | meaning |
|---|---|
| invalid_submission | the folder cannot be read (exit 2) |
| tool_not_in_crib, holder_not_in_crib | a tool or holder that is not in shop/crib.json |
| tool_not_in_list | an NC file calls a T number that tools.json does not list |
| tool_number | pocket outside 1 to 20, or listed twice |
| stickout, holder_fit, tool_too_long, tool_too_big, boring_range | the tool as set up cannot exist |
| units, wcs, safe_start | G20/G21, a work offset or G90 missing before the first move; axis words with no motion mode |
| g43_h | a tool moves down or cuts without G43, or H does not match T |
| toolchange | motion before any tool change, M06 without T |
| spindle, feed | a cut with the spindle off, S0, no feed |
| feed, rpm | F over 650 in/min, S over 8,100 rpm |
| travel | a program spans more than the machine's travel |
| canned_cycle, arc | a cycle or an arc the control would reject or misread |
| unsupported | code the checker cannot verify (macros, subprograms, G10, G68, ...) |
| program_end | no M30 / M02 |
| below_min_z | the tip goes below the setup's min_tool_z |
| rapid_through_stock | a G0 removes material |
| holder_collision | the holder or a shank wider than the cut touches material |
| beyond_flute_length | material above the flutes is cut |
| thread_tool_in_solid, boring_bar_in_solid | a tap, thread mill or boring bar enters solid stock |
| gouge | material removed below the part surface |
| leftover | unfinished: material left on a part face |
| check_crashed | a stage of the checker raised; the job fails rather than passing unchecked |

Warnings never fail the gate. They include coolant off while cutting, G0 below the clearance plane over the
raw blank, rapids close beside a wall, a restart that depends on an earlier cut, and every waived cut.

## Tolerances (inch; scaled for mm jobs)
- Gouge: more than 0.002 below the part surface on the Z-map. The 3D check measures each removed voxel centre
  against the model mesh. It adds the two errors of its own model to the 0.002: the mesh (up to 0.0005 off the
  true surface) and, where an arc move made the cut, the chords it follows instead of the arc (up to 0.001).
  So a wall cut 0.0017 past the model on purpose passes in both checks. The depth the 3D check reports is
  a voxel's, plus or minus half a voxel (0.005 at its default 0.01 voxel).
- Leftover: more than 0.005 above the part surface counts. The gate fails when leftover covers more than 0.5 %
  of the part's area seen from a setup, or when any region of 9 cells or more is taller than 0.02.
  Single-setup jobs are judged per setup; multi-setup jobs on the final stock.
- Rapid contact: a G0 that removes more than 0.0005.
- Holder clearance 0. Rapid clearance 0.039 above the stock.
- Edge break and hole chamfer: up to 0.015 leg by a chamfer, spot or countersink tool (job.json may raise
  it to 0.03). Drill points and tap drill depth only under modelled holes, with metal left under them.
- Z-map cell 0.01 by default (`--res` changes it). Arcs are cut into chords within 0.001. The STEP is meshed
  within 0.0005.

## Known limits
- A Z-map sees each setup from above. Undercuts, the far side of a wall and anything under an overhang are
  invisible to it. The 3D voxel check covers those, at its coarser voxel size.
- Only setups whose tool axis is a part axis (top, bottom, four sides) carry stock in the Z-map. Tilted setups
  are judged by the voxel check only.
- Cutter compensation (G41/G42) is not applied: the tool is simulated on the programmed path. Use it for wear.
- Macros, subprograms, G10, G12/G13, G47, G68, G51, G93/G95 are not interpreted and fail as unsupported.
- Threads are not simulated as threads. Taps and thread mills cut a reduced core and any contact with solid
  is reported. Thread depth and pitch are not checked against the drawing.
- Counterbore pilots are not modelled. The holder is a stack of cylinders.
- The gate does not model the vise, clamps or fixtures beyond the optional lowest tool Z (`min_tool_z`) the
  submission declares per setup. A program that runs into the vise jaws, a clamp or a parallel above that Z
  can pass the gate.
- Workholding is not judged: whether the part is held, can move, or is clamped on a face that is cut later.
- The gate does not judge cutting data beyond machine limits, the order of operations, tolerances on the
  drawing, surface finish or cycle time. The judge does.
- The 3D check works at voxel size. Leftover thinner than about half a voxel (0.005) on a wall it alone can
  see, and a gouge between 0.002 and 0.0035 on an arc-cut wall, can pass it.
- A cut past the model by a tool other than a chamfer, spot, countersink or drill is never waived.

## Undercuts (T-slots, dovetails, keyseats, ring grooves)
A Z-map sees each setup from above, so it cannot see an undercut. The Z-map leaves the cut of a keyseat, T-slot
or dovetail cutter in its stock and says so in a warning. The 3D voxel check sweeps these cutters with their
head, neck and shank, and judges gouge and leftover under the overhang. Checked on the dovetail and T-slot base
(m-04): a correct program with a 60 degree dovetail cutter and a keyseat cutter passes.

What is verified for an undercut: material left or removed under the overhang at voxel size; the neck and shank
against the stock (holder_collision); flutes above their length.
What is not verified:
- anything thinner than about half a voxel (0.005 at the default voxel), so the exact flank of a dovetail and
  the exact width of a groove are the judge's to read from the program, not the gate's;
- whether the cutter can get in: the gate simulates the path given, it does not check the entry route beyond
  the material the tool touches on the way;
- thread forms in a groove or undercut.
Pick the crib cutter whose angle matches the model. A 45 degree dovetail cutter in a 60 degree dovetail leaves
material along the flank (about 0.08 in on m-04) and fails as leftover.

## Tilted and side setups
`rotation_deg` takes any angles (for example [35, 0, 0], 35 degrees about X) and `matrix` any rigid transform.
A setup whose tool axis is a part axis (top, bottom, four sides) is simulated on the Z-map and in 3D. Any other
setup is simulated in 3D only.

## 3D surfaces and scallop
Ball and bull nose finishing leaves cusps. Cusps up to 0.005 high are not counted. Higher cusps count as
leftover: they fail when they cover more than 0.5 % of the part area seen from a setup, or when 9 cells or more
of one region stand over 0.02. In practice finish a 3D surface to a cusp of 0.005 or less (with a 1/4 in ball,
a stepover of about 0.07 in on a flat area, less on steep walls). The Z-map cell (0.01) and the voxel (0.01) are
coarser than such a stepover, so cusps are averaged out, not measured: the gate checks that the surface is
there, not its finish. Surface finish is the judge's.

## Human reference programs
reference/p-*/ hold published programs written by people for other machines. They are not CNC Gym
submissions: tools.json has no crib ids and some transforms are inferred. To gate one, map its tools onto
the crib, write job.json in the format of docs/SUBMISSION.md, and run
`python -m cncgym check tasks/p-NN-... OUT --machine reference/machines/FILE.json`.
Dialect the gate does not read still fails: macro variables, G10 and G08 (the NIST bracket), and Hurco
programs that apply tool length without G43 (the NIST plate). LinuxCNC G64 P Q is accepted.
