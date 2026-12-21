# Human baseline: RPTU benchmark part 9

Source: Schmitz, Mertes, Schillinger, Wagner, "Benchmark Dataset of 10 Multi-Feature Models for Single-Setup 3-Axis Milling", Zenodo 2025, https://doi.org/10.5281/zenodo.17035762, CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). See NOTICE.

## Original (unchanged)
- nc/9.ngc: the published program, byte for byte. Fusion 360 CAM with the Autodesk generic 3-axis post, LinuxCNC dialect, mm, one tool (6 mm flat end mill), German operation names. The record says the parts were made on a three-axis machine.

## Reconstructed by CNC Gym
- tools.json: from the program header.
- job.json: stock box and part-to-setup transform. Both are inferred, not stated; the evidence is in job.json.
- summary.json: counts only.

## Not established
- Workholding. The record does not describe it.
- Cycle time. Not published.
- Material. Not stated in the record.
- setup_sheet.md and process_plan.md. Not published.

## Known issues for a Haas gate
- G64 P0.01 Q0.01 is LinuxCNC path blending. Haas does not take P and Q on G64.
- S16000 and S18000 exceed the VF-2 limit of 8,100 rpm.
- No coolant codes, no program number (O word).
