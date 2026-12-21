# Human baseline: NIST/MTC mounting plate

Source: NIST SMS Test Bed, tdp/mtc ("Design, Manufacturing, and Inspection Data for a Box Assembly", NIST with the Manufacturing Technology Centre UK, 2017), https://github.com/usnistgov/smstestbed (public NIST data; see docs/SOURCES.md). The full NIST notice is in NOTICE at the repository root: see NOTICE.

Changed by CNC Gym on 2026-12-21: the changes are listed below and in NOTICE.

## Original (unchanged)
- nc/PLATE-1.nc: NIST_MTC_CRADA_PLATE-1.NC byte for byte, renamed. Inch, G54, one operation, 7 tools. It ran on a Hurco VMX24 per the package machine list.

## Reconstructed by CNC Gym
- tools.json: from the program header comments.
- job.json and summary.json: one setup, as the program has one work offset.

## Not established
- Stock size and workholding. The package does not document them. The program cuts to Z-0.21 in, deeper than the 5 mm (0.197 in) plate, so the plate sat on something it could cut into.
- Part-to-setup transform.
- Cycle time. The package has real machine logs per part (PartData-Archive.zip, MTConnect) that could give it; CNC Gym has not parsed them yet.

## Caveats
- The 20 plate programs in the source are a designed experiment: speeds, feeds and tool lengths change on purpose per serial number. Plate 1 runs the "short tool, high speed, high feed" case. It is one valid human program, not the only one.
- S12000 exceeds the VF-2 limit of 8,100 rpm.
- The program ends with G58 X12. Y20. as a park move (Hurco practice).
