# Human baseline: NIST D2MI 827-9999-904

Source: NIST SMS Test Bed, tdp/d2mi, https://github.com/usnistgov/smstestbed (public NIST data; see docs/SOURCES.md). The full NIST notice is in NOTICE at the repository root: see NOTICE.

Changed by CNC Gym on 2026-12-21: the changes are listed below and in NOTICE.

## Original (unchanged)
- nc/O1003_FIXT.nc, nc/O1001_OP1.nc, nc/O1002_OP2.nc: the three published programs, byte for byte. Only the file names changed (the originals are "827-9999-904, FIXT.NC" and so on). Haas dialect, inch (G20), G54, Mastercam X8 output.
- setup_sheet.md: the text of the three setup sheets, extracted with LibreOffice. The programmer name was removed.

## Reconstructed by CNC Gym
- tools.json: built from the tool lists on the setup sheets. Holder and reach data are left out. crib_id is null for every tool.
- job.json: setup order and work zero descriptions from the setup sheets.
- summary.json: counts only.

## Not established
- Stock size. The setup sheets do not give it.
- The rotation and translation from the part model to each setup frame.
- Cycle time. The package has no cut log or timing.
- Whether this exact program was cut. The package does not say.
- process_plan.md: not written. The program comments name each operation; no separate plan is published.

## Known issues for the gate
- The programs call S12000 (and S10000 for the face mill). The CNC Gym machine (VF-2) has 8,100 rpm.
- The programs use G08 P1 (Haas high-speed look-ahead), G10 L2 work offset writes and macro variables #501 to #515.
- FIXT makes a separate fixture plate, not the part. A gate that simulates stock against the part should skip it or give it its own stock.
