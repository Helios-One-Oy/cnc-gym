# Sources of the public-real tasks

This page lists the public CNC material that was looked at for CNC Gym, what each source holds, and whether its terms let us redistribute it.

Classes:
- A: may be redistributed (public domain, CC0, CC BY, CC BY-SA, MIT, or explicit permission).
- B: free to download, but the terms do not allow redistribution in CNC Gym (all rights reserved, non-commercial or no-derivatives).
- C: unclear. No terms are stated. Default copyright applies, so we treat these as B until the owner says otherwise.

Licences were read on 2026-12-21 from the URLs given. The folder names are the names used when the material was collected.

| Source | What it holds | URL | Deciding text | Class |
|---|---|---|---|---|
| nist-sms-testbed | NIST SMS Test Bed TDPs: D2MI part 827-9999-904 (STEP AP242 with PMI, NX, Mastercam, 3 Haas programs, setup sheets); parts 906 and 908 (Mastercam and setup sheets only); NIST/MTC box, cover, plate (SolidWorks, SAT, plate STEP, drawings for box and cover, NC programs, inspection QIF, machine logs with real times) | https://github.com/usnistgov/smstestbed ; https://www.nist.gov/open/license | Package notice: "You may use, copy and distribute copies of the software in any medium, provided that you keep intact this entire notice. You may improve, modify and create derivative works..." nist.gov/open/license: "Data/works created by NIST employees ... generally are not subject to copyright protection within the United States." | A (see caveat) |
| zenodo-17035762 | 10 benchmark parts for single-setup 3-axis milling: STEP, Fusion-posted G-code (LinuxCNC, one 6 mm end mill), renders | https://zenodo.org/records/17035762 | Zenodo record metadata: license "cc-by-4.0". | A |
| mendeley-gtvvwmz7r7 | Energy-in-machining data set: 3 aluminium parts really cut on a Spinner U5-630 used as 3-axis; STEP, STL, Siemens 840D programs from NX, photos, tool list | https://data.mendeley.com/datasets/gtvvwmz7r7/2 | Dataset page: licence "CC BY 4.0" (Creative Commons Attribution 4.0 International). | A |
| kit-radar-hvvwn1kfwf7qt48z | KIT wbk milling experiments on a 3-axis horizontal mill: impeller, injection mold, thermoforming mold STEP (several parts per file) and Siemens programs, DoE | https://radar.kit.edu/radar/en/dataset/hvvwn1kfwf7qt48z | RADAR4KIT record: "This work is licensed under" CC BY 4.0. | A |
| kit-radar-vnnu3n9z7ndsnhfd | KIT wbk experiments on a DMG Mori CMX 600 V: Siemens programs for gear and impellers, DoE. No CAD. | https://radar.kit.edu/radar/en/dataset/vnnu3n9z7ndsnhfd | RADAR4KIT record states CC BY 4.0 (per the download notes; same repository terms as above). | A |
| thws-5axis-changeover | THWS Spinner U5-620 production data: NX programs for bottle opener, keychain, axis cross; tool table. No CAD. | https://github.com/ElMoe/Production-Data-Set-for-Five-Axis-CNC-Milling-with-Multiple-Changeovers | GitHub licence: CC-BY-4.0 (LICENCE file, "Attribution 4.0 International"). | A |
| hf-cncgen-preview | CNCGEN synthetic preview: 20 synthetic parts with JSON process plans. Not real, no G-code. | https://huggingface.co/datasets/jimmy-zhou/CNCGEN | Dataset card: license "cc-by-4.0". | A (synthetic, not used) |
| autodesk-haas-fusion | Autodesk + Haas Fusion courses 1 to 4: brake caliper parts, Fusion CAM files, drawings, process plans, Haas tool library | https://www.autodesk.com/learn/ondemand/course/haas-fusion-360-blueprints-cad-cam-cnc | Read me in the zip: "The contents of this course can be reused under the Creative Commons license, with attribution to Autodesk, and not for commercial purposes." | B (non-commercial) |
| titans-of-cnc-academy | Titans of CNC Academy: Building Blocks, Art of Fixturing, 513M isogrid, kids parts: prints, STEP, setup sheets, inspection reports, some Mastercam files. No G-code. | https://titansofcncacademy.com/terms | Terms: "You may not use materials for commercial purposes and you may not modify Content or redistribute modified materials." (CC BY-NC-ND 4.0) | B |
| worldskills | WorldSkills Skill 07 test projects 2019, 2024, 2026: drawings and STEP. No programs. | https://skill07.ch/index.php/testprojekte/ | Drawing title block: "Copyright (c) WorldSkills International. All Rights Reserved." | B |
| steptools-stepnc-demos | STEP Tools STEP-NC AP238 demos (Boxy part, crown wheel, engine casing boss) | https://www.steptools.com/stds/stepnc/ | Site footer: "Copyright STEP Tools Inc. All Rights Reserved"; no reuse licence on the pages. | B |
| haas-workbook | Haas mill programming workbook and answers (2015), UF class copy | https://www.haascnc.com/content/dam/haascnc/en/service/reference/programming-workbooks/mill---programming-workbook.pdf | Workbook: "Copyright 2015, Haas Automation"; reproduction for profit is prohibited, educational reproduction allowed. | B |
| haas-hfo-productivity | Productivity Inc (Haas Factory Outlet) mill programming manual 2025 | https://productivity.com/wp-content/uploads/2025/05/Mill-Programming-2025.pdf | PDF: "The document may not be reproduced without the express written permission of Productivity Inc, nor may it be sold." | B |
| nexgen-cnc-book | Fundamentals of CNC Machining (HSMWorks / Autodesk), textbook PDF | https://haastech.tamu.edu/wp-content/uploads/sites/5/2016/05/Autodesk_CNCBOOK.pdf | PDF: "Copyright 2012 HSMWorks ApS, All Rights Reserved". | B |
| haas-tip-of-the-day | Haas Tip of the Day ep81 bonus files: engraving programs, DXF, cheat sheets | https://www.haascnc.com/video/Video-Bonus-Content.html | No terms stated on the page. Default copyright applies. | C |
| nims | NIMS Level I CNC milling performance project: 4-page drawing and criteria | https://www.nims-skills.org/ | No terms stated. Default copyright applies. | C |
| skills-canada | Skills Canada 2024 and 2026 CNC contest descriptions, tool lists, picture sheets (not dimensioned) | https://www.skillscompetencescanada.com/ | No terms stated. Default copyright applies. | C |
| skills-ontario | Skills Ontario 2024 sample mill drawing (dimensioned) and 2026 scope | https://skillsontario.com/ | No terms stated. Default copyright applies. | C |
| skillsusa | SkillsUSA Ohio 2025 CNC 3-axis milling programmer sheet with a dimensioned drawing | https://www.ohioskillsusa.org/ | No terms stated. Default copyright applies. | C |
| worldskills-uk | WorldSkills UK CNC milling handbooks and pre-competition pack | https://www.worldskillsuk.org/ | No terms stated in the documents. Default copyright applies. | C |
| nyc-cnc | NYC CNC Fusion demo files (.f3d) from the Internet Archive | https://www.nyccnc.com/ | No terms stated with the files. Default copyright applies. | C |
| ucsb-super-mini-mill | UCSB training test part: STEP and SolidWorks file with HSMWorks CAM (not opened) | https://bpm-wiki.cnsi.ucsb.edu/dokuwiki/doku.php?id=haas_super_mini_mill_training_sop | Wiki text is marked CC BY-SA 4.0; the Drive files carry no terms. | C |

## Caveat on the NIST material
The NIST test bed packages were made with partners: D2MI with several companies, the box assembly with the Manufacturing Technology Centre (UK). Under 17 U.S.C. 105 only works of NIST employees are public domain in the United States. NIST publishes these packages with a notice that allows use, copying, distribution and modification if the notice is kept, credit is given and changes are marked, and its open-licence page says it may disseminate extramural data when the funding agreement gives it that right. We treat the material as class A on that basis, keep the credit line in every task, and mark our changes. Use of the NIST logo is not allowed.

## Tasks built from class A sources

| Task | Source | Tier | Human program | What CNC Gym changed |
|---|---|---|---|---|
| p-01-nist-d2mi-bracket | NIST D2MI 827-9999-904 | hard | yes: Haas, 3 programs (fixture, OP1, OP2), setup sheets | none to the STEP (copied byte for byte) |
| p-02-nist-mtc-plate | NIST/MTC box assembly, plate | medium | yes: 1 program, 7 tools | STEP re-exported with only the largest of 5 solids (the others are loose letter counters) |
| p-03-rptu-step-block | Zenodo 17035762, part 3 | easy | yes: Fusion, LinuxCNC, 1 tool | none |
| p-04-rptu-freeform-pocket | Zenodo 17035762, part 7 | medium | yes: Fusion, LinuxCNC, 1 tool | none |
| p-05-rptu-round-pocket-pins | Zenodo 17035762, part 9 | hard | yes: Fusion, LinuxCNC, 1 tool | none |

The human programs are under reference/<task>/ with a NOTES.md that says what is original and what was reconstructed.

## Class A material not used yet
- mendeley-gtvvwmz7r7: the WG back-side part (two lobes with a bore and a cross pocket) and the Enerman bar would make good easy to medium tasks. The STEP files have the long axis on Z and need re-orienting. The programs are Siemens 840D with probing cycles and CYCLE800, so they would need translation before a Haas gate can read them.
- kit-radar-hvvwn1kfwf7qt48z: the STEP files hold two or more parts each and the machine is horizontal. Splitting them is possible but was not done.
- NIST D2MI 906 and 908: geometry only inside Mastercam files, which we cannot read.
- NIST/MTC box: only SAT and SolidWorks geometry; needs a SAT to STEP converter. Its five operations and the real machine logs make it a strong future hard task.
- NIST/MTC cover: the published program covers only the engraving.

## Class B and C material worth a task later
We copy none of these files. tools/fetch_sources.py lists their URLs and sha256 so a user can fetch them for private use.
- WorldSkills Skill 07 2024 M1 (6061, 150 x 100 x 50 blank) and 2019 M2 (C45E steel): real dimensioned drawings with tolerances plus STEP. Hard.
- Titans of CNC Building Blocks and Art of Fixturing: prints, STEP and setup sheets with tool lists for a Haas. Easy to medium.
- Autodesk + Haas brake caliper (courses 1 to 4): drawing, Fusion CAM with toolpaths, process plan, written for a VF-2. Medium. Non-commercial terms.
- Skills Ontario 2024 sample mill drawing, NIMS Level I project, SkillsUSA 2024 regional part: dimensioned drawings without models.
