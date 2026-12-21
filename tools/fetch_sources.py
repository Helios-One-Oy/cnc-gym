#!/usr/bin/env python3
"""List and fetch public CNC material that CNC Gym may not redistribute.

The files below are class B or C in docs/SOURCES.md. CNC Gym does not ship them.
This script downloads them from the original publisher into a folder you choose and
checks each file against the sha256 recorded on 2026-11-23. Read each source's terms
before you use what you fetch.

Usage:
  python tools/fetch_sources.py list
  python tools/fetch_sources.py fetch OUT_DIR [--source NAME]
"""
import argparse, hashlib, json, os, sys, urllib.request

MANIFEST = json.loads(r'''[
 {
  "source": "autodesk-haas-fusion",
  "item": "course1-blueprints-cad-cam-cnc",
  "file": "course_resources.zip",
  "url": "https://files.upskill-dev.autodesk.com/public/aex/HaasF360/C1-CAD_CAM-Blueprints_CAD_CAM_CNC/data/course_resources.zip",
  "sha256": "4050873ddded36a97eb4da638b7c5d7b25a03bf242c048db92d0f59eeba38b9e",
  "bytes": 69374378
 },
 {
  "source": "autodesk-haas-fusion",
  "item": "course2-cad-cam-part-programming",
  "file": "course_resources.zip",
  "url": "https://files.upskill-dev.autodesk.com/public/aex/HaasF360/C2-CAD_CAM-PartProgramming/data/course_resources.zip",
  "sha256": "86bcf78eda17110461eaea3f069f7066e51fd724bbe138ced065cabcd2bd8ffb",
  "bytes": 201668598
 },
 {
  "source": "autodesk-haas-fusion",
  "item": "course3-drafting-soft-jaw",
  "file": "course_resources.zip",
  "url": "https://files.upskill-dev.autodesk.com/public/aex/HaasF360/C3-Draft_Soft_Jaw_Design_Programming/data/course_resources.zip",
  "sha256": "527ea296f7bacbeb59d51b752ea02dc7e503ecd81e9077597265f9cb11d2f288",
  "bytes": 85874688
 },
 {
  "source": "autodesk-haas-fusion",
  "item": "course4-finishing-inspection",
  "file": "course_resources.zip",
  "url": "https://files.upskill-dev.autodesk.com/public/aex/HaasF360/C4-Machined_Part_Finish_Inspect/data/course_resources.zip",
  "sha256": "63065690199a6b8226b73024b29de8ca51c231c9a0ca5dfa4d0de662bd842287",
  "bytes": 156390993
 },
 {
  "source": "titans-of-cnc-academy",
  "item": "aerospace-titan-513m-isogrid",
  "file": "AA-TITAN-FIX-513M-OP1-Operation-Setup-Sheet.pdf",
  "url": "https://api.titansofcnc.com/app/uploads/sites/2/2020/06/AA-TITAN-FIX-513M-OP1-Operation-Setup-Sheet.pdf",
  "sha256": "2fc21db84fb80244ef70bad15084f35276b8606b70ef2409e70e20843c2b322f",
  "bytes": 99077
 },
 {
  "source": "titans-of-cnc-academy",
  "item": "aerospace-titan-513m-isogrid",
  "file": "AA-TITAN-FIX-513M-OP2-Operation-Setup-Sheet.pdf",
  "url": "https://api.titansofcnc.com/app/uploads/sites/2/2020/06/AA-TITAN-FIX-513M-OP2-Operation-Setup-Sheet.pdf",
  "sha256": "327cf81531bf9bc48cd7233b5d6bbd027cba8dd2b82165c10e8e24f2ff096e31",
  "bytes": 105927
 },
 {
  "source": "titans-of-cnc-academy",
  "item": "aerospace-titan-513m-isogrid",
  "file": "FA-Inspection-Report-TITAN-513M-OP1-R2.pdf",
  "url": "https://api.titansofcnc.com/app/uploads/sites/2/2020/05/FA-Inspection-Report-TITAN-513M-OP1-R2.pdf",
  "sha256": "a3da9427ab4a7ed982db03859ffb9525b3ba67efa5f4381fea28b42e50a6da64",
  "bytes": 325224
 },
 {
  "source": "titans-of-cnc-academy",
  "item": "aerospace-titan-513m-isogrid",
  "file": "FA-Inspection-Report-TITAN-513M-OP2-R2.pdf",
  "url": "https://api.titansofcnc.com/app/uploads/sites/2/2020/05/FA-Inspection-Report-TITAN-513M-OP2-R2.pdf",
  "sha256": "406073698edf04917415b7dbf662feb83d558028a131bd5de22f56356a577031",
  "bytes": 693087
 },
 {
  "source": "titans-of-cnc-academy",
  "item": "aerospace-titan-513m-isogrid",
  "file": "TITAN-513M-OP1-Operation-Setup-Sheet.pdf",
  "url": "https://api.titansofcnc.com/app/uploads/sites/2/2020/10/TITAN-513M-OP1-Operation-Setup-Sheet.pdf",
  "sha256": "c6a318fb47b75a5af0046d94b38acdf0b50ff29541140761a412d4ba0b569cfa",
  "bytes": 98306
 },
 {
  "source": "titans-of-cnc-academy",
  "item": "aerospace-titan-513m-isogrid",
  "file": "TITAN-513M-OP2-Operation-Setup-Sheet.pdf",
  "url": "https://api.titansofcnc.com/app/uploads/sites/2/2020/10/TITAN-513M-OP2-Operation-Setup-Sheet.pdf",
  "sha256": "a74bb5495e5e0993127bd56a75705fbc3b4d1200cc8c0d884145a2a9f317a5e8",
  "bytes": 106287
 },
 {
  "source": "titans-of-cnc-academy",
  "item": "aerospace-titan-513m-isogrid",
  "file": "TITAN-513M-PRE-OP-Operation-Setup-Sheet.pdf",
  "url": "https://api.titansofcnc.com/app/uploads/sites/2/2020/10/TITAN-513M-PRE-OP-Operation-Setup-Sheet.pdf",
  "sha256": "4d3d3d5ee71189abc8a535ab66010e4e3c8f592e7ece16d5d09c5a65d1576b2a",
  "bytes": 97143
 },
 {
  "source": "titans-of-cnc-academy",
  "item": "aerospace-titan-513m-isogrid",
  "file": "TITAN-513M-RD-2020-BUBBLED.pdf",
  "url": "https://api.titansofcnc.com/app/uploads/sites/2/2020/06/TITAN-513M-RD-2020-BUBBLED.pdf",
  "sha256": "0d89ef4046ab5fdbfb3af9fec673380fd1558034b5a4aa464e0e3ec79a47bf3a",
  "bytes": 2942131
 },
 {
  "source": "titans-of-cnc-academy",
  "item": "aerospace-titan-513m-isogrid",
  "file": "TITAN-513M.stp",
  "url": "https://toc-academy.b-cdn.net/Aerospace%20Academy/TITAN-513M/TITAN-513M.stp",
  "sha256": "da3e1847e02ed884701c91dddad4a993d8e487b778bba67419ba00cd7e7b8c15",
  "bytes": 26898302
 },
 {
  "source": "titans-of-cnc-academy",
  "item": "art-of-fixturing-fix-401",
  "file": "TITAN-FIX-401 PRINT.pdf",
  "url": "https://toc-academy.b-cdn.net/TITAN%20ED/THE%20ART%20OF%20FIXTURING/FIX-401/TITAN-FIX-401%20PRINT.pdf",
  "sha256": "e4a62506968c42763197028441998de20936458e14a615f6e535fe6c549ea4f5",
  "bytes": 2148869
 },
 {
  "source": "titans-of-cnc-academy",
  "item": "art-of-fixturing-fix-401",
  "file": "TITAN-FIX-401.mcam",
  "url": "https://cdn.shopify.com/s/files/1/0545/4669/4317/files/TITAN-FIX-401.mcam?v=1730743563",
  "sha256": "f4be95cb1dda86839cc7059d9c1b77763b81c8a3b78ecdbd5e56b9395b19d18a",
  "bytes": 856581
 },
 {
  "source": "titans-of-cnc-academy",
  "item": "art-of-fixturing-fix-401",
  "file": "TITAN-FIX-401.stp",
  "url": "https://toc-academy.b-cdn.net/TITAN%20ED/THE%20ART%20OF%20FIXTURING/FIX-401/TITAN-FIX-401.stp",
  "sha256": "fdcf4321fb1022e72a645e85ab919cbdde04d71da4763d9fc228cb9fd5fa5784",
  "bytes": 838854
 },
 {
  "source": "titans-of-cnc-academy",
  "item": "art-of-fixturing-fix-401",
  "file": "TITAN-FIX-401B Setup Sheet.pdf",
  "url": "https://toc-academy.b-cdn.net/TITAN%20ED/THE%20ART%20OF%20FIXTURING/FIX-401/TITAN-FIX-401B%20Setup%20Sheet.pdf",
  "sha256": "a92d789420d6bc8fc8967e289a9e68b81a8953bc291e31e1828d6d8c6fcb7233",
  "bytes": 268228
 },
 {
  "source": "titans-of-cnc-academy",
  "item": "art-of-fixturing-fix-401",
  "file": "TITAN-FIX-401U Setup Sheet.pdf",
  "url": "https://toc-academy.b-cdn.net/TITAN%20ED/THE%20ART%20OF%20FIXTURING/FIX-401/TITAN-FIX-401U%20Setup%20Sheet.pdf",
  "sha256": "69fe5eb88564713bdb097c319d0bd0b25b57a054ecd1b41fd23450fd5768664d",
  "bytes": 250823
 },
 {
  "source": "titans-of-cnc-academy",
  "item": "art-of-fixturing-fix-402",
  "file": "TITAN-FIX-402 PRINT.PDF",
  "url": "https://toc-academy.b-cdn.net/TITAN%20ED/THE%20ART%20OF%20FIXTURING/FIX-402/TITAN-FIX-402%20PRINT.PDF",
  "sha256": "50afd19c51b12883ae169159d982775c7cf78655c404e6054515a1e70918ca6f",
  "bytes": 2028088
 },
 {
  "source": "titans-of-cnc-academy",
  "item": "art-of-fixturing-fix-402",
  "file": "TITAN-FIX-402.mcam",
  "url": "https://cdn.shopify.com/s/files/1/0545/4669/4317/files/TITAN-FIX-402.mcam?v=1730743563",
  "sha256": "ad4acf80b53fa0704189f92e2b773e40c75573af12ca7d584bbe6d92f9913587",
  "bytes": 587567
 },
 {
  "source": "titans-of-cnc-academy",
  "item": "art-of-fixturing-fix-402",
  "file": "TITAN-FIX-402.stp",
  "url": "https://toc-academy.b-cdn.net/TITAN%20ED/THE%20ART%20OF%20FIXTURING/FIX-402/TITAN-FIX-402.stp",
  "sha256": "67d51253cc6221f9935fc0a6838908f2a0f80b6a99409cc07ed8fcc1d1385d93",
  "bytes": 6628455
 },
 {
  "source": "titans-of-cnc-academy",
  "item": "art-of-fixturing-fix-402",
  "file": "TITAN-FIX-402B Setup Sheet.pdf",
  "url": "https://toc-academy.b-cdn.net/TITAN%20ED/THE%20ART%20OF%20FIXTURING/FIX-402/TITAN-FIX-402B%20Setup%20Sheet.pdf",
  "sha256": "e73b6872fd8155960250e5c20cdb5114846f9024b75bcac0594b994c7eac5d97",
  "bytes": 272653
 },
 {
  "source": "titans-of-cnc-academy",
  "item": "art-of-fixturing-fix-403",
  "file": "TITAN-FIX-403 PRINT.PDF",
  "url": "https://toc-academy.b-cdn.net/TITAN%20ED/THE%20ART%20OF%20FIXTURING/FIX-403/TITAN-FIX-403%20PRINT.PDF",
  "sha256": "ab4e8bb6311e15af8018fc801f1f5339b08ab76a0db3ba6b5a67440079d93964",
  "bytes": 2120164
 },
 {
  "source": "titans-of-cnc-academy",
  "item": "art-of-fixturing-fix-403",
  "file": "TITAN-FIX-403.mcam",
  "url": "https://cdn.shopify.com/s/files/1/0545/4669/4317/files/TITAN-FIX-403.mcam?v=1730743563",
  "sha256": "64a23c9c59bf0ef944b312d960cb651fb6265f5355af3aeacce80e97d1aa7646",
  "bytes": 545367
 },
 {
  "source": "titans-of-cnc-academy",
  "item": "art-of-fixturing-fix-403",
  "file": "TITAN-FIX-403.stp",
  "url": "https://toc-academy.b-cdn.net/TITAN%20ED/THE%20ART%20OF%20FIXTURING/FIX-403/TITAN-FIX-403.stp",
  "sha256": "fd2a78a5dffc07dd91b590b52b629b28b92a530abc498e958fb226b9a3b188d7",
  "bytes": 7525961
 },
 {
  "source": "titans-of-cnc-academy",
  "item": "art-of-fixturing-fix-403",
  "file": "TITAN-FIX-403B Setup Sheet.pdf",
  "url": "https://toc-academy.b-cdn.net/TITAN%20ED/THE%20ART%20OF%20FIXTURING/FIX-403/TITAN-FIX-403B%20Setup%20Sheet.pdf",
  "sha256": "39592778e77b16f772b4595824857b48f1b1959efadf8ad284fb785648ddf9d3",
  "bytes": 274359
 },
 {
  "source": "titans-of-cnc-academy",
  "item": "art-of-fixturing-fix-404",
  "file": "TITAN-404.PDF",
  "url": "https://toc-academy.b-cdn.net/TITAN%20ED/THE%20ART%20OF%20FIXTURING/TITAN-404M/TITAN-404.PDF",
  "sha256": "fa444b7bded1557fcc5fccbe5acb73e49ecd98c845556d5dda5afc2f86b57f63",
  "bytes": 713308
 },
 {
  "source": "titans-of-cnc-academy",
  "item": "art-of-fixturing-fix-404",
  "file": "TITAN-FIX-404 PRINT.pdf",
  "url": "https://toc-academy.b-cdn.net/TITAN%20ED/THE%20ART%20OF%20FIXTURING/FIX-404/TITAN-FIX-404%20PRINT.pdf",
  "sha256": "f5871a0e5783cffae2f5143ea0f7f69547a2b12a6c6fa83229bc7e6e6e8d5b01",
  "bytes": 1455746
 },
 {
  "source": "titans-of-cnc-academy",
  "item": "art-of-fixturing-fix-404",
  "file": "TITAN-FIX-404.mcam",
  "url": "https://cdn.shopify.com/s/files/1/0545/4669/4317/files/TITAN-FIX-404.mcam?v=1730743563",
  "sha256": "1758face3be6e225aebef4d954e78edfd33e916b1a97cedef1a45dfcbe3d8dbc",
  "bytes": 564025
 },
 {
  "source": "titans-of-cnc-academy",
  "item": "art-of-fixturing-fix-404",
  "file": "TITAN-FIX-404.stp",
  "url": "https://toc-academy.b-cdn.net/TITAN%20ED/THE%20ART%20OF%20FIXTURING/FIX-404/TITAN-FIX-404.stp",
  "sha256": "0c11b0ea5292a979513ad15170f38889aedb06d1c5392f17d92a0993fedddc51",
  "bytes": 2369937
 },
 {
  "source": "titans-of-cnc-academy",
  "item": "art-of-fixturing-fix-404",
  "file": "TITAN-FIX-404B Setup Sheet.pdf",
  "url": "https://toc-academy.b-cdn.net/TITAN%20ED/THE%20ART%20OF%20FIXTURING/FIX-404/TITAN-FIX-404B%20Setup%20Sheet.pdf",
  "sha256": "8df461e64741b47920d557814bdf947623cb9a7419a306e345075de407a948a9",
  "bytes": 276076
 },
 {
  "source": "titans-of-cnc-academy",
  "item": "art-of-fixturing-sub-400",
  "file": "TITAN-SUB-400.PDF",
  "url": "https://toc-academy.b-cdn.net/TITAN%20ED/THE%20ART%20OF%20FIXTURING/SUB-400/TITAN-SUB-400.PDF",
  "sha256": "50710b98bc5b6372bf536ad4476870030e8e86358c5d8e02812104ad5e020577",
  "bytes": 1585378
 },
 {
  "source": "titans-of-cnc-academy",
  "item": "art-of-fixturing-sub-400",
  "file": "TITAN-SUB-400.mcam",
  "url": "https://cdn.shopify.com/s/files/1/0545/4669/4317/files/TITAN-SUB-400.mcam?v=1730744681",
  "sha256": "3cec62002200d2800af62bbe69c7491292bb79ae83cc6c60204b3229bd27871d",
  "bytes": 2808509
 },
 {
  "source": "titans-of-cnc-academy",
  "item": "art-of-fixturing-sub-400",
  "file": "TITAN-SUB-400.stp",
  "url": "https://toc-academy.b-cdn.net/TITAN%20ED/THE%20ART%20OF%20FIXTURING/SUB-400/TITAN-SUB-400.stp",
  "sha256": "8e731491d5a8ecfb7ba1e7d823ffdfed6a36c488d90b7e7928701e2c6d880a9b",
  "bytes": 4334355
 },
 {
  "source": "titans-of-cnc-academy",
  "item": "building-blocks-shared",
  "file": "2021_MASTERCAM_ROCKET_TOOL_LIBRARY.tooldb",
  "url": "https://cdn.shopify.com/s/files/1/0545/4669/4317/files/2021_MASTERCAM_ROCKET_TOOL_LIBRARY.tooldb?v=1705419391",
  "sha256": "2a93c07c15def20c5016d34637716c0737393420ae8419bf801a7e67495b2991",
  "bytes": 15072256
 },
 {
  "source": "titans-of-cnc-academy",
  "item": "building-blocks-shared",
  "file": "Mill Setup Checklist_v6a.pdf",
  "url": "https://toc-academy.b-cdn.net/TITAN%20ED/TITAN%20BUILDING%20BLOCKS/Mill%20Setup%20Checklist_v6a.pdf",
  "sha256": "7caafa6f74b120d46a2a8c0f312f6bb0d7ca1e6fba3b696cb2ffb39bba03f11d",
  "bytes": 171076
 },
 {
  "source": "titans-of-cnc-academy",
  "item": "building-blocks-titan-10m",
  "file": "CNCX_FIR_TITAN-10M 2026.pdf",
  "url": "https://toc-academy.b-cdn.net/TITAN%20ED/TITAN%20BUILDING%20BLOCKS/TITAN-10M/CNCX_FIR_TITAN-10M%202026.pdf",
  "sha256": "85cbcea21b1d90d1c300891022d908ccca69195871ae76addcf7714dac0aafba",
  "bytes": 416181
 },
 {
  "source": "titans-of-cnc-academy",
  "item": "building-blocks-titan-10m",
  "file": "TITAN-10M BUBBLED 2026.pdf",
  "url": "https://toc-academy.b-cdn.net/TITAN%20ED/TITAN%20BUILDING%20BLOCKS/TITAN-10M/TITAN-10M%20BUBBLED%202026.pdf",
  "sha256": "564c4d93111a8ed4ab5ee5a10bb9bfcd302e9e5c17719510090f988ee43fdb9b",
  "bytes": 283328
 },
 {
  "source": "titans-of-cnc-academy",
  "item": "building-blocks-titan-10m",
  "file": "TITAN-10M Setup _ Operation Sheet.pdf",
  "url": "https://toc-academy.b-cdn.net/TITAN%20ED/TITAN%20BUILDING%20BLOCKS/TITAN-10M/TITAN-10M%20Setup%20_%20Operation%20Sheet.pdf",
  "sha256": "a07b81cb170ac046701759c58bfbaaa617bb042313ba9618a7bba64c3db61279",
  "bytes": 251791
 },
 {
  "source": "titans-of-cnc-academy",
  "item": "building-blocks-titan-10m",
  "file": "TITAN-10M TORMACH.pdf",
  "url": "https://toc-academy.b-cdn.net/TITAN%20ED/TITAN%20BUILDING%20BLOCKS/TITAN-10M/TITAN-10M%20TORMACH.pdf",
  "sha256": "fce7325180ff0114dfab65d0d3989dca28834b95bc387aca9d3936dd901063fc",
  "bytes": 253791
 },
 {
  "source": "titans-of-cnc-academy",
  "item": "building-blocks-titan-1m",
  "file": "CNCX_FIR_TITAN-1M 2026.pdf",
  "url": "https://toc-academy.b-cdn.net/TITAN%20ED/TITAN%20BUILDING%20BLOCKS/TITAN-1M/CNCX_FIR_TITAN-1M%202026.pdf",
  "sha256": "a7801f776560dffcf2a5be3b82394c16abf3f594956458483eaf2141acee2b2d",
  "bytes": 1038426
 },
 {
  "source": "titans-of-cnc-academy",
  "item": "building-blocks-titan-1m",
  "file": "TITAN-1M BUBBLED 2026.pdf",
  "url": "https://toc-academy.b-cdn.net/TITAN%20ED/TITAN%20BUILDING%20BLOCKS/TITAN-1M/TITAN-1M%20BUBBLED%202026.pdf",
  "sha256": "edbd7a4114e46b63306ee58a4b4bed1c870af9852aec97ffff72f23b1eda97f7",
  "bytes": 167197
 },
 {
  "source": "titans-of-cnc-academy",
  "item": "building-blocks-titan-1m",
  "file": "TITAN-1M Setup _ Operation Sheet.pdf",
  "url": "https://toc-academy.b-cdn.net/TITAN%20ED/TITAN%20BUILDING%20BLOCKS/TITAN-1M/TITAN-1M%20Setup%20_%20Operation%20Sheet.pdf",
  "sha256": "2669930605ba48b7c922e898d9335225d7369694288505102c12861a62581574",
  "bytes": 265253
 },
 {
  "source": "titans-of-cnc-academy",
  "item": "building-blocks-titan-1m",
  "file": "TITAN-1M TORMACH.pdf",
  "url": "https://toc-academy.b-cdn.net/TITAN%20ED/TITAN%20BUILDING%20BLOCKS/TITAN-1M/TITAN-1M%20TORMACH.pdf",
  "sha256": "b17ad0c509b29c34ca98adc57f82ec8797733486178a0b98cb98837d31fc4282",
  "bytes": 264514
 },
 {
  "source": "titans-of-cnc-academy",
  "item": "building-blocks-titan-2m",
  "file": "CNCX_FIR_TITAN-2M 2026.pdf",
  "url": "https://toc-academy.b-cdn.net/TITAN%20ED/TITAN%20BUILDING%20BLOCKS/TITAN-2M/CNCX_FIR_TITAN-2M%202026.pdf",
  "sha256": "71e313be5be080fa35465b38d1b8f3f5915f577a07c0707bf7dbceac02e75734",
  "bytes": 999194
 },
 {
  "source": "titans-of-cnc-academy",
  "item": "building-blocks-titan-2m",
  "file": "TITAN-2M BUBBLED 2026.pdf",
  "url": "https://toc-academy.b-cdn.net/TITAN%20ED/TITAN%20BUILDING%20BLOCKS/TITAN-2M/TITAN-2M%20BUBBLED%202026.pdf",
  "sha256": "4eff03c9f028055e03b9a35637684f80e6d98a0de2d9c3e2621a4b33391211bb",
  "bytes": 154405
 },
 {
  "source": "titans-of-cnc-academy",
  "item": "building-blocks-titan-2m",
  "file": "TITAN-2M Setup _ Operation Sheet.pdf",
  "url": "https://toc-academy.b-cdn.net/TITAN%20ED/TITAN%20BUILDING%20BLOCKS/TITAN-2M/TITAN-2M%20Setup%20_%20Operation%20Sheet.pdf",
  "sha256": "14a513a81f03c31e79b5eee7345539fa6b13263e6d897ba8ff9f7bba8d5f266d",
  "bytes": 254627
 },
 {
  "source": "titans-of-cnc-academy",
  "item": "building-blocks-titan-2m",
  "file": "TITAN-2M TORMACH.pdf",
  "url": "https://toc-academy.b-cdn.net/TITAN%20ED/TITAN%20BUILDING%20BLOCKS/TITAN-2M/TITAN-2M%20TORMACH.pdf",
  "sha256": "140e0dc30f8a4d4c3c2f70cf09bac9f3efc068e377c9ab29059a3f881bd90b91",
  "bytes": 254191
 },
 {
  "source": "titans-of-cnc-academy",
  "item": "building-blocks-titan-3m",
  "file": "CNCX_FIR_TITAN-3M 2026.pdf",
  "url": "https://toc-academy.b-cdn.net/TITAN%20ED/TITAN%20BUILDING%20BLOCKS/TITANS-3M/CNCX_FIR_TITAN-3M%202026.pdf",
  "sha256": "a454c7f58c92ce62b01aad94b88c8768ad2f226591d96f511b188da03bd9acf8",
  "bytes": 698114
 },
 {
  "source": "titans-of-cnc-academy",
  "item": "building-blocks-titan-3m",
  "file": "TITAN-3M BUBBLED 2026.pdf",
  "url": "https://toc-academy.b-cdn.net/TITAN%20ED/TITAN%20BUILDING%20BLOCKS/TITANS-3M/TITAN-3M%20BUBBLED%202026.pdf",
  "sha256": "a66e7eb6fe56d8f04a67c71573920381ba9370e4219159729ab21bbdfb432243",
  "bytes": 168751
 },
 {
  "source": "titans-of-cnc-academy",
  "item": "building-blocks-titan-3m",
  "file": "TITAN-3M Setup _ Operation Sheet.pdf",
  "url": "https://toc-academy.b-cdn.net/TITAN%20ED/TITAN%20BUILDING%20BLOCKS/TITANS-3M/TITAN-3M%20Setup%20_%20Operation%20Sheet.pdf",
  "sha256": "fa95f9393e035f5fbbf01ac581abd00e4e3a2b67344ac961b92fceb0686f2389",
  "bytes": 256235
 },
 {
  "source": "titans-of-cnc-academy",
  "item": "building-blocks-titan-3m",
  "file": "TITAN-3M TORMACH.pdf",
  "url": "https://toc-academy.b-cdn.net/TITAN%20ED/TITAN%20BUILDING%20BLOCKS/TITANS-3M/TITAN-3M%20TORMACH.pdf",
  "sha256": "e886449386c301182fabad3272d56a17eef8dd1013d082067c42e06f8849cf85",
  "bytes": 255820
 },
 {
  "source": "titans-of-cnc-academy",
  "item": "building-blocks-titan-4m",
  "file": "CNCX_FIR_TITAN-4M 2026.pdf",
  "url": "https://toc-academy.b-cdn.net/TITAN%20ED/TITAN%20BUILDING%20BLOCKS/TITAN-4M/CNCX_FIR_TITAN-4M%202026.pdf",
  "sha256": "48d901ec9b8b1913307fc6b97a4089a97990171dc54eeb1da16d4e18bc50633b",
  "bytes": 995044
 },
 {
  "source": "titans-of-cnc-academy",
  "item": "building-blocks-titan-4m",
  "file": "TITAN-4M BUBBLED 2026.pdf",
  "url": "https://toc-academy.b-cdn.net/TITAN%20ED/TITAN%20BUILDING%20BLOCKS/TITAN-4M/TITAN-4M%20BUBBLED%202026.pdf",
  "sha256": "7857f9ddb3489539321f8729e7e0b6167c3ba6b44ed12e46baee91827885b303",
  "bytes": 222385
 },
 {
  "source": "titans-of-cnc-academy",
  "item": "building-blocks-titan-4m",
  "file": "TITAN-4M Setup _ Operation Sheet.pdf",
  "url": "https://toc-academy.b-cdn.net/TITAN%20ED/TITAN%20BUILDING%20BLOCKS/TITAN-4M/TITAN-4M%20Setup%20_%20Operation%20Sheet.pdf",
  "sha256": "bc3afcdaed11152dd0c7e68d92de8c39a04c98a4a60f9a7bb5d3dda6e6c3e6db",
  "bytes": 256009
 },
 {
  "source": "titans-of-cnc-academy",
  "item": "building-blocks-titan-4m",
  "file": "TITAN-4M TORMACH.pdf",
  "url": "https://toc-academy.b-cdn.net/TITAN%20ED/TITAN%20BUILDING%20BLOCKS/TITAN-4M/TITAN-4M%20TORMACH.pdf",
  "sha256": "1e1705cbc5e35a83392cb294415a69eaa550dbfac74fec3e61a4c484d0215d5c",
  "bytes": 255543
 },
 {
  "source": "titans-of-cnc-academy",
  "item": "building-blocks-titan-5m",
  "file": "CNCX_FIR_TITAN-5M 2026.pdf",
  "url": "https://toc-academy.b-cdn.net/TITAN%20ED/TITAN%20BUILDING%20BLOCKS/TITAN-5M/CNCX_FIR_TITAN-5M%202026.pdf",
  "sha256": "ac5bb8c097e475be8150b4c1e1ad0cbd897c3d3065748ee39c22e9923f786a4d",
  "bytes": 700037
 },
 {
  "source": "titans-of-cnc-academy",
  "item": "building-blocks-titan-5m",
  "file": "TITAN-5M BUBBLED 2026.pdf",
  "url": "https://toc-academy.b-cdn.net/TITAN%20ED/TITAN%20BUILDING%20BLOCKS/TITAN-5M/TITAN-5M%20BUBBLED%202026.pdf",
  "sha256": "3b8a5ee6c5b848000d96532651645ddd87522adc2756ccb29dc9d12c0ccaab5c",
  "bytes": 178551
 },
 {
  "source": "titans-of-cnc-academy",
  "item": "building-blocks-titan-5m",
  "file": "TITAN-5M Setup _ Operation Sheet.pdf",
  "url": "https://toc-academy.b-cdn.net/TITAN%20ED/TITAN%20BUILDING%20BLOCKS/TITAN-5M/TITAN-5M%20Setup%20_%20Operation%20Sheet.pdf",
  "sha256": "46a9e32d3f41b941f55ac56ac215f428d3dac3d92a138f3b3dfa8cd0ad3f1c69",
  "bytes": 255864
 },
 {
  "source": "titans-of-cnc-academy",
  "item": "building-blocks-titan-5m",
  "file": "TITAN-5M TORMACH.pdf",
  "url": "https://toc-academy.b-cdn.net/TITAN%20ED/TITAN%20BUILDING%20BLOCKS/TITAN-5M/TITAN-5M%20TORMACH.pdf",
  "sha256": "e8c72400d5619bef610b1b2023bb867d35599af2b4b6d81450811ff71a9840e0",
  "bytes": 255498
 },
 {
  "source": "titans-of-cnc-academy",
  "item": "building-blocks-titan-6m",
  "file": "CNCX_FIR_TITAN-6M 2026.pdf",
  "url": "https://toc-academy.b-cdn.net/TITAN%20ED/TITAN%20BUILDING%20BLOCKS/TITAN-6M/CNCX_FIR_TITAN-6M%202026.pdf",
  "sha256": "4d66dbd98af8488d1436075402e3e5c60f6581ca83b549c0606c5626dd8f0e07",
  "bytes": 698387
 },
 {
  "source": "titans-of-cnc-academy",
  "item": "building-blocks-titan-6m",
  "file": "TITAN-6M BUBBLED 2026.pdf",
  "url": "https://toc-academy.b-cdn.net/TITAN%20ED/TITAN%20BUILDING%20BLOCKS/TITAN-6M/TITAN-6M%20BUBBLED%202026.pdf",
  "sha256": "2b0eb4204ec4c42a9f3f9e42fb36b1f5219e15a92e5f7c0397923ea1efcdde72",
  "bytes": 176298
 },
 {
  "source": "titans-of-cnc-academy",
  "item": "building-blocks-titan-6m",
  "file": "TITAN-6M Setup _ Operation Sheet.pdf",
  "url": "https://toc-academy.b-cdn.net/TITAN%20ED/TITAN%20BUILDING%20BLOCKS/TITAN-6M/TITAN-6M%20Setup%20_%20Operation%20Sheet.pdf",
  "sha256": "a57aa91c6ee1bc4f813c77c444e2360290f65a405d282fe9063d724b209f6cc1",
  "bytes": 255939
 },
 {
  "source": "titans-of-cnc-academy",
  "item": "building-blocks-titan-6m",
  "file": "TITAN-6M TORMACH.pdf",
  "url": "https://toc-academy.b-cdn.net/TITAN%20ED/TITAN%20BUILDING%20BLOCKS/TITAN-6M/TITAN-6M%20TORMACH.pdf",
  "sha256": "8f5eb64465273aa80444961d2a73f6cbd5436ede6c9b616194242fca8601d14e",
  "bytes": 255502
 },
 {
  "source": "titans-of-cnc-academy",
  "item": "building-blocks-titan-7m",
  "file": "CNCX_FIR_TITAN-7M 2026.pdf",
  "url": "https://toc-academy.b-cdn.net/TITAN%20ED/TITAN%20BUILDING%20BLOCKS/TITAN-7M/CNCX_FIR_TITAN-7M%202026.pdf",
  "sha256": "52da7aa22b5a1418598568acd50393cafe49744070805453731d2160f94c1f83",
  "bytes": 998426
 },
 {
  "source": "titans-of-cnc-academy",
  "item": "building-blocks-titan-7m",
  "file": "TITAN-7M BUBBLED 2026.pdf",
  "url": "https://toc-academy.b-cdn.net/TITAN%20ED/TITAN%20BUILDING%20BLOCKS/TITAN-7M/TITAN-7M%20BUBBLED%202026.pdf",
  "sha256": "49705f961a501f5e31d46ac6ecf95019e1dc79af2169dc3672f8543b93c181d4",
  "bytes": 152213
 },
 {
  "source": "titans-of-cnc-academy",
  "item": "building-blocks-titan-7m",
  "file": "TITAN-7M Setup _ Operation Sheet.pdf",
  "url": "https://toc-academy.b-cdn.net/TITAN%20ED/TITAN%20BUILDING%20BLOCKS/TITAN-7M/TITAN-7M%20Setup%20_%20Operation%20Sheet.pdf",
  "sha256": "6ad739fb111ed81d0efc6de8731b66a6a5b70abde236608009bcbb726b4602fa",
  "bytes": 254575
 },
 {
  "source": "titans-of-cnc-academy",
  "item": "building-blocks-titan-7m",
  "file": "TITAN-7M TORMACH.pdf",
  "url": "https://toc-academy.b-cdn.net/TITAN%20ED/TITAN%20BUILDING%20BLOCKS/TITAN-7M/TITAN-7M%20TORMACH.pdf",
  "sha256": "0ae07b44ef6ba44df8697489df7629c2b41ed7e05f27100bc89aa5524699da59",
  "bytes": 254238
 },
 {
  "source": "titans-of-cnc-academy",
  "item": "building-blocks-titan-8m",
  "file": "CNCX_FIR_TITAN-8M 2026.pdf",
  "url": "https://toc-academy.b-cdn.net/TITAN%20ED/TITAN%20BUILDING%20BLOCKS/TITAN-8M/CNCX_FIR_TITAN-8M%202026.pdf",
  "sha256": "9c063b37c051ecd2a419c577177173c72b8e509063cf664ac67e6c8a72734f64",
  "bytes": 702666
 },
 {
  "source": "titans-of-cnc-academy",
  "item": "building-blocks-titan-8m",
  "file": "TITAN-8M BUBBLED 2026.pdf",
  "url": "https://toc-academy.b-cdn.net/TITAN%20ED/TITAN%20BUILDING%20BLOCKS/TITAN-8M/TITAN-8M%20BUBBLED%202026.pdf",
  "sha256": "2a7dc9bc75f6c49022697bff25657aeb01292bcbf5b301888da0dd0867e6a35a",
  "bytes": 193288
 },
 {
  "source": "titans-of-cnc-academy",
  "item": "building-blocks-titan-8m",
  "file": "TITAN-8M Setup _ Operation Sheet.pdf",
  "url": "https://toc-academy.b-cdn.net/TITAN%20ED/TITAN%20BUILDING%20BLOCKS/TITAN-8M/TITAN-8M%20Setup%20_%20Operation%20Sheet.pdf",
  "sha256": "c27cee1b5b5ff8d5ebfc69aa2d63fe53550cf97c9e190499bd20263f68fd6375",
  "bytes": 254503
 },
 {
  "source": "titans-of-cnc-academy",
  "item": "building-blocks-titan-8m",
  "file": "TITAN-8M TORMACH.pdf",
  "url": "https://toc-academy.b-cdn.net/TITAN%20ED/TITAN%20BUILDING%20BLOCKS/TITAN-8M/TITAN-8M%20TORMACH.pdf",
  "sha256": "ebb2e50285881e8c9c9ddcd39a6a00b5a73b978ba3815d71c19df30bee9819fb",
  "bytes": 254212
 },
 {
  "source": "titans-of-cnc-academy",
  "item": "building-blocks-titan-9m",
  "file": "CNCX_FIR_TITAN-9M 2026.pdf",
  "url": "https://toc-academy.b-cdn.net/TITAN%20ED/TITAN%20BUILDING%20BLOCKS/TITAN-9M/CNCX_FIR_TITAN-9M%202026.pdf",
  "sha256": "ee2947acc07f1c09267415a2caa6a4815354ad1301b93deb95d6dcc703f3a578",
  "bytes": 1000283
 },
 {
  "source": "titans-of-cnc-academy",
  "item": "building-blocks-titan-9m",
  "file": "TITAN-9M BUBBLED 2026.pdf",
  "url": "https://toc-academy.b-cdn.net/TITAN%20ED/TITAN%20BUILDING%20BLOCKS/TITAN-9M/TITAN-9M%20BUBBLED%202026.pdf",
  "sha256": "90cee3c5ad90ce8adba8a67c3a5703aebd4c65a0b38e0e4e7b52fd7d7ef2ec86",
  "bytes": 212443
 },
 {
  "source": "titans-of-cnc-academy",
  "item": "building-blocks-titan-9m",
  "file": "TITAN-9M Setup _ Operation Sheet.pdf",
  "url": "https://toc-academy.b-cdn.net/TITAN%20ED/TITAN%20BUILDING%20BLOCKS/TITAN-9M/TITAN-9M%20Setup%20_%20Operation%20Sheet.pdf",
  "sha256": "9eab574206b8c494a0dbb18980d1319842a7d7126745dd233d876679eacb74b4",
  "bytes": 253636
 },
 {
  "source": "titans-of-cnc-academy",
  "item": "building-blocks-titan-9m",
  "file": "TITAN-9M TORMACH.pdf",
  "url": "https://toc-academy.b-cdn.net/TITAN%20ED/TITAN%20BUILDING%20BLOCKS/TITAN-9M/TITAN-9M%20TORMACH.pdf",
  "sha256": "7193f43524a90cc07dcc514fc0b8d2d5b58af17bd076b1e840cb8c3799bbb8a5",
  "bytes": 255465
 },
 {
  "source": "titans-of-cnc-academy",
  "item": "kids-1",
  "file": "TITAN-KIDS-1 SETUP SHEET Mastercam.pdf",
  "url": "https://toc-academy.b-cdn.net/TITAN%20ED/TITAN%20KIDS/TITAN%20KIDS-1/TITAN-KIDS-1%20SETUP%20SHEET%20Mastercam.pdf",
  "sha256": "04037295a4d38f62076ea9503c578b577cc7800bc0671411ea9ed1a088ce0b4d",
  "bytes": 260346
 },
 {
  "source": "titans-of-cnc-academy",
  "item": "kids-1",
  "file": "TITAN-KIDS-1 SETUP SHEET.pdf",
  "url": "https://toc-academy.b-cdn.net/TITAN%20ED/TITAN%20KIDS/TITAN%20KIDS-1/TITAN-KIDS-1%20SETUP%20SHEET.pdf",
  "sha256": "b387a70dabfdcdc11f242cdc93ca8afb302436c6dca2b36ac32b0065c22bfee2",
  "bytes": 260179
 },
 {
  "source": "titans-of-cnc-academy",
  "item": "kids-1",
  "file": "TITAN-KIDS-1-ENGRAVING.dxf",
  "url": "https://toc-academy.b-cdn.net/TITAN%20ED/TITAN%20KIDS/TITAN%20KIDS-1/TITAN-KIDS-1-ENGRAVING.dxf",
  "sha256": "1259d9ef4ed11bfd187290ceb460b7d129885e3390862a2f88da830f597f7707",
  "bytes": 109161
 },
 {
  "source": "titans-of-cnc-academy",
  "item": "kids-1",
  "file": "TITAN-KIDS-1.pdf",
  "url": "https://toc-academy.b-cdn.net/TITAN%20ED/TITAN%20KIDS/TITAN%20KIDS-1/TITAN-KIDS-1.pdf",
  "sha256": "462968e26342cbca3cd36d4a3c3b1297886c715f5574628ce063004a83742929",
  "bytes": 230422
 },
 {
  "source": "titans-of-cnc-academy",
  "item": "kids-2",
  "file": "TITAN-KIDS-2 SETUP SHEET Mastercam.pdf",
  "url": "https://toc-academy.b-cdn.net/TITAN%20ED/TITAN%20KIDS/TITAN%20KIDS-2/TITAN-KIDS-2%20SETUP%20SHEET%20Mastercam.pdf",
  "sha256": "b8702c28643db917e11d00e810b8be46c031adc556baf4564aed9db1c079ad8b",
  "bytes": 260361
 },
 {
  "source": "titans-of-cnc-academy",
  "item": "kids-2",
  "file": "TITAN-KIDS-2 SETUP SHEET.pdf",
  "url": "https://toc-academy.b-cdn.net/TITAN%20ED/TITAN%20KIDS/TITAN%20KIDS-2/TITAN-KIDS-2%20SETUP%20SHEET.pdf",
  "sha256": "52e5f7a5a0fa939193b298dc50a859ad231cec46f0ecd49bdd9a2d7096dc9394",
  "bytes": 260333
 },
 {
  "source": "titans-of-cnc-academy",
  "item": "kids-2",
  "file": "TITAN-KIDS-2-ENGRAVING.dxf",
  "url": "https://toc-academy.b-cdn.net/TITAN%20ED/TITAN%20KIDS/TITAN%20KIDS-2/TITAN-KIDS-2-ENGRAVING.dxf",
  "sha256": "fbf5f4b0b3642e0180e9ef279fd91c675556ad2fa80200534cafa6883b7c7f59",
  "bytes": 61366
 },
 {
  "source": "titans-of-cnc-academy",
  "item": "kids-2",
  "file": "TITAN-KIDS-2.pdf",
  "url": "https://toc-academy.b-cdn.net/TITAN%20ED/TITAN%20KIDS/TITAN%20KIDS-2/TITAN-KIDS-2.pdf",
  "sha256": "7e54ae63c6e11deb17aee11fe080b422eb2cfe3a7536a0f6d51060a38a79d098",
  "bytes": 189131
 },
 {
  "source": "titans-of-cnc-academy",
  "item": "kids-3",
  "file": "TITAN-KIDS-3 SETUP SHEET Mastercam.pdf",
  "url": "https://toc-academy.b-cdn.net/TITAN%20ED/TITAN%20KIDS/TITAN%20KIDS-3/TITAN-KIDS-3%20SETUP%20SHEET%20Mastercam.pdf",
  "sha256": "f0ae6ce8cc91a830231d0957b3a5e44feafa40f0729c99de390ce147b936f220",
  "bytes": 260319
 },
 {
  "source": "titans-of-cnc-academy",
  "item": "kids-3",
  "file": "TITAN-KIDS-3 SETUP SHEET.pdf",
  "url": "https://toc-academy.b-cdn.net/TITAN%20ED/TITAN%20KIDS/TITAN%20KIDS-3/TITAN-KIDS-3%20SETUP%20SHEET.pdf",
  "sha256": "76dd1341b09f95544fcb540f4816f102fac5af19245fc7ba475b2bbfa04415c1",
  "bytes": 260255
 },
 {
  "source": "titans-of-cnc-academy",
  "item": "kids-3",
  "file": "TITAN-KIDS-3.pdf",
  "url": "https://toc-academy.b-cdn.net/TITAN%20ED/TITAN%20KIDS/TITAN%20KIDS-3/TITAN-KIDS-3.pdf",
  "sha256": "bf8e8ecb593aad39f7d2a2b246412c4a673cfb7e7649af1db48b25543301c7f6",
  "bytes": 188756
 },
 {
  "source": "titans-of-cnc-academy",
  "item": "kids-4",
  "file": "TITAN KIDS-4.pdf",
  "url": "https://toc-academy.b-cdn.net/TITAN%20ED/TITAN%20KIDS/TITAN%20KIDS-4/TITAN%20KIDS-4.pdf",
  "sha256": "04f13401ed861d33c291d169409bf3b7258e6768f4e872735a765f89e4e4e51b",
  "bytes": 184226
 },
 {
  "source": "titans-of-cnc-academy",
  "item": "kids-4",
  "file": "TITAN-KIDS-4 SETUP SHEET Mastercam.pdf",
  "url": "https://toc-academy.b-cdn.net/TITAN%20ED/TITAN%20KIDS/TITAN%20KIDS-4/TITAN-KIDS-4%20SETUP%20SHEET%20Mastercam.pdf",
  "sha256": "7543b3344c16e596c80e9823a0628c974cc30d56656d2aba5dd647659f363149",
  "bytes": 259540
 },
 {
  "source": "titans-of-cnc-academy",
  "item": "kids-4",
  "file": "TITAN-KIDS-4 SETUP SHEET.pdf",
  "url": "https://toc-academy.b-cdn.net/TITAN%20ED/TITAN%20KIDS/TITAN%20KIDS-4/TITAN-KIDS-4%20SETUP%20SHEET.pdf",
  "sha256": "238ff36c39c2c83166157a048769bd66ea8d8ff358fe85ea9809d48e9afccd7d",
  "bytes": 259599
 },
 {
  "source": "worldskills",
  "item": "wsc2019-m2",
  "file": "WSC2019_TP07_DE_02_EN_Module_2.pdf",
  "url": "https://skill07.ch/wp-content/uploads/2022/11/WSC2019_TP07_DE_02_EN_Module_2.pdf",
  "sha256": "c3adc05b080c974d47e6dfbba09baa13be8cb3fd2c60eae95788b35869432dc3",
  "bytes": 171160
 },
 {
  "source": "worldskills",
  "item": "wsc2019-m2",
  "file": "WSC2019_TP07_DE_02_EN_Module_2.step",
  "url": "https://skill07.ch/wp-content/uploads/2026/10/WSC2019_TP07_DE_02_EN_Module_2.step",
  "sha256": "fa6bf94f0cfc79c8a2cbba48a422c3feb433692dc1a9af35a248acb55f9c95f1",
  "bytes": 719841
 },
 {
  "source": "worldskills",
  "item": "wsc2024-m1",
  "file": "WSC2024_TP07_M1_ISOE_actual_en.pdf",
  "url": "https://skill07.ch/wp-content/uploads/2024/09/WSC2024_TP07_M1_ISOE_actual_en.pdf",
  "sha256": "488d35a95a92f23714ca27bdf3a9c9f03c163b5a8294123c290ff99a7a3cb937",
  "bytes": 447848
 },
 {
  "source": "worldskills",
  "item": "wsc2024-m1",
  "file": "WSC2024_TP07_M1_v3.stp",
  "url": "https://skill07.ch/wp-content/uploads/2026/10/WSC2024_TP07_M1_v3.stp",
  "sha256": "d122702e581a28b864eb944e8923c615600b918f487773730482ae9dc347f7f4",
  "bytes": 475919
 },
 {
  "source": "worldskills",
  "item": "wsc2024-m2",
  "file": "WSC2024_TP07_M2_ISOE_actual_en.pdf",
  "url": "https://skill07.ch/wp-content/uploads/2024/09/WSC2024_TP07_M2_ISOE_actual_en.pdf",
  "sha256": "4ea2cb0d59b0e0c21006d0091bcd7d7fee39d1ea2e2e49eb76761b07b5fe9266",
  "bytes": 960145
 },
 {
  "source": "worldskills",
  "item": "wsc2024-m2",
  "file": "WSC2024_TP07_M2_Part_A.stp",
  "url": "https://skill07.ch/wp-content/uploads/2026/10/WSC2024_TP07_M2_Part_A.stp",
  "sha256": "406149cc1a73528a2505dd1a6e263cc3a6abfc9d3582e714b5ced46364595aed",
  "bytes": 183143
 },
 {
  "source": "worldskills",
  "item": "wsc2024-m2",
  "file": "WSC2024_TP07_M2_Part_B.stp",
  "url": "https://skill07.ch/wp-content/uploads/2026/10/WSC2024_TP07_M2_Part_B.stp",
  "sha256": "a7c96c3215e389de4e084f1981813c5038359f6b46039067e38074832c05407a",
  "bytes": 181353
 },
 {
  "source": "worldskills",
  "item": "wsc2024-m3",
  "file": "WSC2024_TP07_M3_ISOE_actual_en.pdf",
  "url": "https://skill07.ch/wp-content/uploads/2024/09/WSC2024_TP07_M3_ISOE_actual_en.pdf",
  "sha256": "a43556962d1a29d51f48d66f6f20c6c2641385742ffea0a42c4419805360738c",
  "bytes": 548811
 },
 {
  "source": "worldskills",
  "item": "wsc2024-m3",
  "file": "WSC2024_TP07_M3_v7.stp",
  "url": "https://skill07.ch/wp-content/uploads/2026/10/WSC2024_TP07_M3_v7.stp",
  "sha256": "838441013f9ce1965c29e27885fbab91d5a83e96564a4d68511a7d0f80120d7e",
  "bytes": 665797
 },
 {
  "source": "worldskills",
  "item": "wsc2026-m1",
  "file": "WSC2026_TP07_M1.step",
  "url": "https://skill07.ch/wp-content/uploads/2026/10/WSC2026_TP07_M1.step",
  "sha256": "4b0786d5e678b537cd8ebd36e521e2364e3a1bf4e26f70e7b21b143021143020",
  "bytes": 1840430
 },
 {
  "source": "worldskills",
  "item": "wsc2026-m1",
  "file": "WSC2026_TP07_M1_ISO_E_actual_en.pdf",
  "url": "https://skill07.ch/wp-content/uploads/2026/10/WSC2026_TP07_M1_ISO_E_actual_en.pdf",
  "sha256": "66753403b923bd3e9b2aa08576a67ffde72f7478a56f3b6421808e0f8501b96a",
  "bytes": 333342
 },
 {
  "source": "haas-hfo-productivity",
  "item": "mill-programming-manual-2025",
  "file": "Mill-Programming-2025.pdf",
  "url": "https://productivity.com/wp-content/uploads/2025/05/Mill-Programming-2025.pdf",
  "sha256": "45af20f856a84fe6ebb840ba3b458f8d7c3634d4b61ea7e08b5730a5c927b226",
  "bytes": 5190173
 },
 {
  "source": "nexgen-cnc-book",
  "item": "fundamentals-of-cnc-machining",
  "file": "Autodesk_CNCBOOK.pdf",
  "url": "https://haastech.tamu.edu/wp-content/uploads/sites/5/2016/05/Autodesk_CNCBOOK.pdf",
  "sha256": "27f07faf1c01c9f8d676957f62e31eb3f8a435ef4225e7a063c2aa2bc9581af8",
  "bytes": 7166046
 },
 {
  "source": "skills-canada",
  "item": "scnc2024-06-cnc-machining",
  "file": "SCNC24_06PS_Contest-Description_EN.rev_2.pdf",
  "url": "https://www.skillscompetencescanada.com/wp-content/uploads/2023/08/SCNC24_06PS_Contest-Description_EN.rev_2.pdf",
  "sha256": "5b5fbf9d0ed5e98fdd2605e62f5e2c46e633e27137624548f8563eaf37d8ca31",
  "bytes": 379859
 },
 {
  "source": "skills-canada",
  "item": "scnc2024-06-cnc-machining",
  "file": "SCNC24_06PS_Lathe-part_BI.pdf",
  "url": "https://www.skillscompetencescanada.com/wp-content/uploads/2023/08/SCNC24_06PS_Lathe-part_BI.pdf",
  "sha256": "501e85a59263257b7ce3bdaff7115f388290ae11685b118706c321ea4fbcd927",
  "bytes": 127160
 },
 {
  "source": "skills-canada",
  "item": "scnc2024-06-cnc-machining",
  "file": "SCNC24_06PS_Mill-part_BI.pdf",
  "url": "https://www.skillscompetencescanada.com/wp-content/uploads/2023/08/SCNC24_06PS_Mill-part_BI.pdf",
  "sha256": "97ed6150fa0a12bddaed3157d51a482f15db3d5a958823fdbeeb7b4c105953b3",
  "bytes": 141617
 },
 {
  "source": "skills-canada",
  "item": "scnc2024-06-cnc-machining",
  "file": "SCNC24_06PS_Tool-list_BI.pdf",
  "url": "https://www.skillscompetencescanada.com/wp-content/uploads/2023/08/SCNC24_06PS_Tool-list_BI.pdf",
  "sha256": "1b4c55443a01d0f0e400da3c8db4b51eaa60bbd6308aeab5562eed71abb4ede3",
  "bytes": 107317
 },
 {
  "source": "skills-canada",
  "item": "scnc2026-06-cnc-machining",
  "file": "SCNC26_06PS_Contest-Description_EN_formatted_22sept2025-2.pdf",
  "url": "https://www.skillscompetencescanada.com/wp-content/uploads/2025/08/SCNC26_06PS_Contest-Description_EN_formatted_22sept2025-2.pdf",
  "sha256": "31c4a7fc65af01c66af744dd2c46883b8c36177e4a33cf894ae08473e474e296",
  "bytes": 1667309
 },
 {
  "source": "skills-canada",
  "item": "scnc2026-06-cnc-machining",
  "file": "SCNC26_06PS_Projects_BI_12Nov2025.pdf",
  "url": "https://www.skillscompetencescanada.com/wp-content/uploads/2025/08/SCNC26_06PS_Projects_BI_12Nov2025.pdf",
  "sha256": "6b72b07c2d2c8d83d47e9dbec2719cb0599976b3798e2b29251cad95d81138fb",
  "bytes": 581926
 },
 {
  "source": "skills-canada",
  "item": "scnc2026-06-cnc-machining",
  "file": "SCNC26_06PS_Tools-List_BI.pdf",
  "url": "https://www.skillscompetencescanada.com/wp-content/uploads/2025/08/SCNC26_06PS_Tools-List_BI.pdf",
  "sha256": "c56522c0e458cb69c1f9ac29b4a985863c42319735d004352cf96a0c4ba3dcaa",
  "bytes": 78116
 },
 {
  "source": "skills-ontario",
  "item": "cnc-machining-2024-sample-mill",
  "file": "2026_-_CNC_Machining_PS_-_final.pdf",
  "url": "https://skillsontario.com/wp-content/uploads/2026_-_CNC_Machining_PS_-_final.pdf",
  "sha256": "27a4c565509b0e3b32bd32abbe1239bdf5e960bbeb30b09bb5f636f2c7a31014",
  "bytes": 429860
 },
 {
  "source": "skills-ontario",
  "item": "cnc-machining-2024-sample-mill",
  "file": "Mill_2024_-_Sample_Drawing.pdf",
  "url": "https://skillsontario.com/wp-content/uploads/Mill_2024_-_Sample_Drawing.pdf",
  "sha256": "8e73096a48063a4cd930c72b9ae90af103f7c40eb029c1b7bb71970fde8ed318",
  "bytes": 175186
 },
 {
  "source": "skillsusa",
  "item": "ohio-2025-cnc-3-axis-milling-programmer",
  "file": "Offsite-SW-CS-CNC-3-Axis-Milling-Programmer-2025x.pdf",
  "url": "https://www.ohioskillsusa.org/wp-content/uploads/Offsite-SW-CS-CNC-3-Axis-Milling-Programmer-2025x.pdf",
  "sha256": "f2e76f12cd54befb8618d9ce849fa6ce8e711ae565fdf6d49482f47c0d76e54b",
  "bytes": 402141
 },
 {
  "source": "worldskills-uk",
  "item": "pre-competition-activity-pack-2021",
  "file": "CNC-Milling-technical-description-2026-Handbook.pdf",
  "url": "https://www.worldskillsuk.org/wp-content/uploads/2026/02/CNC-Milling-technical-description-2026-Handbook.pdf",
  "sha256": "85a5f82e2415b31b7e6ba3e9cd4e8d7439301891202b34edc197d73bd7b732e6",
  "bytes": 1132079
 },
 {
  "source": "worldskills-uk",
  "item": "pre-competition-activity-pack-2021",
  "file": "CNC-Milling-technical-handbook-2022.pdf",
  "url": "https://www.worldskillsuk.org/wp-content/uploads/2022/02/CNC-Milling-technical-handbook-2022.pdf",
  "sha256": "060423dc89d55135448769895fdbed894f68419624169bb93db46c3fb1154b05",
  "bytes": 1395885
 },
 {
  "source": "worldskills-uk",
  "item": "pre-competition-activity-pack-2021",
  "file": "Pre-competition-Activity-Pack-CNC-Milling.pdf",
  "url": "https://www.worldskillsuk.org/wp-content/uploads/2021/03/Pre-competition-Activity-Pack-CNC-Milling.pdf",
  "sha256": "26e5b77955a50e52b4a28b9ff1259f88e044ec7a17102847e339da0d42435564",
  "bytes": 1075589
 },
 {
  "source": "nyc-cnc",
  "item": "cam-ex1",
  "file": "CAM_EX1.f3d",
  "url": "https://www.nyccnc.com/NYC%20Uploads/CAM_EX1.f3d",
  "sha256": "6edc66fd0b719d99e337145e523110cd0c82153b945a980e1a0539e15ef67120",
  "bytes": 121434
 },
 {
  "source": "nyc-cnc",
  "item": "cam-ex2",
  "file": "CAM_EX2.f3d",
  "url": "https://www.nyccnc.com/NYC%20Uploads/CAM_EX2.f3d",
  "sha256": "6ee1f1dee14482502bb1cc96d3b3d783b5358551d5e7eb5fe1c86805e7b953a7",
  "bytes": 378933
 },
 {
  "source": "nyc-cnc",
  "item": "chamfering-example",
  "file": "Chamfering in Fusion 360.f3d",
  "url": "https://www.nyccnc.com/NYC%20Uploads/Chamfering%20in%20Fusion%20360.f3d",
  "sha256": "fe33a5c96989917f3458b61847670b1aafc29a1f8c6aa9b30e8df056cd956279",
  "bytes": 521725
 },
 {
  "source": "nyc-cnc",
  "item": "microarc-wednesday-widget",
  "file": "MicroArc 4th Wednesday Widget.f3d",
  "url": "https://www.nyccnc.com/NYC%20Uploads/MicroArc%204th%20Wednesday%20Widget.f3d",
  "sha256": "391492326f4748cdb8c6ffdedb9cbe440c49122310cabbd6be7d4952574cbbab",
  "bytes": 440262
 }
]''')


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    f = sub.add_parser("fetch")
    f.add_argument("out")
    f.add_argument("--source", default=None)
    a = ap.parse_args(argv)
    rows = [m for m in MANIFEST if a.cmd == "list" or a.source in (None, m["source"])]
    if a.cmd == "list":
        for m in rows:
            print(f"{m['source']:28} {m['item']:40} {m['file']}  {m['url']}")
        return 0
    bad = 0
    for m in rows:
        dst = os.path.join(a.out, m["source"], m["item"], m["file"])
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        if not (os.path.exists(dst) and sha256(dst) == m["sha256"]):
            req = urllib.request.Request(m["url"], headers={"User-Agent": "cncgym-fetch/1.0"})
            try:
                with urllib.request.urlopen(req, timeout=120) as r, open(dst, "wb") as out:
                    out.write(r.read())
            except Exception as e:  # network errors, 403 from bot checks
                print(f"FAIL {m['url']}: {e}", file=sys.stderr)
                bad += 1
                continue
        ok = sha256(dst) == m["sha256"]
        bad += not ok
        print(("ok   " if ok else "HASH ") + dst)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
