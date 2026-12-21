"""Rebuild the fixture part: a 3 x 2 x 0.5 in plate with two 1/4 in through holes."""
from pathlib import Path

import cadquery as cq

HERE = Path(__file__).resolve().parent
part = (cq.Workplane("XY").box(3.0 * 25.4, 2.0 * 25.4, 0.5 * 25.4, centered=False)
        .faces(">Z").workplane(origin=(0, 0, 0))
        .pushPoints([(1.0 * 25.4, 1.0 * 25.4), (2.0 * 25.4, 1.0 * 25.4)]).hole(0.25 * 25.4))
cq.exporters.export(part, str(HERE / "plate2" / "task" / "part.step"))
