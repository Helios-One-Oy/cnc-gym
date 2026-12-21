"""Load the part as a triangle mesh (STEP via OCP/CadQuery, STL/OBJ/PLY via trimesh).

A STEP face that the mesher gives no triangles (or too few: under FACE_AREA_MIN of the face's own area) would be a
hole in the model, and every check that compares with the model would call the part's own solid there leftover.
So each face's triangles are set against the face's area; the model is meshed again finer (MESH_RETRIES times, the
tolerance divided by MESH_FINER each time) and when a face is still missing the load fails with words that say so:
a check that cannot have a whole model does not run."""
from __future__ import annotations

from pathlib import Path

import numpy as np


FACE_AREA_MIN = 0.9              # a face whose triangles hold less than this share of its area is missing
FACE_AREA_MAX = 1.1
MESH_RETRIES = 3
MESH_FINER = 4.0


def load_triangles(path: Path | str, tolerance_mm: float = 0.01, angular_tol: float = 0.1, info: dict | None = None) -> np.ndarray:
    """Return (M, 3, 3) float64 triangles in the file's native units (STEP -> millimetres). info, when given, gets
    {"faces", "tolerance", "asked", "retries", "dropped": [{"area", "min", "max", "at"}]} of a STEP model (native units)."""
    path = Path(path)
    suf = path.suffix.lower()
    if suf in (".step", ".stp"):
        return _step_triangles(path, tolerance_mm, angular_tol, info)
    import trimesh
    mesh = trimesh.load(path, force="mesh")
    return np.asarray(mesh.triangles, dtype=np.float64)


def _mesh(shape, tol: float, ang: float) -> None:
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.BRepTools import BRepTools
    BRepTools.Clean_s(shape)
    BRepMesh_IncrementalMesh(shape, tol, False, ang, True)


def _face_triangles(face, tol: float):
    """(K, 3, 3) triangles of one meshed face, or None when the mesher gave it none. tol: the tolerance it was
    meshed at (not used here; a test that plays a mesher which drops a face needs it)."""
    from OCP.BRep import BRep_Tool
    from OCP.TopAbs import TopAbs_REVERSED
    from OCP.TopLoc import TopLoc_Location
    loc = TopLoc_Location()
    tri = BRep_Tool.Triangulation_s(face, loc)
    if tri is None or tri.NbTriangles() == 0:
        return None
    trsf = loc.Transformation()
    nodes = np.array([[p.X(), p.Y(), p.Z()] for p in
                      (tri.Node(i).Transformed(trsf) for i in range(1, tri.NbNodes() + 1))])
    idx = np.array([tri.Triangle(i).Get() for i in range(1, tri.NbTriangles() + 1)]) - 1
    if face.Orientation() == TopAbs_REVERSED:
        idx = idx[:, ::-1]
    return nodes[idx]


def _face_facts(face):
    """(area, bbox min, bbox max) of a face of the B-rep."""
    from OCP.Bnd import Bnd_Box
    from OCP.BRepBndLib import BRepBndLib
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps
    g = GProp_GProps()
    BRepGProp.SurfaceProperties_s(face, g)
    b = Bnd_Box()
    BRepBndLib.Add_s(face, b)
    x0, y0, z0, x1, y1, z1 = b.Get()
    return float(g.Mass()), [x0, y0, z0], [x1, y1, z1]


def _step_triangles(path: Path, tol: float, ang: float, info: dict | None = None) -> np.ndarray:
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.STEPControl import STEPControl_Reader
    from OCP.TopAbs import TopAbs_FACE
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS

    reader = STEPControl_Reader()
    if reader.ReadFile(str(path)) != IFSelect_RetDone:
        raise RuntimeError(f"cannot read STEP {path}")
    reader.TransferRoots()
    shape = reader.OneShape()
    faces = []
    exp = TopExp_Explorer(shape, TopAbs_FACE)
    while exp.More():
        faces.append(TopoDS.Face_s(exp.Current()))
        exp.Next()
    if not faces:
        raise RuntimeError(f"no faces in {path}")
    facts = [_face_facts(f) for f in faces]
    total = sum(a for a, _, _ in facts)
    first, t = None, float(tol)
    for attempt in range(MESH_RETRIES + 1):
        _mesh(shape, t, ang)
        out, bad = [], []
        for i, f in enumerate(faces):
            tri = _face_triangles(f, t)
            area, lo, hi = facts[i]
            got = 0.0 if tri is None else float(0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1).sum())
            # a face too small to matter (under a millionth of the model's area) may have no triangles
            if area > 1e-6 * total and not (FACE_AREA_MIN * area <= got <= FACE_AREA_MAX * area):
                bad.append({"face": i, "area": round(area, 4), "meshed_area": round(got, 4),
                            "min": [round(v, 4) for v in lo], "max": [round(v, 4) for v in hi]})
            if tri is not None:
                out.append(tri)
        if first is None:
            first = bad
        if not bad:
            break
        t /= MESH_FINER
    if info is not None:
        info.update(faces=len(faces), asked=float(tol), tolerance=float(t), retries=attempt, dropped=first)
    if bad:
        worst = max(bad, key=lambda b: b["area"])
        raise RuntimeError(
            f"THE MODEL COULD NOT BE MESHED WHOLE: {len(bad)} of the {len(faces)} faces of {path.name} got no (or too "
            f"few) triangles, at the tolerance asked ({tol:g}) and at {MESH_RETRIES} finer ones down to {t * MESH_FINER:g}. The "
            f"largest is {worst['area']:g} (model units, squared) at X {worst['min'][0]:g}..{worst['max'][0]:g} "
            f"Y {worst['min'][1]:g}..{worst['max'][1]:g} Z {worst['min'][2]:g}..{worst['max'][2]:g}. A comparison "
            f"with a model that has a face missing calls the part's own solid there leftover, so it does not run. "
            f"Export the STEP again (or heal that face), or try another sim.mesh_tolerance")
    return np.concatenate(out).astype(np.float64)
