"""Hole recognition from a STEP solid (OCP / OpenCascade B-rep).

Used by checks.intended to tie drill points, tap drill depth and hole chamfers to modelled holes.
A hole is a coaxial stack of concave cylinders and cones whose axis runs through air. Per hole: axis,
entry point and direction, the stack from the entry (cylinders and cones with their diameters and depths),
and whether it is through, blind or breaks into another hole.

STEP units: OCCT converts every STEP file to millimetres; lengths here are in inches unless said.
Limits: analytic surfaces only (plane, cylinder, cone, torus). Holes that break out sideways through a wall
(less than 300 degrees of cylinder) are reported as partial cylinders, not holes.
"""
from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from pathlib import Path

import numpy as np


MM = 25.4
TOL = 0.01  # mm, geometric comparison tolerance
PRINCIPAL = {"+X": (1, 0, 0), "-X": (-1, 0, 0), "+Y": (0, 1, 0), "-Y": (0, -1, 0), "+Z": (0, 0, 1), "-Z": (0, 0, -1)}


# ----------------------------------------------------------------------------------------- loading

def read_step(path):
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.STEPControl import STEPControl_Reader
    from OCP.TopAbs import TopAbs_SOLID
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS
    r = STEPControl_Reader()
    if r.ReadFile(str(path)) != IFSelect_RetDone:
        raise RuntimeError(f"cannot read STEP {path}")
    r.TransferRoots()
    shape = r.OneShape()
    solids = []
    ex = TopExp_Explorer(shape, TopAbs_SOLID)
    while ex.More():
        solids.append(TopoDS.Solid_s(ex.Current()))
        ex.Next()
    if not solids:
        raise RuntimeError(f"no solid in {path}")
    if len(solids) > 1:  # keep the largest solid
        from OCP.BRepGProp import BRepGProp
        from OCP.GProp import GProp_GProps
        def vol(s):
            p = GProp_GProps(); BRepGProp.VolumeProperties_s(s, p); return p.Mass()
        solids.sort(key=vol, reverse=True)
    return solids[0], len(solids)


def step_file_unit(path) -> str:
    """The length unit the STEP file declares. The unit entities stand in the DATA section wherever the writer put
    them (seen: 500 KB into a 1.5 MB file), so the whole file is read, spaces ignored. With both
    an inch and an SI unit in the file the one a GLOBAL_UNIT_ASSIGNED_CONTEXT names wins; else the inch."""
    text = Path(path).read_bytes().decode("latin-1", "replace").upper()
    flat = re.sub(r"\s+", "", text)
    units = {}
    for m in re.finditer(r"#(\d+)=\(?[A-Z_(),*$.']*?(?:CONVERSION_BASED_UNIT\('(INCH|FOOT|MILLIMETRE|MILLIMETER)'|SI_UNIT\((\$|\.[A-Z]+\.),\.METRE\.\))",
                         flat):
        units[m.group(1)] = {"INCH": "inch", "FOOT": "foot", "MILLIMETRE": "mm", "MILLIMETER": "mm"}.get(m.group(2)) or \
            {"$": "m", ".MILLI.": "mm", ".CENTI.": "cm", ".MICRO.": "micron"}.get(m.group(3), "unknown")
    if not units:
        return "unknown"
    used = [units[i] for g in re.findall(r"GLOBAL_UNIT_ASSIGNED_CONTEXT\(\(([#\d,]+)\)\)", flat) for i in re.findall(r"#(\d+)", g) if i in units]
    kinds = used or list(units.values())
    for k in ("inch", "mm", "cm", "m", "foot", "micron"):       # an inch file also holds the SI metre its inch is defined by
        if k in kinds and (k == "inch" or "inch" not in kinds):
            return k
    return kinds[0]


def _v(p):
    return np.array([p.X(), p.Y(), p.Z()], dtype=float)


def _principal(d, tol=1e-6):
    for k, v in PRINCIPAL.items():
        if np.dot(d, v) > 1 - tol:
            return k
    return None


def _canon(d):
    d = np.asarray(d, float)
    d = d / np.linalg.norm(d)
    for c in d:
        if abs(c) > 1e-9:
            return d if c > 0 else -d
    return d


class Part:
    """B-rep solid with face data and helpers (all in mm)."""

    def __init__(self, path):
        from OCP.Bnd import Bnd_Box
        from OCP.BRepBndLib import BRepBndLib
        from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE
        from OCP.TopExp import TopExp
        from OCP.TopTools import TopTools_IndexedDataMapOfShapeListOfShape, TopTools_IndexedMapOfShape
        self.path = Path(path)
        self.solid, self.n_solids = read_step(path)
        box = Bnd_Box()
        BRepBndLib.AddOptimal_s(self.solid, box, False, False)
        x0, y0, z0, x1, y1, z1 = box.Get()
        self.bmin, self.bmax = np.array([x0, y0, z0]), np.array([x1, y1, z1])
        self.diag = float(np.linalg.norm(self.bmax - self.bmin))
        self.fmap = TopTools_IndexedMapOfShape()
        TopExp.MapShapes_s(self.solid, TopAbs_FACE, self.fmap)
        self.emap = TopTools_IndexedDataMapOfShapeListOfShape()
        TopExp.MapShapesAndAncestors_s(self.solid, TopAbs_EDGE, TopAbs_FACE, self.emap)
        self.faces = [self._info(i) for i in range(1, self.fmap.Extent() + 1)]
        self.adj = defaultdict(set)
        for ei in range(1, self.emap.Extent() + 1):
            lst = self.emap.FindFromIndex(ei)
            ids = [self.fmap.FindIndex(f) - 1 for f in lst]
            for a in ids:
                for b in ids:
                    if a != b:
                        self.adj[a].add(b)
        from OCP.IntCurvesFace import IntCurvesFace_ShapeIntersector
        self._isect = IntCurvesFace_ShapeIntersector()
        self._isect.Load(self.solid, 1e-4)
        from OCP.BRepMesh import BRepMesh_IncrementalMesh
        BRepMesh_IncrementalMesh(self.solid, 0.05, False, 0.5, True)

    def inner_point(self, fid):
        """A point inside the face (centroid of its largest mesh triangle)."""
        from OCP.BRep import BRep_Tool
        from OCP.TopLoc import TopLoc_Location
        fi = self.faces[fid]
        if "_inner" in fi:
            return fi["_inner"]
        loc = TopLoc_Location()
        tri = BRep_Tool.Triangulation_s(fi["face"], loc)
        best, pt = -1.0, fi["pmid"]
        if tri is not None:
            trsf = loc.Transformation()
            for k in range(1, tri.NbTriangles() + 1):
                a, b, c = tri.Triangle(k).Get()
                P = [_v(tri.Node(x).Transformed(trsf)) for x in (a, b, c)]
                ar = float(np.linalg.norm(np.cross(P[1] - P[0], P[2] - P[0])))
                if ar > best:
                    best, pt = ar, (P[0] + P[1] + P[2]) / 3
        fi["_inner"] = pt
        return pt

    def open_along(self, pt, n, eps=0.05) -> bool:
        """True when the ray from pt along n leaves the part without meeting material."""
        L = self.diag * 1.5
        runs = self.line_runs(np.asarray(pt, float), np.asarray(n, float), eps, L)
        return not runs

    # -- per-face data
    def _info(self, i):
        from OCP.BRepAdaptor import BRepAdaptor_Surface
        from OCP.BRepGProp import BRepGProp, BRepGProp_Face
        from OCP.BRepTools import BRepTools
        from OCP.Bnd import Bnd_Box
        from OCP.BRepBndLib import BRepBndLib
        from OCP.GeomAbs import GeomAbs_Cone, GeomAbs_Cylinder, GeomAbs_Plane, GeomAbs_Sphere, GeomAbs_Torus
        from OCP.GProp import GProp_GProps
        from OCP.TopoDS import TopoDS
        from OCP.gp import gp_Pnt, gp_Vec
        f = TopoDS.Face_s(self.fmap.FindKey(i))
        a = BRepAdaptor_Surface(f)
        t = a.GetType()
        props = GProp_GProps()
        BRepGProp.SurfaceProperties_s(f, props)
        u0, u1, v0, v1 = BRepTools.UVBounds_s(f)
        p, n = gp_Pnt(), gp_Vec()
        BRepGProp_Face(f).Normal((u0 + u1) / 2, (v0 + v1) / 2, p, n)
        nv = _v(n)
        nv = nv / (np.linalg.norm(nv) or 1)
        box = Bnd_Box()
        BRepBndLib.AddOptimal_s(f, box, False, False)
        bx = box.Get()
        info = {"id": i - 1, "face": f, "area": props.Mass(), "centroid": _v(props.CentreOfMass()),
                "uv": (u0, u1, v0, v1), "pmid": _v(p), "nmid": nv,
                "bmin": np.array(bx[:3]), "bmax": np.array(bx[3:])}
        if t == GeomAbs_Plane:
            info.update(kind="plane", normal=nv)
        elif t in (GeomAbs_Cylinder, GeomAbs_Cone):
            g = a.Cylinder() if t == GeomAbs_Cylinder else a.Cone()
            ax = g.Axis()
            d, o = _v(ax.Direction()), _v(ax.Location())
            q = o + d * np.dot(info["pmid"] - o, d)  # axis point level with the mid point
            concave = float(np.dot(nv, q - info["pmid"])) > 0
            info.update(kind="cylinder" if t == GeomAbs_Cylinder else "cone", axis_dir=d, axis_loc=o,
                        concave=concave, span=u1 - u0)
            if t == GeomAbs_Cylinder:
                info.update(radius=g.Radius(), v_range=(v0, v1))
            else:
                sa = g.SemiAngle()
                r0 = g.RefRadius()
                info.update(semi_angle=math.degrees(abs(sa)),
                            radii=(r0 + v0 * math.sin(sa), r0 + v1 * math.sin(sa)),
                            ax_range=(v0 * math.cos(sa), v1 * math.cos(sa)))
        elif t == GeomAbs_Torus:
            g = a.Torus()
            ax = g.Axis()
            d, o = _v(ax.Direction()), _v(ax.Location())
            info.update(kind="torus", axis_dir=d, axis_loc=o, major=g.MajorRadius(), minor=g.MinorRadius())
            # concave (a fillet in an inside corner) when the outward normal points at the centre of the tube, which
            # lies in the plane through the torus centre (taking the centre at the height of the point itself
            # inverts the answer: a root fillet reads convex)
            rvec = info["pmid"] - o - d * np.dot(info["pmid"] - o, d)
            cc = o + rvec / (np.linalg.norm(rvec) or 1) * g.MajorRadius()
            info["concave"] = float(np.dot(nv, cc - info["pmid"])) > 0
        elif t == GeomAbs_Sphere:
            g = a.Sphere()
            o = _v(g.Location())
            info.update(kind="sphere", centre=o, radius=g.Radius(), concave=float(np.dot(nv, o - info["pmid"])) > 0)
        else:
            info.update(kind="other")
            self._as_analytic(f, a, info)
        return info

    def _as_analytic(self, f, a, info, tol=2e-4):
        """A freeform face that IS a plane, cylinder, cone, torus or sphere within ``tol`` mm (CAD systems write a
        drill point, a round pin end or a blend as a B-spline or a surface of revolution): the same record an
        analytic face gets, its ranges measured on the face itself. Anything else stays kind 'other'."""
        from OCP.BRep import BRep_Tool
        from OCP.GeomAdaptor import GeomAdaptor_Surface
        from OCP.GeomAbs import GeomAbs_Cone, GeomAbs_Cylinder, GeomAbs_Plane, GeomAbs_Sphere, GeomAbs_Torus
        from OCP.GeomConvert import GeomConvert_SurfToAnaSurf
        try:
            cv = GeomConvert_SurfToAnaSurf(BRep_Tool.Surface_s(f))
            g = cv.ConvertToAnalytical(tol)
            if g is None or cv.Gap() > tol:
                return
            ga = GeomAdaptor_Surface(g)
            t = ga.GetType()
        except Exception:                                   # noqa: BLE001  a surface the converter cannot take
            return
        u0, u1, v0, v1 = info["uv"]
        P = np.array([_v(a.Value(u0 + (u1 - u0) * i / 24, v0 + (v1 - v0) * j / 24)) for i in range(25) for j in range(25)])
        nv, pm = info["nmid"], info["pmid"]

        def around(d, o):       # axial positions, radii and the angle the face covers about the axis (o, d)
            w = P - o
            s = w @ d
            rad = w - np.outer(s, d)
            r = np.linalg.norm(rad, axis=1)
            e1 = rad[int(np.argmax(r))] / (r.max() or 1)
            ang = np.sort(np.arctan2(rad @ np.cross(d, e1), rad @ e1)[r > 1e-6])
            if len(ang) < 2:
                return s, r, 2 * math.pi
            gap = float(max(np.max(np.diff(ang)), ang[0] + 2 * math.pi - ang[-1]))
            return s, r, (2 * math.pi if gap < 0.35 else 2 * math.pi - gap)
        if t == GeomAbs_Plane:
            info.update(kind="plane", normal=nv, converted=True)
        elif t in (GeomAbs_Cylinder, GeomAbs_Cone):
            gg = ga.Cylinder() if t == GeomAbs_Cylinder else ga.Cone()
            d, o = _v(gg.Axis().Direction()), _v(gg.Axis().Location())
            s, r, span = around(d, o)
            q = o + d * np.dot(pm - o, d)
            info.update(kind="cylinder" if t == GeomAbs_Cylinder else "cone", axis_dir=d, axis_loc=o,
                        concave=float(np.dot(nv, q - pm)) > 0, span=span, converted=True)
            if t == GeomAbs_Cylinder:
                info.update(radius=gg.Radius(), v_range=(float(s.min()), float(s.max())))
            else:
                i0, i1 = int(np.argmin(s)), int(np.argmax(s))
                info.update(semi_angle=math.degrees(abs(gg.SemiAngle())), radii=(float(r[i0]), float(r[i1])),
                            ax_range=(float(s[i0]), float(s[i1])))
        elif t == GeomAbs_Torus:
            gg = ga.Torus()
            d, o = _v(gg.Axis().Direction()), _v(gg.Axis().Location())
            rvec = pm - o - d * np.dot(pm - o, d)
            cc = o + rvec / (np.linalg.norm(rvec) or 1) * gg.MajorRadius()
            info.update(kind="torus", axis_dir=d, axis_loc=o, major=gg.MajorRadius(), minor=gg.MinorRadius(),
                        concave=float(np.dot(nv, cc - pm)) > 0, converted=True)
        elif t == GeomAbs_Sphere:
            o = _v(ga.Sphere().Location())
            info.update(kind="sphere", centre=o, radius=ga.Sphere().Radius(), concave=float(np.dot(nv, o - pm)) > 0,
                        converted=True)

    # -- axial range of a cylinder/cone face on a canonical line (base, c)
    def axial_range(self, fi, base, c):
        d, o = fi["axis_dir"], fi["axis_loc"]
        s0 = float(np.dot(o - base, c))
        k = float(np.dot(d, c))
        if fi["kind"] == "cylinder":
            a, b = fi["v_range"]
        else:
            a, b = fi["ax_range"]
        lo, hi = sorted((s0 + a * k, s0 + b * k))
        return lo, hi

    # -- point classification and line intersection
    def classify(self, pt) -> str:
        """'in' / 'on' / 'out' of the solid. One classifier is loaded per part and reused: building it per
        point re-scans every face (13 s of 15 s on the engraved e-04; same results, 8x faster)."""
        from OCP.BRepClass3d import BRepClass3d_SolidClassifier
        from OCP.TopAbs import TopAbs_IN, TopAbs_ON
        from OCP.gp import gp_Pnt
        c = self.__dict__.get("_classifier")
        if c is None:
            c = self._classifier = BRepClass3d_SolidClassifier(self.solid)
        c.Perform(gp_Pnt(*map(float, pt)), 1e-5)
        s = c.State()
        return "in" if s == TopAbs_IN else ("on" if s == TopAbs_ON else "out")

    def line_runs(self, base, c, lo, hi):
        """Material (IN) intervals [(a, b)] along base + s c for s in [lo, hi]."""
        from OCP.gp import gp_Dir, gp_Lin, gp_Pnt
        lin = gp_Lin(gp_Pnt(*map(float, base)), gp_Dir(*map(float, c)))
        self._isect.Perform(lin, float(lo), float(hi))
        ws = sorted({round(self._isect.WParameter(i), 6) for i in range(1, self._isect.NbPnt() + 1)})
        pts = [lo] + [w for w in ws if lo < w < hi] + [hi]
        runs = []
        for a, b in zip(pts[:-1], pts[1:]):
            if b - a < 1e-6:
                continue
            m = (a + b) / 2
            if self.classify(base + c * m) == "in":
                if runs and abs(runs[-1][1] - a) < 1e-6:
                    runs[-1] = (runs[-1][0], b)
                else:
                    runs.append((a, b))
        return runs

    def min_distance(self, ids_a, ids_b, points: bool = False):
        from OCP.BRep import BRep_Builder
        from OCP.BRepExtrema import BRepExtrema_DistShapeShape
        from OCP.TopoDS import TopoDS_Compound
        if not ids_a or not ids_b:
            return None
        bld = BRep_Builder()
        ca, cb = TopoDS_Compound(), TopoDS_Compound()
        bld.MakeCompound(ca)
        bld.MakeCompound(cb)
        for i in ids_a:
            bld.Add(ca, self.faces[i]["face"])
        for i in ids_b:
            bld.Add(cb, self.faces[i]["face"])
        d = BRepExtrema_DistShapeShape(ca, cb)
        if points:
            if not d.IsDone() or d.NbSolution() < 1:
                return None
            return float(d.Value()), _v(d.PointOnShape1(1)), _v(d.PointOnShape2(1))
        return float(d.Value()) if d.IsDone() else None

    def faces_at(self, p, tol=0.02) -> list[int]:
        """Faces whose surface passes through point p (analytic test for planes, cylinders and cones, inside the
        face's bounding box): which face a closest point lies on."""
        p = np.asarray(p, float)
        out = []
        for fi in self.faces:
            if np.any(p < fi["bmin"] - tol) or np.any(p > fi["bmax"] + tol):
                continue
            k = fi["kind"]
            if k == "plane":
                ok = abs(float(np.dot(fi["normal"], p - fi["pmid"]))) < tol
            elif k == "cylinder":
                v = p - fi["axis_loc"]
                ok = abs(float(np.linalg.norm(v - fi["axis_dir"] * np.dot(v, fi["axis_dir"]))) - fi["radius"]) < tol
            elif k == "cone":
                v = p - fi["axis_loc"]
                a = float(np.dot(v, fi["axis_dir"]))
                (a0, a1), (r0, r1) = fi["ax_range"], fi["radii"]
                t = (a - a0) / (a1 - a0) if abs(a1 - a0) > 1e-9 else 0.0
                ok = -0.05 <= t <= 1.05 and abs(float(np.linalg.norm(v - fi["axis_dir"] * a)) - abs(r0 + (r1 - r0) * t)) < 5 * tol
            else:
                ok = False
            if ok:
                out.append(fi["id"])
        return out

    def outer_wire_neighbors(self, fid):
        from OCP.BRepTools import BRepTools
        from OCP.TopAbs import TopAbs_EDGE
        from OCP.TopExp import TopExp_Explorer
        w = BRepTools.OuterWire_s(self.faces[fid]["face"])
        out = set()
        ex = TopExp_Explorer(w, TopAbs_EDGE)
        while ex.More():
            idx = self.emap.FindIndex(ex.Current())
            if idx:
                for f in self.emap.FindFromIndex(idx):
                    j = self.fmap.FindIndex(f) - 1
                    if j != fid:
                        out.add(j)
            ex.Next()
        return out

    def face_nodes(self, fid):
        """Mesh nodes of a face (exact vertices plus interior samples)."""
        from OCP.BRep import BRep_Tool
        from OCP.TopLoc import TopLoc_Location
        fi = self.faces[fid]
        if "_nodes" not in fi:
            loc = TopLoc_Location()
            tri = BRep_Tool.Triangulation_s(fi["face"], loc)
            if tri is None:
                fi["_nodes"] = np.array([[x, y, z] for x in (fi["bmin"][0], fi["bmax"][0])
                                         for y in (fi["bmin"][1], fi["bmax"][1]) for z in (fi["bmin"][2], fi["bmax"][2])])
            else:
                trsf = loc.Transformation()
                fi["_nodes"] = np.array([_v(tri.Node(i).Transformed(trsf)) for i in range(1, tri.NbNodes() + 1)])
        return fi["_nodes"]

    def extent_along(self, fid, n):
        s = self.face_nodes(fid) @ np.asarray(n, float)
        return float(s.min()), float(s.max())

    def top_along(self, n):
        n = np.asarray(n, float)
        if not hasattr(self, "_allnodes"):
            self._allnodes = np.concatenate([self.face_nodes(i) for i in range(len(self.faces))])
        return float(np.max(self._allnodes @ n))


# ----------------------------------------------------------------------------------------- holes

def _group_axes(part):
    """Concave cylinders/cones grouped by axis line."""
    groups = []
    for fi in part.faces:
        if fi["kind"] not in ("cylinder", "cone") or not fi.get("concave"):
            continue
        c = _canon(fi["axis_dir"])
        o = fi["axis_loc"]
        base = o - c * np.dot(o, c)  # point on the line closest to the origin
        for g in groups:
            if abs(np.dot(g["c"], c)) > 1 - 1e-6 and np.linalg.norm(np.cross(base - g["base"], g["c"])) < TOL:
                g["faces"].append(fi["id"])
                break
        else:
            groups.append({"c": c, "base": base, "faces": [fi["id"]]})
    return groups


def _elements(part, g):
    """Axial elements (cylinder bands, cones) of a group, sorted along the axis."""
    c, base = g["c"], g["base"]
    bands = []
    for fid in g["faces"]:
        fi = part.faces[fid]
        lo, hi = part.axial_range(fi, base, c)
        if fi["kind"] == "cylinder":
            r = fi["radius"]
            for b in bands:
                if b["kind"] == "cyl" and abs(b["r"] - r) < TOL and abs(b["lo"] - lo) < TOL and abs(b["hi"] - hi) < TOL:
                    b["span"] += fi["span"]
                    b["faces"].append(fid)
                    break
            else:
                bands.append({"kind": "cyl", "r": r, "lo": lo, "hi": hi, "span": fi["span"], "faces": [fid]})
        else:
            # radius at each axial end
            r_a, r_b = fi["radii"]
            ax_a, ax_b = fi["ax_range"]
            k = float(np.dot(fi["axis_dir"], c))
            s0 = float(np.dot(fi["axis_loc"] - base, c))
            ends = sorted([(s0 + ax_a * k, abs(r_a)), (s0 + ax_b * k, abs(r_b))])
            for b in bands:
                if b["kind"] == "cone" and abs(b["lo"] - ends[0][0]) < TOL and abs(b["hi"] - ends[1][0]) < TOL:
                    b["span"] += fi["span"]
                    b["faces"].append(fid)
                    break
            else:
                bands.append({"kind": "cone", "lo": ends[0][0], "hi": ends[1][0], "r_lo": ends[0][1],
                              "r_hi": ends[1][1], "semi": fi["semi_angle"], "span": fi["span"], "faces": [fid]})
    # merge cylinder bands of equal radius that touch (split faces along the axis)
    bands.sort(key=lambda b: (b["lo"], b["hi"]))
    return bands


def _axis_air(part, base, c, s):
    return part.classify(base + c * s) != "in"


def _bore_air(part, base, c, s, e):
    """Air from the axis out to (just inside) the element's wall at level s: a real hole, not the outer wall of
    an annular groove around an island."""
    r = e["r"] if e["kind"] == "cyl" else min(e["r_lo"], e["r_hi"])
    perp = np.cross(c, [0, 0, 1.0])
    if np.linalg.norm(perp) < 1e-6:
        perp = np.cross(c, [1.0, 0, 0])
    perp /= np.linalg.norm(perp)
    perp2 = np.cross(c, perp)
    p0 = base + c * s
    for frac in (0.0, 0.35, 0.7, 0.93):
        for dv in ((perp,) if frac == 0 else (perp, -perp, perp2, -perp2)):
            if part.classify(p0 + dv * r * frac) == "in":
                return False
    return True


def find_holes(part):
    holes, partial = [], []
    for g in _group_axes(part):
        c, base = g["c"], g["base"]
        els = _elements(part, g)
        full, parts_ = [], []
        for e in els:
            cover = e["span"] >= math.radians(300)
            mid = (e["lo"] + e["hi"]) / 2
            (full if cover and _bore_air(part, base, c, mid, e) else parts_).append(e)
        # a band with partial cover next to a full band of the same radius (split by a cross hole) joins it
        for e in list(parts_):
            if e["kind"] == "cyl" and e["span"] >= math.radians(150) and any(
                    f["kind"] == "cyl" and abs(f["r"] - e["r"]) < TOL for f in full) and \
                    _axis_air(part, base, c, (e["lo"] + e["hi"]) / 2):
                # both halves of a band cut by a cross hole appear as separate bands with the same range;
                # _elements merged them already, so this is a genuine partial: keep only if the other half exists
                pass
        for e in parts_:
            partial.append({**e, "c": c, "base": base})
        if not full:
            continue
        full.sort(key=lambda e: e["lo"])
        # chain elements into holes; a gap that is air along the axis keeps them in one hole
        chains = [[full[0]]]
        for e in full[1:]:
            prev_hi = max(x["hi"] for x in chains[-1])
            gap = e["lo"] - prev_hi
            if gap <= TOL * 5 or all(_axis_air(part, base, c, prev_hi + gap * f) for f in (0.25, 0.5, 0.75)):
                chains[-1].append(e)
            else:
                chains.append([e])
        for ch in chains:
            holes.append(_hole_record(part, c, base, ch))
    return holes, partial


def _hole_record(part, c, base, els):
    lo = min(e["lo"] for e in els)
    hi = max(e["hi"] for e in els)
    L = part.diag * 1.5
    runs = part.line_runs(base, c, lo - L, hi + L)

    def end_state(s, sign):
        eps = 0.05
        probe = s + sign * eps
        if part.classify(base + c * probe) == "in" or any(a - 1e-6 <= probe <= b + 1e-6 for a, b in runs):
            return "blind"
        beyond = [r for r in runs if (r[0] > s + 1e-6 if sign > 0 else r[1] < s - 1e-6)]
        return "breaks_into" if beyond else "open"

    st_lo, st_hi = end_state(lo, -1), end_state(hi, +1)
    cyls = [e for e in els if e["kind"] == "cyl"]
    rmax = max([e["r"] for e in cyls] + [e.get("r_hi", 0) for e in els if e["kind"] == "cone"] + [0])

    def closes(s, sign):
        """The air past this end is the hole's own bottom (a drill point or round end the file holds as a freeform
        face), not a cavity: material follows within 1.5 radii and, half way there, stands inside the hole's
        radius all round. Returns that distance, or None."""
        r = next((e["r"] for e in cyls if abs((e["lo"] if sign < 0 else e["hi"]) - s) < TOL * 5), None)
        if r is None:
            return None
        beyond = [(a - s) if sign > 0 else (s - b) for a, b in runs if (a > s + 1e-6 if sign > 0 else b < s - 1e-6)]
        g = min(beyond, default=None)
        if g is None or g > 1.5 * r:
            return None
        perp = np.cross(c, [0, 0, 1.0])
        if np.linalg.norm(perp) < 1e-6:
            perp = np.cross(c, [1.0, 0, 0])
        perp /= np.linalg.norm(perp)
        p0 = base + c * (s + sign * g * 0.5)
        if all(part.classify(p0 + dv * r * 0.95) == "in" for dv in (perp, -perp, np.cross(c, perp), -np.cross(c, perp))):
            return g
        return None
    shaped = {}
    if st_lo == "breaks_into" and closes(lo, -1) is not None:
        shaped["lo"], st_lo = closes(lo, -1), "blind"
    if st_hi == "breaks_into" and closes(hi, +1) is not None:
        shaped["hi"], st_hi = closes(hi, +1), "blind"

    def end_radius(s):
        best = None
        for e in els:
            if abs(e["lo"] - s) < TOL * 5:
                r = e["r"] if e["kind"] == "cyl" else e["r_lo"]
            elif abs(e["hi"] - s) < TOL * 5:
                r = e["r"] if e["kind"] == "cyl" else e["r_hi"]
            else:
                continue
            best = r if best is None else max(best, r)
        return best or 0.0

    # entry end: an open end; with two open ends the larger diameter, then the +Z/+X/+Y side
    opens = [(lo, -1) for _ in [0] if st_lo == "open"] + [(hi, +1) for _ in [0] if st_hi == "open"]
    if not opens:
        opens = [(lo, -1) if st_lo != "blind" else (hi, +1)]
    if len(opens) == 2:
        ra, rb = end_radius(lo), end_radius(hi)

        def gap(o):  # air from the end to the bounding box (0 = the end is on the outer skin)
            p0 = base + c * o[0]
            ext = [(part.bmax[k] - p0[k]) / (c[k] * o[1]) if c[k] * o[1] > 1e-9 else
                   ((part.bmin[k] - p0[k]) / (c[k] * o[1]) if c[k] * o[1] < -1e-9 else np.inf) for k in range(3)]
            return round(min(ext), 2)
        opens.sort(key=lambda o: (0 if abs(ra - rb) <= TOL else -end_radius(o[0]), gap(o),
                                  -float(np.dot(c * o[1], [0.001, 0.0001, 1.0]))))
    s_entry, sign = opens[0]
    entry_dir = c * sign                     # points out of the part at the entry
    s_exit = hi if sign < 0 else lo
    depth_total = hi - lo
    # elements ordered from the entry
    ordered = sorted(els, key=lambda e: (e["lo"] if sign < 0 else -e["hi"]))

    def dist_from_entry(s):
        return abs(s - s_entry)

    stack = []
    for e in ordered:
        a, b = dist_from_entry(e["lo"]), dist_from_entry(e["hi"])
        a, b = min(a, b), max(a, b)
        if e["kind"] == "cyl":
            stack.append({"type": "cyl", "d": 2 * e["r"], "from": a, "to": b, "faces": e["faces"]})
        else:
            r_near = e["r_lo"] if dist_from_entry(e["lo"]) < dist_from_entry(e["hi"]) else e["r_hi"]
            r_far = e["r_hi"] if r_near == e["r_lo"] else e["r_lo"]
            stack.append({"type": "cone", "d_near": 2 * r_near, "d_far": 2 * r_far, "included_angle": 2 * e["semi"],
                          "from": a, "to": b, "faces": e["faces"]})
    cyl_st = [s for s in stack if s["type"] == "cyl"]
    main = cyl_st[-1] if cyl_st else None
    # full-diameter depth = to the end of the last cylinder
    full_depth = max(s["to"] for s in cyl_st) if cyl_st else depth_total
    exit_state = st_hi if sign < 0 else st_lo
    sees_out = exit_state == "open"
    if exit_state == "open":
        # line of sight to the outside, but the exit is inside the part envelope (a pocket, maybe looking
        # through another hole): the hole exits into a cavity
        pe = base + c * (hi if sign < 0 else lo)
        out_dir = c * (1 if sign < 0 else -1)
        ext = [(part.bmax[k] - pe[k]) / out_dir[k] if out_dir[k] > 1e-9 else
               ((part.bmin[k] - pe[k]) / out_dir[k] if out_dir[k] < -1e-9 else np.inf) for k in range(3)]
        if min(ext) > 0.5:
            exit_state = "breaks_into"
    kind = "blind" if exit_state == "blind" else "through"
    hole = {"axis": c.tolist(), "entry_dir": entry_dir.tolist(), "tool_axis": (-entry_dir).tolist(),
            "entry_point": (base + c * s_entry).tolist(), "exit_point": (base + c * s_exit).tolist(),
            "diameter": main["d"] if main else 0.0, "depth": full_depth, "depth_total": depth_total,
            "kind": kind, "exits_into": {"open": "outside", "breaks_into": "cavity", "blind": None}[exit_state],
            "stack": stack, "exit_sees_out": bool(sees_out and kind == "through"),
            "faces": sorted({f for e in els for f in e["faces"]})}
    # classification of the stack
    tags = []
    if cyl_st and len({round(s["d"], 3) for s in cyl_st}) > 1 and cyl_st[0]["d"] > cyl_st[-1]["d"] + TOL:
        tags.append("counterbore")
        hole["counterbore"] = {"d": cyl_st[0]["d"], "depth": cyl_st[0]["to"]}
    if stack and stack[0]["type"] == "cone" and stack[0]["d_near"] > stack[0]["d_far"]:
        cone = stack[0]
        size = (cone["d_near"] - cone["d_far"]) / 2
        if cone["d_near"] >= 1.35 * cone["d_far"] and size > 0.6:  # > ~.025 in radial: a countersink
            tags.append("countersink")
            hole["countersink"] = {"d": cone["d_near"], "included_angle": round(cone["included_angle"], 1)}
        else:
            tags.append("entry_chamfer")
            hole["entry_chamfer"] = {"size": size, "included_angle": round(cone["included_angle"], 1)}
    if stack and stack[-1]["type"] == "cone" and stack[-1]["d_near"] > stack[-1]["d_far"] and kind != "through":
        tags.append("drill_point")
        hole["point_angle"] = round(stack[-1]["included_angle"], 1)
    elif kind == "blind" and shaped.get("hi" if sign < 0 else "lo") is not None:
        g = shaped["hi" if sign < 0 else "lo"]             # a bottom that is no cone the kernel knows: its depth says the angle
        tags.append("shaped_bottom")
        hole["bottom_depth"] = g
        hole["point_angle_if_cone"] = round(2 * math.degrees(math.atan2(main["d"] / 2, g)), 0) if main else None
    elif kind == "blind":
        tags.append("flat_bottom")
    for s in stack[1:]:
        if s["type"] == "cone" and s is not stack[-1] and s["d_near"] < s["d_far"]:
            tags.append("exit_chamfer")
    for k in range(1, len(cyl_st) - 1):
        if cyl_st[k]["d"] > cyl_st[k - 1]["d"] + TOL and cyl_st[k]["d"] > cyl_st[k + 1]["d"] + TOL:
            tags.append("internal_groove")
            hole.setdefault("internal_grooves", []).append(
                {"d": cyl_st[k]["d"], "width": cyl_st[k]["to"] - cyl_st[k]["from"], "at": cyl_st[k]["from"]})
    hole["tags"] = tags
    # the other end is also open for through holes
    hole["access_dirs"] = [entry_dir.tolist()] + ([(-entry_dir).tolist()] if kind == "through" else [])
    # material pierced along the axis (radius just outside the hole)
    r0 = (main["d"] / 2 if main else rmax) + 0.2
    perp = np.cross(c, [0, 0, 1.0])
    if np.linalg.norm(perp) < 1e-6:
        perp = np.cross(c, [1.0, 0, 0])
    perp /= np.linalg.norm(perp)
    perp2 = np.cross(c, perp)
    best = None
    for dvec in (perp, -perp, perp2, -perp2):
        rr = part.line_runs(base + dvec * r0, c, lo - L, hi + L)
        rr = [(a, b) for a, b in rr if a >= lo - 0.05 and b <= hi + 0.05]  # walls the hole passes through
        tot = sum(b - a for a, b in rr)
        if best is None or tot > best[0]:
            best = (tot, rr, dvec * r0)
    hole["pierced_runs"] = [b - a for a, b in best[1]] if best else []
    hole["min_wall_pierced"] = min(hole["pierced_runs"]) if hole["pierced_runs"] else None
    hole["_axis"] = (c, base, lo, hi)
    hole["_els"] = els
    hole["_entry_s"] = s_entry
    hole["_runs"] = (best[2], best[1]) if best else None       # (line offset from the axis, [(a, b)])
    return hole


def _hole_relations(part, holes):
    for i, h in enumerate(holes):
        h["intersects"] = []
        h["breaks_into"] = []
    for i, a in enumerate(holes):
        ca, ba, la, ha = a["_axis"]
        ra = max([s["d"] for s in a["stack"] if s["type"] == "cyl"] + [a["diameter"]]) / 2
        for j, b in enumerate(holes):
            if j <= i:
                continue
            cb, bb, lb, hb = b["_axis"]
            rb = max([s["d"] for s in b["stack"] if s["type"] == "cyl"] + [b["diameter"]]) / 2
            n = np.cross(ca, cb)
            if np.linalg.norm(n) < 1e-6:
                continue  # parallel axes (coaxial holes were merged)
            # closest points of the two lines
            w = ba - bb
            A, B, C = np.dot(ca, ca), np.dot(ca, cb), np.dot(cb, cb)
            D, E = np.dot(ca, w), np.dot(cb, w)
            den = A * C - B * B
            sa = (B * E - C * D) / den
            sb = (A * E - B * D) / den
            dist = float(np.linalg.norm((ba + ca * sa) - (bb + cb * sb)))
            if dist < ra + rb - TOL and la - rb <= sa <= ha + rb and lb - ra <= sb <= hb + ra:
                a["intersects"].append(j)
                b["intersects"].append(i)
                mid = ((ba + ca * sa) + (bb + cb * sb)) / 2
                a.setdefault("_cross", {})[j] = (mid, sa)
                b.setdefault("_cross", {})[i] = (mid, sb)
                # the smaller hole breaks into the larger; with equal size the shorter into the longer
                small, big = (i, j) if (a["diameter"], a["depth"]) < (b["diameter"], b["depth"]) else (j, i)
                holes[small]["breaks_into"].append(big)


LINE_BORE_MIN_GAP = 0.25      # mm: a shorter break between two bore faces is model noise, not a gap


def _line_bores(part, holes):
    """Bores on one axis with open space between them (two walls with a channel between, a hole through a
    hollow part). ``find_holes`` chains them into one hole because the axis is air all the way; this ADDS
    ``line_bore``, ``coaxial_bores`` (each bore with its own depth) and ``axis_gaps`` to that hole. Every older
    key keeps its meaning: ``depth`` is still entry to the end of the last full-diameter cylinder, gaps included.

    A gap is a stretch of the axis with no bore face at all and air all round it just outside the bore radius
    (8 directions). Not a gap: a stretch where a crossing hole took the wall (``hole_meetings`` names that), and a
    stretch with material on any side (a blend face between two diameters; a slot that leaves a trough of the bore
    wall). A bore's ``depth`` here is its own length through its wall, counterbore and chamfers included.
    Needs the ids and ``_hole_relations``."""
    for h in holes:
        c, base, lo, hi = h["_axis"]
        se = h["_entry_s"]
        els = sorted(h["_els"], key=lambda e: e["lo"])
        dist = lambda s: abs(s - se)        # noqa: E731
        perp = np.cross(c, [0, 0, 1.0])
        if np.linalg.norm(perp) < 1e-6:
            perp = np.cross(c, [1.0, 0, 0])
        perp /= np.linalg.norm(perp)
        perp2 = np.cross(c, perp)
        dirs = [perp * math.cos(a) + perp2 * math.sin(a) for a in np.arange(8) * math.pi / 4]
        groups, gaps = [[els[0]]], []
        for e in els[1:]:
            a = max(x["hi"] for x in groups[-1])
            if e["lo"] - a <= LINE_BORE_MIN_GAP:
                groups[-1].append(e)
                continue
            b = e["lo"]
            crossing = [holes[j]["id"] for j, (_, s) in (h.get("_cross") or {}).items() if a - 0.05 <= s <= b + 0.05]
            prev = max(groups[-1], key=lambda x: x["hi"])
            r = max(prev["r"] if prev["kind"] == "cyl" else prev["r_hi"], e["r"] if e["kind"] == "cyl" else e["r_lo"])
            mid = base + c * (a + b) / 2
            air = sum(part.classify(mid + d * (r + 0.1)) != "in" for d in dirs)
            if crossing or air < len(dirs):
                groups[-1].append(e)        # the same bore: a cross hole took the wall, or wall is left on a side
                continue
            gaps.append((a, b))
            groups.append([e])
        if not gaps:
            continue
        grooves = h.get("internal_grooves") or []
        bores = []
        for k, g in enumerate(groups):
            a, b = min(x["lo"] for x in g), max(x["hi"] for x in g)
            near, far = (a, b) if dist(a) <= dist(b) else (b, a)
            cyl = [x["r"] * 2 for x in g if x["kind"] == "cyl"]
            d = h["diameter"] if any(abs(v - h["diameter"]) < TOL for v in cyl) else (min(cyl) if cyl else 0.0)
            rec = {"bore": 0, "diameter": d, "from": dist(near), "to": dist(far), "depth": b - a,
                   "entry_point": (base + c * near).tolist(), "exit_point": (base + c * far).tolist()}
            ch = []
            for x in g:
                if x["kind"] != "cone":
                    continue
                for end, s in (("near", near), ("far", far)):      # a cone at an end of the bore that opens toward it
                    if (abs(x["lo"] - s) < TOL * 5 and x["r_lo"] > x["r_hi"]) or \
                            (abs(x["hi"] - s) < TOL * 5 and x["r_hi"] > x["r_lo"]):
                        ch.append({"end": end, "size": abs(x["r_hi"] - x["r_lo"])})
            if ch:
                rec["chamfers"] = ch
            gr = [{**q, "from_bore_start": q["at"] - rec["from"], "from_bore_end": rec["to"] - q["at"] - q["width"]}
                  for q in grooves if rec["from"] - TOL <= q["at"] <= rec["to"] + TOL]
            if gr:
                rec["internal_grooves"] = gr
            bores.append(rec)
        bores.sort(key=lambda x: x["from"])
        for k, bo in enumerate(bores):
            bo["bore"] = k + 1
        h["line_bore"] = True
        h["coaxial_bores"] = bores
        h["axis_gaps"] = sorted(({"from": min(dist(a), dist(b)), "to": max(dist(a), dist(b)), "gap": b - a,
                                  "from_point": (base + c * (a if dist(a) < dist(b) else b)).tolist(),
                                  "to_point": (base + c * (b if dist(a) < dist(b) else a)).tolist()}
                                 for a, b in gaps), key=lambda x: x["from"])


def _radius_at(h, s, tol=0.05):
    """Radius of a hole's void at axial station s (0 past its ends). Between two elements (where a crossing hole
    removed the wall) the smaller neighbour."""
    els = h["_els"]
    r = 0.0
    for e in els:
        if e["lo"] - tol <= s <= e["hi"] + tol:
            if e["kind"] == "cyl":
                rr = e["r"]
            else:
                t = min(max((s - e["lo"]) / max(e["hi"] - e["lo"], 1e-9), 0.0), 1.0)
                rr = e["r_lo"] + (e["r_hi"] - e["r_lo"]) * t
            r = max(r, rr)
    if r == 0.0 and h["_axis"][2] < s < h["_axis"][3]:
        below = max((e for e in els if e["hi"] < s), key=lambda e: e["hi"], default=None)
        above = min((e for e in els if e["lo"] > s), key=lambda e: e["lo"], default=None)
        cand = [e["r"] if e["kind"] == "cyl" else (e["r_hi"] if e is below else e["r_lo"]) for e in (below, above) if e]
        r = min(cand) if cand else 0.0
    return r


def _in_hole(h, p, tol=0.05) -> bool:
    """Point p lies in the void of hole h (its stack of cylinders and cones)."""
    c, base = h["_axis"][0], h["_axis"][1]
    v = np.asarray(p, float) - base
    s = float(np.dot(v, c))
    r = _radius_at(h, s, tol)
    return r > 0 and float(np.linalg.norm(v - c * s)) <= r + tol


def _hole_part_faces(part, holes) -> dict:
    """face id -> (hole index, {"part", "d"}) for the faces of the holes and the planar faces that belong to
    them: counterbore floors (a smaller bore goes on below) and flat bottoms. part: bore / cone / point /
    counterbore_floor / floor; d: the diameter of that part."""
    own = {}
    for i, h in enumerate(holes):
        c, base, lo, hi = h["_axis"]
        se = h["_entry_s"]
        end = hi if abs(se - lo) < 1e-9 else lo
        els = h["_els"]
        rmax = max([e["r"] if e["kind"] == "cyl" else max(e["r_lo"], e["r_hi"]) for e in els] + [0.0])
        for e in els:
            if e["kind"] == "cyl":
                lab = {"part": "bore", "d": 2 * e["r"]}
            else:
                tip = min(e["r_lo"], e["r_hi"]) < TOL and "drill_point" in h.get("tags", ())
                lab = {"part": "point" if tip else "cone", "d": 2 * max(e["r_lo"], e["r_hi"])}
            for f in e["faces"]:
                own.setdefault(f, (i, lab))
        for f in list(h["faces"]):
            for j in part.adj[f]:
                fj = part.faces[j]
                if j in own or fj["kind"] != "plane" or abs(float(np.dot(fj["normal"], c))) < 0.999:
                    continue
                s = float(np.dot(fj["pmid"] - base, c))
                if abs(s - se) < TOL * 5 or s < lo - TOL * 5 or s > hi + TOL * 5:
                    continue        # the face the hole opens on
                if float(np.linalg.norm(fj["bmax"] - fj["bmin"])) / 2 > rmax * 1.42 + TOL * 5:
                    continue
                ds = [2 * e["r"] for e in els if e["kind"] == "cyl" and min(abs(e["lo"] - s), abs(e["hi"] - s)) < TOL * 5]
                own[j] = (i, {"part": "floor" if abs(s - end) < TOL * 5 else "counterbore_floor",
                              "d": max(ds) if ds else 2 * rmax})
    return own


def _face_desc(part, fid) -> str:
    fi = part.faces[fid]
    if fi["kind"] == "plane":
        d = _principal(fi["normal"], 1e-4)
        if d:
            k = "XYZ".index(d[1])
            edge = part.bmax[k] if d[0] == "+" else part.bmin[k]
            return f"outside face {d}" if abs(float(fi["pmid"][k]) - edge) < TOL * 5 else f"flat face facing {d}"
        return "oblique flat face"
    if fi["kind"] == "cylinder":
        return "round wall (not a hole)" if fi.get("concave") else "outside round"
    return {"cone": "conical face", "torus": "fillet"}.get(fi["kind"], "freeform face")


def _hole_walls(part, holes, limit: float = 0.15 * MM):
    """min_wall_around (smallest wall from a hole's cylinders to any face that is not its own, a neighbour or part
    of a hole it crosses) and what it is measured to (min_wall_to); walls: every wall under ``limit`` between two
    named parts of two holes with material in between (a counterbore floor over a bore, a step beside a cross
    hole), also for holes that cross each other. Returns {(i, j): [wall]} for the pairs."""
    hole_face_sets = [set(h["faces"]) for h in holes]
    all_ids = set(range(len(part.faces)))
    own = _hole_part_faces(part, holes)
    by_hole = defaultdict(list)
    for f, (i, lab) in own.items():
        by_hole[i].append(f)
    for i, h in enumerate(holes):
        mine = hole_face_sets[i]
        nb = set()
        for f in mine:
            nb |= part.adj[f]
        crossing = set()
        for j in h["intersects"]:
            crossing |= hole_face_sets[j]
        others = sorted(all_ids - mine - nb - crossing)
        cyl_faces = [f for f in mine if part.faces[f]["kind"] == "cylinder"]
        r = part.min_distance(cyl_faces or sorted(mine), others, points=True)
        h["min_wall_around"] = r[0] if r else None
        h["walls"] = []
        if r:
            d, p1, p2 = r
            oset = set(others)
            fo = [f for f in part.faces_at(p2) if f in oset]
            fo.sort(key=lambda f: f not in own)
            fm = [f for f in part.faces_at(p1) if f in mine]
            to = None
            if fo and fo[0] in own:
                to = {"hole": own[fo[0]][0], **own[fo[0]][1]}
            elif fo:
                to = {"face": _face_desc(part, fo[0])}
            h["min_wall_to"] = {"own": dict(own[fm[0]][1]) if fm else None, "to": to, "at_point": ((p1 + p2) / 2).tolist()}
            if to and "face" in to and TOL < d <= limit and part.classify((p1 + p2) / 2) == "in":
                h["walls"].append({"thickness": d, "own": dict(own[fm[0]][1]) if fm else None, "to": to,
                                   "at_point": ((p1 + p2) / 2).tolist()})
    box = {i: (np.min([part.faces[f]["bmin"] for f in fs], axis=0), np.max([part.faces[f]["bmax"] for f in fs], axis=0))
           for i, fs in by_hole.items()}
    pairs = {}
    ids = sorted(by_hole)
    for x, i in enumerate(ids):
        for j in ids[x + 1:]:
            if np.any(box[i][0] > box[j][1] + limit) or np.any(box[j][0] > box[i][1] + limit):
                continue
            found = {}
            for fa in by_hole[i]:
                A = part.faces[fa]
                for fb in by_hole[j]:
                    B = part.faces[fb]
                    if fb in part.adj[fa] or np.any(A["bmin"] > B["bmax"] + limit) or np.any(B["bmin"] > A["bmax"] + limit):
                        continue
                    r = part.min_distance([fa], [fb], points=True)
                    if not r or r[0] <= TOL or r[0] > limit:
                        continue
                    d, p1, p2 = r
                    if part.classify((p1 + p2) / 2) == "out":
                        continue        # air between them, not a wall
                    la, lb = own[fa][1], own[fb][1]
                    # one wall is met by several face pairs (a bore, its floor and the edge they share): keep the
                    # pair that names it best, a floor against a wall first
                    flat = sum(x["part"] in ("floor", "counterbore_floor") for x in (la, lb))
                    key = round(d, 2)
                    cand = {"thickness": d, "a": dict(la), "b": dict(lb), "at_point": ((p1 + p2) / 2).tolist(),
                            "_pref": {1: 0, 0: 1, 2: 2}[flat]}
                    if key not in found or cand["_pref"] < found[key]["_pref"]:
                        found[key] = cand
            if found:
                pairs[(i, j)] = sorted(found.values(), key=lambda w: w["thickness"])
                for w in pairs[(i, j)]:
                    holes[i]["walls"].append({"thickness": w["thickness"], "own": dict(w["a"]),
                                              "to": {"hole": j, **w["b"]}, "at_point": w["at_point"]})
                    holes[j]["walls"].append({"thickness": w["thickness"], "own": dict(w["b"]),
                                              "to": {"hole": i, **w["a"]}, "at_point": w["at_point"]})
    for h in holes:
        h["walls"].sort(key=lambda w: w["thickness"])
    return pairs


