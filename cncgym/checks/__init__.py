"""The CNC Gym gate: G-code lint and stock-removal simulation against the part STEP."""
import importlib

_STATIC = (("OCP.TopoDS", "TopoDS"), ("OCP.BRepBndLib", "BRepBndLib"), ("OCP.BRepGProp", "BRepGProp"),
           ("OCP.BRepTools", "BRepTools"), ("OCP.BRep", "BRep_Tool"), ("OCP.TopExp", "TopExp"))


def _ocp_compat():
    """OCP 7.8 dropped the _s suffix of static methods (TopoDS.Face_s is TopoDS.Face). Add the old names back so
    the checker runs on either version."""
    for mod, cls in _STATIC:
        try:
            c = getattr(importlib.import_module(mod), cls)
        except Exception:
            continue
        for name in dir(c):
            if name.startswith("_") or name.endswith("_s") or hasattr(c, name + "_s"):
                continue
            try:
                setattr(c, name + "_s", getattr(c, name))
            except Exception:
                pass


_ocp_compat()
