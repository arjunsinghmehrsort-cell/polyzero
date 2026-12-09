"""One checker per op: validates its params and returns them in normal form.

validate() and canonical() both go through these, so they cannot disagree.
Numbers are rounded before they are checked.
"""
import math
import re

PRIM_TYPES = ("box", "wedge", "cyl", "cone", "uvsphere", "icosphere", "torus")
AXES = ("x", "y", "z")
FACE_SELECTORS = ("top", "bottom", "side", "side_+x", "side_-x", "side_+y", "side_-y", "all")
EDGE_SELECTORS = ("top_ring", "bottom_ring", "all")  # and ring_N
UNSUPPORTED = ("boolean", "move_verts", "call", "merge", "cull_hidden", "weld")

_REQUIRED = object()


class Params:
    """Reads one op's params, collecting (field, message) errors."""

    def __init__(self, raw, cfg):
        self.raw = raw
        self.limits = cfg["limits"]
        self.defaults = cfg["defaults"]
        self.decimals = cfg["canonical_decimals"]
        self.out = {}
        self.errors = []
        self._seen = set()

    def fail(self, key, message):
        self.errors.append((key, message))

    def _take(self, key, default):
        self._seen.add(key)
        value = self.raw.get(key, default)
        if value is _REQUIRED:
            self.fail(key, "is required")
        return value

    def _float(self, key, value):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            self.fail(key, "must be a number")
            return None
        try:
            value = float(value)
        except OverflowError:
            value = math.inf
        if not math.isfinite(value):
            self.fail(key, "must be finite")
            return None
        return round(value, self.decimals) + 0.0  # + 0.0 turns -0.0 into 0.0

    def number(self, key, default=_REQUIRED, *, gt=None, ge=None, lt=None, le=None):
        value = self._take(key, default)
        if value is _REQUIRED:
            return None
        value = self._float(key, value)
        if value is None:
            return None
        if gt is not None and not value > gt:
            self.fail(key, f"must be > {gt}")
        elif ge is not None and not value >= ge:
            self.fail(key, f"must be >= {ge}")
        elif lt is not None and not value < lt:
            self.fail(key, f"must be < {lt}")
        elif le is not None and not value <= le:
            self.fail(key, f"must be <= {le}")
        else:
            self.out[key] = value
            return value
        return None

    def integer(self, key, bounds, default=_REQUIRED):
        low, high = bounds
        value = self._take(key, default)
        if value is _REQUIRED:
            return None
        if isinstance(value, bool) or not isinstance(value, int):
            self.fail(key, "must be an integer")
        elif not low <= value <= high:
            self.fail(key, f"must be between {low} and {high}")
        else:
            self.out[key] = value
            return value
        return None

    def vec3(self, key, default=_REQUIRED, *, positive=False):
        value = self._take(key, default)
        if value is _REQUIRED:
            return None
        if not (isinstance(value, (list, tuple)) and len(value) == 3):
            self.fail(key, "must be a list of 3 numbers")
            return None
        vector = [self._float(key, v) for v in value]
        if None in vector:
            return None
        if positive and min(vector) <= 0:
            self.fail(key, "must be > 0 on every axis")
            return None
        self.out[key] = vector
        return vector

    def choice(self, key, options, default=_REQUIRED):
        value = self._take(key, default)
        if value is _REQUIRED:
            return None
        if not (isinstance(value, str) and value in options):
            self.fail(key, f"must be one of: {', '.join(options)}")
            return None
        self.out[key] = value
        return value

    def edges(self, key):
        value = self._take(key, _REQUIRED)
        if value is _REQUIRED:
            return
        if isinstance(value, str) and (value in EDGE_SELECTORS
                                       or re.fullmatch(r"ring_(0|[1-9][0-9]*)", value)):
            self.out[key] = value
        else:
            self.fail(key, f"must be one of: {', '.join(EDGE_SELECTORS)}, ring_N")

    def reject_unknown(self, what):
        for key in self.raw:
            if key not in self._seen:
                self.fail(key, f"unknown parameter for {what}")


# Each checker returns the label used in "unknown parameter for <label>",
# or None when it cannot tell which params apply.

def _prim(p):
    kind = p.choice("type", PRIM_TYPES)
    p.vec3("size", positive=True)  # full bounding box
    if kind is None:
        return None
    segments = None
    if kind in ("cyl", "cone", "uvsphere", "torus"):
        segments = p.integer("segments", p.limits["segments"], p.defaults["segments"])
    if kind == "uvsphere":
        low = p.limits["rings"][0]
        p.integer("rings", p.limits["rings"], max(low, (segments or 0) // 2))
    elif kind == "icosphere":
        p.integer("subdiv", p.limits["icosphere_subdiv"], p.defaults["icosphere_subdiv"])
    elif kind == "torus":
        p.integer("minor_segments", p.limits["minor_segments"], p.defaults["minor_segments"])
        low, high = p.limits["torus_thickness"]
        p.number("thickness", p.defaults["torus_thickness"], gt=low, lt=high)
    return f"prim '{kind}'"


def _xform(p):
    translate = p.vec3("translate", [0, 0, 0])
    rotate = p.vec3("rotate", [0, 0, 0])
    scale = p.vec3("scale", [1, 1, 1], positive=True)
    if rotate is not None:  # degrees, wrapped into [-180, 180)
        rotate = [round((a + 180.0) % 360.0 - 180.0, p.decimals) + 0.0 for a in rotate]
        p.out["rotate"] = rotate
    if translate == [0, 0, 0] and rotate == [0, 0, 0] and scale == [1, 1, 1]:
        p.fail("", "does nothing")
    return "xform"


def _extrude(p):
    p.choice("faces", FACE_SELECTORS)
    if p.number("distance") == 0:
        p.fail("distance", "must not be 0")
    p.number("inset", 0.0, ge=0)
    p.choice("mode", ("region", "individual"), "region")
    return "extrude"


def _inset(p):
    p.choice("faces", FACE_SELECTORS)
    p.number("width", gt=0)
    return "inset"


def _bevel(p):
    p.edges("edges")
    p.number("width", gt=0)
    p.integer("segments", p.limits["bevel_segments"], p.defaults["bevel_segments"])
    return "bevel"


def _loopcut(p):
    p.choice("axis", AXES)
    p.number("position", gt=0, lt=1)
    return "loopcut"


def _taper(p):
    p.choice("axis", AXES)
    if p.number("factor", gt=0, le=p.limits["taper_factor_max"]) == 1:
        p.fail("factor", "1 does nothing")
    return "taper"


def _mirror(p):
    p.choice("axis", ("x", "y"))
    return "mirror"


def _array(p):
    mode = p.choice("mode", ("linear", "radial"))
    p.integer("count", p.limits["array_count"])
    if mode == "linear":
        if p.vec3("offset") == [0, 0, 0]:
            p.fail("offset", "must not be zero")
    elif mode == "radial":
        p.choice("axis", AXES)
        p.number("angle", p.defaults["radial_angle"], gt=0, le=360)
    else:
        return None
    return f"{mode} array"


OP_SPECS = {
    "prim": _prim, "xform": _xform, "extrude": _extrude, "inset": _inset,
    "bevel": _bevel, "loopcut": _loopcut, "taper": _taper, "mirror": _mirror,
    "array": _array,
}


def normalise(kind, params, cfg):
    """Return (normal-form params, [(field, message), ...])."""
    if kind in UNSUPPORTED:
        return {}, [("", "op is not supported yet")]
    if kind not in OP_SPECS:
        return {}, [("", "unknown op")]
    p = Params(params, cfg)
    label = OP_SPECS[kind](p)
    if label is not None:
        p.reject_unknown(label)
    return p.out, p.errors
