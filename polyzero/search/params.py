"""M1.5 search parameters (D29): a program's free continuous numbers <-> a CMA-ES vector.

Each parameter is addressed by part name + op index + key + component (never by part index:
`analyse` sorts parts). The vector is in "units" relative to the start, so x = 0 is the start
program and one unit is a natural step. Discrete fields (types, segments, counts, axes,
selectors, mirror, parent, colour) and invisible/cliff-like widths stay fixed (advisor plan in
IMPLEMENTATION.md §7 M1.5).
"""
import copy
import math
from dataclasses import dataclass

import numpy as np

from .. import ir
from ..ir.schema import IRError
from ..kernel import KernelError, build


@dataclass
class Param:
    part: str
    op: int
    kind: str          # op kind ("xform", "prim", ...)
    key: str           # field inside the op
    comp: int | None   # vector component, or None for a scalar
    encoding: str      # "lin" | "deg" | "log" | "logit"
    start: float       # value in the start program
    unit: float
    low: float         # bounds in units (may be -inf / inf)
    high: float
    role: str          # "pose" | "shape"

    def encode(self, value):
        if self.encoding in ("lin", "deg"):
            return value
        if self.encoding == "log":
            return math.log(abs(value))
        return math.log(value / (1 - value))  # logit

    def decode(self, z):
        if self.encoding in ("lin", "deg"):
            return z
        if self.encoding == "log":
            return math.copysign(math.exp(z), self.start)
        return 1 / (1 + math.exp(-z))


def _ops(part):
    return [next(iter(op.items())) for op in part["ops"]]


def extract(program, cfg, diagonal):
    """-> (normal-form dict of the program, [Param]). `diagonal` = target bbox diagonal (D)."""
    rc = cfg["refine"]
    units, bounds = rc["units"], rc["bounds"]
    normal = ir.canonical(program, cfg)
    part_unit = _part_units(program, cfg, diagonal)
    t_range = bounds["translate_rel"] * diagonal  # bounds stay start +- 0.5 D for every part
    log_unit = math.log(units["log"])
    log_bound = math.log(bounds["log_factor"]) / log_unit
    taper_max = cfg["limits"]["taper_factor_max"]
    params = []
    for part in normal["parts"]:
        ops = _ops(part)
        name = part["name"]
        t_unit = part_unit.get(name, units["translate_rel"] * diagonal)
        t_bound = t_range / t_unit
        xforms = [i for i, (kind, _) in enumerate(ops) if kind == "xform"]
        pose = None
        if xforms:
            last = xforms[-1]
            after = ops[last + 1:]
            if not any(k == "mirror" or (k == "array" and p["mode"] == "radial") for k, p in after):
                pose = last
        for i, (kind, p) in enumerate(ops):
            if kind == "xform":
                for c in range(3):
                    if i == pose or p["translate"][c] != 0:
                        params.append(Param(name, i, kind, "translate", c, "lin", p["translate"][c],
                                            t_unit, -t_bound, t_bound, "pose" if i == pose else "shape"))
                for c in range(3):
                    if p["rotate"][c] != 0:
                        role = "pose" if i == pose and i == len(ops) - 1 else "shape"
                        params.append(Param(name, i, kind, "rotate", c, "deg", p["rotate"][c],
                                            units["rot_deg"], -np.inf, np.inf, role))
                for c in range(3):
                    if p["scale"][c] != 1:
                        params.append(Param(name, i, kind, "scale", c, "log", p["scale"][c],
                                            log_unit, -log_bound, log_bound, "shape"))
            elif kind == "prim":
                for c in range(3):
                    params.append(Param(name, i, kind, "size", c, "log", p["size"][c],
                                        log_unit, -log_bound, log_bound, "shape"))
            elif kind == "extrude":
                params.append(Param(name, i, kind, "distance", None, "log", p["distance"],
                                    log_unit, -log_bound, log_bound, "shape"))
            elif kind == "array" and p["mode"] == "linear":
                for c in range(3):
                    if p["offset"][c] != 0:
                        params.append(Param(name, i, kind, "offset", c, "log", p["offset"][c],
                                            log_unit, -log_bound, log_bound, "shape"))
            elif kind == "taper":
                start = p["factor"]
                high = min(log_bound, (math.log(taper_max) - math.log(start)) / log_unit)
                params.append(Param(name, i, kind, "factor", None, "log", start,
                                    log_unit, -log_bound, high, "shape"))
            elif kind == "loopcut":
                low, high = bounds["loopcut"]
                start = p["position"]
                z0 = math.log(start / (1 - start))
                params.append(Param(name, i, kind, "position", None, "logit", start, units["logit"],
                                    (math.log(low / (1 - low)) - z0) / units["logit"],
                                    (math.log(high / (1 - high)) - z0) / units["logit"], "shape"))
    return normal, params


def _part_units(program, cfg, diagonal):
    """Translate unit per part (D31): clip(translate_part_rel x part bbox diagonal,
    0.1 x translate_rel x D, translate_rel x D), so a small part on a big model moves in steps of
    its own size. {} if the program does not build (every part then uses translate_rel x D)."""
    units = cfg["refine"]["units"]
    high = units["translate_rel"] * diagonal
    try:
        parts = build(program, cfg)
    except (KernelError, IRError):
        return {}
    out = {}
    for p in parts:
        if "." not in p.name:  # mirror copies share their original's params
            size = float(np.linalg.norm(p.mesh.verts.max(axis=0) - p.mesh.verts.min(axis=0)))
            out[p.name] = float(np.clip(units["translate_part_rel"] * size, 0.1 * high, high))
    return out


def bounds_of(params):
    return (np.array([p.low for p in params]), np.array([p.high for p in params]))


def write_back(normal, params, x, cfg):
    """Vector (units) -> normal-form dict, rounded and nudged so it always validates."""
    decimals = cfg["canonical_decimals"]
    tiny = 10.0 ** -decimals
    out = copy.deepcopy(normal)
    parts = {part["name"]: part for part in out["parts"]}
    x = np.clip(np.asarray(x, float), *bounds_of(params))
    for param, value in zip(params, x):
        v = param.decode(param.encode(param.start) + value * param.unit)
        if param.encoding == "deg":
            v = (v + 180.0) % 360.0 - 180.0
        v = round(v, decimals) + 0.0
        if param.encoding == "log" and abs(v) < tiny:
            v = math.copysign(tiny, param.start)
        if param.encoding == "logit":
            v = min(max(v, tiny), 1 - tiny)
        op = parts[param.part]["ops"][param.op][param.kind]
        if param.comp is None:
            op[param.key] = v
        else:
            op[param.key] = list(op[param.key])
            op[param.key][param.comp] = v
    _nudge(out, params, decimals)
    return out


def _nudge(out, params, decimals):
    """Fix the two cases rounding can make invalid: an identity xform and a taper factor of 1."""
    tiny = 10.0 ** -decimals
    parts = {part["name"]: part for part in out["parts"]}
    for param in params:
        op = parts[param.part]["ops"][param.op][param.kind]
        if param.kind == "xform" and param.key == "translate":
            if op["translate"] == [0, 0, 0] and op["rotate"] == [0, 0, 0] and op["scale"] == [1, 1, 1]:
                op["translate"] = list(op["translate"])
                op["translate"][param.comp] = math.copysign(tiny, param.start or 1.0)
        elif param.kind == "taper" and op["factor"] == 1:
            op["factor"] = round(1 + math.copysign(tiny, param.start - 1), decimals)
        elif param.kind == "array" and op["offset"] == [0, 0, 0]:
            op["offset"] = list(op["offset"])
            op["offset"][param.comp] = math.copysign(tiny, param.start)


def to_program(d):
    return ir.from_dict(d)
