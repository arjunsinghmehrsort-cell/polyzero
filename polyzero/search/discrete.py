"""M1.5 discrete enumeration, stage E (D36; IMPLEMENTATION.md §7 M1.5 plan steps 5 and 8).

Runs AFTER the D28 final rule, on the chosen result. The discrete knobs are prim `segments`
(cyl, cone, uvsphere, torus; never a bevel's `segments`) and array `count` (linear and radial).
One greedy pass over the fields, largest part first: every neighbour value is scored on the
incumbent's numbers; the ones that survive the screen get a warm CMA-ES polish of the changed
part's own params (pose + shape) and its parent's and children's pose params; the best accepted
neighbour becomes the incumbent. Up to `enum.passes` passes while one accepts.
Accept (D36, refines D28 for discrete moves): every full gate passes, search fitness gains more
than min_gain, IoU drops by at most iou_tol, and IoU stays >= T unless the incumbent was below T.
The continuous params are never re-extracted: their units depend on part sizes, which a count
change alters, so the incumbent's x keeps its meaning. A uvsphere keeps its stored `rings`.
"""
import copy
import math
import time

import numpy as np

from ..ir.schema import IRError
from ..kernel import KernelError, build
from . import params as P
from .cmaes import CMAES

SEGMENT_PRIMS = ("cyl", "cone", "uvsphere", "torus")


def _ops(part):
    return [next(iter(op.items())) for op in part["ops"]]


def fields(normal):
    """Discrete knobs of a normal-form program: [(part name, op index, kind, key)]."""
    out = []
    for part in normal["parts"]:
        for i, (kind, p) in enumerate(_ops(part)):
            if kind == "prim" and p["type"] in SEGMENT_PRIMS:
                out.append((part["name"], i, "prim", "segments"))
            elif kind == "array":
                out.append((part["name"], i, "array", "count"))
    return out


def value_of(normal, field):
    name, i, kind, key = field
    part = next(p for p in normal["parts"] if p["name"] == name)
    return part["ops"][i][kind][key]


def with_value(normal, field, value):
    name, i, kind, key = field
    out = copy.deepcopy(normal)
    part = next(p for p in out["parts"] if p["name"] == name)
    part["ops"][i][kind][key] = value
    return out


def structure_key(normal):
    """The discrete values of every field (part of the full-gate cache key)."""
    return tuple(value_of(normal, f) for f in fields(normal))


def neighbours(field, value, cfg):
    """Counts: value +-1 .. +-count_radius, nearest first, inside limits.array_count.
    Segments: the nearest value of enum.segments below and above, inside limits.segments."""
    ec = cfg["refine"]["enum"]
    if field[3] == "count":
        low, high = cfg["limits"]["array_count"]
        out = []
        for d in range(1, ec["count_radius"] + 1):
            out += [value - d, value + d]
        return [v for v in out if low <= v <= high]
    low, high = cfg["limits"]["segments"]
    allowed = sorted(ec["segments"])
    assert all(low <= s <= high for s in allowed), "refine.enum.segments must lie inside limits.segments"
    below = [s for s in allowed if s < value]
    above = [s for s in allowed if s > value]
    return ([below[-1]] if below else []) + ([above[0]] if above else [])


def _order(fs, parts):
    """Largest part first (biggest bbox face, mirror copies counted with their original);
    ties by (part name, op index) so the order is deterministic."""
    area = {}
    for p in parts:
        ext = p.mesh.verts.max(axis=0) - p.mesh.verts.min(axis=0)
        face = max(ext[0] * ext[1], ext[0] * ext[2], ext[1] * ext[2])
        name = p.name.partition(".")[0]
        area[name] = area.get(name, 0.0) + float(face)
    return sorted(fs, key=lambda f: (-area.get(f[0], 0.0), f[0], f[1]))


def _polish_index(search, name):
    """The changed part's own params, plus the pose params of its parent and direct children;
    all pose params if that is empty."""
    parent = next(p.get("parent") for p in search.normal["parts"] if p["name"] == name)
    kids = {p["name"] for p in search.normal["parts"] if p.get("parent") == name}
    idx = [i for i, p in enumerate(search.params)
           if p.part == name or (p.role == "pose" and (p.part == parent or p.part in kids))]
    if not idx:
        idx = [i for i, p in enumerate(search.params) if p.role == "pose"]
    return np.array(idx, int)


def _warm_start(search, field, old, new, x):
    """A linear array keeps its overall length: offset x (n-1)/(n'-1)."""
    if field[3] != "count":
        return x
    y = x.copy()
    for i, p in enumerate(search.params):
        if p.part == field[0] and p.op == field[1] and p.kind == "array" and p.key == "offset":
            y[i] = np.clip(y[i] + math.log((old - 1) / (new - 1)) / p.unit, search.low[i], search.high[i])
    return y


def _eval(search, x):
    from .refine import _OutOfTime
    if time.perf_counter() > search.deadline:
        raise _OutOfTime
    search.evals += 1
    return search.candidate(x)


def _polish(search, field, start, k):
    """Warm CMA-ES on _polish_index from `start`; the best candidate by search fitness."""
    ec = search.rc["enum"]
    idx = _polish_index(search, field[0])
    best = start
    if not len(idx):
        return best
    es = CMAES(start.x[idx], ec["polish_sigma"], search.seed * 1009 + 101 + k,
               bounds=(search.low[idx], search.high[idx]), max_evals=ec["evals"])
    while not es.stop():
        zs, values = es.ask(), []
        for z in zs:
            x = start.x.copy()
            x[idx] = z
            c = _eval(search, x)
            if c is None:
                values.append(search.rc["build_error_fitness"])
                continue
            values.append(-c.fitness)
            if c.fitness > best.fitness:
                best = c
        es.tell(zs, values)
    return best


def enumerate_fields(search, x, s):
    """Stage E on the final result (x, its full-gate score s). Swaps search.normal for each trial
    and leaves it on the accepted structure. -> (x, s, report)."""
    from .refine import _OutOfTime
    ec, T = search.rc["enum"], search.target.threshold
    began = time.perf_counter()
    search.deadline = began + ec["max_seconds"][search.budget]
    report = {"accepts": [], "tried": 0, "skipped": 0, "out_of_time": False, "seconds": 0.0}
    inc_normal, k = search.normal, 0
    inc = search.candidate(x)  # re-scored: watch terms may have been added after it was stored
    if inc is None:
        return x, s, report
    try:
        for _ in range(ec["passes"]):
            accepted = False
            parts = build(search.program(inc.x), search.cfg, search.cache)
            for field in _order(fields(inc_normal), parts):
                old = value_of(inc_normal, field)
                pick = None
                for new in neighbours(field, old, search.cfg):
                    trial = with_value(inc_normal, field, new)
                    try:
                        P.to_program(trial)
                    except IRError:
                        continue
                    search.set_structure(trial)
                    report["tried"] += 1
                    c = _eval(search, _warm_start(search, field, old, new, inc.x))
                    if c is None or c.hard or c.iou < inc.iou - ec["screen_iou"]:
                        report["skipped"] += 1
                        continue
                    k += 1
                    c = search.snap(_polish(search, field, c, k))
                    full = search.full_score(c)
                    if (full is None or c.fitness <= inc.fitness + ec["min_gain"]
                            or full["iou_orbit"] < s["iou_orbit"] - ec["iou_tol"]
                            or (full["iou_orbit"] < T <= s["iou_orbit"])):
                        continue
                    if pick is None or c.fitness > pick[1].fitness:
                        pick = (trial, c, full, new)
                search.set_structure(inc_normal)
                if pick is not None:
                    inc_normal, inc, s, new = pick
                    search.set_structure(inc_normal)
                    report["accepts"].append((field[0], field[3], old, new))
                    accepted = True
            if not accepted:
                break
    except _OutOfTime:
        report["out_of_time"] = True
    except (KernelError, IRError):
        pass
    search.set_structure(inc_normal)
    report["seconds"] = time.perf_counter() - began
    return inc.x, s, report


def enumerate_program(program, target, cfg, seed=0):
    """Stage E alone on `program` (x = 0, no continuous search first). -> (normal dict, s, report).
    For tests and the --discrete bench. RuntimeError if the program fails the full gates."""
    from .refine import _Search
    search = _Search(program, target, cfg, seed)
    start = search.candidate(np.zeros(len(search.params)))
    if start is None:
        raise RuntimeError("start does not build")
    search.add(start)
    start = search.snap(start)
    s = search.full_score(start)
    if s is None:
        raise RuntimeError("start fails the full gates")
    x, s, report = enumerate_fields(search, start.x, s)
    return P.write_back(search.normal, search.params, x, cfg), s, report
