"""M1.5 discrete enumeration, stage E (D36; IMPLEMENTATION.md §7 M1.5 plan steps 5 and 8).

Runs AFTER the D28 final rule, on the chosen result. The discrete knobs are prim `segments`
(cyl, cone, uvsphere, torus; never a bevel's `segments`) and array `count` (linear and radial).
Each pass: (1) score phase - every neighbour value of every field is scored once, unpolished, on
the incumbent's numbers (screened: a hard gate failure or an IoU drop > screen_iou drops it);
(2) polish phase - the survivors whose unpolished fitness gain exceeds min_gain (11 Dec: every
true recovery measured had it, min +0.00031; both false accepts did not), ranked by that gain
(best first, `_rank`), get a
warm CMA-ES polish of the changed part's own params (pose + shape) and its parent's and children's
pose params, at most `enum.max_polish` per pass; the FIRST one accepted becomes the incumbent and
the next pass re-scores everything (fields interact). Up to `enum.passes` passes while one accepts.
Accept (D36, refines D28 for discrete moves): every full gate passes, search fitness gains more
than min_gain over the incumbent AND over a control polish of the incumbent (same params and
evals; once per part per pass with the seed of the first neighbour of that part to get that far;
never adopted), IoU drops by at most iou_tol,
and IoU stays >= T unless the incumbent was below T. The eval counts set the cost; the clock
(`enum.max_seconds`) is only a safety net (full_score and snap do not check it: ~1 s overrun).
The continuous params are never re-extracted: their units depend on part sizes, which a count
change alters, so the incumbent's x keeps its meaning. A uvsphere keeps its stored `rings`.
"""
import copy
import math
import time

import numpy as np

from ..ir.schema import IRError
from ..kernel import KernelError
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


def _rank(scored):
    """Polish order: rows (gain, field, new, ...) sorted best unpolished gain first; ties by
    (part name, op index, new value) so the order is deterministic."""
    return sorted(scored, key=lambda r: (-r[0], r[1][0], r[1][1], r[2]))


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
    and leaves it on the accepted structure. -> (x, s, report). Report: accepts
    [(part, key, old, new)], gains [(over incumbent, over control, IoU change, unpolished gain)]
    per accept, tried (neighbours scored), skipped (screened out), no_gain (unpolished gain <=
    min_gain, not polished), polished,
    controls (control polishes), evals, out_of_time, seconds, error (only if a build error
    stopped it)."""
    from .refine import _OutOfTime
    ec, T = search.rc["enum"], search.target.threshold
    began, evals0 = time.perf_counter(), search.evals
    search.deadline = began + ec["max_seconds"][search.budget]
    report = {"accepts": [], "gains": [], "tried": 0, "skipped": 0, "no_gain": 0, "polished": 0, "controls": 0,
              "evals": 0, "out_of_time": False, "seconds": 0.0}
    inc_normal, k = search.normal, 0
    inc = search.candidate(x)  # re-scored: watch terms may have been added after it was stored
    if inc is None:
        return x, s, report
    try:
        for _ in range(ec["passes"]):
            scored = []  # score phase: (gain, field, new, unpolished candidate, trial, old)
            for field in fields(inc_normal):
                old = value_of(inc_normal, field)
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
                    c = search.snap(c)  # a count change can open a contact gap the snap closes
                    if c.fitness - inc.fitness <= ec["min_gain"]:
                        report["no_gain"] += 1  # only a neighbour that gains unpolished is polished
                        continue
                    scored.append((c.fitness - inc.fitness, field, new, c, trial, old))
            search.set_structure(inc_normal)
            pick, controls = None, {}
            for _gain, field, new, c, trial, old in _rank(scored)[:ec["max_polish"]]:
                k += 1
                report["polished"] += 1
                search.set_structure(trial)
                c = search.snap(_polish(search, field, c, k))
                search.set_structure(inc_normal)
                # the accept tests, cheapest first (full gates cost ~7 s on a CPU, D29)
                if c.fitness <= inc.fitness + ec["min_gain"]:
                    continue
                if field[0] not in controls:  # is the gain the new value, or just the polish?
                    report["controls"] += 1
                    controls[field[0]] = search.snap(_polish(search, field, inc, k))
                if c.fitness <= controls[field[0]].fitness + ec["min_gain"]:
                    continue
                search.set_structure(trial)
                full = search.full_score(c)
                search.set_structure(inc_normal)
                if (full is None or full["iou_orbit"] < s["iou_orbit"] - ec["iou_tol"]
                        or (full["iou_orbit"] < T <= s["iou_orbit"])):
                    continue
                pick = (trial, c, full, field, old, new,
                        (round(c.fitness - inc.fitness, 5), round(c.fitness - controls[field[0]].fitness, 5),
                         round(full["iou_orbit"] - s["iou_orbit"], 5), round(_gain, 5)))
                break
            if pick is None:
                break
            inc_normal, inc, s, field, old, new, gains = pick
            search.set_structure(inc_normal)
            report["accepts"].append((field[0], field[3], old, new))
            report["gains"].append(gains)
    except _OutOfTime:
        report["out_of_time"] = True
    except (KernelError, IRError) as err:  # stage E stops early; the bench shows it
        report["error"] = f"{type(err).__name__}: {err}"
    search.set_structure(inc_normal)
    report["evals"] = search.evals - evals0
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
