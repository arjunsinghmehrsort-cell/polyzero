"""M1.6 blind build (D38 + the advisor's binding step-5 rules): a program from a BlindTarget.

The builder sees only the BlindTarget (renders + rig + tier). The real Target is reachable only
through a `SealedJudge` (score, full gates, refine, new-part polish); every objective eval it
spends is counted. Order (D38 step-5 rules):
  1 start: carve -> best-first decomposition with ceil(start_cap x max_parts) parts -> colours
  2 compaction: each array/mirror merge kept only if fitness is not worse (1 eval each)
  3 start check: full gates; a failing start drops its smallest part and retries (3 times)
  4 joint refine (M1.5, eval-budgeted, no stage E) -> colours -> prune (smallest first, 1 eval)
  5 residual additions: target hull - model hull, opened by 1 voxel; top components x prim
    options render-scored (1 eval each); best 2 polished (new part only); accept on fitness gain,
    IoU >= +add_iou and full gates; stop on no accept, the part cap, tris > 1.25x tier, budget
  6 final: refine with the reserved share (D28/D37 final + stage E)
"""
import math
import time

import numpy as np

from .. import ir
from ..ir.schema import IRError
from ..judge.soft import score
from ..kernel import KernelError, build
from ..render import rasterise, triangle_soup
from . import carve as C
from .cmaes import CMAES
from .compact import compact
from .decompose import exposure, fit, opened, part_ops, pieces
from .colour_vox import min_region, voxel_colours
from .edges import edge_voxels
from .colour_vox import regions as colour_regions
from .palette import palette
from .refine import _Search, refine


class _BlindScale:
    """The real Target with its true bbox diagonal replaced by the builder's D (D38(1)): the search
    units, bounds and gap term must come from the carved hull, not the true mesh."""

    def __init__(self, target, diagonal):
        self._target, self.diagonal = target, diagonal

    def __getattr__(self, name):
        return getattr(self._target, name)


class SealedJudge:
    """The builder's only path to the real Target (D38(1)). Counts objective evals."""

    def __init__(self, target, cfg):
        if getattr(target, "economy", None) != "tier":  # D39: the true triangle count is not in renders
            raise ValueError("a blind build needs Target(..., economy='tier')")
        self.__target, self.cfg, self.evals = target, cfg, 0
        self.__scaled = target  # until scale(D) is called (tests that skip the carve)

    def scale(self, diagonal):
        """Use the builder's D (from the carved hull box) in the search, refine and polish."""
        self.__scaled = _BlindScale(self.__target, float(diagonal))

    def _search(self, program, seed=0):
        return _Search(program, self.__scaled, self.cfg, seed, seconds=1.0e9)

    def evaluate(self, program):
        """Search fitness of the program as written (1 eval) -> refine.Candidate or None."""
        self.evals += 1
        try:
            s = self._search(program)
        except (KernelError, IRError):
            return None
        return s.candidate(np.zeros(len(s.params)))

    def full(self, program):
        """Full-gate score dict (plain build), or None if it does not build."""
        try:
            return score(build(program, self.cfg), program, self.__target, self.cfg, gates="full")
        except (KernelError, IRError):
            return None

    def refine(self, program, seed, **budget):
        r = refine(program, self.__scaled, self.cfg, seed, **budget)
        self.evals += r.evals
        return r

    def polish(self, program, name, evals, sigma, seed):
        """CMA-ES on the params of part `name` only (D38: new-part polish, no control).
        -> (program, Candidate) of the best point, or (program, None) if it does not build."""
        try:
            s = self._search(program, seed)
        except (KernelError, IRError):
            return program, None
        idx = np.array([i for i, p in enumerate(s.params) if p.part == name], int)
        start = s.candidate(np.zeros(len(s.params)))
        self.evals += 1
        if start is None or not len(idx):
            return program, start
        best = start
        es = CMAES(start.x[idx], sigma, seed * 1009 + 7, bounds=(s.low[idx], s.high[idx]), max_evals=evals)
        while not es.stop():
            zs, values = es.ask(), []
            for z in zs:
                x = start.x.copy()
                x[idx] = z
                self.evals += 1
                c = s.candidate(x)
                values.append(self.cfg["refine"]["build_error_fitness"] if c is None else -c.fitness)
                if c is not None and c.fitness > best.fitness:
                    best = c
            es.tell(zs, values)
        return s.program(best.x), best


def hull_diagonal(hull, grid, blind):
    """The builder's D (D38(1)): diagonal of the carved hull's box (voxel centres +- half a voxel)."""
    pts = grid.centres(np.flatnonzero(hull))
    return float(np.linalg.norm(np.ptp(pts, axis=0) + grid.size)) if len(pts) else 2 * blind.half


def _plain(v):
    """numpy scalars -> Python numbers, recursively (the IR stays YAML/JSON-clean)."""
    if isinstance(v, dict):
        return {k: _plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    return v.item() if isinstance(v, np.generic) else v


def _program(parts, pal, tier):
    return ir.from_dict({"object": "build", "polyir_version": 1, "palette": list(pal), "budget": tier,
                         "parts": [_plain(dict(p)) for p in parts]})


def _parts(program):
    return [dict(p) for p in ir.to_dict(program)["parts"]]


def recolour(program, blind, cfg, pal):
    """D38(9): each part's colour = the majority target colour over pixels where the model part is
    drawn and the target silhouette is set (mirror copies count for their part); parts drawn
    nowhere keep their colour."""
    try:
        built = build(program, cfg)
    except (KernelError, IRError):
        return program
    soup = triangle_soup(built)
    _, tri = rasterise(soup, blind.views, blind.res, cfg)
    tri = tri.cpu().numpy()
    sil = np.asarray(blind.silhouette, bool)
    codes = np.round(np.clip(np.asarray(blind.rgb, float), 0, 1) * 255).astype(np.int64)
    keys = (codes[..., 0] << 16) | (codes[..., 1] << 8) | codes[..., 2]
    pal_keys = [int(h.lstrip("#"), 16) for h in pal]
    base = [p.name.split(".mirror")[0] for p in built]
    parts = _parts(program)
    for p in parts:
        ids = [i for i, b in enumerate(base) if b == p["name"]]
        hit = (tri >= 0) & sil
        mine = hit & np.isin(np.where(tri >= 0, soup["part"][np.clip(tri, 0, None)], -1), ids)
        if not mine.any():
            continue
        vals, counts = np.unique(keys[mine], return_counts=True)
        order = np.lexsort((vals, -counts))
        for v in vals[order]:
            if int(v) in pal_keys:
                p["color"] = pal_keys.index(int(v))
                break
    return _program(parts, pal, program.budget)


def keep_start(score, keep_codes):
    """A16 (D42): keep a failing start for the refine to repair iff the full gates ran (score not None),
    failed, and every failure code is in `keep_codes` (build.start_keep_codes, [floating_part]: the
    refine's start snap / contact slope repairs gaps). Anything else, or an empty list: the old rule
    (drop the smallest part)."""
    return score is not None and bool(score["failures"]) and all(f.code in keep_codes for f in score["failures"])


def keep_colour_start(plain, colour, cfg, plain_fails=0, colour_fails=0):
    """M1.8 (b), D41: keep the colour start only if it builds, fails no more full gates than the plain
    start (`*_fails` = full-gate failure counts; colour regions can leave floating pieces, which the
    search gates only penalise and the start check then drops), and its Judge SHAPE term beats the
    plain start's by more than `colour_vox.min_shape_gain` (ties and palette-only gains: plain)."""
    if colour is None or colour_fails > plain_fails:
        return False
    return plain is None or colour.shape > plain.shape + cfg["colour_vox"]["min_shape_gain"]


def _alternatives(prim):
    """Other prim types for the same box (thin parts are box/cyl coin-flips in voxels)."""
    out = []
    if prim["type"] != "box":
        out.append({"type": "box", "size": prim["size"]})
    if prim["type"] != "cyl":
        out.append({"type": "cyl", "size": prim["size"], "segments": max(prim.get("segments", 8), 6)})
    elif prim.get("segments", 8) < 8:
        out.append(dict(prim, segments=8))
    return out


def retype(prog, cur, judge, blind, cfg, pal, report):
    """After the refine: per part (largest first), try the alternative prim types at the refined
    size, 1 eval each; keep the best only if the search fitness rises."""
    if cur is None:
        return prog, cur
    for p in sorted(_parts(prog), key=lambda q: -_volume(q)):
        k = next(i for i, op in enumerate(p["ops"]) if "prim" in op)
        best = None
        for alt in _alternatives(p["ops"][k]["prim"]):
            q = dict(p, ops=[dict(op) for op in p["ops"]])
            q["ops"][k] = {"prim": alt}
            trial = _program([q if r["name"] == p["name"] else r for r in _parts(prog)], pal, prog.budget)
            c = judge.evaluate(trial)
            if c is not None and c.fitness > (best[1].fitness if best else cur.fitness) + cfg["refine"]["enum"]["min_gain"]:
                best = (trial, c)
        if best is not None:
            prog, cur = best
            report.setdefault("retyped", []).append(p["name"])
    return prog, cur


def _volume(part):
    size = next(op["prim"]["size"] for op in part["ops"] if "prim" in op)
    return float(np.prod(size))


def _tris(program, cfg):
    try:
        return len(triangle_soup(build(program, cfg))["verts"])
    except (KernelError, IRError):
        return 10 ** 9


def build_from_target(blind, judge, cfg, seed=0):
    """-> (Program, report dict). Uses only `blind` and `judge`."""
    b = cfg["build"]
    tier = blind.budget
    total = b["evals"][tier]
    share = {k: int(v * total) for k, v in b["split"].items()}
    clock = lambda n: n * b["s_per_eval_cpu4"] * b["clock_factor"]  # noqa: E731 (backstop only)
    cap = cfg["budget_tiers"][tier]["max_parts"]
    tri_cap = 1.25 * cfg["budget_tiers"][tier]["tris"][1]
    began = time.perf_counter()
    report = {"stages": [], "merges": [], "pruned": [], "added": [], "final_pruned": []}

    def stage(name, evals_before, extra=None):
        report["stages"].append(dict({"stage": name, "evals": judge.evals - evals_before,
                                      "seconds": round(time.perf_counter() - began, 2)}, **(extra or {})))

    # 1 start
    e0 = judge.evals
    grid = C.Grid(blind.centre, blind.half, cfg["carve"]["grid"])
    hull = C.target_hull(blind, grid, cfg)
    d_blind = hull_diagonal(hull, grid, blind)
    judge.scale(d_blind)  # D38(1): the builder's D comes from the hull box
    report["d_blind"] = d_blind
    pal = palette(blind, cfg)
    # M1.8 (b): a start from the occupancy components and, if the colour regions split some
    # component, one from the colour regions. Colour is only a hint (D41): the colour start is kept
    # only if it passes the hard search gates and the Judge's SHAPE term beats the plain start by
    # more than `colour_vox.min_shape_gain` (ties and palette-only gains: plain). Colour regions are
    # not always prim-shaped (table: rails + legs), so they can spend the start cap on poor fits.
    start_cap = math.ceil(b["start_cap"] * cap)

    cue = edge_voxels(hull, grid, blind, cfg) if cfg["edges"]["enabled"] else None  # outline cuts

    def start(regs, col=None):
        f_ = [f for _, f in pieces(hull, grid, cfg, start_cap, regs, col, cue)]
        ps = [{"name": f"p{i}", "color": f["colour"], "ops": part_ops(f, blind, cfg)} for i, f in enumerate(f_)]
        p_ = recolour(_program(ps, pal, tier), blind, cfg, pal)
        return f_, p_, judge.evaluate(p_)

    cv = cfg["colour_vox"]
    report["colour_start"] = None  # None: no colour start tried; "cuts"; else whether it was kept
    if cv["enabled"] and cv["mode"] == "cuts":
        # "cuts" (A14): one start; colour boundaries are cut candidates and colour impurity counts in the cut gain
        cols, seen = voxel_colours(hull, grid, blind, pal, cfg)
        fits, prog, cur = start(None, (cols, seen))
        report["colour_start"] = "cuts"
    else:
        fits, prog, cur = start(None)
    if cv["enabled"] and cv["mode"] == "start":
        cols, seen = voxel_colours(hull, grid, blind, pal, cfg)
        regs = colour_regions(cols, seen, grid.n, min_region(seen, cfg), start_cap)
        if len(regs) > C.components(hull, grid.n, cfg["decompose"]["min_voxels"]).max():
            f2, p2, c2 = start(regs)
            nfail = lambda p: (lambda r: 10 ** 6 if r is None else len(r["failures"]))(judge.full(p))
            fp, fc = nfail(prog), nfail(p2)
            keep = keep_colour_start(cur, c2, cfg, fp, fc)
            report["colour_start"] = bool(keep)
            report["starts"] = {k: None if c is None else {"shape": round(c.shape, 4), "iou": round(c.iou, 4), "parts": len(p.parts), "full_fails": nf}
                                for k, c, p, nf in (("plain", cur, prog, fp), ("colour", c2, p2, fc))}
            if keep:
                fits, prog, cur = f2, p2, c2

    # 2 compaction: fit index i lives in part p{i} until merged
    owner = {i: f"p{i}" for i in range(len(fits))}
    for k, m in enumerate(compact(fits, grid, blind, cfg)):
        names = {owner[i] for i in m["members"]}
        if len(names) != len(m["members"]):
            continue
        kept = [p for p in _parts(prog) if p["name"] not in names]
        trial = recolour(_program(kept + [dict(m["part"], name=f"m{k}")], pal, tier), blind, cfg, pal)
        c = judge.evaluate(trial)
        if c is not None and cur is not None and c.fitness >= cur.fitness - 1e-9:
            prog, cur = trial, c
            for i in m["members"]:
                owner[i] = f"m{k}"
            report["merges"].append(m["kind"])
    stage("start", e0, {"parts": len(prog.parts), "iou": cur.iou if cur else None})

    # 3 start check: full gates; drop the smallest part on failure
    for _ in range(3):
        s = judge.full(prog)
        if s is not None and not s["failures"] or len(prog.parts) <= 1:
            break
        if keep_start(s, b["start_keep_codes"]):
            report["start_kept"] = sorted({f.code for f in s["failures"]})  # the refine's start snap / contact term repairs these
            break
        parts = sorted(_parts(prog), key=_volume)[1:]
        prog = _program(parts, pal, tier)
        report.setdefault("start_dropped", 0)
        report["start_dropped"] += 1

    # 4 joint refine (no stage E), colours, prune
    e0 = judge.evals
    n = share["start_refine"] - judge.evals  # the start and compaction evals count against this share
    r = judge.refine(prog, seed, max_evals=max(n, 50), p_evals=b["p_evals"][tier], seconds=clock(max(n, 50)), enum=False)
    prog = recolour(ir.from_dict(r.program), blind, cfg, pal)
    cur = judge.evaluate(prog)
    stage("refine", e0, {"iou": r.iou, "passed": r.passed, "repaired": r.repaired, "out_of_evals": r.out_of_evals,
                        "clock_out": any(st[0] == "out of time" for st in r.stages) and not r.out_of_evals,
                        "final_out_of_time": r.final_out_of_time, "enum_out_of_time": bool((r.enum_report or {}).get("out_of_time"))})
    e0 = judge.evals
    prog, cur = retype(prog, cur, judge, blind, cfg, pal, report)
    for p in sorted(_parts(prog), key=_volume):
        if len(prog.parts) <= 1:
            break
        trial = _program([q for q in _parts(prog) if q["name"] != p["name"]], pal, tier)
        c = judge.evaluate(trial)
        if c is not None and cur is not None and c.fitness >= cur.fitness and cur.iou - c.iou < b["prune_iou"]:
            prog, cur = trial, c
            report["pruned"].append(p["name"])
    stage("prune", e0, {"parts": len(prog.parts), "iou": cur.iou if cur else None})

    # 5 residual additions
    e0 = judge.evals
    limit = judge.evals + share["additions"]
    n3 = grid.n
    tried = 0
    while judge.evals < limit and len(prog.parts) < cap and cur is not None:
        model = C.model_hull(build(prog, cfg), blind, grid, cfg)
        res = opened(hull & ~model, n3, b["residual_open_vox"])
        labels = C.components(res, n3, cfg["decompose"]["min_voxels"])
        accepted = False
        for comp in range(1, min(labels.max(), b["residual_components"]) + 1):
            if judge.evals >= limit:
                break
            blob = labels == comp
            options = fit(blob, grid, cfg, exposure(blob, model, grid), every=True)[:b["residual_candidates"]]
            name = f"a{len(report['added'])}_{tried}"
            tried += 1
            scored = []
            for f in options:
                trial = recolour(_program(_parts(prog) + [{"name": name, "color": 0, "ops": part_ops(f, blind, cfg)}],
                                          pal, tier), blind, cfg, pal)
                c = judge.evaluate(trial)
                if c is not None:
                    scored.append((c.fitness, len(scored), trial))
            best = None
            for _, _, trial in sorted(scored, key=lambda t: (-t[0], t[1]))[:b["residual_polish"]]:
                polished, c = judge.polish(trial, name, b["polish_evals"], b["polish_sigma"], seed)
                if c is not None and (best is None or c.fitness > best[1].fitness):
                    best = (polished, c)
            if best is None:
                continue
            trial, c = best
            if (c.fitness > cur.fitness + cfg["refine"]["enum"]["min_gain"] and c.iou >= cur.iou + b["add_iou"]
                    and _tris(trial, cfg) <= tri_cap):
                s = judge.full(trial)
                if s is not None and not s["failures"]:
                    prog, cur, accepted = recolour(trial, blind, cfg, pal), c, True
                    report["added"].append(name)
                    break
        if not accepted:
            break
    stage("additions", e0, {"parts": len(prog.parts), "iou": cur.iou if cur else None})

    # 6 final: the reserved share (D28/D37 final + stage E)
    e0 = judge.evals
    ec = cfg["refine"]["enum"]
    e_cost = ec["max_polish"] * ec["evals"] * ec["passes"]  # stage E's polish evals only; its neighbour scores and control polishes run on top, E is outside the total (D39 dev. e)
    n = max(total - judge.evals - e_cost, share["final"] // 2, 50)  # all unspent evals, >= the reserve
    r = judge.refine(prog, seed + 1, max_evals=n, p_evals=b["p_evals"][tier], seconds=clock(n + e_cost), enum=True)
    prog = recolour(ir.from_dict(r.program), blind, cfg, pal)
    stage("final", e0, {"iou": r.iou, "passed": r.passed, "out_of_evals": r.out_of_evals,
                        "enum_evals": (r.enum_report or {}).get("evals", 0),
                        "clock_out": any(st[0] == "out of time" for st in r.stages) and not r.out_of_evals,
                        "final_out_of_time": r.final_out_of_time, "enum_out_of_time": bool((r.enum_report or {}).get("out_of_time"))})
    # 7 builder-only prune (M1.8 plan step 5, D42(6)): after the final refine, smallest part first; a part
    # goes when the IoU loss < prune_iou, the search-fitness drop <= prune_fit and the full gates still pass,
    # with the total IoU loss of the build <= prune_iou_total. The Judge is unchanged (no economy term, A6).
    if b["final_prune"]:
        prog = final_prune(prog, judge, b, pal, tier, report, stage)
    report.update(evals=judge.evals, seconds=time.perf_counter() - began, budget=total, share=share)
    return prog, report


def final_prune(prog, judge, b, pal, tier, report, stage):
    """Builder-only prune after the final refine (D42(6)). Only a program that passes the full gates is
    pruned, and every accepted removal must still pass them. -> the (possibly smaller) program."""
    e0 = judge.evals
    cur = judge.evaluate(prog)
    s0 = judge.full(prog)
    lost = 0.0
    if cur is not None and s0 is not None and not s0["failures"]:
        for p in sorted(_parts(prog), key=_volume):
            if len(prog.parts) <= 1:
                break
            trial = _program([q for q in _parts(prog) if q["name"] != p["name"]], pal, tier)
            c = judge.evaluate(trial)
            if c is None:
                continue
            loss = cur.iou - c.iou
            if loss >= b["prune_iou"] or cur.fitness - c.fitness > b["prune_fit"] or lost + max(loss, 0.0) > b["prune_iou_total"]:
                continue
            s = judge.full(trial)
            if s is None or s["failures"]:
                continue
            prog, cur = trial, c
            lost += max(loss, 0.0)
            report["final_pruned"].append(p["name"])
    stage("final_prune", e0, {"parts": len(prog.parts), "iou": cur.iou if cur else None, "iou_lost": round(lost, 5)})
    return prog
