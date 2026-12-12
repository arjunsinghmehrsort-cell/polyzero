"""M1.5 continuous refinement (D29, D30, D31; advisor attempt-3 design, IMPLEMENTATION.md §7).

The program STRUCTURE is fixed; only its free continuous numbers (search.params) move.

Objective (search fitness, higher is better), from score(gates="search") on a cached build:
  raw - (1 + fail_step x #hard failures, if any)       hard = every gate but floating / grounding
      - gap_weight x (component gap + ground gap) / D   component gap = minimum spanning tree
                                                       over the floating gate's components,
                                                       closest-surface edges (a slope, not a cliff)
      - vis_weight x sum over parts of max(0, min(vis_floor, start visibility) - visibility)
                                                       (sinking or shrinking a part out of sight)
      - watch weight x sum over watched parts of max(0, floor - visibility) / floor
                                                       (lazy constraints, see below)
Schedule: evaluate + snap-repair the start; A = joint pose CMA-ES; P = adaptive compass search
(one parameter at a time, plus "move this part alone" directions that keep its children in place),
restarted while a pass gains; then up to `gradient.rounds` rounds of G (gradient descent on the
multi-view silhouette chamfer, search.chamfer: moves every parameter together, past the compass's
plateaus) followed by P again, while a round improves the last full-passing point.
Hidden geometry (invisible to silhouettes) is caught by checkpoints: the best must pass the FULL
gates on a plain build(). If a part is hidden: first REPAIR (small pose moves of that part and of
the parts whose boxes overlap it, cheapest IoU loss first, until the full gates pass); else
binary-search the accepted moves since the last passing point, restore the last passing one, ban
the move that broke it and WATCH the hidden part (lazy constraint: from then on the search fitness
charges it for dropping below watch.frac x its visibility at the restored point).
Final (D28): the full-passing candidate with the highest IoU among IoU >= T, else the best
full-passing total, else the start program, flagged.
Then stage E (search.discrete, D36): discrete enumeration of segments / array counts on the
chosen result, with its own time cap.
"""
import time
from dataclasses import dataclass

import numpy as np

from ..ir.schema import IRError
from ..judge.checks import check
from ..judge.soft import score
from ..kernel import KernelError, build
from ..kernel.build import BuildCache
from . import discrete as E
from . import params as P
from .chamfer import Chamfer
from .cmaes import CMAES
from .contact import component_gap, gaps

SOFT = {"floating_part", "not_grounded"}


class _OutOfTime(Exception):
    pass


@dataclass
class Candidate:
    x: np.ndarray
    fitness: float   # search fitness (see module docstring)
    iou: float       # mean orbit IoU (the gate metric) at the Judge resolution
    total: float
    gates_ok: bool   # passes the search gates (fast + self-intersection)
    hard: int = 0    # number of failing hard (non-contact) search gates
    shape: float = 0.0  # the Judge's shape term (M1.8 (b): the start choice uses shape, not palette, D41)


@dataclass
class Result:
    program: dict    # normal form of the chosen program
    iou: float       # gate metric of the chosen program, plain build()
    total: float
    passed: bool     # every hard gate passes (full gates, plain build)
    flagged: bool    # nothing passed: the start program is returned
    start_iou: float
    evals: int
    seconds: float
    stages: list     # (stage name, evaluations, best IoU after it, seconds)
    feasible: float  # share of evaluated candidates passing the search gates
    repaired: bool   # the start failed the search gates and the snap fixed it
    rollbacks: int   # hidden-geometry checkpoints that failed and were rolled back
    final_seconds: float
    repairs: int = 0  # hidden-geometry checkpoints fixed by a repair move (no rollback)
    repair_seconds: float = 0.0  # time inside repair() (counted in the search cap)
    pre_enum_iou: float = 0.0    # IoU of the D28 final choice before stage E
    enum_accepts: list = None    # stage E: [(part, key, old, new)]
    enum_seconds: float = 0.0
    enum_report: dict = None     # stage E report (polished, controls, evals, out_of_time, ...)
    final_checks: int = 0        # uncached full-gate checks in final() (D37)
    final_skipped: int = 0       # final candidates pruned: cheap IoU <= the incumbent's full IoU
    final_out_of_time: bool = False  # the final cap (refine.final_max_seconds) was hit
    search_overrun: float = 0.0  # search seconds past its cap (repair/rollback now stop at it)
    out_of_evals: bool = False   # the eval budget (refine(max_evals=...), M1.6) ended the search


class _Search:
    def __init__(self, program, target, cfg, seed, max_evals=None, p_evals=None, seconds=None):
        self.cfg, self.rc, self.target, self.seed = cfg, cfg["refine"], target, seed
        self.normal, self.params = P.extract(program, cfg, target.diagonal)
        self.low, self.high = P.bounds_of(self.params)
        self.cache = BuildCache(cfg)
        self.budget = program.budget
        self.seconds = self.rc["max_seconds"][program.budget] if seconds is None else seconds
        # M1.6 eval budgets (D38): the count ends the search, the clock is only a backstop
        self.max_evals, self.p_evals, self.out_of_evals = max_evals, p_evals, False
        self.skey = E.structure_key(self.normal)  # full-gate cache key part (stage E swaps it)
        start = P.to_program(self.normal)
        try:
            build(start, cfg, self.cache)
        except KernelError:
            build(start, cfg)  # raises if the start program itself does not build
            self.cache = None  # D30 grid case: only the cached build fails, so do without it
        self.clock = time.perf_counter()
        self.deadline = self.clock + self.seconds  # stage E sets its own
        self.repair_seconds = 0.0
        self.evals, self.archive, self.best, self.stages = 0, [], None, []
        self.full = {}        # x bytes -> full-gate score dict (plain build), or None if it fails
        self.vis_start = None  # part name -> visibility of the start program
        self.move = None      # tag of the move being tried (compass direction, sign)
        self.safe, self.trail, self.banned = None, [], set()
        self.checked_iou, self.rollbacks, self.repaired = 0.0, 0, False
        self.watch, self.repairs, self.chamfer = {}, 0, None  # watched part -> visibility floor
        self.unrepairable = set()  # hidden parts a repair already failed on (not tried again)
        self.last_visible = {}

    # -- evaluation -------------------------------------------------------------------------
    def set_structure(self, normal):
        """Stage E: score candidates on another discrete structure (same params)."""
        self.normal, self.skey = normal, E.structure_key(normal)

    def program(self, x):
        return P.to_program(P.write_back(self.normal, self.params, x, self.cfg))

    def candidate(self, x):
        """Score x (cached build, search gates) with the search fitness. None if it does not build."""
        x = np.clip(np.asarray(x, float), self.low, self.high)
        try:
            prog = self.program(x)
            parts = build(prog, self.cfg, self.cache)
        except (KernelError, IRError):
            return None
        rc = self.rc
        s = score(parts, prog, self.target, self.cfg, gates="search", visibility=True)
        failures = s["failures"]
        hard = {(f.code, f.part) for f in failures if f.code not in SOFT}
        fit = s["raw"] - (1 + rc["fail_step"] * len(hard) if hard else 0.0)
        floating = any(f.code == "floating_part" for f in failures)
        gap = component_gap(parts, self.cfg) if floating else 0.0
        if any(f.code == "not_grounded" for f in failures):
            gap += abs(min(float(p.mesh.verts[:, 2].min()) for p in parts))
        fit -= rc["gap_weight"] * gap / self.target.diagonal
        visible = {p.name: float(v) for p, v in zip(parts, s["visible"])}
        if self.vis_start is None:
            self.vis_start = visible
        fit -= rc["vis_weight"] * sum(max(0.0, min(rc["vis_floor"], self.vis_start.get(n, 0.0)) - v)
                                      for n, v in visible.items())
        fit -= rc["watch"]["weight"] * sum(max(0.0, floor - visible.get(n, 0.0)) / floor
                                           for n, floor in self.watch.items())
        self.last_visible = visible
        return Candidate(x, fit, s["iou_orbit"], s["total"], not failures, len(hard), s["shape"])

    def full_score(self, c):
        """Full-gate score of a candidate on a plain build(), or None if any gate fails (cached).
        The cheap gates run first, so the hidden-geometry renders only run on likely passes."""
        key = (self.skey, c.x.tobytes())
        if key not in self.full:
            out = None
            try:
                prog = self.program(c.x)
                parts = build(prog, self.cfg)
                if not check(parts, prog, self.cfg, hidden=False, intersect=True):
                    s = score(parts, prog, self.target, self.cfg, gates="full")
                    out = None if s["failures"] else s
            except (KernelError, IRError):
                pass
            self.full[key] = out
        return self.full[key]

    def add(self, c):
        self.archive.append(c)
        if self.best is None or c.fitness > self.best.fitness:
            self.best = c
            self.trail.append((c, self.move))

    def _in_time(self):
        """Raise _OutOfTime past the deadline (D37: repair and rollback stop at the search cap;
        final() reads only archive and safe, so the state stays valid)."""
        if time.perf_counter() > self.deadline:
            raise _OutOfTime

    def objective(self, x):
        if time.perf_counter() > self.deadline:
            raise _OutOfTime
        if self.max_evals is not None and self.evals >= self.max_evals:
            self.out_of_evals = True
            raise _OutOfTime
        self.evals += 1
        c = self.candidate(x)
        if c is None:
            return self.rc["build_error_fitness"]
        self.add(c)
        return -c.fitness

    # -- hidden-geometry checkpoints ------------------------------------------------------------
    def checkpoint(self):
        """The best must pass the full gates. Else repair a hidden part in place; else restore the
        last passing point on the trail of accepted moves since `safe` (binary search), ban the
        move that broke it and watch the hidden part(s)."""
        self.checked_iou = self.best.iou
        if self.best is self.safe:
            return
        if self.full_score(self.best):
            self._passed(self.best)
            return
        self._in_time()  # the hidden check below, repair and rollback all cost full-gate time
        prog = self.program(self.best.x)
        hidden = [f.part for f in check(build(prog, self.cfg), prog, self.cfg)
                  if f.code == "hidden_part" and f.part]
        fresh = [h for h in hidden if h not in self.unrepairable]
        began = time.perf_counter()
        try:
            fixed = self.repair(self.best, fresh) if fresh else None
        finally:
            self.repair_seconds += time.perf_counter() - began
        if fresh and fixed is None:
            self.unrepairable.update(fresh)  # watched from now on; repair costs seconds per try
        if fixed is not None:
            self.repairs += 1
            self._passed(fixed)
            self.archive.append(fixed)
            return
        self._rollback()
        if hidden and self.safe is not None:
            self.candidate(self.safe.x)  # visibility at the restored point
            for name in hidden:
                seen = self.last_visible.get(name, 0.0)
                if seen > 0:
                    self.watch[name] = max(self.watch.get(name, 0.0), self.rc["watch"]["frac"] * seen)
            again = self.candidate(self.safe.x)  # its fitness under the new watch terms
            self.best = self.safe = again

    def _passed(self, c):
        self.best, self.safe, self.trail, self.banned = c, c, [], set()
        self.checked_iou = c.iou

    def repair(self, c, hidden):
        """Small pose moves of the hidden part(s) and of every part whose box overlaps one; the
        moves are ranked by the cheap search fitness and full-checked in that order. The first
        that passes the full gates, else None."""
        rc = self.rc["repair"]
        parts = build(self.program(c.x), self.cfg, self.cache)
        box = {p.name: (p.mesh.verts.min(axis=0), p.mesh.verts.max(axis=0)) for p in parts}
        tol = self.cfg["weld_distance_m"]
        names = {h.partition(".")[0] for h in hidden}
        for h in hidden:
            if h not in box:
                continue
            low, high = box[h]
            for name, (lo, hi) in box.items():
                if name != h and (lo <= high + tol).all() and (hi >= low - tol).all():
                    names.add(name.partition(".")[0])
        tries = []
        for i, p in enumerate(self.params):
            if p.part not in names or p.role != "pose":
                continue
            for step in rc["steps"]:
                for sign in (1, -1):
                    y = c.x.copy()
                    y[i] = np.clip(y[i] + sign * step, self.low[i], self.high[i])
                    if y[i] == c.x[i]:
                        continue
                    self._in_time()
                    self.evals += 1
                    k = self.candidate(y)
                    if k is not None and k.gates_ok:
                        tries.append(k)
        for k in sorted(tries, key=lambda k: -k.fitness)[:rc["max_full"]]:
            self._in_time()
            if self.full_score(k):
                return k
        return None

    def _rollback(self):
        self.rollbacks += 1
        low, high = -1, len(self.trail) - 1  # trail[low] passes (-1 = safe); trail[high] fails
        while high - low > 1:
            mid = (low + high) // 2
            self._in_time()
            if self.full_score(self.trail[mid][0]):
                low = mid
            else:
                high = mid
        restored = self.trail[low][0] if low >= 0 else self.safe
        if restored is None:  # nothing has passed yet: nothing to roll back to
            return
        if self.trail[high][1] is not None:
            self.banned.add(self.trail[high][1])
        self.best, self.safe, self.trail = restored, restored, []
        self.checked_iou = restored.iou

    # -- stages -----------------------------------------------------------------------------
    def stage_a(self):
        """Joint CMA-ES over every pose parameter."""
        idx = np.array([i for i, p in enumerate(self.params) if p.role == "pose"])
        if not len(idx):
            return
        rc, base = self.rc, self.best.x.copy()
        es = CMAES(base[idx], rc["sigma0"], self.seed * 1009 + 1, bounds=(self.low[idx], self.high[idx]),
                   tolx=rc["tolx"], tolfun=rc["tolfun"], max_evals=rc["pose_evals"])
        while not es.stop():
            zs = es.ask()
            values = []
            for z in zs:
                full = base.copy()
                full[idx] = z
                values.append(self.objective(full))
            es.tell(zs, values)

    def directions(self):
        """Unit vectors of every parameter, plus per parented part and axis: move the part by one
        of its translate units in world space and its children back by the same vector."""
        n = len(self.params)
        out = [np.eye(n)[i] for i in range(n)]
        parts = build(self.program(self.best.x), self.cfg, self.cache)
        names = {p.name for p in parts}
        children = {}
        for part in self.normal["parts"]:
            if part.get("parent"):
                children.setdefault(part["parent"], []).append(part["name"])
        for name, kids in sorted(children.items()):
            units = {p.comp: p.unit for p in self.params
                     if p.part == name and p.role == "pose" and p.key == "translate"}
            if name not in names or not units:
                continue
            for c, unit in sorted(units.items()):
                world = np.zeros(3)
                world[c] = unit
                d = self._delta(parts, name, world)
                if d is None:
                    continue
                for kid in kids:
                    back = self._delta(parts, kid, -world)
                    if back is not None:
                        d = d + back
                if np.abs(d).sum() > 0:
                    out.append(d)
        return out

    def compass(self):
        """Adaptive compass search over directions(); restarted while a pass gains."""
        c = self.rc["compass"]
        dirs = self.directions()
        step = np.full(len(dirs), c["step0"])
        sign = np.ones(len(dirs))
        began = self.evals
        while True:
            gained_from = self.best.fitness
            while (step >= c["step_min"]).any():
                for k, d in enumerate(dirs):
                    if self.p_evals is not None and self.evals - began >= self.p_evals:
                        self.checkpoint()  # M1.6: this compass run's eval budget is spent
                        return
                    if step[k] < c["step_min"]:
                        continue
                    before, ok = self.best.fitness, False
                    for sg in (sign[k], -sign[k]):
                        if (k, sg) in self.banned:
                            continue
                        self.move = (k, sg)
                        self.objective(self.best.x + sg * step[k] * d)
                        self.move = None
                        if self.best.fitness > before + 1e-9:
                            sign[k], ok = sg, True
                            break
                    step[k] = min(c["step_max"], step[k] * 2) if ok else step[k] * 0.5
                    if self.best.iou - self.checked_iou >= self.rc["hidden_check_iou"]:
                        self.checkpoint()
            self.checkpoint()
            if self.best.fitness - gained_from < c["restart_min_gain"]:
                return
            step[:] = c["restart_step"]

    def stage_g(self):
        """Adam on the silhouette chamfer (search.chamfer) over every parameter. d loss / d x by
        forward differences of the cached build's triangles (no render), chained with the exact
        d loss / d triangles. Every `eval_every` steps the point is scored with the search fitness.
        Returns the last scored candidate (or None)."""
        g = self.rc["gradient"]
        if self.chamfer is None:
            self.chamfer = Chamfer(self.target, self.cfg, self.seed)
        n, x = len(self.params), self.best.x.copy()
        m, v = np.zeros(n), np.zeros(n)
        (b1, b2), last = g["betas"], None
        for it in range(g["iters"]):
            if time.perf_counter() > self.deadline:
                raise _OutOfTime
            try:
                tri = self._triangles(x)
            except (KernelError, IRError):
                break
            _, d_tri = self.chamfer.value_and_grad(tri)
            grad = np.zeros(n)
            for i in range(n):
                y = x.copy()
                y[i] = min(y[i] + g["fd_step"], self.high[i])
                if y[i] == x[i]:
                    y[i] = max(x[i] - g["fd_step"], self.low[i])
                if y[i] == x[i]:
                    continue
                try:
                    moved = self._triangles(y)
                except (KernelError, IRError):
                    continue
                if moved.shape == tri.shape:
                    grad[i] = float(((moved - tri) * d_tri).sum()) / (y[i] - x[i])
            m = b1 * m + (1 - b1) * grad
            v = b2 * v + (1 - b2) * grad * grad
            mh, vh = m / (1 - b1 ** (it + 1)), v / (1 - b2 ** (it + 1))
            lr = g["lr"] * (g["lr_floor"] + (1 - g["lr_floor"]) * 0.5 * (1 + np.cos(np.pi * it / g["iters"])))
            x = np.clip(x - lr * mh / (np.sqrt(vh) + 1e-8), self.low, self.high)
            if (it + 1) % g["eval_every"] == 0 or it == g["iters"] - 1:
                self.objective(x)
                last = self.archive[-1]
        return last

    def _triangles(self, x):
        from ..render import triangle_soup
        return triangle_soup(build(self.program(x), self.cfg, self.cache))["verts"]

    def gradient_round(self):
        """G from the best, then continue from G's (snapped) end even if it scores lower: the
        compass that follows repairs and improves it, and checkpoints guard the full gates."""
        end = self.stage_g()
        if end is None:
            return
        snapped = self.snap(end)
        if snapped.fitness <= self.best.fitness:
            self.best, self.trail = snapped, [(snapped, None)]
        self.add(snapped)

    def run(self):
        start = self.candidate(np.zeros(len(self.params)))
        if start is None:
            raise KernelError("start_does_not_build")
        self.evals += 1
        self.add(start)
        self.trail = []
        if self.full_score(start):
            self.safe = start
        try:
            if not start.gates_ok:
                snapped = self.snap(start)
                if snapped is not start:
                    self.repaired = snapped.gates_ok
                    self.add(snapped)
            for name, stage in (("A pose", self.stage_a), ("P compass", self.compass)):
                began, evals = time.perf_counter(), self.evals
                stage()
                if name == "A pose":
                    self.checkpoint()
                self.stages.append((name, self.evals - evals, self.best.iou,
                                    time.perf_counter() - began))
            g = self.rc["gradient"]
            for r in range(g["rounds"]):
                before = self.safe.fitness if self.safe is not None else -np.inf
                began, evals = time.perf_counter(), self.evals
                self.gradient_round()
                self.compass()
                self.stages.append((f"G+P {r}", self.evals - evals, self.best.iou,
                                    time.perf_counter() - began))
                if self.safe is None or self.safe.fitness <= before + g["min_gain"]:
                    break
        except _OutOfTime:
            self.stages.append(("out of time", 0, self.best.iou, 0.0))

    # -- snap step ----------------------------------------------------------------------------
    def _delta(self, parts, name, world):
        """x-space change that moves part `name` (an original part) by a world vector through its
        pose translate; None if it has no pose translate."""
        part = next((p for p in parts if p.name == name), None)
        if part is None:
            return None
        outer = np.eye(4)
        if part.parent:
            outer = next(p for p in parts if p.name == part.parent).frame
        local = outer[:3, :3].T @ world
        d = np.zeros(len(self.params))
        for i, p in enumerate(self.params):
            if p.part == name and p.role == "pose" and p.key == "translate":
                d[i] = local[p.comp] / p.unit
        return d if d.any() else None

    def _move(self, x, parts, name, world):
        d = self._delta(parts, name, world)
        return None if d is None else np.clip(x + d, self.low, self.high)

    def snap(self, c):
        """Close contact gaps by the closest-point vector (+ a small overshoot) and ground the
        model. Kept only if the search gates then pass and IoU drops by at most snap_max_iou_drop."""
        if c.gates_ok:
            return c
        x = c.x
        for _ in range(self.rc["snap_rounds"]):
            try:
                prog = self.program(x)
                parts = build(prog, self.cfg, self.cache)
            except (KernelError, IRError):
                return c
            codes = check(parts, prog, self.cfg, hidden=False, intersect=True)
            floating = {f.part for f in codes if f.code == "floating_part"}
            grounded = not any(f.code == "not_grounded" for f in codes)
            if not floating and grounded:
                break
            step = self._contact(x, parts, floating) if floating else self._ground(x, parts)
            if step is None:
                return c
            x = step
        new = self.candidate(x)
        if new and new.gates_ok and new.iou >= c.iou - self.rc["snap_max_iou_drop"]:
            return new
        return c

    def _contact(self, x, parts, floating):
        """Move the floating part nearest to the main group onto it (or, if that part has no
        pose, move the part it should touch the other way)."""
        found = gaps(parts, floating)
        name = min(found, key=lambda n: found[n][0])
        _, v, anchor = found[name]
        if v is None:
            return None
        length = float(np.linalg.norm(v))
        if length > 0:
            v = v + v / length * self.rc["snap_overshoot_m"]
        for who, vector in ((name, v), (anchor, -v)):
            moved = self._move(x, parts, *_original(who, vector))
            if moved is not None:
                return moved
        return None

    def _ground(self, x, parts):
        """Shift the part holding the lowest vertex so that vertex lands on z = 0."""
        lowest = min(parts, key=lambda p: p.mesh.verts[:, 2].min())
        world = np.array([0.0, 0.0, -float(lowest.mesh.verts[:, 2].min())])
        return self._move(x, parts, *_original(lowest.name, world))

    # -- final rule ---------------------------------------------------------------------------
    def final(self):
        """D28 final rule, budgeted (D37). The last full-passing point `safe` (its full score is
        cached by the checkpoint, so free) is the incumbent. If it has IoU >= T, only candidates
        whose cheap IoU beats its full IoU are checked, in falling IoU order; the first that
        passes with a higher full IoU >= T wins. Otherwise the D28 order: elites by IoU (>= T),
        then by fitness, then the start; the first passing with IoU >= T wins, else the highest
        total. Snaps and FULL gates on a plain build(). Past refine.final_max_seconds no new
        candidate is checked: the best checked one is returned (budgeted D28). The start program
        is returned, flagged, only when nothing checked passes."""
        n, T = self.rc["elites"], self.target.threshold
        deadline = time.perf_counter() + self.rc["final_max_seconds"][self.budget]
        self.final_checks, self.final_skipped, self.final_out_of_time = 0, 0, False
        by_iou = sorted((c for c in self.archive if c.iou >= T), key=lambda c: -c.iou)[:n]
        by_fit = sorted(self.archive, key=lambda c: -c.fitness)[:n]
        seen, union = set(), []
        for c in by_iou + by_fit:
            if c.x.tobytes() not in seen:
                seen.add(c.x.tobytes())
                union.append(c)
        passed = []  # (x, full score) of every checked candidate that passes

        def full(c):
            if (self.skey, c.x.tobytes()) not in self.full:
                self.final_checks += 1
            s = self.full_score(c)
            if s is not None:
                passed.append((c.x, s))
            return s

        if self.safe is not None:
            assert (self.skey, self.safe.x.tobytes()) in self.full, "safe is full-checked when set"
            full(self.safe)
        inc = max((p for p in passed if p[1]["iou_orbit"] >= T), key=lambda p: p[1]["iou_orbit"],
                  default=None)
        if inc is not None:  # prune mode: only a higher IoU can replace the incumbent
            for c in sorted(union, key=lambda c: -c.iou):
                if c.iou <= inc[1]["iou_orbit"]:
                    self.final_skipped += 1
                    continue
                if time.perf_counter() > deadline:
                    self.final_out_of_time = True
                    break
                c = self.snap(c)
                s = full(c)
                if s is not None and T <= s["iou_orbit"] and s["iou_orbit"] > inc[1]["iou_orbit"]:
                    return c.x, s, False
            return inc[0], inc[1], False
        start = self.archive[0]
        if start.x.tobytes() not in seen:
            union.append(start)
        for c in union:
            if time.perf_counter() > deadline:
                self.final_out_of_time = True
                break
            c = self.snap(c)
            s = full(c)
            if s is not None and s["iou_orbit"] >= T:
                return c.x, s, False
        if passed:  # none reached T (or the cap hit): the highest IoU >= T, else the highest total
            above = [p for p in passed if p[1]["iou_orbit"] >= T]
            if above:
                return max(above, key=lambda p: p[1]["iou_orbit"]) + (False,)
            return max(passed, key=lambda p: p[1]["total"]) + (False,)
        x = start.x
        prog = self.program(x)
        return x, score(build(prog, self.cfg), prog, self.target, self.cfg, gates="full"), True

def _original(name, world):
    """(original part name, world vector for it): a mirror copy moves as its original reflected."""
    original, _, copies = name.partition(".")
    world = np.array(world, float)
    for a in copies.replace("mirror_", "").split("."):
        if a:
            world["xy".index(a)] *= -1
    return original, world


def refine(program, target, cfg, seed=0, max_evals=None, p_evals=None, seconds=None, enum=True):
    """Tune program's free numbers toward `target` (a judge.soft.Target). -> Result.
    M1.6 (D38): `max_evals` caps the search's objective evals, `p_evals` each compass run's, and
    `seconds` replaces the tier clock cap (a backstop); all None = the M1.5 behaviour. enum=False
    skips stage E (the M1.6 builder runs it once, at the end)."""
    search = _Search(program, target, cfg, seed, max_evals, p_evals, seconds)
    search.run()
    began = time.perf_counter()
    overrun = max(0.0, began - search.deadline)
    x, s, flagged = search.final()
    final_seconds = time.perf_counter() - began
    feasible = float(np.mean([c.gates_ok for c in search.archive]))
    pre_iou, report = s["iou_orbit"], {"accepts": [], "seconds": 0.0}
    if not flagged and enum:
        x, s, report = E.enumerate_fields(search, x, s)
    return Result(P.write_back(search.normal, search.params, x, cfg), s["iou_orbit"], s["total"],
                  not s["failures"], flagged, search.archive[0].iou, search.evals,
                  time.perf_counter() - search.clock, search.stages, feasible, search.repaired,
                  search.rollbacks, final_seconds, search.repairs, search.repair_seconds,
                  pre_iou, report["accepts"], report["seconds"], report, search.final_checks,
                  search.final_skipped, search.final_out_of_time, overrun, search.out_of_evals)
