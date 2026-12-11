"""M1.5 continuous refinement (search/refine.py, search/contact.py) and its pass bench (D31)."""
import copy
import os
import time

import numpy as np

from helpers import CFG, part, prim, program, xform
from polyzero import ir
from polyzero.bench.refine_examples import PASS_IOU, ROOT, noisy_start, run
from polyzero.judge.checks import check
from polyzero.judge.soft import Target, score
from polyzero.kernel import build
from polyzero.search.refine import SOFT, _Search, refine


def small(cfg=CFG):
    """Tiny budgets for the unit tests (the pass test uses the real ones)."""
    out = copy.deepcopy(cfg)
    out["refine"]["pose_evals"] = 40
    out["refine"]["compass"] = dict(out["refine"]["compass"], step_min=0.5)
    out["refine"]["gradient"] = dict(out["refine"]["gradient"], rounds=1, iters=10)
    return out


def stack(top_z=1.0):
    return program(part("base", [prim(), xform(translate=(0.3, 0, 0))]),
                   part("top", [prim(size=(0.5, 0.5, 0.5)), xform(translate=(0, 0, top_z))],
                        parent="base"), budget="tiny")


def target_of(prog, cfg=CFG):
    return Target(build(prog, cfg), prog, cfg)


def test_examples_reach_the_pass_iou_with_full_gates():
    # the real method and budgets; sword ~50 s; crate too (~100 s) with POLYZERO_FULL_TESTS=1
    names = ("sword", "crate") if os.environ.get("POLYZERO_FULL_TESTS") else ("sword",)
    for name in names:
        began = time.perf_counter()
        result, start_iou, _, ok = run(name, 0, CFG)
        assert ok, f"{name}: {start_iou:.3f} -> {result.iou:.3f}, passed={result.passed}"
        assert result.iou >= PASS_IOU and not result.flagged
        assert time.perf_counter() - began <= 150


def test_bench_start_passes_every_gate_but_contact():
    for name in ("sword", "street_lamp"):
        prog = ir.load(ROOT / "examples" / f"{name}.yaml")
        target = target_of(prog)
        start, _, _ = noisy_start(prog, target, CFG, np.random.default_rng(0))
        assert not {f.code for f in check(build(start, CFG), start, CFG)} - SOFT


def test_same_seed_gives_the_same_program():
    target = target_of(stack())
    a = refine(stack(top_z=1.3), target, small(), seed=3)
    b = refine(stack(top_z=1.3), target, small(), seed=3)
    assert a.program == b.program and a.iou == b.iou


def test_result_is_never_worse_than_a_passing_start():
    prog = stack()
    result = refine(prog, target_of(prog), small(), seed=0)  # the start IS the target
    assert result.passed and not result.flagged
    assert result.iou >= result.start_iou - 1e-9 and result.iou > 0.99


def test_gap_penalty_is_a_slope_proportional_to_the_gap():
    target = target_of(stack())
    search = _Search(stack(), target, CFG, seed=0)
    search.candidate(np.zeros(len(search.params)))  # start visibility comes from the start
    out = []
    for gap in (0.02, 0.05):
        lifted = stack(top_z=1.0 + gap)
        s = _Search(lifted, target, CFG, seed=0)
        s.vis_start = search.vis_start
        c = s.candidate(np.zeros(len(s.params)))
        raw = score(build(lifted, CFG), lifted, target, CFG, gates="none")["raw"]
        expected = raw - CFG["refine"]["gap_weight"] * gap / target.diagonal
        assert abs(c.fitness - expected) < 1e-6, (gap, c.fitness, expected)
        out.append(c.fitness)
    assert out[1] < out[0]


def test_gap_counts_a_split_once_whichever_piece_is_main():
    # base alone vs. a lifted two-part piece: the lifted piece is "main" for the floating gate
    # (more parts), yet the gap is the one distance between the pieces, charged once
    from polyzero.search.contact import component_gap

    def split(gap):
        return program(part("base", [prim()]),
                       part("top", [prim(size=(0.5, 0.5, 0.5)), xform(translate=(0, 0, 1.0 + gap))]),
                       part("cap", [prim(size=(0.3, 0.3, 0.3)), xform(translate=(0, 0, 1.5 + gap))]),
                       budget="tiny")
    for gap in (0.02, 0.07):
        parts = build(split(gap), CFG)
        floating = {f.part for f in check(parts, split(gap), CFG) if f.code == "floating_part"}
        assert floating == {"base"}
        assert abs(component_gap(parts, CFG) - gap) < 1e-9
    assert component_gap(build(split(0.0), CFG), CFG) == 0.0


def test_snap_closes_a_small_contact_gap():
    target = target_of(stack())
    search = _Search(stack(top_z=1.02), target, CFG, seed=0)  # top floats 2 cm above the base
    start = search.candidate(np.zeros(len(search.params)))
    assert not start.gates_ok
    snapped = search.snap(start)
    assert snapped.gates_ok and snapped.iou >= start.iou - CFG["refine"]["snap_max_iou_drop"]


def ring_on_pole(lift):
    return program(part("base", [prim(size=(1, 1, 0.2))]),
                   part("pole", [prim(type="cyl", size=(0.1, 0.1, 1.0)), xform(translate=(0, 0, 0.2))]),
                   part("ring", [prim(type="torus", size=(0.6, 0.6, 0.1)),
                                 xform(translate=(0, 0, 0.2 + lift))]), budget="tiny")


def test_snap_uses_closest_points_when_boxes_overlap():
    # the ring's box contains the pole's, but the nearest surface is the base, 2 cm below
    search = _Search(ring_on_pole(0.02), target_of(ring_on_pole(0.0)), CFG, seed=0)
    start = search.candidate(np.zeros(len(search.params)))
    assert not start.gates_ok
    assert search.snap(start).gates_ok


def test_snap_moves_the_anchor_when_the_floating_part_has_no_pose():
    def layout(gap):
        return program(part("a", [prim()]),  # no xform: cannot move
                       part("c", [prim(), xform(translate=(1.0 + gap, 0, 0))]),
                       part("b", [prim(), xform(translate=(1.0 + gap, 0, 1))]), budget="tiny")
    search = _Search(layout(0.02), target_of(layout(0.0)), CFG, seed=0)
    start = search.candidate(np.zeros(len(search.params)))
    assert not start.gates_ok  # a is floating: {b, c} is the larger group
    assert search.snap(start).gates_ok


def test_part_alone_directions_keep_the_children_in_place():
    prog = ir.load(ROOT / "examples" / "street_lamp.yaml")
    search = _Search(prog, target_of(prog), CFG, seed=0)
    search.best = search.candidate(np.zeros(len(search.params)))
    dirs = search.directions()
    extra = dirs[len(search.params):]
    assert extra, "street lamp has parented parts"
    before = {p.name: p.mesh.verts for p in build(search.program(search.best.x), CFG)}
    for d in extra:
        after = {p.name: p.mesh.verts for p in build(search.program(search.best.x + d), CFG)}
        moved = {n.partition(".")[0] for n in before
                 if np.abs(after[n] - before[n]).max() > 1e-9}
        assert len(moved) == 1, moved  # one part moved; its children stayed (to 1e-9 after rounding)


def hooped(hoop=0.84):
    return program(part("body", [prim(type="cyl", segments=12, size=(0.8, 0.8, 1.0))]),
                   part("hoop", [prim(type="cyl", segments=12, size=(hoop, hoop, 0.1)),
                                 xform(translate=(0, 0, 0.45))]), budget="tiny")


def shrunk_hoop_search(cfg):
    """A search whose accepted moves end with the hoop shrunk inside the body (hidden)."""
    search = _Search(hooped(), target_of(hooped()), cfg, seed=0)
    size = [i for i, p in enumerate(search.params) if p.part == "hoop" and p.key == "size" and p.comp < 2]
    x = np.zeros(len(search.params))
    passing = search.candidate(x)
    assert search.full_score(passing)
    search.add(passing)
    search.safe, search.trail = passing, []
    for k, shrink in enumerate((0.0, -1.5)):  # ln 1.25 units: x0.72 puts the hoop inside the body
        y = x.copy()
        y[size] = shrink
        c = search.candidate(y)
        c.fitness = passing.fitness + 0.01 * (k + 1)  # pretend each move looked better
        search.move = ("dir", k)
        search.add(c)
        search.move = None
    assert search.full_score(search.best) is None  # the shrunk hoop fails the hidden gate
    return search


def test_checkpoint_repairs_a_hidden_part_in_place():
    search = shrunk_hoop_search(CFG)
    search.checkpoint()
    assert search.repairs == 1 and search.rollbacks == 0
    assert search.full_score(search.best) and search.safe is search.best


def test_checkpoint_rolls_back_and_watches_when_repair_fails():
    cfg = copy.deepcopy(CFG)
    cfg["refine"]["repair"] = dict(cfg["refine"]["repair"], max_full=0)  # no repair
    search = shrunk_hoop_search(cfg)
    search.checkpoint()
    assert search.full_score(search.best) and search.rollbacks == 1
    assert ("dir", 1) in search.banned
    assert set(search.watch) == {"hoop"} and search.watch["hoop"] > 0
    y = np.zeros(len(search.params))
    y[[i for i, p in enumerate(search.params) if p.part == "hoop" and p.key == "size" and p.comp < 2]] = -1.5
    unwatched = search.watch.pop("hoop")
    before = search.candidate(y).fitness
    search.watch["hoop"] = unwatched
    assert search.candidate(y).fitness < before - 0.1  # the watch now charges hiding the hoop


def test_chamfer_is_near_zero_at_the_target_and_has_a_gradient():
    from polyzero.render import triangle_soup
    from polyzero.search.chamfer import Chamfer
    prog = ir.load(ROOT / "examples" / "street_lamp.yaml")
    target = target_of(prog)
    chamfer = Chamfer(target, CFG)
    tri = triangle_soup(build(prog, CFG))["verts"]
    at_target, _ = chamfer.value_and_grad(tri)
    lifted, grad = chamfer.value_and_grad(tri + np.array([0.0, 0.0, 0.05 * target.diagonal]))
    assert at_target < 0.3 and lifted > at_target + 0.5
    assert grad[..., 2].sum() > 0  # moving down lowers the loss


# -- D37: the budgeted D28 final rule and the search deadline --------------------------------
import pytest  # noqa: E402

from polyzero.search.refine import Candidate, _OutOfTime  # noqa: E402


def stub_search(table, cfg=CFG, safe=None, archive=()):
    """A _Search on `stack()` whose full_score is a table x-tag -> (iou, total) or None (fails).
    Returns (search, calls): calls lists the tags full-checked (cached or not)."""
    s = _Search(stack(), target_of(stack(), cfg), cfg, 0)
    calls = []

    def full_score(c):
        tag = float(c.x[0])
        calls.append(tag)
        row = table.get(tag)
        out = None if row is None else {"iou_orbit": row[0], "total": row[1], "failures": []}
        s.full[(s.skey, c.x.tobytes())] = out
        return out
    s.full_score = full_score
    s.snap = lambda c: c
    s.archive = list(archive)
    if safe is not None:
        s.safe = safe
        s.full[(s.skey, safe.x.tobytes())] = None  # mark cached (the checkpoint did it)
    return s, calls


def cand(s_len, tag, iou, fitness, total=0.5):
    x = np.zeros(s_len)
    x[0] = tag
    return Candidate(x, fitness, iou, total, True)


def test_final_keeps_a_higher_iou_safe_over_a_passing_fitness_elite():
    cfg = copy.deepcopy(CFG)
    cfg["refine"]["elites"] = 1
    n = len(_Search(stack(), target_of(stack()), cfg, 0).params)
    start, top, fit, safe = (cand(n, 0.0, 0.5, 0.1), cand(n, 0.1, 0.98, 0.2),
                             cand(n, 0.2, 0.96, 0.9), cand(n, 0.3, 0.97, 0.5))
    table = {0.1: None, 0.2: (0.96, 0.8), 0.3: (0.97, 0.7)}  # top fails, fit and safe pass
    s, calls = stub_search(table, cfg, safe, [start, top, fit, safe])
    x, score_, flagged = s.final()
    assert float(x[0]) == 0.3 and not flagged  # old order returned the 0.96 fitness elite
    assert 0.2 not in calls  # cheap IoU 0.96 <= incumbent 0.97: never full-checked
    assert s.final_checks == 1 and s.final_skipped >= 1  # only `top` was checked uncached


def test_final_cap_zero_returns_safe_without_checks_else_the_flagged_start():
    cfg = copy.deepcopy(CFG)
    cfg["refine"]["final_max_seconds"] = {k: 0 for k in cfg["refine"]["final_max_seconds"]}
    n = len(_Search(stack(), target_of(stack()), cfg, 0).params)
    start, top, safe = cand(n, 0.0, 0.5, 0.1), cand(n, 0.1, 0.99, 0.9), cand(n, 0.3, 0.97, 0.5)
    s, _ = stub_search({0.1: (0.99, 0.9), 0.3: (0.97, 0.7)}, cfg, safe, [start, top, safe])
    x, _, flagged = s.final()
    assert float(x[0]) == 0.3 and not flagged and s.final_checks == 0 and s.final_out_of_time
    s, calls = stub_search({0.1: (0.99, 0.9)}, cfg, None, [start, top])
    x, _, flagged = s.final()
    assert flagged and float(x[0]) == 0.0 and calls == []


def test_final_without_a_pass_at_T_picks_the_highest_total():
    n = len(_Search(stack(), target_of(stack()), CFG, 0).params)
    T = target_of(stack()).threshold
    start, a, b = cand(n, 0.0, 0.5, 0.1), cand(n, 0.1, T - 0.05, 0.9), cand(n, 0.2, T - 0.15, 0.8)
    s, _ = stub_search({0.1: (T - 0.05, 0.6), 0.2: (T - 0.15, 0.7)}, CFG, None, [start, a, b])
    x, score_, flagged = s.final()
    assert float(x[0]) == 0.2 and score_["total"] == 0.7 and not flagged


def test_checkpoint_past_the_deadline_runs_no_repair_or_rollback():
    n = len(_Search(stack(), target_of(stack()), CFG, 0).params)
    safe, bad = cand(n, 0.3, 0.97, 0.5), cand(n, 0.4, 0.98, 0.9)
    s, calls = stub_search({0.3: (0.97, 0.7)}, CFG, safe, [safe, bad])
    s.best, s.trail = bad, [(bad, None)]
    s.deadline = time.perf_counter() - 1.0
    with pytest.raises(_OutOfTime):
        s.checkpoint()
    assert calls == [0.4] and s.safe is safe and s.repairs == 0 and s.rollbacks == 0


def test_an_eval_budget_ends_the_search_not_the_clock():
    """M1.6 (D38): with max_evals the search stops at the count (huge clock); p_evals caps each
    compass run. Same seed + same budget -> same program."""
    from polyzero.search.refine import refine as run_refine
    prog = ir.load(ROOT / "examples" / "crate.yaml")
    target = Target(build(prog, CFG), prog, CFG)
    start = noisy_start(prog, target, CFG, np.random.default_rng(3))[0]
    a = run_refine(start, target, CFG, seed=0, max_evals=150, p_evals=40, seconds=1.0e6)
    b = run_refine(start, target, CFG, seed=0, max_evals=150, p_evals=40, seconds=1.0e6)
    assert a.out_of_evals and a.evals <= 150 + CFG["refine"]["repair"]["max_full"] * 8
    assert a.program == b.program
