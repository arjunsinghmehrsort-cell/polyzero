"""M1.5 discrete enumeration, stage E (search/discrete.py, D36)."""
import copy

from helpers import CFG
from polyzero import ir
from polyzero.bench.refine_examples import ROOT
from polyzero.judge.soft import Target
from polyzero.kernel import build
from polyzero.search import discrete as E


def well():
    return ir.load(ROOT / "examples" / "well.yaml")


def normal_of(prog):
    return ir.canonical(prog, CFG)


def changed(prog, part, kind, key, value):
    """prog with one discrete field set to value (normal form -> program)."""
    normal = normal_of(prog)
    field = next(f for f in E.fields(normal) if f[0] == part and f[2] == kind and f[3] == key)
    return ir.from_dict(E.with_value(normal, field, value)), field


def test_fields_are_prim_segments_and_array_counts_only():
    fs = E.fields(normal_of(well()))
    assert ("stones", 3, "array", "count") in fs
    assert ("wall", 0, "prim", "segments") in fs
    names = {f[0] for f in fs}
    assert not names & {"post", "beam", "roof", "crank_arm", "rope"}  # boxes / wedge: no field
    assert all(f[2] in ("prim", "array") for f in fs)  # a bevel's `segments` is never a field


def test_count_neighbours_stay_inside_the_limits():
    low, high = CFG["limits"]["array_count"]
    field = ("p", 0, "array", "count")
    assert E.neighbours(field, 12, CFG) == [11, 13, 10, 14]
    assert E.neighbours(field, low, CFG) == [low + 1, low + 2]
    assert E.neighbours(field, high, CFG) == [high - 1, high - 2]


def test_segment_neighbours_are_the_nearest_allowed_values():
    field = ("p", 0, "prim", "segments")
    assert E.neighbours(field, 7, CFG) == [6, 8]
    assert E.neighbours(field, 12, CFG) == [10, 16]
    assert E.neighbours(field, 3, CFG) == [4]


def stage_e(prog, cfg=CFG, seed=0):
    target = Target(build(well(), cfg), well(), cfg)
    return E.enumerate_program(prog, target, cfg, seed)


def within_budget(report, cfg=CFG):
    """The eval counts, not the clock, must end stage E (a pass by luck of timing fails here)."""
    ec = cfg["refine"]["enum"]
    assert report["out_of_time"] is False, report
    assert report["polished"] <= ec["max_polish"] * ec["passes"], report


def test_polish_order_is_best_gain_first_with_deterministic_ties():
    a, b = ("wall", 0, "prim", "segments"), ("stones", 3, "array", "count")
    rows = [(-0.01, a, 16), (0.02, b, 11), (0.02, a, 8), (0.02, b, 9), (-0.0, a, 12)]
    order = [(r[1][0], r[2]) for r in E._rank(rows)]
    assert order == [("stones", 9), ("stones", 11), ("wall", 8), ("wall", 12), ("wall", 16)]
    assert E._rank(list(reversed(rows))) == E._rank(rows)


def test_the_exact_target_comes_back_unchanged():
    normal, s, report = stage_e(well())
    assert report["accepts"] == [], report
    assert normal == normal_of(well())
    within_budget(report)


def test_well_stone_count_returns_to_12():
    prog, field = changed(well(), "stones", "array", "count", 10)
    normal, s, report = stage_e(prog)
    assert E.value_of(normal, field) == 12, report
    within_budget(report)


def test_well_wall_segments_return_to_12():
    prog, field = changed(well(), "wall", "prim", "segments", 10)
    normal, s, report = stage_e(prog)
    assert E.value_of(normal, field) == 12, report
    within_budget(report)


def test_well_drum_segments_small_gain_returns_to_8():
    """A barely visible move (fitness gain ~3e-4, IoU +0.0009) must still be recovered."""
    prog, field = changed(well(), "drum", "prim", "segments", 10)
    normal, s, report = stage_e(prog, seed=1)
    assert E.value_of(normal, field) == 8, report
    within_budget(report)


def test_same_seed_gives_the_same_program():
    prog, _ = changed(well(), "stones", "array", "count", 10)
    cfg = copy.deepcopy(CFG)
    cfg["refine"]["enum"] = dict(cfg["refine"]["enum"], evals=20)
    a, _, _ = stage_e(prog, cfg, seed=2)
    b, _, _ = stage_e(prog, cfg, seed=2)
    assert a == b
