"""M1.3 hidden-geometry gate (D27): honest stacking passes, buried junk fails."""
import numpy as np
import pytest

from helpers import CFG, part, prim, program, xform
from polyzero.bench.m1_targets import load_targets
from polyzero.judge.checks import check
from polyzero.judge.hidden import hidden_failures, measure
from polyzero.kernel import build


def solid(size, at, name):
    ops = [prim("box", size)] + ([xform(translate=at)] if any(at) else [])
    return part(name, ops)


def parts_of(*ps):
    return build(program(*ps), CFG)


def codes(parts):
    return {f.code for f in hidden_failures(parts, CFG)}


def test_all_45_targets_pass_with_margin():
    worst = [0.0, 0.0, 0.0]
    for name, prog, parts, _ in load_targets(CFG):
        assert hidden_failures(parts, CFG) == [], name
        m = measure(parts, CFG)
        worst = [max(w, m[k]) for w, k in zip(worst, ("area", "shell", "overlap"))]
    assert worst[0] < CFG["hidden"]["max_area_fraction"] * 0.7
    assert worst[1] < CFG["hidden"]["max_shell_fraction"] * 0.7
    assert worst[2] == 0


def test_twenty_small_boxes_sunk_in_a_big_one_fail():
    rng = np.random.default_rng(0)
    minis = [solid((0.1, 0.1, rng.uniform(0.1, 0.9)), (rng.uniform(0.1, 0.9), rng.uniform(0.1, 0.9), 0), f"m{i}")
             for i in range(20)]
    parts = parts_of(solid((1, 1, 1), (0.5, 0.5, 0), "big"), *minis)
    assert "hidden_area" in codes(parts)


def test_a_part_fully_inside_another_fails():
    parts = parts_of(solid((1, 1, 1), (0, 0, 0), "shell"), solid((0.4, 0.4, 0.6), (0, 0, 0.1), "junk"))
    assert "hidden_part" in codes(parts)


def test_tiny_box_inside_fails_but_the_same_box_on_top_passes():
    base = solid((1, 1, 1), (0, 0, 0), "base")
    assert "hidden_part" in codes(parts_of(base, solid((0.1, 0.1, 0.2), (0.0, 0.0, 0.3), "inside")))
    assert codes(parts_of(base, solid((0.1, 0.1, 0.2), (0.0, 0.0, 1.0), "on_top"))) == set()


def test_honest_stacking_passes():
    parts = parts_of(solid((1, 1, 0.3), (0, 0, 0), "a"), solid((0.6, 0.6, 0.3), (0, 0, 0.3), "b"),
                     solid((0.3, 0.3, 0.3), (0, 0, 0.6), "c"))
    assert hidden_failures(parts, CFG) == []


def test_same_part_overlap_fails():
    one = part("two", [prim("box", (1, 1, 1)), {"array": {"mode": "linear", "count": 2, "offset": [0.5, 0, 0]}}])
    try:
        parts = parts_of(one)
    except Exception:
        pytest.skip("kernel already refuses this overlap")
    assert "self_intersection" in codes(parts)


def test_check_runs_the_gate_unless_told_not_to():
    parts = parts_of(solid((1, 1, 1), (0, 0, 0), "shell"), solid((0.4, 0.4, 0.6), (0, 0, 0.1), "junk"))
    prog = program(solid((1, 1, 1), (0, 0, 0), "shell"), solid((0.4, 0.4, 0.6), (0, 0, 0.1), "junk"))
    assert any(f.code == "hidden_part" for f in check(parts, prog, CFG))
    assert not any(f.code.startswith("hidden") for f in check(parts, prog, CFG, hidden=False))
