"""M1.6 compaction pass (search/compact.py): arrays and mirrors from decomposed pieces."""
import math

import numpy as np

from helpers import CFG, part, prim, program, xform
from polyzero import ir
from polyzero.judge.blind import BlindTarget, renders
from polyzero.judge.soft import Target, score
from polyzero.kernel import build
from polyzero.search import carve as C
from polyzero.search.compact import compact
from polyzero.search.decompose import part_ops, pieces


def run(*parts):
    prog = program(*parts, budget="small")
    built = build(prog, CFG)
    target = Target(built, prog, CFG)
    blind = BlindTarget(target, prog.budget, renders(built, prog, target, CFG, CFG["carve"]["res"]))
    grid = C.Grid(blind.centre, blind.half, CFG["carve"]["grid"])
    fits = [f for _, f in pieces(C.target_hull(blind, grid, CFG), grid, CFG, 24)]
    return fits, compact(fits, grid, blind, CFG), blind, target


def iou_of(parts, target):
    prog = ir.from_dict({"object": "t", "polyir_version": 1, "palette": ["#FFFFFF"], "budget": "small",
                         "parts": [dict(p, name=f"q{i}") for i, p in enumerate(parts)]})
    return score(build(prog, CFG), prog, target, CFG, gates="none")["iou_orbit"]


def merged(fits, merges, blind):
    used = {i for m in merges for i in m["members"]}
    return [m["part"] for m in merges] + [{"color": 0, "ops": part_ops(f, blind, CFG)}
                                         for i, f in enumerate(fits) if i not in used]


def check(fits, merges, blind, target):
    plain = [{"color": 0, "ops": part_ops(f, blind, CFG)} for f in fits]
    before, after = iou_of(plain, target), iou_of(merged(fits, merges, blind), target)
    assert after >= before - 0.02, (before, after)


def test_four_legs_on_a_rectangle_become_two_mirror_parts():
    legs = [part(f"l{i}", [prim(size=(0.1, 0.1, 0.7)), xform(translate=(x, y, 0))])
            for i, (x, y) in enumerate([(0.6, 0.3), (-0.6, 0.3), (0.6, -0.3), (-0.6, -0.3)])]
    fits, merges, blind, target = run(*legs)
    assert len(fits) == 4 and [m["kind"] for m in merges] == ["mirror", "mirror"], merges
    check(fits, merges, blind, target)


def test_six_posts_on_a_circle_become_one_radial_array():
    posts = [part(f"p{i}", [prim(type="cyl", size=(0.12, 0.12, 0.5), segments=8),
                            xform(translate=(0.7 * math.cos(math.radians(60 * i + 15)),
                                             0.7 * math.sin(math.radians(60 * i + 15)), 0))])
             for i in range(6)]
    fits, merges, blind, target = run(*posts)
    assert len(fits) == 6 and len(merges) == 1 and merges[0]["kind"] == "radial", merges
    arr = [op["array"] for op in merges[0]["part"]["ops"] if "array" in op][0]
    assert arr["count"] == 6
    check(fits, merges, blind, target)


def test_a_row_of_posts_becomes_a_linear_array():
    posts = [part(f"p{i}", [prim(size=(0.1, 0.1, 0.4)), xform(translate=(-0.6 + 0.4 * i, 0.5, 0))]) for i in range(4)]
    fits, merges, blind, target = run(*posts)
    kinds = sorted(m["kind"] for m in merges)
    assert kinds == ["linear"], merges
    check(fits, merges, blind, target)
