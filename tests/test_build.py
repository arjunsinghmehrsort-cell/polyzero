"""M1.6 blind build (search/add.py): blind, deterministic, eval shares respected."""
import copy
from pathlib import Path

import pytest

from helpers import CFG, part, prim, program, xform
from polyzero import ir
from polyzero.judge.blind import BlindTarget, renders
from polyzero.judge.soft import Target
from polyzero.kernel import build
from polyzero.search import carve as C
from polyzero.search.add import SealedJudge, build_from_target, hull_diagonal

SMALL = copy.deepcopy(CFG)
SMALL["build"]["evals"]["tiny"] = 800
SMALL["build"]["s_per_eval_cpu4"] = 1000.0  # a huge clock: only the eval counts decide (determinism)
SMALL["refine"]["enum"]["max_seconds"]["tiny"] = 10 ** 6
SMALL["refine"]["final_max_seconds"]["tiny"] = 10 ** 6


def target_of():
    prog = program(part("base", [prim(type="cyl", size=(0.8, 0.8, 0.2), segments=8)]),
                   part("post", [prim(size=(0.15, 0.15, 0.9)), xform(translate=(0, 0, 0.2))]),
                   part("cap", [prim(size=(0.5, 0.3, 0.1)), xform(translate=(0, 0, 1.1))]), budget="tiny")
    parts = build(prog, SMALL)
    target = Target(parts, prog, SMALL, economy="tier")
    return target, BlindTarget(target, "tiny", renders(parts, prog, target, SMALL, SMALL["carve"]["res"]))


def test_blind_build_is_deterministic_and_keeps_its_eval_shares():
    target, blind = target_of()
    runs = []
    for _ in range(2):
        judge = SealedJudge(target, SMALL)
        prog, rep = build_from_target(blind, judge, SMALL, seed=0)
        runs.append((ir.to_dict(prog), rep))
    assert runs[0][0] == runs[1][0]
    rep = runs[0][1]
    share = rep["share"]
    by = {s["stage"]: s["evals"] for s in rep["stages"]}
    assert by["start"] + by["refine"] <= share["start_refine"] + 50
    assert by["additions"] <= share["additions"] + SMALL["build"]["polish_evals"] * 2 + 20
    fin = next(s for s in rep["stages"] if s["stage"] == "final")
    ec = SMALL["refine"]["enum"]
    pre = rep["evals"] - by["final"]
    n = max(rep["budget"] - pre - ec["max_polish"] * ec["evals"] * ec["passes"], share["final"] // 2, 50)
    # the final refine keeps its n (+ start eval / D31 repair probes, refine.py bypasses max_evals there);
    # stage E runs on top of the total (D39 deviation e)
    assert by["final"] - fin["enum_evals"] <= n + 50
    assert len(prog.parts) <= SMALL["budget_tiers"]["tiny"]["max_parts"]


def test_the_builder_cannot_see_the_target():
    target, blind = target_of()
    judge = SealedJudge(target, SMALL)
    assert not hasattr(judge, "target") and not hasattr(blind, "ch") and not hasattr(blind, "tris")


def test_sealed_judge_needs_the_tier_economy():
    """D39: the target's true triangle count is not in its renders."""
    prog = program(part("a", [prim()]), budget="tiny")
    with pytest.raises(ValueError):
        SealedJudge(Target(build(prog, SMALL), prog, SMALL), SMALL)


@pytest.mark.parametrize("name", ["crate", "sword"])
def test_builder_D_comes_from_the_hull(name):
    """D38(1): the search units use the hull's D (within 5% of the true D), not target.diagonal."""
    prog = ir.load(Path(__file__).parents[1] / "examples" / f"{name}.yaml")
    parts = build(prog, CFG)
    target = Target(parts, prog, CFG, economy="tier")
    blind = BlindTarget(target, prog.budget, renders(parts, prog, target, CFG, CFG["carve"]["res"]))
    grid = C.Grid(blind.centre, blind.half, CFG["carve"]["grid"])
    d = hull_diagonal(C.target_hull(blind, grid, CFG), grid, blind)
    assert abs(d / target.diagonal - 1) < 0.05, (d, target.diagonal)
    judge = SealedJudge(target, CFG)
    judge.scale(d)
    s = judge._search(prog)
    assert s.target.diagonal == d and s.target.tris == target.tris
