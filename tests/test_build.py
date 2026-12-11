"""M1.6 blind build (search/add.py): blind, deterministic, eval shares respected."""
import copy

from helpers import CFG, part, prim, program, xform
from polyzero import ir
from polyzero.judge.blind import BlindTarget, renders
from polyzero.judge.soft import Target
from polyzero.kernel import build
from polyzero.search.add import SealedJudge, build_from_target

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
    target = Target(parts, prog, SMALL)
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
    assert rep["evals"] <= rep["budget"] * 1.1
    assert len(prog.parts) <= SMALL["budget_tiers"]["tiny"]["max_parts"]


def test_the_builder_cannot_see_the_target():
    target, blind = target_of()
    judge = SealedJudge(target, SMALL)
    assert not hasattr(judge, "target") and not hasattr(blind, "ch") and not hasattr(blind, "tris")
