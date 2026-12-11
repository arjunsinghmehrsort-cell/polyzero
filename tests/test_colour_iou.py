from helpers import CFG, part, prim, program, xform
from polyzero import ir
from polyzero.bench.colour_iou import colour_iou
from polyzero.kernel import build


def _two_colour(top_colour=1):
    p = program(part("base", [prim("box", (1, 1, 0.5))], color=0),
                part("top", [prim("box", (0.6, 0.6, 0.4)), xform(translate=(0, 0, 0.5))], color=top_colour),
                budget="tiny")
    return ir.from_dict({**ir.to_dict(p), "palette": ["#AA2222", "#2222AA"]})


def test_a_build_scores_itself_one_and_a_missing_colour_zero():
    truth = _two_colour()
    same = colour_iou(build(truth, CFG), truth, build(truth, CFG), truth, CFG)
    assert same["mean"] == 1.0 and same["worst"] == 1.0
    one = _two_colour(top_colour=0)  # right shape, the top in the base colour
    got = colour_iou(build(truth, CFG), truth, build(one, CFG), one, CFG)
    assert got["per"]["#2222AA"] == 0.0 and got["worst_colour"] == "#2222AA"
    assert 0.0 < got["per"]["#AA2222"] < 1.0 and got["mean"] < 0.5
