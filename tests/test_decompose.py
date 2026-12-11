"""M1.6 voxel-space proposals (search/decompose.py, D38(4)) and the go/no-go spike."""
import numpy as np
import pytest

from helpers import CFG, part, prim, program, xform
from polyzero import ir
from polyzero.bench.refine_examples import ROOT
from polyzero.bench.spike_decompose import GO, spike
from polyzero.judge.blind import BlindTarget, renders
from polyzero.judge.soft import Target
from polyzero.kernel import build
from polyzero.search import carve as C
from polyzero.search.decompose import decompose

NAMES = sorted(p.stem for p in (ROOT / "examples").glob("*.yaml"))


def proposals(*parts):
    prog = program(*parts, budget="tiny")
    built = build(prog, CFG)
    target = Target(built, prog, CFG)
    blind = BlindTarget(target, prog.budget, renders(built, prog, target, CFG, CFG["carve"]["res"]))
    grid = C.Grid(blind.centre, blind.half, CFG["carve"]["grid"])
    return decompose(C.target_hull(blind, grid, CFG), grid, blind, CFG), built, grid


def test_a_box_comes_back_as_one_box_of_the_right_size():
    found, built, grid = proposals(part("b", [prim(size=(0.8, 0.5, 0.3)), xform(translate=(0.1, -0.05, 0.2))]))
    assert len(found) == 1 and found[0]["ops"][0]["prim"]["type"] == "box"
    got = np.array(found[0]["ops"][0]["prim"]["size"])
    v = built[0].mesh.verts
    assert np.all(np.abs(got - (v.max(0) - v.min(0))) <= 1.0 * grid.size), got


def test_a_cyl_comes_back_with_its_radius_within_one_voxel():
    """Guards decompose.bias_vox: it was measured for carve grid 128, res 512, depth_eps 0.9 only.
    Change any of the three without re-measuring and this (or the box test) fails."""
    assert (CFG["carve"]["grid"], CFG["carve"]["res"], CFG["carve"]["depth_eps_vox"]) == (128, 512, 0.9), \
        "re-measure decompose.bias_vox for the new carve settings, then update this fingerprint"
    found, built, grid = proposals(part("c", [prim(type="cyl", size=(0.6, 0.6, 0.5), segments=16), xform(translate=(-0.1, 0.2, 0.0))]))
    assert len(found) == 1 and found[0]["ops"][0]["prim"]["type"] == "cyl"
    got = np.array(found[0]["ops"][0]["prim"]["size"])
    v = built[0].mesh.verts
    assert np.all(np.abs(got - (v.max(0) - v.min(0))) <= 1.0 * grid.size), got


def test_a_round_post_is_a_cyl_and_a_tapered_blade_gets_a_taper():
    found, _, _ = proposals(part("post", [prim(type="cyl", size=(0.3, 0.3, 1.0), segments=16)]))
    assert found[0]["ops"][0]["prim"]["type"] == "cyl"
    found, _, _ = proposals(part("blade", [prim(size=(0.3, 0.3, 1.0)), {"taper": {"axis": "z", "factor": 0.4}}]))
    tapers = [op["taper"]["factor"] for op in found[0]["ops"] if "taper" in op]
    assert tapers and abs(tapers[0] - 0.4) <= 0.15, found[0]["ops"]


# measured 11 Dec (step 3 spike, GO); a regression floor is measured - 0.03, never below GO (advisor)
MEASURED = {"barrel": 0.936, "crate": 0.978, "street_lamp": 0.770, "sword": 0.802,
            "table": 0.949, "watchtower": 0.911, "well": 0.873}


@pytest.mark.parametrize("name", NAMES)
def test_spike_builds_every_example_above_its_floor_within_the_part_cap(name):
    """D38 order of work step 3: proposals -> program with NO search, Judge IoU >= 0.75."""
    guess, iou, _ = spike(name, CFG)
    cap = CFG["budget_tiers"][ir.load(ROOT / "examples" / f"{name}.yaml").budget]["max_parts"]
    assert len(guess.parts) <= cap
    assert iou >= max(GO, MEASURED[name] - 0.03), (name, iou)
