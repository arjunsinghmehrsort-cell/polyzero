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


def proposals_at(cap, *parts):
    prog = program(*parts, budget="tiny")
    built = build(prog, CFG)
    target = Target(built, prog, CFG)
    blind = BlindTarget(target, prog.budget, renders(built, prog, target, CFG, CFG["carve"]["res"]))
    grid = C.Grid(blind.centre, blind.half, CFG["carve"]["grid"])
    return decompose(C.target_hull(blind, grid, CFG), grid, blind, CFG, cap=cap), grid


def test_stacked_tiers_stay_separate_under_a_tight_cap():
    """M1.8 step 1 (advisor): the old all-slabs cut was coarsened to fit the room and merged the
    tiers into one tapered cyl while the candles stayed separate."""
    tiers = [part(f"t{i}", [prim("cyl", (2 * r, 2 * r, 0.25), segments=16)] + ([xform(translate=(0, 0, 0.25 * i))] if i else []))
             for i, r in enumerate((0.6, 0.45, 0.3))]
    candles = part("c", [prim("cyl", (0.05, 0.05, 0.15), segments=6), xform(translate=(0.2, 0, 0.75)),
                         {"array": {"mode": "radial", "count": 6, "axis": "z", "angle": 360}}])
    found, grid = proposals_at(9, *tiers, candles)
    radii = sorted(op["prim"]["size"][0] / 2 for p in found for op in p["ops"][:1]
                   if op["prim"]["type"] == "cyl" and op["prim"]["size"][0] > 0.3)
    assert len(radii) >= 3 and all(abs(a - b) <= grid.size for a, b in zip(radii[-3:], (0.3, 0.45, 0.6))), radii


@pytest.mark.xfail(strict=True, reason="known limit (M1.8 step 1): the greedy wrong-voxel cut prefers z 0.817 to the neck at 0.77 and the sphere cap is sliced (uvsphere + 3 slices; the old cuts gave 9 cyl slices); no sphere-cap fit yet")
def test_two_stacked_spheres_come_back_as_two_spheres():
    found, _ = proposals_at(9, part("low", [prim("uvsphere", (0.8, 0.8, 0.8), segments=12)]),
                            part("up", [prim("uvsphere", (0.5, 0.5, 0.5), segments=12), xform(translate=(0, 0, 0.7))]))
    assert [p["ops"][0]["prim"]["type"] for p in found].count("uvsphere") >= 2, found


def test_a_slab_on_four_posts_is_at_least_five_pieces():
    found, _ = proposals_at(9, part("top", [prim("box", (1.0, 0.6, 0.06)), xform(translate=(0, 0, 0.7))]),
                            part("post", [prim("box", (0.06, 0.06, 0.7)), xform(translate=(0.45, 0.25, 0))], mirror="x"),
                            part("post2", [prim("box", (0.06, 0.06, 0.7)), xform(translate=(0.45, -0.25, 0))], mirror="x"))
    assert len(found) >= 5, found
