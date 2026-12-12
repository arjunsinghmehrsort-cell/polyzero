"""M1.8 (b) voxel colours from the renders, colour regions, and the colour-start rule
(search/colour_vox.py, search/add.py keep_colour_start, D41)."""
import numpy as np

from helpers import CFG
from polyzero import ir
from polyzero.bench.refine_examples import ROOT
from polyzero.judge.blind import BlindTarget, renders
from polyzero.judge.soft import Target
from polyzero.kernel import build
from polyzero.search import carve as C
from polyzero.search import colour_vox as V
from polyzero.search.add import keep_colour_start
from polyzero.search.decompose import pieces
from polyzero.search.palette import palette
from polyzero.search.refine import Candidate


def setup(prog):
    parts = build(prog, CFG)
    target = Target(parts, prog, CFG)
    blind = BlindTarget(target, prog.budget, renders(parts, prog, target, CFG, CFG["carve"]["res"]))
    grid = C.Grid(blind.centre, blind.half, CFG["carve"]["grid"])
    return blind, grid, C.target_hull(blind, grid, CFG), parts


def colour_regions(blind, grid, hull, cap=12):
    pal = palette(blind, CFG)
    cols, seen = V.voxel_colours(hull, grid, blind, pal, CFG)
    return pal, cols, V.regions(cols, seen, grid.n, V.min_region(seen, CFG), cap)


def two_part(low, top, z_top):
    return ir.from_dict({"object": "t", "polyir_version": 1, "palette": ["#F0E0C0", "#E04080"],
                         "budget": "tiny", "parts": [
                             {"name": "low", "color": 0, "ops": [{"prim": low}]},
                             {"name": "top", "color": 1, "ops": [{"prim": top}, {"xform": {"translate": [0, 0, z_top]}}]}]})


def stacked():
    """A cream cyl with a pink cyl of the same radius on top (one occupancy component)."""
    cyl = {"type": "cyl", "size": [0.6, 0.6, 0.3], "segments": 16}
    return two_part(cyl, cyl, 0.3)


def test_stacked_two_colour_cyls_give_two_regions_with_their_colours():
    blind, grid, hull, _ = setup(stacked())
    pal, cols, regs = colour_regions(blind, grid, hull)
    assert ((cols >= 0) == hull).all()
    assert len(regs) == 2
    for idx, j in regs:
        zc = grid.centres(idx)[:, 2]
        assert pal[j] == ("#F0E0C0" if zc.mean() < 0.3 else "#E04080")
        assert (zc < 0.3).mean() > 0.9 or (zc > 0.3).mean() > 0.9  # split at the colour boundary
    assert sum(len(i) for i, _ in regs) == int(hull.sum())


def test_a_thin_lid_claims_only_its_slab_not_a_pyramid_beneath_it():
    blind, grid, hull, parts = setup(two_part({"type": "box", "size": [0.8, 0.8, 0.6]},
                                              {"type": "box", "size": [0.8, 0.8, 0.08]}, 0.6))
    pal, _, regs = colour_regions(blind, grid, hull)
    lid = [idx for idx, j in regs if pal[j] == "#E04080"]
    true_lid = int(C.voxelise([p for p in parts if p.name == "top"], grid).sum())
    assert len(lid) == 1 and len(lid[0]) <= 1.5 * true_lid, (len(lid[0]), true_lid)


def test_the_crate_lid_region_is_close_to_the_true_lid():
    prog = ir.load(ROOT / "examples" / "crate.yaml")
    blind, grid, hull, parts = setup(prog)
    pal, _, regs = colour_regions(blind, grid, hull)
    lid_colour = prog.palette[[p for p in parts if p.name == "lid"][0].color].upper()
    true_lid = int(C.voxelise([p for p in parts if p.name == "lid"], grid).sum())
    lid = max((idx for idx, j in regs if pal[j] == lid_colour), key=len)
    assert len(lid) <= 1.5 * true_lid, (len(lid), true_lid)


def test_one_colour_prop_gives_its_occupancy_components():
    prog = ir.load(ROOT / "examples" / "crate.yaml")
    prog = ir.from_dict(dict(ir.to_dict(prog), parts=[dict(p, color=0) for p in ir.to_dict(prog)["parts"]]))
    blind, grid, hull, _ = setup(prog)
    pal, _, regs = colour_regions(blind, grid, hull, 100)
    assert len(pal) == 1
    labels = C.components(hull, grid.n, CFG["decompose"]["min_voxels"])
    assert len(regs) == labels.max()
    for k, (idx, _) in enumerate(regs, 1):
        assert np.array_equal(idx, np.flatnonzero(labels == k))


def test_regions_with_few_seen_voxels_merge_into_the_neighbour_with_most_faces():
    n = 8
    cols = np.full(n ** 3, -1)
    vol = cols.reshape(n, n, n)
    vol[1:7, 1:7, 1:4] = 0      # big region, colour 0
    vol[1:7, 1:7, 4:7] = 1      # big region, colour 1
    vol[3, 3, 7] = 2            # a 1-voxel speck on top of colour 1
    seen = cols >= 0
    regs = V.regions(cols, seen, n, 2, 10)
    assert sorted(len(i) for i, _ in regs) == [108, 109]
    assert [j for i, j in regs if len(i) == 109] == [1]
    one = V.regions(cols, seen, n, 2, 1)
    assert len(one) == 1 and len(one[0][0]) == 217


def test_over_the_cap_a_separate_component_survives_while_a_neighbour_merges():
    n = 12
    cols = np.full(n ** 3, -1)
    vol = cols.reshape(n, n, n)
    vol[1:9, 1:9, 1:5] = 0       # A: 256 voxels
    vol[1:9, 1:9, 5:7] = 1       # B: 128 voxels, touches A
    vol[10:12, 10:12, 1:11] = 0  # C: 40 voxels, a separate component (the smallest)
    regs = V.regions(cols, cols >= 0, n, 1, 2)
    assert sorted(len(i) for i, _ in regs) == [40, 384]


def test_pieces_start_from_colour_regions_and_carry_their_colour():
    blind, grid, hull, _ = setup(stacked())
    pal, _, regs = colour_regions(blind, grid, hull)
    out = pieces(hull, grid, CFG, 12, regs)
    by = {pal[f["colour"]]: f for _, f in out}
    assert set(by) == {"#F0E0C0", "#E04080"} and len(out) == 2
    assert abs(by["#F0E0C0"]["hi"][2] - 0.3) < 0.03 and abs(by["#E04080"]["lo"][2] - 0.3) < 0.03


def cand(shape, hard=0):
    return Candidate(np.zeros(1), 0.5, 0.9, 0.5, hard == 0, hard, shape)


def test_the_colour_start_is_kept_only_for_a_shape_gain():
    gain = CFG["colour_vox"]["min_shape_gain"]
    assert keep_colour_start(cand(0.80), cand(0.80 + 2 * gain), CFG)
    assert not keep_colour_start(cand(0.80), cand(0.80), CFG)               # tie -> plain
    assert not keep_colour_start(cand(0.80), cand(0.80 + gain / 2), CFG)    # palette-only / noise -> plain
    assert not keep_colour_start(cand(0.80), cand(0.90), CFG, 0, 2)         # fails more full gates (floating pieces)
    assert keep_colour_start(cand(0.80), cand(0.90), CFG, 2, 1)             # fails fewer than plain
    assert not keep_colour_start(cand(0.80), None, CFG)
    assert keep_colour_start(None, cand(0.5), CFG)


def test_cuts_mode_splits_same_radius_stacked_cyls_at_the_colour_boundary():
    blind, grid, hull, _ = setup(stacked())
    pal = palette(blind, CFG)
    cols, seen = V.voxel_colours(hull, grid, blind, pal, CFG)
    plain = pieces(hull, grid, CFG, 12)
    out = pieces(hull, grid, CFG, 12, col=(cols, seen))
    assert len(plain) == 1  # no cross-section change: shape alone sees one cyl
    by = {pal[f["colour"]]: f for _, f in out}
    assert set(by) == {"#F0E0C0", "#E04080"} and len(out) == 2
    assert abs(by["#F0E0C0"]["hi"][2] - 0.3) < 0.03 and abs(by["#E04080"]["lo"][2] - 0.3) < 0.03


def test_cuts_mode_on_a_one_colour_prop_equals_plain():
    prog = ir.load(ROOT / "examples" / "crate.yaml")
    prog = ir.from_dict(dict(ir.to_dict(prog), parts=[dict(p, color=0) for p in ir.to_dict(prog)["parts"]]))
    blind, grid, hull, _ = setup(prog)
    cols, seen = V.voxel_colours(hull, grid, blind, palette(blind, CFG), CFG)
    a, b = pieces(hull, grid, CFG, 12, col=(cols, seen)), pieces(hull, grid, CFG, 12)
    assert len(a) == len(b)
    for (na, fa), (nb, fb) in zip(a, b):
        assert na == nb and fa["type"] == fb["type"] and np.allclose(fa["lo"], fb["lo"]) and np.allclose(fa["hi"], fb["hi"])
