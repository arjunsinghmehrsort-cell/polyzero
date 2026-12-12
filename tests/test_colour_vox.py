"""M1.8 (b) voxel colours from the renders and colour regions (search/colour_vox.py)."""
import numpy as np

from helpers import CFG
from polyzero import ir
from polyzero.bench.refine_examples import ROOT
from polyzero.judge.blind import BlindTarget, renders
from polyzero.judge.soft import Target
from polyzero.kernel import build
from polyzero.search import carve as C
from polyzero.search import colour_vox as V
from polyzero.search.palette import palette



def setup(prog):
    parts = build(prog, CFG)
    target = Target(parts, prog, CFG)
    blind = BlindTarget(target, prog.budget, renders(parts, prog, target, CFG, CFG["carve"]["res"]))
    grid = C.Grid(blind.centre, blind.half, CFG["carve"]["grid"])
    return blind, grid, C.target_hull(blind, grid, CFG)


def stacked():
    """A cream cyl with a pink cyl of the same radius on top (one occupancy component)."""
    cyl = {"type": "cyl", "size": [0.6, 0.6, 0.3], "segments": 16}
    return ir.from_dict({"object": "t", "polyir_version": 1, "palette": ["#F0E0C0", "#E04080"],
                         "budget": "tiny", "parts": [
                             {"name": "low", "color": 0, "ops": [{"prim": cyl}]},
                             {"name": "top", "color": 1, "ops": [{"prim": cyl}, {"xform": {"translate": [0, 0, 0.3]}}]}]})


def test_stacked_two_colour_cyls_give_two_regions_with_their_colours():
    blind, grid, hull = setup(stacked())
    pal = palette(blind, CFG)
    cols = V.voxel_colours(hull, grid, blind, pal, CFG)
    assert ((cols >= 0) == hull).all()
    regs = V.regions(cols, grid.n, V.min_region(hull, CFG), 12)
    assert len(regs) == 2
    z = grid.centres(np.flatnonzero(hull))[:, 2]
    for idx, j in regs:
        zc = grid.centres(idx)[:, 2]
        want = "#F0E0C0" if zc.mean() < 0.3 else "#E04080"
        assert pal[j] == want
        assert (zc < 0.3).mean() > 0.9 or (zc > 0.3).mean() > 0.9  # split at the colour boundary
    assert sum(len(i) for i, _ in regs) == int(hull.sum()) and z.size == hull.sum()


def test_one_colour_prop_gives_its_occupancy_components():
    prog = ir.load(ROOT / "examples" / "crate.yaml")
    prog = ir.from_dict(dict(ir.to_dict(prog), parts=[dict(p, color=0) for p in ir.to_dict(prog)["parts"]]))
    blind, grid, hull = setup(prog)
    pal = palette(blind, CFG)
    assert len(pal) == 1
    cols = V.voxel_colours(hull, grid, blind, pal, CFG)
    regs = V.regions(cols, grid.n, CFG["decompose"]["min_voxels"], 100)
    labels = C.components(hull, grid.n, CFG["decompose"]["min_voxels"])
    assert len(regs) == labels.max()
    for k, (idx, _) in enumerate(regs, 1):
        assert np.array_equal(idx, np.flatnonzero(labels == k))


def test_small_regions_merge_into_the_neighbour_with_most_faces_and_the_cap_holds():
    n = 8
    cols = np.full(n ** 3, -1)
    vol = cols.reshape(n, n, n)
    vol[1:7, 1:7, 1:4] = 0      # big region, colour 0
    vol[1:7, 1:7, 4:7] = 1      # big region, colour 1
    vol[3, 3, 7] = 2            # a 1-voxel speck on top of colour 1
    regs = V.regions(cols, n, 2, 10)
    assert sorted(len(i) for i, _ in regs) == [108, 109]
    assert {j for _, j in regs} == {0, 1}
    top = [j for i, j in regs if len(i) == 109]
    assert top == [1]
    one = V.regions(cols, n, 2, 1)
    assert len(one) == 1 and len(one[0][0]) == 217


def test_pieces_start_from_colour_regions_and_carry_their_colour():
    from polyzero.search.decompose import pieces
    blind, grid, hull = setup(stacked())
    pal = palette(blind, CFG)
    cols = V.voxel_colours(hull, grid, blind, pal, CFG)
    out = pieces(hull, grid, CFG, 12, cols)
    by = {pal[f["colour"]]: f for _, f in out}
    assert set(by) == {"#F0E0C0", "#E04080"} and len(out) == 2
    assert by["#F0E0C0"]["hi"][2] < by["#E04080"]["hi"][2]
    assert abs(by["#F0E0C0"]["hi"][2] - 0.3) < 0.03 and abs(by["#E04080"]["lo"][2] - 0.3) < 0.03


def test_one_colour_pieces_are_unchanged_by_colours():
    from polyzero.search.decompose import pieces
    prog = ir.load(ROOT / "examples" / "crate.yaml")
    prog = ir.from_dict(dict(ir.to_dict(prog), parts=[dict(p, color=0) for p in ir.to_dict(prog)["parts"]]))
    blind, grid, hull = setup(prog)
    cols = V.voxel_colours(hull, grid, blind, palette(blind, CFG), CFG)
    a, b = pieces(hull, grid, CFG, 12, cols), pieces(hull, grid, CFG, 12)
    assert len(a) == len(b)
    for (na, fa), (nb, fb) in zip(a, b):
        assert na == nb and fa["type"] == fb["type"] and np.allclose(fa["lo"], fb["lo"]) and np.allclose(fa["hi"], fb["hi"])
