"""M1.8 outline cuts from depth jumps and creases (search/edges.py, Arjun's idea): no colour."""
import numpy as np

from helpers import CFG
from polyzero import ir
from polyzero.judge.blind import BlindTarget, renders
from polyzero.judge.soft import Target
from polyzero.kernel import build
from polyzero.search import carve as C
from polyzero.search.edges import edge_cuts, edge_voxels


def hooped():
    """One colour: a cyl with a slightly wider hoop around it (near-flush, like a barrel hoop)."""
    return ir.from_dict({"object": "t", "polyir_version": 1, "palette": ["#A07040"], "budget": "tiny", "parts": [
        {"name": "body", "color": 0, "ops": [{"prim": {"type": "cyl", "size": [0.6, 0.6, 0.8], "segments": 16}}]},
        {"name": "hoop", "color": 0, "ops": [{"prim": {"type": "cyl", "size": [0.66, 0.66, 0.08], "segments": 16}},
                                             {"xform": {"translate": [0, 0, 0.3]}}]}]})


def test_a_one_colour_hoop_gives_cut_candidates_at_its_rims():
    prog = hooped()
    parts = build(prog, CFG)
    target = Target(parts, prog, CFG)
    blind = BlindTarget(target, prog.budget, renders(parts, prog, target, CFG, CFG["carve"]["res"]))
    grid = C.Grid(blind.centre, blind.half, CFG["carve"]["grid"])
    hull = C.target_hull(blind, grid, CFG)
    edge, seen = edge_voxels(hull, grid, blind, CFG)
    assert edge.sum() > 0 and (edge <= seen).all() and (seen <= hull).all()
    idx = np.flatnonzero(hull)
    coord = np.stack(np.unravel_index(idx, (grid.n,) * 3), 1)
    layers = edge_cuts(idx, coord, 2, (edge, seen), CFG)
    z = [grid.centres(np.ravel_multi_index(([0], [0], [l]), (grid.n,) * 3))[0, 2] - grid.size / 2 for l in layers]
    rims = (0.3, 0.38)
    assert any(min(abs(zz - r) for r in rims) < 2 * grid.size for zz in z), (z, grid.size)
