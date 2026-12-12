"""M1.6 blind rule and occupancy from renders (judge/blind.py, search/carve.py, D38)."""
import numpy as np
import pytest

from helpers import CFG, part, prim, program, xform
from polyzero import ir
from polyzero.bench.refine_examples import ROOT
from polyzero.judge.blind import BlindTarget, renders
from polyzero.judge.soft import Target
from polyzero.kernel import build
from polyzero.render import triangle_soup
from polyzero.search import carve as C

NAMES = sorted(p.stem for p in (ROOT / "examples").glob("*.yaml"))


def setup(prog):
    parts = build(prog, CFG)
    target = Target(parts, prog, CFG)
    blind = BlindTarget(target, prog.budget, renders(parts, prog, target, CFG, CFG["carve"]["res"]))
    grid = C.Grid(blind.centre, blind.half, CFG["carve"]["grid"])
    return parts, blind, grid


def test_blind_target_hides_everything_but_renders_and_rig():
    prog = ir.load(ROOT / "examples" / "crate.yaml")
    _, blind, _ = setup(prog)
    for name in ("ch", "tris", "diagonal", "threshold", "box_iou", "part", "colour", "tri", "program", "cfg"):
        with pytest.raises(AttributeError):
            getattr(blind, name)
    assert blind.silhouette.shape == blind.depth.shape and blind.budget == "tiny"
    with pytest.raises(AttributeError):
        blind.budget = "small"


def dilate(occ, n, r):
    vol = occ.reshape(n, n, n).copy()
    for _ in range(r):
        out = vol.copy()
        for axis in range(3):
            out[tuple(slice(1, None) if a == axis else slice(None) for a in range(3))] |= vol[tuple(slice(None, -1) if a == axis else slice(None) for a in range(3))]
            out[tuple(slice(None, -1) if a == axis else slice(None) for a in range(3))] |= vol[tuple(slice(1, None) if a == axis else slice(None) for a in range(3))]
        vol = out
    return vol.reshape(-1)


@pytest.mark.parametrize("name", NAMES)
def test_hull_contains_the_surface_and_is_not_much_bigger(name):
    """Containment by AREA (a sharp tip thinner than a pixel is legitimately lost, D38(3));
    upper bound: the hull lies inside the true shape (voxels touched, 2x supersampled) grown by
    2 voxels (grid 128: 1 Judge px), but for <= 1% (concavities hidden from every view stay
    filled; measured 11 Dec: well 7.4% = the space under its roof, others <= 0.07%)."""
    prog = ir.load(ROOT / "examples" / f"{name}.yaml")
    parts, blind, grid = setup(prog)
    hull = C.target_hull(blind, grid, CFG)
    tri = triangle_soup(parts)["verts"]
    area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    bary = np.array([[1 / 3, 1 / 3, 1 / 3], [.6, .2, .2], [.2, .6, .2], [.2, .2, .6]])
    points = np.einsum("bk,tkj->tbj", bary, tri).reshape(-1, 3)
    idx = grid.index(points)
    n = grid.n
    inside = hull.reshape(n, n, n)[idx[:, 0], idx[:, 1], idx[:, 2]].reshape(-1, len(bary))
    contained = float((inside.mean(1) * area).sum() / area.sum())
    assert contained >= 0.99, (name, contained)
    fine = C.voxelise(parts, C.Grid(grid.centre, grid.half, 2 * n)).reshape(n, 2, n, 2, n, 2)
    true = fine.any(axis=(1, 3, 5)).reshape(-1)  # a voxel any part of which is inside
    extra = (hull & ~dilate(true, n, 2)).sum()
    allow = {"well": 0.08}.get(name, 0.01)  # well: the space under its gable roof is seen by no view
    assert extra <= allow * true.sum(), (name, int(extra), int(true.sum()))


@pytest.mark.parametrize("name", NAMES)
def test_model_hull_of_the_target_leaves_no_residual(name):
    prog = ir.load(ROOT / "examples" / f"{name}.yaml")
    parts, blind, grid = setup(prog)
    hull = C.target_hull(blind, grid, CFG)
    own = C.model_hull(parts, blind, grid, CFG)
    assert (hull & ~own).sum() <= 0.005 * hull.sum()


def test_a_box_target_carves_to_the_box_within_one_voxel():
    prog = program(part("b", [prim(size=(1.0, 0.6, 0.4)), xform(translate=(0.1, 0, 0.2))]), budget="tiny")
    parts, blind, grid = setup(prog)
    hull = C.target_hull(blind, grid, CFG)
    v = parts[0].mesh.verts
    lo, hi = v.min(0), v.max(0)
    p = grid.points
    shrunk = np.all((p > lo + grid.size) & (p < hi - grid.size), axis=1)
    grown = np.all((p > lo - 1.5 * grid.size) & (p < hi + 1.5 * grid.size), axis=1)
    assert hull[shrunk].all()
    assert not (hull & ~grown).any()


def test_components_are_labelled_largest_first():
    n = 8
    occ = np.zeros((n, n, n), bool)
    occ[0:2, 0:2, 0:2] = True        # 8 voxels
    occ[4:7, 4:7, 4:7] = True        # 27 voxels
    occ[0, 7, 7] = True              # 1 voxel
    lab = C.components(occ.reshape(-1), n, min_voxels=2).reshape(n, n, n)
    assert (lab[4:7, 4:7, 4:7] == 1).all() and (lab[0:2, 0:2, 0:2] == 2).all()
    assert lab[0, 7, 7] == 0 and lab.max() == 2


def test_sparse_labels_equal_the_dense_labels():
    rng = np.random.default_rng(3)
    n = 12
    for density in (0.15, 0.3, 0.5):
        occ = rng.random(n ** 3) < density
        idx = np.flatnonzero(occ)
        dense = C.components(occ, n, min_voxels=2)
        assert np.array_equal(C.label_sparse(idx, n, min_voxels=2), dense[idx])
    assert len(C.label_sparse(np.zeros(0, int), n)) == 0
