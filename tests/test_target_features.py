import numpy as np

from polyzero import ir
from polyzero.bench.target_features import holes, tilted

from polyzero.bench.refine_examples import ROOT


def test_holes_finds_an_enclosed_gap_only():
    ring = np.zeros((16, 16), bool)
    ring[3:13, 3:13] = True
    ring[6:10, 6:10] = False          # 16 enclosed background pixels
    assert holes(ring, 4) == 16
    assert holes(ring, 17) == 0       # below the minimum size
    open_u = ring.copy()
    open_u[6:10, 6:13] = False        # the gap reaches the border side: not enclosed
    open_u[6:10, 13:] = False
    assert holes(open_u, 1) == 0


def test_tilted_parts_are_x_or_y_rotations_off_the_90_grid():
    snowman = ir.load(ROOT / "targets" / "m1v2" / "42_snowman.yaml")
    assert tilted(snowman) == ["arm"]  # nose is rotated by exactly 90 about x: not tilted
    assert tilted(ir.load(ROOT / "targets" / "m1v2" / "27_arch_gate.yaml")) == []


def _one(type_, size, rotate):
    from helpers import part, prim, program, xform
    return program(part("p", [prim(type_, size), xform(rotate=list(rotate))]))


def test_tilt_is_measured_in_the_world_frame():
    from helpers import CFG
    box, cyl = ("box", (0.2, 0.4, 0.6)), ("cyl", (0.2, 0.2, 0.6))
    assert tilted(_one(*box, (90, 30, 0)), CFG) == ["p"]  # a box side ends up 30-60 deg from horizontal
    assert tilted(_one(*cyl, (90, 30, 0)), CFG) == []     # the cyl's axis stays horizontal
    assert tilted(_one(*box, (0, 0, 30)), CFG) == []      # a turn about z tilts nothing
    assert tilted(_one(*box, (90, 0, 45)), CFG) == []


def test_the_45_tilt_counts_per_tier():
    from helpers import CFG
    from polyzero.bench.target_features import load_set
    rows = [(t, bool(tilted(p, CFG))) for _, t, p in load_set(ROOT / "targets" / "m1v2", [1, 2])]
    assert [sum(b for t, b in rows if t == k) for k in (1, 2)] == [4, 5]
