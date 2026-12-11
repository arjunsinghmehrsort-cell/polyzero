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
