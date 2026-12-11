"""M1.6 palette recovery from target renders (search/palette.py, D38)."""
import numpy as np
import pytest

from helpers import CFG
from polyzero import ir
from polyzero.bench.refine_examples import ROOT
from polyzero.judge.blind import BlindTarget, renders
from polyzero.judge.soft import Target
from polyzero.kernel import build
from polyzero.search.palette import _kmeans, palette

NAMES = sorted(p.stem for p in (ROOT / "examples").glob("*.yaml"))


def blind_of(prog):
    parts = build(prog, CFG)
    target = Target(parts, prog, CFG)
    return BlindTarget(target, prog.budget, renders(parts, prog, target, CFG, CFG["carve"]["res"])), parts


@pytest.mark.parametrize("name", NAMES)
def test_the_visible_palette_is_recovered_exactly(name):
    prog = ir.load(ROOT / "examples" / f"{name}.yaml")
    blind, parts = blind_of(prog)
    used = {prog.palette[p.color].upper() for p in parts}
    got = palette(blind, CFG)
    assert len(got) == len(set(got)) and set(got) <= {c.upper() for c in prog.palette}
    assert set(got) == used, (name, got, used)  # every used colour is visible in these examples


def test_kmeans_merges_near_colours_and_keeps_the_heavy_ones():
    cols = np.array([[1.0, 0, 0], [0.98, 0.02, 0], [0, 0, 1.0], [0, 0.02, 0.97]])
    w = np.array([10.0, 1.0, 5.0, 1.0])
    out = _kmeans(cols, w, 2, 20)
    assert np.allclose(out[0], [1.0 * 10 / 11 + 0.98 / 11, 0.02 / 11, 0], atol=1e-6)
    assert out[1][2] > 0.9
