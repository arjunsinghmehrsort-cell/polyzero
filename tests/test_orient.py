"""M1.8 step 2 (D40, advisor): oriented prims for rods and discs (search/orient.py)."""
import math

import numpy as np
import pytest

from helpers import CFG, part, prim, xform
from polyzero.kernel.ops import rotation
from polyzero.search import orient as O
from test_decompose import proposals


def test_euler_round_trips_through_the_kernel_rotation():
    rng = np.random.default_rng(0)
    cases = [rotation(a) for a in rng.uniform(-180, 180, (40, 3))]
    cases += [rotation([a, s * 90, b]) for a, b in rng.uniform(-180, 180, (6, 2)) for s in (1, -1)]  # gimbal lock
    for r in cases:
        assert np.allclose(rotation(O.euler_xyz(r)), r, atol=1e-9)


def test_align_z_takes_z_to_the_axis_pointing_up():
    for axis in ([1, 0, 0], [0, -1, 0], [0.3, 0.4, -0.866], [0, 0, 1], [0, 0, -1]):
        a = np.asarray(axis, float) / np.linalg.norm(axis)
        r = O.align_z(a)
        assert np.allclose(r @ r.T, np.eye(3)) and np.isclose(np.linalg.det(r), 1)
        assert np.allclose(r @ [0, 0, 1], a if a[2] >= 0 else -a)


def _axis(found):
    """The single part's prim axis in the world and its size."""
    assert len(found) == 1, found
    ops = found[0]["ops"]
    rot = next((op["xform"].get("rotate") for op in ops if "xform" in op), None)
    assert rot is not None, ops
    return rotation(rot) @ [0, 0, 1], np.array(ops[0]["prim"]["size"]), ops[0]["prim"]["type"]


def _angle(a, b):
    return math.degrees(math.acos(min(1.0, abs(float(np.dot(a, b)) / np.linalg.norm(a) / np.linalg.norm(b)))))


def test_a_rod_tilted_30_degrees_comes_back_tilted():
    found, built, grid = proposals(part("rod", [prim(type="cyl", size=(0.1, 0.1, 0.8), segments=16),
                                                xform(rotate=(0, 30, 0), translate=(0, 0, 0.1))]))
    axis, size, kind = _axis(found)
    assert kind == "cyl" and _angle(axis, rotation([0, 30, 0]) @ [0, 0, 1]) <= 5
    assert abs(size[2] - 0.8) <= 2 * grid.size and abs(size[:2].mean() - 0.1) <= 2 * grid.size, size / grid.size


def test_a_horizontal_cyl_comes_back_turned_90():
    found, built, grid = proposals(part("log", [prim(type="cyl", size=(0.3, 0.3, 0.9), segments=16),
                                                xform(rotate=(0, 90, 0), translate=(-0.45, 0, 0.15))]))
    axis, size, kind = _axis(found)
    assert kind == "cyl" and _angle(axis, [1, 0, 0]) <= 2
    assert abs(size[2] - 0.9) <= 2 * grid.size and abs(size[:2].mean() - 0.3) <= 2 * grid.size, size / grid.size


def test_a_tilted_disc_comes_back_tilted():
    found, built, grid = proposals(part("disc", [prim(type="cyl", size=(0.7, 0.7, 0.08), segments=16),
                                                 xform(rotate=(30, 0, 0), translate=(0, 0, 0.3))]))
    axis, size, kind = _axis(found)
    assert kind == "cyl" and _angle(axis, rotation([30, 0, 0]) @ [0, 0, 1]) <= 5
    assert abs(size[:2].mean() - 0.7) <= 2 * grid.size, size / grid.size


def test_upright_parts_get_no_rotation():
    found, _, _ = proposals(part("post", [prim(size=(0.1, 0.1, 0.8))]),
                            part("slab", [prim(size=(0.8, 0.5, 0.1)), xform(translate=(0.6, 0, 0))]))
    assert all("rotate" not in op.get("xform", {}) for p in found for op in p["ops"]), found
