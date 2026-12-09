from pathlib import Path

import numpy as np
import pytest

from helpers import CFG, mesh, part, prim, program, xform
from polyzero import ir
from polyzero.judge.checks import check
from polyzero.kernel import Mesh, PartMesh, build

LAMP = Path(__file__).parent / "data" / "street_lamp.yaml"


def box(size=(1, 1, 1), at=(0, 0, 0)):
    m = mesh(prim("box", size))
    return Mesh(m.verts + np.array(at, dtype=float), list(m.faces), set())


def join(*meshes):
    verts, faces, base = [], [], 0
    for m in meshes:
        verts.append(m.verts)
        faces += [tuple(i + base for i in f) for f in m.faces]
        base += len(m.verts)
    return Mesh(np.vstack(verts), faces, set())


def codes(*meshes, budget="large"):
    parts = [PartMesh(f"p{i}", None, 0, m, np.eye(4)) for i, m in enumerate(meshes)]
    return {f.code for f in check(parts, program(part(), budget=budget), CFG)}


def test_clean_box_passes():
    assert codes(box()) == set()


def test_street_lamp_passes():
    p = ir.load(LAMP)
    assert check(build(p, CFG), p, CFG) == []


def test_open_box():
    m = box()
    m.faces.pop()
    assert "non_manifold_edge" in codes(m)


def test_flipped_face():
    m = box()
    m.faces[1] = m.faces[1][::-1]
    assert "non_manifold_edge" in codes(m)


def test_cubes_sharing_one_vertex():
    a, b = box(), box(at=(1, 1, 1))
    m = join(a, b)
    corner_a = int(np.argmax(a.verts.sum(axis=1)))
    corner_b = 8 + int(np.argmin(b.verts.sum(axis=1)))
    m.faces = [tuple(corner_a if i == corner_b else i for i in f) for f in m.faces]
    assert "non_manifold_vertex" in codes(m)


def test_duplicate_face():
    assert "duplicate_face" in codes(join(box(), box()))


def test_repeated_vertex():
    m = box()
    m.faces.append((0, 1, 1))
    assert "repeated_vertex" in codes(m)


def test_inverted_box():
    m = box()
    m.faces = [f[::-1] for f in m.faces]
    assert "inverted_shell" in codes(m)


@pytest.mark.parametrize("other", [
    box(at=(1.0, 0, 0)),          # face contact
    box(at=(0.5, 0.2, 0.3)),      # overlapping
    box(at=(1.0005, 0, 0)),       # 0.5 mm gap
    box((3, 0.2, 0.2), at=(0, 0, 0.4)),  # bar passing right through
], ids=["touch", "overlap", "hairline", "through"])
def test_connected_parts(other):
    assert "floating_part" not in codes(box(), other)


def test_edge_to_edge_contact():
    a = mesh(prim("box", (2, 0.2, 0.2)))
    b = mesh(prim("box", (0.2, 2, 0.2)), xform(translate=(0, 0, 0.2)))
    assert "floating_part" not in codes(a, b)


def test_floating_part():
    assert "floating_part" in codes(box(), box(at=(1.01, 0, 0)))


def test_over_triangle_budget():
    sphere = mesh(prim("uvsphere", segments=16, rings=8))
    assert "over_tri_budget" in codes(sphere, sphere, sphere, budget="tiny")
    assert "over_tri_budget" not in codes(sphere, budget="tiny")


def test_over_part_budget():
    assert "over_part_budget" in codes(*[box()] * 13, budget="tiny")


@pytest.mark.parametrize("m, code", [
    (box((60, 1, 1)), "size_out_of_bounds"),
    (box((0.01, 0.01, 0.01)), "size_out_of_bounds"),
    (box(at=(0, 0, 1)), "not_grounded"),
    (box(at=(0, 0, -1)), "not_grounded"),
])
def test_size_and_ground(m, code):
    assert code in codes(m)


@pytest.mark.parametrize("op", [
    prim("cyl", (0.08, 0.08, 3.0), segments=6),
    prim("cone", (0.05, 0.05, 2.0), segments=8),
], ids=["pole", "spike"])
def test_long_thin_shapes_are_not_slivers(op):
    assert "sliver" not in codes(mesh(op))


def test_hair_thin_strip_is_a_sliver():
    # 1.5 mm: thinner than the 2 mm minimum feature, wider than the 1 mm weld
    assert "sliver" in codes(mesh(prim(), {"loopcut": {"axis": "z", "position": 0.0015}}))


def single_face(*points):
    verts = np.array(points, dtype=float)
    return Mesh(verts, [tuple(range(len(verts)))], set())


@pytest.mark.parametrize("m", [
    single_face((0, 0, 0), (1, 0, 0), (0.5, 0.0001, 0)),                 # cap triangle
    single_face((0, 0, 0), (1, 0, 0), (2, 0.05, 0), (1, 0.05, 0)),       # collapsed quad
], ids=["cap", "collapsed_quad"])
def test_degenerate_faces_are_slivers(m):
    assert "sliver" in codes(m)


def test_zero_area_face():
    assert "zero_area" in codes(single_face((0, 0, 0), (1, 0, 0), (2, 0, 0)))
