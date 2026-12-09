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


# --- self-intersection inside one part (pre-M1 #4) ---
def one_part(m):
    return codes(m)


def test_two_overlapping_boxes_in_one_part_intersect():
    assert "self_intersection" in one_part(join(box(), box(at=(0.5, 0.3, 0.2))))


def test_two_boxes_in_one_part_apart_or_nearly_touching_pass():
    gap = CFG["intersect_tol_m"] * 2
    assert "self_intersection" not in one_part(join(box(), box(at=(1.0 + gap, 0, 0))))
    assert "self_intersection" not in one_part(join(box(), box(at=(1.0, 0, 0))))  # face contact


def test_box_stacked_on_box_sharing_no_vertices_passes():
    assert "self_intersection" not in one_part(join(box(), box(size=(0.5, 0.5, 0.5), at=(0, 0, 1))))


def test_crossing_triangles_that_share_one_vertex_are_found():
    # two triangles share the vertex 0; the second one's far edge passes through the first
    verts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0.2, 0.2, -1], [0.2, 0.2, 1]], float)
    m = Mesh(verts, [(0, 1, 2), (0, 3, 4)], set())
    from polyzero.judge.checks import self_intersects
    assert self_intersects(m, CFG["intersect_tol_m"])
    flat = Mesh(verts[:4], [(0, 1, 2), (0, 2, 3)], set())  # a fold, no crossing
    assert not self_intersects(flat, CFG["intersect_tol_m"])


def test_clean_shapes_do_not_self_intersect():
    from polyzero.judge.checks import self_intersects
    for ops_ in ([prim("icosphere", (1, 1, 1), subdiv=2)],
                 [prim("cyl", (1, 1, 1)), {"bevel": {"edges": "top_ring", "width": 0.05, "segments": 2}}],
                 [prim(), {"extrude": {"faces": "top", "distance": -0.2, "inset": 0.2}}],
                 [prim("torus", (1, 1, 0.3))]):
        assert not self_intersects(mesh(*ops_), CFG["intersect_tol_m"])


# --- symmetric overlaps and legitimate touching (advisor, item 4) ---
def rotated_box(angle_x=0.0, angle_z=0.0, at=(0, 0, 0)):
    ax, az = np.radians(angle_x), np.radians(angle_z)
    rx = np.array([[1, 0, 0], [0, np.cos(ax), -np.sin(ax)], [0, np.sin(ax), np.cos(ax)]])
    rz = np.array([[np.cos(az), -np.sin(az), 0], [np.sin(az), np.cos(az), 0], [0, 0, 1]])
    m = box()
    return Mesh(m.verts @ (rz @ rx).T + np.array(at, float), list(m.faces), set())


def test_mirror_symmetric_overlap_is_found():
    from polyzero.judge.checks import self_intersects
    ico = mesh(prim("icosphere", (1, 1, 1), subdiv=2))
    for shift in (0.2, 0.4, 0.8):
        twin = Mesh(ico.verts + np.array([shift, 0, 0]), list(ico.faces), set())
        assert self_intersects(join(ico, twin), CFG["intersect_tol_m"]), shift
    far = Mesh(ico.verts + np.array([1.2, 0, 0]), list(ico.faces), set())
    assert not self_intersects(join(ico, far), CFG["intersect_tol_m"])


@pytest.mark.parametrize("array, expect", [
    ({"mode": "linear", "count": 3, "offset": [0.5, 0.2, 0.1]}, True),
    ({"mode": "linear", "count": 3, "offset": [1.5, 0, 0]}, False),
    ({"mode": "radial", "count": 6, "axis": "z", "angle": 360.0}, True),
], ids=["linear_overlap", "linear_apart", "radial_overlap"])
def test_array_copies_inside_one_part(array, expect):
    from polyzero.judge.checks import self_intersects
    m = mesh(prim("box", (1, 1, 1)), {"xform": {"translate": [1.0, 0, 0.0]}}, {"array": array}) \
        if array["mode"] == "radial" else mesh(prim("box", (1, 1, 1)), {"array": array})
    assert self_intersects(m, CFG["intersect_tol_m"]) is expect


def test_legitimate_touching_is_not_an_intersection():
    from polyzero.judge.checks import self_intersects
    tol = CFG["intersect_tol_m"]
    ridge_a = rotated_box(angle_z=45)                       # a ridge pointing along +x
    ridge_b = rotated_box(angle_z=45, at=(2 * 0.7071067811865476, 0, 0))  # ridge pointing back
    assert not self_intersects(join(ridge_a, ridge_b), tol)  # tip to tip
    assert not self_intersects(join(box(), box(at=(1, 1, 0))), tol)  # edge to edge
    assert not self_intersects(join(box(), box(at=(1, 0, 0))), tol)  # face to face
    tilted = rotated_box(angle_x=45)
    resting = Mesh(tilted.verts + np.array([0, 0, 1.0 - tilted.verts[:, 2].min()]),
                   list(tilted.faces), set())
    assert not self_intersects(join(box(), resting), tol)    # edge down on a face


def test_known_limit_aligned_overlap_is_left_to_the_hidden_triangle_gate():
    # Boxes shifted along one axis overlap in volume but never cross each other's planes
    # (coplanar faces only). self_intersects does not see this; the M1 hidden-triangle gate does.
    from polyzero.judge.checks import self_intersects
    assert not self_intersects(join(box(), box(at=(0.5, 0, 0))), CFG["intersect_tol_m"])


def test_gate_cache_never_goes_stale_when_cfg_changes():
    import copy
    parts = build(ir.load(LAMP), CFG)
    prog = ir.load(LAMP)
    assert check(parts, prog, CFG, hidden=False) == []          # fills the cache with default cfg
    strict = copy.deepcopy(CFG)
    strict["sliver_max_corner_deg"] = 1.0                      # every corner now too wide
    assert any(f.code == "sliver" for f in check(parts, prog, strict, hidden=False))
    loose_weld = copy.deepcopy(CFG)
    loose_weld["weld_distance_m"] = CFG["weld_distance_m"] * 2  # weld is part of the cache key
    check(parts, prog, loose_weld, hidden=False)
    assert check(parts, prog, CFG, hidden=False) == []


def test_gate_cache_key_is_a_content_digest():
    from polyzero.judge.checks import _key
    a = mesh(prim("box"))
    b = Mesh(a.verts.copy(), list(a.faces), set())
    assert _key(a) == _key(b) and isinstance(_key(a), bytes) and len(_key(a)) == 16
    b.verts[0, 0] += 1e-12
    assert _key(a) != _key(b)

