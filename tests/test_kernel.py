import random
from pathlib import Path

import numpy as np
import pytest

from helpers import (CFG, box_of, closed, mesh, part, prim, program, volume, xform)
from polyzero import ir
from polyzero.ir.random_program import random_program
from polyzero.kernel import KernelError, build, ops, selectors
from polyzero.kernel.mesh import Mesh

LAMP = Path(__file__).parent / "data" / "street_lamp.yaml"
TYPES = ["box", "wedge", "cyl", "cone", "uvsphere", "icosphere", "torus"]
SEGMENTED = ("cyl", "cone", "uvsphere", "torus")


def approx(x):
    return pytest.approx(x, abs=1e-9)


@pytest.mark.parametrize("n", [3, 4, 5, 16])
@pytest.mark.parametrize("kind", TYPES)
def test_prim_fills_its_size_and_is_closed(kind, n):
    size = (2.0, 3.0, 0.5)
    m = mesh(prim(kind, size, **({"segments": n} if kind in SEGMENTED else {})))
    low, high = box_of(m)
    assert low == approx([-1, -1.5, 0])
    assert high == approx([1, 1.5, 0.5])
    assert closed(m) and volume(m) > 0


@pytest.mark.parametrize("op, verts, faces", [
    (prim("box"), 8, 6),
    (prim("wedge"), 6, 5),
    (prim("cyl", segments=7), 14, 9),
    (prim("cone", segments=7), 8, 8),
    (prim("uvsphere", segments=8, rings=4), 26, 32),
    (prim("icosphere", subdiv=1), 42, 80),
    (prim("icosphere", subdiv=2), 162, 320),
    (prim("torus", segments=6, minor_segments=5), 30, 30),
])
def test_prim_counts(op, verts, faces):
    m = mesh(op)
    assert (len(m.verts), len(m.faces)) == (verts, faces)


@pytest.mark.parametrize("op, expected", [
    (prim("box", (2, 3, 4)), 24),
    (prim("wedge", (2, 3, 4)), 12),
    (prim("cyl", (2, 3, 4), segments=4), 24),
    (prim("cone", (2, 3, 4), segments=4), 8),
])
def test_prim_volume(op, expected):
    assert volume(mesh(op)) == approx(expected)


@pytest.mark.parametrize("n", [3, 5, 16])
def test_a_flat_side_faces_minus_y(n):
    assert selectors.faces(mesh(prim("cyl", segments=n)), "side_-y", CFG)


def test_prims_emit_seams():
    for kind in TYPES:
        assert mesh(prim(kind)).seams, kind


def test_xform_order_is_scale_rotate_translate():
    m = mesh(prim("box", (2, 1, 1)),
             xform(scale=(1, 3, 1), rotate=(0, 0, 90), translate=(10, 0, 0)))
    low, high = box_of(m)
    assert low == approx([8.5, -1, 0]) and high == approx([11.5, 1, 1])


def test_rotation_is_xyz_euler():
    m = mesh(prim(), xform(translate=(5, 0, 0)), xform(rotate=(90, 0, 90)))
    low, high = box_of(m)
    assert (low + high) / 2 == approx([0.5, 5, 0])


def test_face_and_edge_selector_counts():
    box = mesh(prim())
    assert [len(selectors.faces(box, s, CFG))
            for s in ("top", "bottom", "side", "side_+x", "all")] == [1, 1, 4, 1, 6]
    assert [len(selectors.edges(box, s, CFG))
            for s in ("top_ring", "bottom_ring", "ring_0", "all")] == [4, 4, 4, 12]
    cut = mesh(prim(), {"loopcut": {"axis": "z", "position": 0.5}})
    assert len(selectors.edges(cut, "ring_1", CFG)) == 4


@pytest.mark.parametrize("op", [
    {"bevel": {"edges": "ring_5", "width": 0.1}},
    {"extrude": {"faces": "top", "distance": 0.1}},
], ids=["ring_out_of_range", "cone_has_no_top"])
def test_empty_selection_is_a_dropped_no_op(op):  # D22
    before = mesh(prim("cone"))
    after = mesh(prim("cone"), op)
    assert after.faces == before.faces and np.array_equal(after.verts, before.verts)


def extrude(faces, distance, **extra):
    return {"extrude": {"faces": faces, "distance": distance, **extra}}


@pytest.mark.parametrize("op, vol, faces", [
    (extrude("top", 0.5), 1.5, 10),
    (extrude("top", 0.5, inset=0.1), 1.32, 14),
    (extrude("top", -0.5, inset=0.2), 0.82, 14),
    (extrude("side", 0.5, mode="individual"), 3.0, 22),
    (extrude("side", 0.5), 4.0, 14),
], ids=["cap", "cap_inset", "recess", "individual", "band"])
def test_extrude(op, vol, faces):
    m = mesh(prim(), op)
    assert closed(m)
    assert volume(m) == approx(vol)
    assert len(m.faces) == faces


@pytest.mark.parametrize("ops_, code", [
    ([prim(), extrude("top", -0.5)], "fold"),
    ([prim("wedge", (1, 1, 0.02)), extrude("all", 0.01)], "miter_limit"),
], ids=["fold_back", "spike"])
def test_extrude_errors(ops_, code):
    with pytest.raises(KernelError) as e:
        mesh(*ops_)
    assert e.value.code == code


def test_inset():
    m = mesh(prim(), {"inset": {"faces": "top", "width": 0.1}})
    assert closed(m) and volume(m) == approx(1)
    areas = sorted(m.area(f) for f in m.faces)
    assert any(a == approx(0.64) for a in areas)
    wide = mesh(prim(), {"inset": {"faces": "top", "width": 0.6}})  # D22: clamped
    assert closed(wide) and volume(wide) == approx(1)
    top = max(wide.faces, key=lambda f: wide.points(f)[:, 2].mean())
    assert wide.area(top) == pytest.approx(0.55 ** 2, rel=1e-2)  # widest is 0.5 wide; we use 0.45 of it


def bevel(edges, width, segments=1):
    return {"bevel": {"edges": edges, "width": width, "segments": segments}}


@pytest.mark.parametrize("ops_, verts, faces", [
    ([prim(), bevel("all", 0.1)], 24, 26),
    ([prim(), bevel("all", 0.1, 2)], 56, 78),
    ([prim("cyl", segments=8), bevel("top_ring", 0.1)], 24, 18),
    ([prim("cyl", segments=8), bevel("top_ring", 0.1, 2)], 32, 26),
], ids=["box_1", "box_2", "ring_1", "ring_2"])
def test_bevel(ops_, verts, faces):
    m = mesh(*ops_)
    assert closed(m)
    assert 0 < volume(m) < volume(mesh(ops_[0]))
    assert (len(m.verts), len(m.faces)) == (verts, faces)


def test_bevel_width_is_measured_in_the_face():
    m = mesh(prim(), bevel("top_ring", 0.1))
    top = max(m.faces, key=lambda f: m.verts[list(f), 2].mean())
    assert m.area(top) == approx(0.64)


def test_bevel_errors():
    box = mesh(prim())
    with pytest.raises(KernelError):
        ops.bevel(box, {next(iter(selectors.edges(box, "all", CFG)))}, 0.1, 1, CFG)
    assert closed(mesh(prim(), bevel("all", 0.6)))  # D22: clamped


def test_loopcut():
    cut = {"loopcut": {"axis": "z", "position": 0.5}}
    m = mesh(prim(), cut)
    assert closed(m) and volume(m) == approx(1)
    assert (len(m.verts), len(m.faces)) == (12, 10)
    with pytest.raises(KernelError):
        mesh(prim(), cut, cut)


def test_taper():
    m = mesh(prim(), {"taper": {"axis": "z", "factor": 0.5}})
    top = m.verts[m.verts[:, 2] > 0.5]
    assert np.abs(top[:, :2]).max() == approx(0.25)
    assert np.abs(m.verts[:, :2]).max() == approx(0.5)
    assert volume(m) == approx(1.75 / 3)


@pytest.mark.parametrize("shift, half_width, vol", [
    (0.2, 0.7, 1.4),  # crosses the plane
    (0.5, 1.0, 2.0),  # touches it
    (2.0, 2.5, 2.0),  # clear of it
])
def test_mirror_op(shift, half_width, vol):
    m = mesh(prim(), xform(translate=(shift, 0, 0)), {"mirror": {"axis": "x"}})
    low, high = box_of(m)
    assert (low[0], high[0]) == approx((-half_width, half_width))
    assert closed(m) and volume(m) == approx(vol)


def test_linear_array():
    m = mesh(prim(), {"array": {"mode": "linear", "count": 3, "offset": [2, 0, 0]}})
    low, high = box_of(m)
    assert (low[0], high[0]) == approx((-0.5, 4.5))
    assert volume(m) == approx(3)


@pytest.mark.parametrize("count, angle, centres", [
    (4, 360, [(2, 0), (0, 2), (-2, 0), (0, -2)]),
    (3, 180, [(2, 0), (0, 2), (-2, 0)]),
])
def test_radial_array(count, angle, centres):
    m = mesh(prim(), xform(translate=(2, 0, 0)),
             {"array": {"mode": "radial", "count": count, "axis": "z", "angle": angle}})
    got = m.verts.reshape(count, 8, 3).mean(axis=1)[:, :2]
    assert got == approx(np.array(centres, dtype=float))


def test_children_inherit_translate_and_rotate_but_not_scale():
    parts = build(program(
        part("p", [prim(), xform(scale=(2, 2, 2), rotate=(0, 0, 90), translate=(0, 0, 1))]),
        part("c", [prim(), xform(translate=(1, 0, 0))], parent="p")), CFG)
    child = parts[1]
    low, high = box_of(child.mesh)
    assert (low + high) / 2 == approx([0, 1, 1.5])
    assert high - low == approx([1, 1, 1])
    assert child.frame[:3, 3] == approx([0, 1, 1])


def test_part_mirror_copies_the_subtree():
    parts = build(program(
        part("a", [prim(), xform(translate=(2, 0, 0))], mirror="x"),
        part("b", [prim(), xform(translate=(0, 0, 1))], parent="a")), CFG)
    assert [(p.name, p.parent) for p in parts] == [
        ("a", None), ("a.mirror_x", None), ("b", "a"), ("b.mirror_x", "a.mirror_x")]
    copy = parts[3]
    assert np.linalg.det(copy.frame[:3, :3]) == approx(1)
    assert volume(copy.mesh) == approx(1) and closed(copy.mesh)
    low, high = box_of(copy.mesh)
    assert (low + high) / 2 == approx([-2, 0, 1.5])


def test_parts_are_ordered_by_depth_then_name():
    parts = build(program(part("c"), part("a", parent="c"), part("b")), CFG)
    assert [p.name for p in parts] == ["b", "c", "a"]


def test_street_lamp_builds():
    parts = build(ir.load(LAMP), CFG)
    assert [p.name for p in parts] == ["base", "pole"]
    assert all(closed(p.mesh) for p in parts)


def test_random_programs_keep_the_mesh_invariants():
    rng = random.Random(0)
    built = 0
    for _ in range(200):
        p = random_program(rng, CFG)
        assert ir.validate(p, CFG) == []
        try:
            first = build(p, CFG)
        except KernelError:
            continue
        built += 1
        for a, b in zip(first, build(p, CFG)):
            m = a.mesh
            assert np.array_equal(m.verts, b.mesh.verts) and m.faces == b.mesh.faces
            used = {i for f in m.faces for i in f}
            assert used == set(range(len(m.verts)))
            for f in m.faces:
                assert len(set(f)) == len(f) >= 3
                assert m.is_flat_and_convex(f, CFG["planar_tol_m"])
    assert built >= 100, built


@pytest.mark.parametrize("turn", [7.5, 22.5, 37.5, 52.5])
@pytest.mark.parametrize("kind", TYPES)
def test_mirror_welds_cut_vertices(kind, turn):
    m = mesh(prim(kind), xform(rotate=(0, 0, turn), translate=(0.13, 0, 0)),
             {"mirror": {"axis": "x"}})
    assert closed(m)


def test_extrude_pinched_region_is_an_error():
    cuts = [{"loopcut": {"axis": a, "position": p}} for a, p in
            (("x", 1 / 3), ("x", 2 / 3), ("y", 1 / 3), ("y", 2 / 3))]
    m = mesh(prim("box", (3, 3, 1)), *cuts)
    # 3x3 grid on top; the picked cells (0,1) and (1,2) meet only at one corner
    picked = {(0, 0), (1, 0), (2, 0), (2, 1), (2, 2), (1, 2), (0, 1)}
    chosen = [i for i in selectors.faces(m, "top", CFG)
              if tuple(np.floor(m.points(m.faces[i]).mean(axis=0)[:2] + 1.5).astype(int))
              in picked]
    assert len(chosen) == 7
    with pytest.raises(KernelError) as e:
        ops.extrude(m, chosen, 0.2, "region", CFG)
    assert e.value.code == "pinched_region"


@pytest.mark.parametrize("ops_", [
    # two coplanar halves of the top, extruded one by one: walls back to back
    [prim(), {"loopcut": {"axis": "x", "position": 0.5}},
     extrude("top", 0.2, mode="individual")],
    # copies that land exactly on each other
    [prim(), {"array": {"mode": "radial", "count": 4, "axis": "z"}}],
    [prim(), {"array": {"mode": "linear", "count": 3, "offset": [0, 0, 2]}},
     {"array": {"mode": "linear", "count": 2, "offset": [0, 0, 2]}}],
], ids=["back_to_back_walls", "radial_on_axis", "repeated_array"])
def test_coincident_faces_are_an_error(ops_):
    with pytest.raises(KernelError) as e:
        mesh(*ops_)
    assert e.value.code == "coincident_faces"


def test_recess_through_the_far_side_is_an_error():
    # the slope is thinner than the recess is deep: the floor would pierce the bottom
    with pytest.raises(KernelError) as e:
        mesh(prim("wedge", (0.95, 0.93, 1.12)),
             extrude("side_-y", -0.14, inset=0.06))
    assert e.value.code == "pierce"


def test_clamped_inset_is_deterministic():
    ops_ = {"inset": {"faces": "top", "width": 0.6}}
    assert np.array_equal(mesh(prim(), ops_).verts, mesh(prim(), ops_).verts)


def test_clamp_below_the_floor_is_a_dropped_no_op():
    thin = prim(size=[0.02, 0.02, 1.0])  # widest inset is under 0.01, so 0.45x is under 5 mm
    before = mesh(thin)
    after = mesh(thin, {"inset": {"faces": "top", "width": 0.5}})
    assert after.faces == before.faces and np.array_equal(after.verts, before.verts)


def test_extrude_with_too_wide_inset_is_clamped():
    m = mesh(prim(), {"extrude": {"faces": "top", "distance": 0.2, "inset": 0.9}})
    assert closed(m) and volume(m) > 1


# --- bevel corners with several unselected edges (pre-M1 #3) ---
@pytest.mark.parametrize("segments", [1, 2])
@pytest.mark.parametrize("ring", ["ring_1", "top_ring", "bottom_ring"])
def test_bevel_ring_on_icosphere_sound_or_clean_refusal(ring, segments):
    base = mesh(prim("icosphere", size=(1, 1, 1), subdiv=2))
    try:
        m = mesh(prim("icosphere", size=(1, 1, 1), subdiv=2), bevel(ring, 0.02, segments))
    except KernelError as e:
        assert e.code in {"bevel_complex_corner", "bevel_too_wide", "empty_selection",
                          "bevel_open_end"}
        return
    assert closed(m)
    assert 0 < volume(m) <= volume(base) + 1e-9


def test_bevel_icosphere_latitude_ring_actually_builds():
    base = mesh(prim("icosphere", size=(1, 1, 1), subdiv=2))
    m = mesh(prim("icosphere", size=(1, 1, 1), subdiv=2), bevel("top_ring", 0.02, 1))
    assert closed(m) and len(m.verts) > len(base.verts)
    assert volume(m) < volume(base)


def _sides_extruded():
    return mesh(prim(), {"extrude": {"faces": "side", "distance": 0.2, "mode": "individual"}})


def test_bevel_corner_with_flat_quads_builds():
    # each top corner has 2 unselected edges and quad faces; by symmetry they stay flat
    base = _sides_extruded()
    m = mesh(prim(), {"extrude": {"faces": "side", "distance": 0.2, "mode": "individual"}},
             bevel("top_ring", 0.02, 1))
    assert closed(m) and 0 < volume(m) < volume(base)


def test_bevel_corner_whose_quad_would_bend_is_refused():
    m = _sides_extruded()
    verts = m.verts.copy()
    verts[4, 2] += 0.05  # lift one corner so its quads are no longer flat after the slide
    with pytest.raises(KernelError) as e:
        ops.bevel(Mesh(verts, m.faces, m.seams), selectors.edges(m, "top_ring", CFG), 0.02, 1, CFG)
    assert (e.value.code, e.value.detail) == ("bevel_complex_corner", "face would bend")


def test_bevel_corner_with_spread_out_edges_is_refused():
    m = mesh(prim("icosphere", size=(1, 1, 1), subdiv=2))
    verts = m.verts + np.random.default_rng(0).normal(0, 0.12, m.verts.shape)
    with pytest.raises(KernelError) as e:
        ops.bevel(Mesh(verts, m.faces, m.seams), selectors.edges(m, "top_ring", CFG), 0.01, 1, CFG)
    assert (e.value.code, e.value.detail) == ("bevel_complex_corner", "edges spread too wide")


def test_bevel_complex_corner_refuses_when_edges_cancel(monkeypatch):
    # a corner whose unselected edges point in opposite directions has no sensible slide direction
    m = mesh(prim("icosphere", size=(1, 1, 1), subdiv=2))
    monkeypatch.setattr(ops.np, "sum", lambda a, axis=None: np.zeros(3))
    with pytest.raises(KernelError) as e:
        ops.bevel(m, selectors.edges(m, "top_ring", CFG), 0.02, 1, CFG)
    assert (e.value.code, e.value.detail) == ("bevel_complex_corner", "edges cancel out")
