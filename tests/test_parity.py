"""The parity comparison itself: it must notice disagreements (no Blender needed)."""
import numpy as np

from helpers import CFG, mesh, prim
from polyzero.blender.parity import _compare_part, _shells
from polyzero.kernel import PartMesh


def blender_view(m, **over):
    """What Blender would report for mesh m."""
    got = {"name": "p", "parent": None, "matrix": np.eye(4).tolist(), "verts": m.verts.tolist(),
           "faces": [list(f) for f in m.faces], "seams": sorted(list(e) for e in m.seams),
           "shells": [[v, c.tolist()] for v, c in _shells(m)],
           "areas": [m.area(f) for f in m.faces],
           "bad_edges": False, "bad_verts": False, "flipped": 0}
    return {**got, **over}


def compare(m, got, codes, accepted=False):
    part = PartMesh("p", None, 0, m, np.eye(4))
    return _compare_part(part, codes, got, accepted, CFG["parity_tolerance"])


def open_box():
    m = mesh(prim())
    m.faces.pop()
    return m


def test_blender_must_agree_a_rejected_mesh_is_broken():
    m = open_box()
    assert compare(m, blender_view(m, bad_edges=False), ["non_manifold_edge"]) == ["oracle_edges"]
    assert compare(m, blender_view(m, bad_edges=True), ["non_manifold_edge"]) == []


def test_a_moved_vertex_is_reported():
    m = mesh(prim())
    got = blender_view(m)
    got["verts"][0][0] += 0.01
    assert compare(m, got, []) == ["positions"]


def test_a_reordered_face_is_reported():
    m = mesh(prim())
    got = blender_view(m)
    got["faces"][0] = got["faces"][0][1:] + got["faces"][0][:1]
    assert compare(m, got, []) == ["faces"]


def two_shells():
    a, b = mesh(prim()), mesh(prim())
    b.verts = b.verts + [3.0, 0, 0]
    from polyzero.kernel.mesh import combine
    return combine([a, b])


def test_matching_shells_pass_in_any_order():
    m = two_shells()
    got = blender_view(m)
    got["shells"].reverse()
    assert compare(m, got, [], accepted=True) == []


def test_a_wrong_shell_volume_is_reported_even_if_the_total_matches():
    m = two_shells()
    got = blender_view(m)
    got["shells"][0][0] += 0.2
    got["shells"][1][0] -= 0.2
    assert compare(m, got, [], accepted=True) == ["volume"]
