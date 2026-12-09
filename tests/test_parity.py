"""The parity comparison itself: it must notice disagreements (no Blender needed)."""
import numpy as np

from helpers import CFG, mesh, prim
from polyzero.blender.parity import _compare_part
from polyzero.kernel import PartMesh


def blender_view(m, **over):
    """What Blender would report for mesh m."""
    got = {"name": "p", "parent": None, "matrix": np.eye(4).tolist(), "verts": m.verts.tolist(),
           "faces": [list(f) for f in m.faces], "seams": sorted(list(e) for e in m.seams),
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
