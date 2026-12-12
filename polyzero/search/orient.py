"""M1.8 step 2 (D40, advisor): oriented prims for rods and discs, from the voxels only (blind-legal).

A blob's principal axes (PCA of its voxel centres, eigenvalues l1 >= l2 >= l3) give a candidate
prim axis: a rod (sqrt(l1/l2) >= orient.min_elong) along e1, a disc (sqrt(l2/l3) >= orient.min_flat)
along e3. Round prims (cyl, cone) are offered when that axis is >= orient.min_tilt_deg from z
(horizontal included, D38(8)); a box only when the axis is that far from every grid axis. The prim
is fitted in the local frame (z = the axis) by the same extents/shave/IoU rules as the upright
fit and written as prim + xform {rotate: XYZ Euler of R (kernel: R = Rz @ Ry @ Rx), translate}.
"""
import math

import numpy as np

from ..kernel.ops import rotation

Z = np.array([0.0, 0.0, 1.0])


def euler_xyz(r):
    """Rotation matrix -> XYZ Euler degrees [rx, ry, rz] with r = Rz @ Ry @ Rx (kernel convention)."""
    sy = -float(np.clip(r[2, 0], -1.0, 1.0))
    ry = math.asin(sy)
    if abs(math.cos(ry)) > 1e-9:
        rx = math.atan2(r[2, 1], r[2, 2])
        rz = math.atan2(r[1, 0], r[0, 0])
    else:  # gimbal lock (ry = +-90): put the whole turn about x
        rz = 0.0
        rx = math.atan2(-r[1, 2], r[1, 1])
    return [math.degrees(rx), math.degrees(ry), math.degrees(rz)]


def align_z(axis):
    """Smallest rotation taking world z onto `axis` (unit, any sign; the up-pointing sign is used)."""
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    if a[2] < 0:
        a = -a
    v = np.cross(Z, a)
    s, c = np.linalg.norm(v), float(np.dot(Z, a))
    if s < 1e-12:
        return np.eye(3)
    k = v / s
    kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + s * kx + (1 - c) * kx @ kx


def _angle_to(axis, ref):
    return math.degrees(math.acos(min(1.0, abs(float(np.dot(axis, ref))))))


def frames(pts, cfg):
    """Candidate local frames for a blob's voxel centres -> list of (kinds, R): R's columns are the
    local x, y, z in the world; `kinds` the prim types allowed in that frame."""
    o = cfg["orient"]
    if len(pts) < o["min_voxels"]:
        return []
    cov = np.cov((pts - pts.mean(0)).T)
    lam, vec = np.linalg.eigh(cov)  # ascending
    lam = np.maximum(lam[::-1], 1e-12)
    e1, e2, e3 = vec[:, 2], vec[:, 1], vec[:, 0]
    out = []
    for axis, side, ok in ((e1, e2, math.sqrt(lam[0] / lam[1]) >= o["min_elong"]),
                           (e3, e1, math.sqrt(lam[1] / lam[2]) >= o["min_flat"])):
        if not ok:
            continue
        axis = axis if axis[2] >= 0 else -axis
        kinds = []
        if _angle_to(axis, Z) >= o["min_tilt_deg"]:
            kinds += [k for k in o["round_prims"]]
        if min(_angle_to(axis, np.eye(3)[i]) for i in range(3)) >= o["min_tilt_deg"]:
            kinds.append("box")
        if not kinds:
            continue
        r_round = align_z(axis)
        x = side - np.dot(side, axis) * axis
        x = x / max(np.linalg.norm(x), 1e-12)
        r_box = np.stack([x, np.cross(axis, x), axis], 1)
        out.append(([k for k in kinds if k != "box"], r_round))
        if "box" in kinds:
            out.append((["box"], r_box))
    return [(k, r) for k, r in out if k]


def to_local(pts, r, origin):
    return (np.asarray(pts) - origin) @ r


def world_box(r, origin, lo, hi):
    """World axis-aligned bounds of the local box lo..hi."""
    corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    w = corners @ r.T + origin
    return w.min(0), w.max(0)


def xform_of(r, origin, lo, hi, decimals):
    """The prim's xform: rotate = Euler of R, translate = the world position of its local base centre."""
    base = np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]])
    move = origin + r @ base
    rot = [round(v, decimals) + 0.0 for v in euler_xyz(r)]
    assert np.allclose(rotation(rot), r, atol=10 ** -(decimals - 2)), "Euler round trip"
    return {"rotate": rot, "translate": [round(float(v), decimals) + 0.0 for v in move]}
