"""M1.3 hidden-geometry gate (D27): stops the search burying parts inside others.

A triangle is hidden if no pixel of any view that it faces shows it. A hidden triangle is excused
where it lies within weld distance of another shell (an honest contact face); the rest is "bad".
Any buried solid is at least 2 mm thick (sliver rule), so its far faces are never within 1 mm of
another surface and always count. Needs torch (the id-buffer comes from render.raster).
"""
import numpy as np

from ..render import camera_rig, frame, rasterise, triangle_soup
from ..render.rig import _view, project

# 7 fixed interior points per triangle
BARY = np.array([[1 / 3, 1 / 3, 1 / 3], [.6, .2, .2], [.2, .6, .2], [.2, .2, .6],
                 [.2, .4, .4], [.4, .2, .4], [.4, .4, .2]])


def shells(soup, weld):
    """Shell index per triangle: connected pieces of one part (vertices welded at `weld`)."""
    tri, n = soup["verts"], len(soup["verts"])
    key = np.round(tri.reshape(-1, 3) / weld).astype(np.int64)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.reshape(n, 3)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    first = {}
    for t in range(n):
        for v in inv[t]:
            k = (soup["part"][t], v)
            if k in first:
                parent[find(t)] = find(first[k])
            else:
                first[k] = t
    return np.unique([find(t) for t in range(n)], return_inverse=True)[1]


def _distance(points, tri):
    """Smallest distance from each of m points to a set of k triangles: (m,)."""
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    p = points[:, None]
    normal = np.cross(b - a, c - a)
    nn = np.maximum((normal * normal).sum(1), 1e-30)
    ap = p - a
    height = (ap * normal).sum(2) / np.sqrt(nn)
    foot = p - (ap * normal).sum(2, keepdims=True) * normal / nn[:, None]
    inside = np.ones(height.shape, bool)
    for x, y in ((a, b), (b, c), (c, a)):
        inside &= (np.cross(y - x, foot - x) * normal).sum(2) >= 0

    def segment(x, y):
        xy = y - x
        t = np.clip(((p - x) * xy).sum(2) / np.maximum((xy * xy).sum(1), 1e-30), 0, 1)
        return np.linalg.norm(p - (x + t[..., None] * xy), axis=2)

    edge = np.minimum(np.minimum(segment(a, b), segment(b, c)), segment(c, a))
    return np.where(inside, np.abs(height), edge).min(1)


def _winding(points, tri):
    """Generalised winding number of a closed triangle set around each point: (m,)."""
    a, b, c = (tri[None, :, i] - points[:, None] for i in range(3))
    la, lb, lc = (np.linalg.norm(x, axis=2) for x in (a, b, c))
    det = np.einsum("mkj,mkj->mk", a, np.cross(b, c))
    den = (la * lb * lc + np.einsum("mkj,mkj->mk", a, b) * lc
           + np.einsum("mkj,mkj->mk", b, c) * la + np.einsum("mkj,mkj->mk", c, a) * lb)
    return (2 * np.arctan2(det, den)).sum(1) / (4 * np.pi)


def _areas(tri):
    return np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1) / 2


def views_for(soup, cfg):
    """The 11 rig views plus 8 low orbit views, framed from the candidate itself."""
    h = cfg["hidden"]
    centre, radius = frame(soup["verts"].reshape(-1, 3))
    views = camera_rig(cfg, centre, radius)
    half = radius * cfg["render"]["frame_margin"]
    count = cfg["render"]["orbit_views"]
    return views + [_view(f"low_{k}", 360.0 * k / count, h["low_orbit_elevation_deg"], centre, half)
                    for k in range(count)]


def visible(soup, views, res, cfg, dev=None):
    """Bool per triangle: seen in a pixel of a view it faces, or sub-pixel and not occluded."""
    tri, n = soup["verts"], len(soup["verts"])
    depth, ids = rasterise(soup, views, res, cfg, dev)
    depth, ids = depth.cpu().numpy(), ids.cpu().numpy()
    seen = np.zeros(n, bool)
    for k, v in enumerate(views):
        u = np.unique(ids[k])
        u = u[u >= 0]
        seen[u[soup["normal"][u] @ v["back"] > 0]] = True
    centroid = tri.mean(1)
    px, py, pz = project(centroid, views, res)
    for k, v in enumerate(views):
        corners = project(tri.reshape(-1, 3), [v], res)
        x, y = corners[0][0].reshape(n, 3), corners[1][0].reshape(n, 3)
        small = np.abs((x[:, 1] - x[:, 0]) * (y[:, 2] - y[:, 0])
                       - (x[:, 2] - x[:, 0]) * (y[:, 1] - y[:, 0])) / 2 < cfg["hidden"]["subpixel_area_px2"]
        inside = (px[k] >= 0) & (px[k] < res) & (py[k] >= 0) & (py[k] < res)
        zb = depth[k][np.clip(py[k].astype(int), 0, res - 1), np.clip(px[k].astype(int), 0, res - 1)]
        seen |= (soup["normal"] @ v["back"] > 0) & small & inside & (pz[k] <= zb + cfg["hidden"]["depth_eps_px"] * 2 * v["half"] / res)
    return seen


def measure(parts, cfg, dev=None):
    """dict: area (whole-model bad-hidden fraction), shell (worst shell fraction, part name),
    overlap (worst same-part overlap fraction, part name)."""
    h, weld = cfg["hidden"], cfg["weld_distance_m"]
    soup = triangle_soup(parts)
    tri, n = soup["verts"], len(soup["verts"])
    area = _areas(tri)
    shell = shells(soup, weld)
    seen = visible(soup, views_for(soup, cfg), h["res"], cfg, dev)
    bad = np.zeros(n)
    unseen = np.nonzero(~seen)[0]
    for s in np.unique(shell[unseen]):  # vectorised per shell (same result as per triangle)
        mine = unseen[shell[unseen] == s]
        points = np.einsum("bk,tkj->tbj", BARY, tri[mine]).reshape(-1, 3)
        near = np.zeros(len(points), bool)
        other = tri[shell != s]
        if len(other):  # only triangles that can come within weld of these points
            low, high = points.min(0) - weld, points.max(0) + weld
            keep = (other.min(1) <= high).all(1) & (other.max(1) >= low).all(1)
            other = other[keep]
        if len(other):
            step = max(1, int(h["chunk_pairs"] // len(other)))
            for i in range(0, len(points), step):
                near[i:i + step] = _distance(points[i:i + step], other) <= weld
        bad[mine] = (~near).reshape(len(mine), len(BARY)).mean(1)
    weight = area * bad
    worst, worst_part = 0.0, None
    for s in np.unique(shell):
        pick = shell == s
        share = weight[pick].sum() / max(area[pick].sum(), 1e-30)
        if share > worst:
            worst, worst_part = share, parts[soup["part"][pick][0]].name
    over, over_part = 0.0, None
    for i, part in enumerate(parts):
        mine = np.nonzero(soup["part"] == i)[0]
        kinds = np.unique(shell[mine])
        if len(kinds) < 2:
            continue
        hit = np.zeros((len(mine), len(BARY)), bool)
        for s in kinds:  # vectorised per (shell, other shell) pair (same result as per triangle)
            rows = np.nonzero(shell[mine] != s)[0]
            other = tri[shell == s]
            o_low, o_high = other.reshape(-1, 3).min(0) - weld, other.reshape(-1, 3).max(0) + weld
            points = np.einsum("bk,tkj->tbj", BARY, tri[mine[rows]]).reshape(-1, 3)
            # a point outside the other shell's box has winding 0 there: it cannot count
            box = ((points >= o_low) & (points <= o_high)).all(1)
            inside = np.zeros(len(points), bool)
            pick = np.nonzero(box)[0]
            step = max(1, int(h["chunk_pairs"] // len(other)))
            for i in range(0, len(pick), step):
                q = points[pick[i:i + step]]
                inside[pick[i:i + step]] = (_winding(q, other) > 0.5) & (_distance(q, other) > weld)
            hit[rows] |= inside.reshape(len(rows), len(BARY))
        covered = float((area[mine] * hit.mean(1)).sum())
        share = covered / max(area[mine].sum(), 1e-30)
        if share > over:
            over, over_part = share, part.name
    return {"area": float(weight.sum() / max(area.sum(), 1e-30)), "shell": float(worst),
            "shell_part": worst_part, "overlap": float(over), "overlap_part": over_part}


def hidden_failures(parts, cfg, dev=None):
    from .checks import Failure
    if not parts:
        return []
    h = cfg["hidden"]
    m = measure(parts, cfg, dev)
    out = []
    if m["area"] > h["max_area_fraction"]:
        out.append(Failure("hidden_area", None, f"{m['area']:.1%} > {h['max_area_fraction']:.0%}"))
    if m["shell"] > h["max_shell_fraction"]:
        out.append(Failure("hidden_part", m["shell_part"],
                           f"{m['shell']:.1%} > {h['max_shell_fraction']:.0%}"))
    if m["overlap"] > h["max_same_part_overlap"]:
        out.append(Failure("self_intersection", m["overlap_part"], "shell overlap"))
    return out
