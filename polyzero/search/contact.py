"""Closest-point distances between parts, for the refinement's contact gap and snap (D31).

The floating gate needs surfaces within 1 mm; a silhouette pixel is 1-3 cm. The search therefore
gets the true gap as a slope (gap = weight of the minimum spanning tree over the floating gate's
connected components, so no component is special and no gap counts twice) and the snap moves a
part by the closest-point vector (gaps).
"""
import numpy as np

from ..judge.checks import _inverse, components

_CACHE, _CACHE_LIMIT = {}, 200_000
_CHUNK = 2_000_000  # speed only: point x triangle pairs per batch (memory cap)


def soup(part):
    """(t, 3, 3) triangles of a built part (fan triangulation, as in render.triangle_soup)."""
    faces = part.mesh.faces
    index = [[f[0], f[k], f[k + 1]] for f in faces for k in range(1, len(f) - 1)]
    return part.mesh.verts[np.array(index)]


def _point_to_triangles(points, tri):
    """Closest point on any triangle for each point: (distance (m,), closest points (m, 3))."""
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    p = points[:, None]
    normal = np.cross(b - a, c - a)
    nn = np.maximum((normal * normal).sum(1), 1e-30)
    foot = p - ((p - a) * normal).sum(2, keepdims=True) * normal / nn[:, None]
    inside = np.ones(foot.shape[:2], bool)
    for u, v in ((a, b), (b, c), (c, a)):
        inside &= (np.cross(v - u, foot - u) * normal).sum(2) >= 0
    options = [np.where(inside[..., None], foot, np.inf)]
    for u, v in ((a, b), (b, c), (c, a)):
        uv = v - u
        t = np.clip(((p - u) * uv).sum(2) / np.maximum((uv * uv).sum(1), 1e-30), 0, 1)
        options.append(u + t[..., None] * uv)
    q = np.stack(options)                                  # (4, m, k, 3)
    d = np.linalg.norm(q - p[None], axis=3)
    d = np.where(np.isfinite(d), d, np.inf)
    flat = d.transpose(1, 0, 2).reshape(len(points), -1)
    best = flat.argmin(1)
    which, k = np.divmod(best, d.shape[2])
    rows = np.arange(len(points))
    return flat[rows, best], q[which, rows, k]


def _box_distance(points, low, high):
    return np.linalg.norm(np.maximum(0, np.maximum(low - points, points - high)), axis=-1)


def _one_way(points, tri, bound):
    """Closest (distance, point, closest point) from points to triangles, considering only pairs
    that can beat `bound` (an upper bound on the answer)."""
    points = points[_box_distance(points, tri.reshape(-1, 3).min(0), tri.reshape(-1, 3).max(0)) <= bound]
    if not len(points):
        return np.inf, None, None
    low, high = points.min(0), points.max(0)
    gap = np.linalg.norm(np.maximum(0, np.maximum(tri.min(1) - high, low - tri.max(1))), axis=1)
    tri = tri[gap <= bound]
    if not len(tri):
        return np.inf, None, None
    best = (np.inf, None, None)
    step = max(1, _CHUNK // len(tri))
    for i in range(0, len(points), step):
        d, q = _point_to_triangles(points[i:i + step], tri)
        j = int(d.argmin())
        if d[j] < best[0]:
            best = (float(d[j]), points[i + j], q[j])
    return best


def closest(a, b):
    """Smallest distance between two triangle sets (vertex-to-triangle both ways):
    (distance, vector from a's point to b's point). Pruned by the nearest vertex pair (an upper
    bound) and bounding boxes; the result is the same as testing every vertex-triangle pair
    (edge-edge minima, e.g. crossed beams, are not measured: an upper bound, fine for the slope)."""
    pa, pb = np.unique(a.reshape(-1, 3), axis=0), np.unique(b.reshape(-1, 3), axis=0)
    bound = np.inf
    step = max(1, _CHUNK // len(pb))
    for i in range(0, len(pa), step):
        diff = pa[i:i + step, None] - pb[None]
        bound = min(bound, float(np.sqrt((diff * diff).sum(2).min())))
    bound = bound * (1 + 1e-9) + 1e-12
    best = (np.inf, None)
    for x, y, sign in ((pa, b, 1.0), (pb, a, -1.0)):
        d, p, q = _one_way(x, y, bound)
        if d < best[0]:
            best = (d, sign * (q - p))
    return best


def _closest_parts(pa, pb, sa, sb):
    """closest() between two built parts, cached by their pre-pose meshes and relative placement
    when both come from a cached build (the compass moves one part at a time)."""
    if pa.key is None or pb.key is None:
        return closest(sa, sb)
    relative = np.round(_inverse(pa.place) @ pb.place, 9) + 0.0  # -0.0 -> 0.0 (same key)
    key = (pa.key, pb.key, relative.tobytes())
    if key not in _CACHE:
        d, v = closest(sa, sb)
        if len(_CACHE) >= _CACHE_LIMIT:
            _CACHE.clear()
        _CACHE[key] = (d, None if v is None else pa.place[:3, :3].T @ v)  # in a's pre-pose frame
    d, v = _CACHE[key]
    return d, None if v is None else pa.place[:3, :3] @ v


def _box_gap(a, b):
    la, ha = a.reshape(-1, 3).min(0), a.reshape(-1, 3).max(0)
    lb, hb = b.reshape(-1, 3).min(0), b.reshape(-1, 3).max(0)
    return float(np.linalg.norm(np.maximum(0, np.maximum(lb - ha, la - hb))))


def _between(ga, gb, parts, soups):
    """Closest distance between two groups of part indices, pruned by bounding-box gap."""
    best = np.inf
    for lower, i, j in sorted((_box_gap(soups[i], soups[j]), i, j) for i in ga for j in gb):
        if lower >= best:
            break
        best = min(best, _closest_parts(parts[i], parts[j], soups[i], soups[j])[0])
    return best


def component_gap(parts, cfg):
    """Total gap that keeps the model in pieces: weight of the minimum spanning tree (Kruskal)
    over the floating gate's connected components, edge = closest surface distance. 0 if whole."""
    groups = components(parts, cfg)
    if len(groups) < 2:
        return 0.0
    soups = [soup(p) for p in parts]
    edges = sorted((_between(groups[i], groups[j], parts, soups), i, j)
                   for i in range(len(groups)) for j in range(i + 1, len(groups)))
    root = list(range(len(groups)))

    def find(i):
        while root[i] != i:
            i = root[i]
        return i

    total = 0.0
    for d, i, j in edges:
        if find(i) != find(j):
            root[find(j)] = find(i)
            total += d
    return total


def gaps(parts, floating):
    """For each floating part name: (distance to the nearest non-floating part, vector from it to
    that part, that part's name). Used by the snap. Parts are pruned by bounding-box gap."""
    soups = {p.name: soup(p) for p in parts}
    by_name = {p.name: p for p in parts}
    main = [p.name for p in parts if p.name not in floating]
    out = {}
    for f in floating:
        best = (np.inf, None, None)
        for m in sorted(main, key=lambda m: _box_gap(soups[f], soups[m])):
            if _box_gap(soups[f], soups[m]) >= best[0]:
                break
            d, v = _closest_parts(by_name[f], by_name[m], soups[f], soups[m])
            if d < best[0]:
                best = (d, v, m)
        out[f] = best
    return out
