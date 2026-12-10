"""Hard-gate geometry checks. Standard library and numpy only.

Not covered in M0: self-intersection inside one part (e.g. overlapping array copies).
"""
from dataclasses import dataclass

import numpy as np

from ..kernel.mesh import EPS, _cross, corner_angles, edge, newell, pairs


@dataclass
class Failure:
    code: str
    part: str | None
    detail: str = ""


def _find(parent, i):
    while parent[i] != i:
        parent[i] = parent[parent[i]]
        i = parent[i]
    return i


def topology(mesh, weld):
    """Failure codes from connectivity alone."""
    codes = []
    if any(len(set(f)) != len(f) for f in mesh.faces):
        codes.append("repeated_vertex")
    if mesh.has_coincident_faces(weld):
        codes.append("duplicate_face")
    directed = {}
    for face in mesh.faces:
        for pair in pairs(face):
            directed[pair] = directed.get(pair, 0) + 1
    if any(n != 1 or directed.get((b, a), 0) != 1 for (a, b), n in directed.items()):
        codes.append("non_manifold_edge")
    around = {}
    for i, face in enumerate(mesh.faces):
        for v in face:
            around.setdefault(v, []).append(i)
    by_edge = mesh.edge_faces()
    for v, incident in around.items():
        parent = {i: i for i in incident}
        for i in incident:
            for a, b in pairs(mesh.faces[i]):
                if v in (a, b):
                    for j in by_edge[edge(a, b)]:
                        parent[_find(parent, i)] = _find(parent, j)
        if len({_find(parent, i) for i in incident}) > 1:
            codes.append("non_manifold_vertex")
            break
    return codes


def _shell_volumes(mesh):
    parent = list(range(len(mesh.faces)))
    for fs in mesh.edge_faces().values():
        for j in fs[1:]:
            parent[_find(parent, j)] = _find(parent, fs[0])
    volumes = {}
    v = mesh.verts - mesh.verts.mean(axis=0)  # centred: an open shell's volume then ignores rigid moves
    for i, face in enumerate(mesh.faces):
        total = sum(float(np.dot(v[face[0]], np.cross(v[face[k]], v[face[k + 1]])))
                    for k in range(1, len(face) - 1)) / 6
        root = _find(parent, i)
        volumes[root] = volumes.get(root, 0.0) + total
    return list(volumes.values())


def _face_shape(points, feature, cfg):
    """'zero_area', 'sliver' or None. Judges authored faces, so long thin ones pass."""
    normal = newell(points)
    lengths = np.linalg.norm(points - np.roll(points, 1, axis=0), axis=1)
    double_area = float(np.linalg.norm(normal))
    if double_area < max(feature ** 2, EPS):
        return "zero_area"
    if lengths.min() < feature:
        return "sliver"
    angles = corner_angles(points, normal)
    if max(angles) > cfg["sliver_max_corner_deg"]:
        return "sliver"
    if len(points) == 3:
        return "sliver" if double_area / lengths.max() < feature else None
    return "sliver" if min(angles) < cfg["sliver_min_corner_deg"] else None


def _segment_distance(p1, q1, p2, q2):
    d1, d2, r = q1 - p1, q2 - p2, p1 - p2
    a, e, f = d1 @ d1, d2 @ d2, d2 @ r
    c, b = d1 @ r, d1 @ d2
    denominator = a * e - b * b
    s = np.clip((b * f - c * e) / denominator, 0, 1) if denominator > EPS else 0.0
    t = (b * s + f) / e
    if t < 0:
        t, s = 0.0, np.clip(-c / a, 0, 1)
    elif t > 1:
        t, s = 1.0, np.clip((b - c) / a, 0, 1)
    return float(np.linalg.norm(p1 + d1 * s - p2 - d2 * t))


def _point_triangle(p, tri):
    """Distance from p to the triangle's inside, or inf if it projects outside."""
    n = np.cross(tri[1] - tri[0], tri[2] - tri[0])
    length = np.linalg.norm(n)
    if length < EPS:
        return np.inf
    n = n / length
    h = float((p - tri[0]) @ n)
    q = p - h * n
    for i in range(3):
        if np.cross(tri[(i + 1) % 3] - tri[i], q - tri[i]) @ n < 0:
            return np.inf
    return abs(h)


def _pierces(p, q, tri):
    n = np.cross(tri[1] - tri[0], tri[2] - tri[0])
    dp, dq = (p - tri[0]) @ n, (q - tri[0]) @ n
    if dp * dq >= 0:
        return False
    return _point_triangle(p + (q - p) * dp / (dp - dq), tri) < np.inf


def _triangles_touch(a, b, tol):
    for x, y in ((a, b), (b, a)):
        for i in range(3):
            if _point_triangle(x[i], y) <= tol or _pierces(x[i], x[(i + 1) % 3], y):
                return True
    return any(_segment_distance(a[i], a[(i + 1) % 3], b[j], b[(j + 1) % 3]) <= tol
               for i in range(3) for j in range(3))


def _edges_cross(a, b, tol):
    """(n, 3, 3) triangle pairs. True where an edge of a pierces b's interior, strictly."""
    n = np.cross(b[:, 1] - b[:, 0], b[:, 2] - b[:, 0])
    length = np.linalg.norm(n, axis=1)
    ok = length > EPS
    n = n / np.where(ok, length, 1)[:, None]
    hit = np.zeros(len(a), dtype=bool)
    for i in range(3):
        p, q = a[:, i], a[:, (i + 1) % 3]
        dp = np.einsum("ij,ij->i", p - b[:, 0], n)
        dq = np.einsum("ij,ij->i", q - b[:, 0], n)
        across = ok & (((dp > tol) & (dq < -tol)) | ((dp < -tol) & (dq > tol)))
        t = dp / np.where(across, dp - dq, 1)
        x = p + (q - p) * t[:, None]
        inside = across
        for k in range(3):
            edge = b[:, (k + 1) % 3] - b[:, k]
            edge_length = np.maximum(np.linalg.norm(edge, axis=1), EPS)
            side = np.einsum("ij,ij->i", np.cross(edge, x - b[:, k]), n) / edge_length
            inside = inside & (side > tol)
        hit |= inside
    return hit


def _plane_distances(tri, other):
    """Unit normal of `other`, and the signed distance of tri's three corners to its plane."""
    n = np.cross(other[:, 1] - other[:, 0], other[:, 2] - other[:, 0])
    n = n / np.maximum(np.linalg.norm(n, axis=1), EPS)[:, None]
    return n, np.einsum("pkj,pj->pk", tri - other[:, :1], n)


def _interval(tri, d, direction, tol):
    """Where a triangle meets the other's plane, as [low, high] along `direction`."""
    points, valid = [], []
    for k in range(3):
        p, q = tri[:, k], tri[:, (k + 1) % 3]
        dp, dq = d[:, k], d[:, (k + 1) % 3]
        t = dp / np.where(dp != dq, dp - dq, 1)
        points.append(p + (q - p) * t[:, None])
        valid.append(dp * dq < 0)
        points.append(p)  # a corner lying in the plane
        valid.append(np.abs(dp) <= tol)
    along = np.stack([np.einsum("pj,pj->p", pt, direction) for pt in points], axis=1)
    ok = np.stack(valid, axis=1)
    return np.where(ok, along, np.inf).min(axis=1), np.where(ok, along, -np.inf).max(axis=1)


def _surfaces_cross(a, b, tol):
    """Each triangle strictly straddles the other's plane and they overlap along the common line.

    Catches symmetric overlaps (copies, mirrors) whose crossings all land on triangle edges.
    Crossed ridges that touch at one point overlap in a single point, so they pass.
    """
    na, d_b = _plane_distances(b, a)  # b's corners against a's plane
    nb, d_a = _plane_distances(a, b)
    both = ((d_a.max(axis=1) > tol) & (d_a.min(axis=1) < -tol)
            & (d_b.max(axis=1) > tol) & (d_b.min(axis=1) < -tol))
    if not both.any():
        return False
    a, b, na, nb, d_a, d_b = a[both], b[both], na[both], nb[both], d_a[both], d_b[both]
    line = np.cross(na, nb)
    length = np.linalg.norm(line, axis=1)
    live = length > 1e-9
    if not live.any():
        return False
    a, b, d_a, d_b, line, length = a[live], b[live], d_a[live], d_b[live], line[live], length[live]
    line = line / length[:, None]
    lo_a, hi_a = _interval(a, d_a, line, tol)
    lo_b, hi_b = _interval(b, d_b, line, tol)
    return bool((np.minimum(hi_a, hi_b) - np.maximum(lo_a, lo_b) > tol).any())


def self_intersects(mesh, tol, chunk=256):
    """True if two triangles of one mesh cross each other (touching and shared edges are fine)."""
    index = np.array([(f[0], f[k], f[k + 1]) for f in mesh.faces for k in range(1, len(f) - 1)])
    tris = mesh.verts[index]
    # sweep along the longest axis: sort by low end, so each triangle only meets later ones
    axis = int(np.argmax(mesh.verts.max(axis=0) - mesh.verts.min(axis=0)))
    order = np.argsort(tris[:, :, axis].min(axis=1), kind="stable")
    index, tris = index[order], tris[order]
    low, high = tris.min(axis=1), tris.max(axis=1)
    reach = np.searchsorted(low[:, axis], high[:, axis] + tol, side="right")
    count = len(tris)
    for start in range(0, count, chunk):
        stop = min(start + chunk, count)
        end = int(reach[start:stop].max())
        if end <= start + 1:
            continue
        cols = slice(start + 1, end)
        near = np.ones((stop - start, end - start - 1), dtype=bool)
        for k in range(3):  # axis by axis: much cheaper than one (rows, cols, 3) array
            near &= low[start:stop, None, k] <= high[None, cols, k] + tol
            near &= low[None, cols, k] <= high[start:stop, None, k] + tol
        near &= np.arange(start + 1, end)[None] > np.arange(start, stop)[:, None]
        i, j = np.nonzero(near)
        i, j = i + start, j + start + 1
        if not len(i):
            continue
        equal = index[i][:, :, None] == index[j][:, None, :]  # (pairs, a corner, b corner)
        keep = equal.sum(axis=(1, 2)) < 2  # triangles sharing an edge never count
        i, j, equal = i[keep], j[keep], equal[keep]
        if not len(i):
            continue
        a, b = tris[i], tris[j]
        for first, second, shared in ((a, b, equal.any(axis=2)), (b, a, equal.any(axis=1))):
            # an edge of `first` can only pierce `second` if its corners are not all on one side
            n = np.cross(second[:, 1] - second[:, 0], second[:, 2] - second[:, 0])
            n = n / np.maximum(np.linalg.norm(n, axis=1), EPS)[:, None]
            d = np.einsum("pkj,pj->pk", first - second[:, :1], n)
            above = np.where(shared, np.inf, d).min(axis=1) > tol
            below = np.where(shared, -np.inf, d).max(axis=1) < -tol
            live = ~(above | below)
            if live.any() and _edges_cross(first[live], second[live], tol).any():
                return True
        if _surfaces_cross(a, b, tol):
            return True
    return False


def _dot(a, b):
    return (a * b).sum(-1)


def _pairs_touch(a, b, tol):
    """Vectorised _triangles_touch over m triangle pairs: a, b are (m, 3, 3). -> bool (m,)."""
    hit = np.zeros(len(a), bool)
    for x, y in ((a, b), (b, a)):
        n = _cross(y[:, 1] - y[:, 0], y[:, 2] - y[:, 0])
        length = np.linalg.norm(n, axis=1)
        n = n / np.maximum(length, EPS)[:, None]
        ok = length >= EPS
        edges = [y[:, (i + 1) % 3] - y[:, i] for i in range(3)]

        def projects_inside(q):
            inside = ok.copy()
            for i in range(3):
                inside &= _dot(_cross(edges[i], q - y[:, i]), n) >= 0
            return inside

        height = [_dot(x[:, i] - y[:, 0], n) for i in range(3)]
        for i in range(3):
            q = x[:, i] - height[i][:, None] * n
            hit |= projects_inside(q) & (np.abs(height[i]) <= tol)
            j = (i + 1) % 3
            crossing = height[i] * height[j] < 0
            w = height[i] / np.where(crossing, height[i] - height[j], 1.0)
            point = x[:, i] + (x[:, j] - x[:, i]) * w[:, None]
            hit |= crossing & projects_inside(point)
    for i in range(3):
        for j in range(3):
            p1, q1, p2, q2 = a[:, i], a[:, (i + 1) % 3], b[:, j], b[:, (j + 1) % 3]
            d1, d2, r = q1 - p1, q2 - p2, p1 - p2
            aa, e, f = _dot(d1, d1), _dot(d2, d2), _dot(d2, r)
            c, bb = _dot(d1, r), _dot(d1, d2)
            den = aa * e - bb * bb
            safe = den > EPS
            s_ = np.where(safe, np.clip((bb * f - c * e) / np.where(safe, den, 1.0), 0, 1), 0.0)
            t_ = (bb * s_ + f) / np.maximum(e, EPS)
            low, high = t_ < 0, t_ > 1
            s_ = np.where(low, np.clip(-c / np.maximum(aa, EPS), 0, 1), s_)
            s_ = np.where(high, np.clip((bb - c) / np.maximum(aa, EPS), 0, 1), s_)
            t_ = np.clip(t_, 0, 1)
            gap = np.linalg.norm(p1 + d1 * s_[:, None] - p2 - d2 * t_[:, None], axis=1)
            hit |= gap <= tol
    return hit


def _touch(a, b, tol):
    """a and b are (n, 3, 3) triangle arrays."""
    a_low, a_high = a.min(axis=1), a.max(axis=1)
    b_low, b_high = b.min(axis=1), b.max(axis=1)
    if (a_low.min(axis=0) > b_high.max(axis=0) + tol).any():
        return False
    if (b_low.min(axis=0) > a_high.max(axis=0) + tol).any():
        return False
    near = ((a_low[:, None] <= b_high[None] + tol) & (b_low[None] <= a_high[:, None] + tol))
    i, j = np.nonzero(near.all(axis=2))
    for start in range(0, len(i), 4096):
        if _pairs_touch(a[i[start:start + 4096]], b[j[start:start + 4096]], tol).any():
            return True
    return False


_PROFILES, _TOUCHES = {}, {}
_CACHE_LIMIT = 8192


def _key(mesh):
    """Collision-safe content key: 128-bit digest of the vertices and faces."""
    return mesh.digest()


def _profile(mesh, weld, cfg, key):
    """Everything about one part that does not depend on the other parts (cached by content):
    topology codes (depend on weld, which is in the key), smallest shell volume, and raw per-face
    measures; every cfg threshold is applied in check(), so a cached profile never goes stale.
    All of it is unchanged by a rigid move or reflection, so a cached build's pre-pose key works;
    the world-space triangles are NOT cached, only their vertex index ("index")."""
    key = (key, weld)
    cached = _PROFILES.get(key)
    if cached is not None:
        return cached
    area, shortest, largest_angle, smallest_angle, ratio = [], [], [], [], []
    for face in mesh.faces:
        points = mesh.points(face)
        normal = newell(points)
        lengths = np.linalg.norm(points - np.roll(points, 1, axis=0), axis=1)
        double = float(np.linalg.norm(normal))
        area.append(double)
        shortest.append(float(lengths.min()))
        if double < EPS:  # zero_area: angles are never looked at
            largest_angle.append(-np.inf)
            smallest_angle.append(np.inf)
            ratio.append(np.inf)
            continue
        angles = corner_angles(points, normal)
        largest_angle.append(float(max(angles)))
        if len(points) == 3:  # triangles use the height rule, not the minimum corner angle
            smallest_angle.append(np.inf)
            ratio.append(double / float(lengths.max()))
        else:
            smallest_angle.append(float(min(angles)))
            ratio.append(np.inf)
    index = [(f[0], f[k], f[k + 1]) for f in mesh.faces for k in range(1, len(f) - 1)]
    profile = {"index": np.array(index), "topology": topology(mesh, weld), "volume": min(_shell_volumes(mesh)),
               "area": np.array(area), "shortest": np.array(shortest),
               "largest_angle": np.array(largest_angle), "smallest_angle": np.array(smallest_angle),
               "ratio": np.array(ratio)}
    if len(_PROFILES) >= _CACHE_LIMIT:
        _PROFILES.clear()
    _PROFILES[key] = profile
    return profile


def _inverse(place):
    """Inverse of an isometry (rotation or reflection + translate); None means identity."""
    out = np.eye(4)
    if place is not None:
        out[:3, :3] = place[:3, :3].T
        out[:3, 3] = -place[:3, :3].T @ place[:3, 3]
    return out


def _intersects(profile, mesh, tol):
    """Self-intersection is unchanged by a rigid move or reflection: cached in the profile."""
    key = ("intersects", tol)
    if key not in profile:
        profile[key] = self_intersects(mesh, tol)
    return profile[key]


def _touching(a, b, soups, keys, places, inverses, weld):
    """Touch is unchanged by moving both parts together, so the key is (content a, content b,
    b's placement relative to a). Plain builds have no place: keys are world digests, place = I."""
    other = np.eye(4) if places[b] is None else places[b]
    relative = (np.round(inverses[a] @ other, 9) + 0.0).tobytes()
    key = (keys[a], keys[b], relative, weld)
    cached = _TOUCHES.get(key)
    if cached is None:
        cached = _touch(soups[a], soups[b], weld)
        if len(_TOUCHES) >= _CACHE_LIMIT:
            _TOUCHES.clear()
        _TOUCHES[key] = cached
    return cached


def _groups(soups, keys, places, inverses, weld):
    """Connected components of parts linked by touching surfaces: [[part index]], in index order
    (the first component found first, so ties for the largest resolve the same way every time)."""
    group = list(range(len(soups)))
    for i in range(len(soups)):
        for j in range(i + 1, len(soups)):
            if _find(group, i) != _find(group, j) and _touching(i, j, soups, keys, places, inverses, weld):
                group[_find(group, j)] = _find(group, i)
    out = {}
    for i in range(len(soups)):
        out.setdefault(_find(group, i), []).append(i)
    return list(out.values())


def components(parts, cfg):
    """The floating gate's connected components, [[part index]] (shared with search.contact)."""
    weld = cfg["weld_distance_m"]
    keys = [_key(part.mesh) if part.key is None else part.key for part in parts]
    places = [part.place for part in parts]
    soups = [part.mesh.verts[_profile(part.mesh, weld, cfg, key)["index"]]
             for part, key in zip(parts, keys)]
    return _groups(soups, keys, places, [_inverse(p) for p in places], weld)


def check(parts, program, cfg, hidden=True, intersect=True) -> list:
    """Return [Failure]; empty means every gate passes. The search's inner loop passes
    hidden=False, intersect=False and runs the full set on elites and the final result."""
    failures = []

    def fail(code, part=None, detail=""):
        failures.append(Failure(code, part, detail))

    tier = cfg["budget_tiers"][program.budget]
    weld = cfg["weld_distance_m"]
    if len(parts) > tier["max_parts"]:
        fail("over_part_budget", detail=f"{len(parts)} > {tier['max_parts']}")
    tris = sum(len(f) - 2 for p in parts for f in p.mesh.faces)
    if tris > tier["tris"][1]:
        fail("over_tri_budget", detail=f"{tris} > {tier['tris'][1]}")

    every = np.vstack([p.mesh.verts for p in parts])
    extent = every.max(axis=0) - every.min(axis=0)
    bounds = cfg["size_bounds"]
    if not bounds["min_extent_m"] <= extent.max() <= bounds["max_extent_m"]:
        fail("size_out_of_bounds", detail=f"largest extent {extent.max():.4f} m")
    if abs(every[:, 2].min()) > bounds["ground_tol_m"]:
        fail("not_grounded", detail=f"lowest point z = {every[:, 2].min():.4f} m")

    feature = max(2 * weld, cfg["sliver_min_feature_rel"] * float(np.linalg.norm(extent)))
    keys = [_key(part.mesh) if part.key is None else part.key for part in parts]
    places = [part.place for part in parts]
    inverses = [_inverse(place) for place in places]
    soups = []
    for part, key in zip(parts, keys):
        mesh = part.mesh
        profile = _profile(mesh, weld, cfg, key)
        soups.append(mesh.verts[profile["index"]])
        for code in profile["topology"]:
            fail(code, part.name)
        zero = profile["area"] < max(feature ** 2, EPS)
        angled = ((profile["largest_angle"] > cfg["sliver_max_corner_deg"])
                  | (profile["smallest_angle"] < cfg["sliver_min_corner_deg"]))
        sliver = ~zero & ((profile["shortest"] < feature) | angled | (profile["ratio"] < feature))
        if zero.any():
            fail("zero_area", part.name)
        if sliver.any():
            fail("sliver", part.name)
        if profile["volume"] <= feature ** 3:
            fail("inverted_shell", part.name)
        if intersect and _intersects(profile, mesh, cfg["intersect_tol_m"]):
            fail("self_intersection", part.name)

    # floating: every part must connect to the rest through touching surfaces
    groups = _groups(soups, keys, places, inverses, weld)
    main = max(groups, key=len)
    for group in groups:
        if group is not main:
            for i in group:
                fail("floating_part", parts[i].name)

    if hidden and parts:  # D27; the search's inner loop passes hidden=False and runs this on elites
        from .hidden import hidden_failures
        failures.extend(hidden_failures(parts, cfg))
    return failures
