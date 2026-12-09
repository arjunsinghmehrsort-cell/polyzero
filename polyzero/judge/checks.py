"""Hard-gate geometry checks. Standard library and numpy only.

Not covered in M0: self-intersection inside one part (e.g. overlapping array copies).
"""
from dataclasses import dataclass

import numpy as np

from ..kernel.mesh import EPS, corner_angles, edge, newell, pairs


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


def _topology(mesh, weld):
    """Failure codes from connectivity alone."""
    codes = []
    if any(len(set(f)) != len(f) for f in mesh.faces):
        codes.append("repeated_vertex")
    keys = [tuple(sorted(map(tuple, np.round(mesh.points(f) / weld).astype(int).tolist())))
            for f in mesh.faces]
    if len(set(keys)) != len(keys):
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
    v = mesh.verts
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


def _touch(a, b, tol):
    """a and b are (n, 3, 3) triangle arrays."""
    a_low, a_high = a.min(axis=1), a.max(axis=1)
    b_low, b_high = b.min(axis=1), b.max(axis=1)
    if (a_low.min(axis=0) > b_high.max(axis=0) + tol).any():
        return False
    if (b_low.min(axis=0) > a_high.max(axis=0) + tol).any():
        return False
    near = ((a_low[:, None] <= b_high[None] + tol) & (b_low[None] <= a_high[:, None] + tol))
    return any(_triangles_touch(a[i], b[j], tol) for i, j in zip(*np.nonzero(near.all(axis=2))))


def check(parts, program, cfg) -> list:
    """Return [Failure]; empty means every gate passes."""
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
    for part in parts:
        mesh = part.mesh
        for code in _topology(mesh, weld):
            fail(code, part.name)
        shapes = {_face_shape(mesh.points(f), feature, cfg) for f in mesh.faces}
        for code in ("zero_area", "sliver"):
            if code in shapes:
                fail(code, part.name)
        if any(volume <= feature ** 3 for volume in _shell_volumes(mesh)):
            fail("inverted_shell", part.name)

    # floating: every part must connect to the rest through touching surfaces
    soups = []
    for part in parts:
        index = [(f[0], f[k], f[k + 1]) for f in part.mesh.faces for k in range(1, len(f) - 1)]
        soups.append(part.mesh.verts[np.array(index)])
    group = list(range(len(parts)))
    for i in range(len(parts)):
        for j in range(i + 1, len(parts)):
            if _find(group, i) != _find(group, j) and _touch(soups[i], soups[j], weld):
                group[_find(group, j)] = _find(group, i)
    main = max(range(len(parts)), key=lambda i: sum(_find(group, k) == _find(group, i)
                                                    for k in range(len(parts))))
    for i, part in enumerate(parts):
        if _find(group, i) != _find(group, main):
            fail("floating_part", part.name)
    return failures
