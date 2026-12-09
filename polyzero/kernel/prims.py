"""Primitives. Origin at bottom centre; size is the exact bounding box."""
import numpy as np

from .mesh import Mesh, edge, pairs


def _ring(n, radius, z):
    """n points counter-clockwise, placed so that one flat side faces -Y."""
    angles = np.radians(-90 - 180 / n + np.arange(n) * 360 / n)
    return [(radius * np.cos(a), radius * np.sin(a), z) for a in angles]


def _loop_edges(loop):
    return {edge(a, b) for a, b in pairs(loop)}


def _cyl(n):
    verts = _ring(n, 0.5, 0.0) + _ring(n, 0.5, 1.0)
    bottom, top = tuple(range(n)), tuple(range(n, 2 * n))
    faces = [bottom[::-1], top]
    faces += [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)]
    return verts, faces, _loop_edges(bottom) | _loop_edges(top) | {edge(0, n)}


def _cone(n):
    verts = _ring(n, 0.5, 0.0) + [(0.0, 0.0, 1.0)]
    base = tuple(range(n))
    faces = [base[::-1]] + [(i, (i + 1) % n, n) for i in range(n)]
    return verts, faces, _loop_edges(base) | {edge(0, n)}


def _wedge():
    verts = [(-.5, -.5, 0), (-.5, .5, 0), (-.5, .5, 1), (.5, -.5, 0), (.5, .5, 0), (.5, .5, 1)]
    faces = [(0, 1, 4, 3), (1, 2, 5, 4), (0, 3, 5, 2), (0, 2, 1), (3, 4, 5)]
    return verts, faces, _loop_edges((0, 2, 1)) | _loop_edges((3, 4, 5)) | {edge(1, 4)}


def _uvsphere(n, rings):
    verts = [(0.0, 0.0, -0.5)]
    for r in range(1, rings):
        lat = np.pi * r / rings - np.pi / 2
        verts += _ring(n, 0.5 * np.cos(lat), 0.5 * np.sin(lat))
    top = len(verts)
    verts.append((0.0, 0.0, 0.5))

    def at(r, i):
        return 1 + (r - 1) * n + i % n

    faces = [(0, at(1, i + 1), at(1, i)) for i in range(n)]
    for r in range(1, rings - 1):
        faces += [(at(r, i), at(r, i + 1), at(r + 1, i + 1), at(r + 1, i)) for i in range(n)]
    faces += [(at(rings - 1, i), at(rings - 1, i + 1), top) for i in range(n)]
    meridian = [0] + [at(r, 0) for r in range(1, rings)] + [top]
    return verts, faces, {edge(a, b) for a, b in zip(meridian, meridian[1:])}


def _icosphere(subdiv):
    t = (1 + 5 ** 0.5) / 2
    verts = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t),
             (0, -1, -t), (0, 1, -t), (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]
    verts = [np.array(v, dtype=float) / np.linalg.norm(v) for v in verts]
    faces = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4),
             (11, 10, 2), (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8),
             (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]
    for _ in range(subdiv):
        middle = {}

        def mid(a, b):
            key = edge(a, b)
            if key not in middle:
                v = verts[a] + verts[b]
                middle[key] = len(verts)
                verts.append(v / np.linalg.norm(v))
            return middle[key]

        finer = []
        for a, b, c in faces:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            finer += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        faces = finer
    # seam: the loop separating the upper from the lower faces
    upper = [sum(verts[i][2] for i in f) > 0 for f in faces]
    sides = {}
    for f, up in zip(faces, upper):
        for a, b in pairs(f):
            sides.setdefault(edge(a, b), set()).add(up)
    return verts, faces, {e for e, s in sides.items() if len(s) == 2}


def _torus(n, m, thickness):
    r = thickness / 2
    big = 0.5 - r
    verts = []
    for u in np.radians(-90 - 180 / n + np.arange(n) * 360 / n):
        for v in np.radians(-90 - 180 / m + np.arange(m) * 360 / m):
            d = big + r * np.cos(v)
            verts.append((d * np.cos(u), d * np.sin(u), r * np.sin(v)))

    def at(i, j):
        return (i % n) * m + j % m

    faces = [(at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1))
             for i in range(n) for j in range(m)]
    seams = {edge(at(i, 0), at(i + 1, 0)) for i in range(n)}
    seams |= {edge(at(0, j), at(0, j + 1)) for j in range(m)}
    return verts, faces, seams


def make(p) -> Mesh:
    """p is a prim op's normal-form params."""
    kind = p["type"]
    if kind == "box":
        verts, faces, seams = _cyl(4)
    elif kind == "cyl":
        verts, faces, seams = _cyl(p["segments"])
    elif kind == "cone":
        verts, faces, seams = _cone(p["segments"])
    elif kind == "wedge":
        verts, faces, seams = _wedge()
    elif kind == "uvsphere":
        verts, faces, seams = _uvsphere(p["segments"], p["rings"])
    elif kind == "icosphere":
        verts, faces, seams = _icosphere(p["subdiv"])
    else:
        verts, faces, seams = _torus(p["segments"], p["minor_segments"], p["thickness"])
    verts = np.array(verts, dtype=float)
    low, high = verts.min(axis=0), verts.max(axis=0)
    centre = (low + high) / 2
    centre[2] = low[2]
    return Mesh((verts - centre) / (high - low) * np.array(p["size"]), faces, seams)
