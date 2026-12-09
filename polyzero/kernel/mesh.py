"""Indexed polygon mesh. Standard library and numpy only (also runs inside Blender)."""
import hashlib

import numpy as np

EPS = 1e-12


class KernelError(Exception):
    """A valid program whose geometry cannot be built."""

    def __init__(self, code, detail=""):
        super().__init__(code, detail)
        self.code = code
        self.detail = detail
        self.part = None
        self.op_index = None

    def __str__(self):
        return f"{self.part}.ops[{self.op_index}]: {self.code} {self.detail}".strip()


def edge(a, b):
    return (a, b) if a < b else (b, a)


def pairs(face):
    """Directed edges of a face."""
    return [(face[i], face[(i + 1) % len(face)]) for i in range(len(face))]


def newell(points):
    """Normal whose length is twice the polygon's area."""
    return _cross(points, np.roll(points, -1, axis=0)).sum(axis=0)


def unit(v):
    length = np.linalg.norm(v)
    if length < EPS:
        raise KernelError("degenerate", "zero-length direction")
    return v / length


def _cross(a, b):
    """Row-wise cross product of (n, 3) arrays; np.cross is slow for tiny inputs."""
    return np.stack([a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1],
                     a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2],
                     a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]], axis=-1)


def corner_angles(points, normal):
    """Interior angle in degrees at each corner; above 180 means reflex."""
    a = np.roll(points, -1, axis=0) - points
    b = np.roll(points, 1, axis=0) - points
    c = _cross(a, b)
    angle = np.degrees(np.arctan2(np.linalg.norm(c, axis=1), (a * b).sum(axis=1)))
    angle = np.where(c @ normal < -EPS, 360 - angle, angle)
    return [float(x) for x in angle]


def fan(points):
    """Triangulate a polygon as a fan from the apex that gives the largest minimum angle."""
    n = len(points)
    if n == 3:
        return [(0, 1, 2)]
    normal = newell(points)
    best, best_score = None, -1.0
    for apex in range(n):
        triangles = [(apex, (apex + i) % n, (apex + i + 1) % n) for i in range(1, n - 1)]
        score = 360.0
        for t in triangles:
            tri = points[list(t)]
            if np.dot(newell(tri), normal) <= EPS:
                score = -1.0
                break
            score = min(score, min(corner_angles(tri, normal)))
        if score > best_score + 1e-9:  # ties go to the lowest apex
            best, best_score = triangles, score
    if best is None:
        raise KernelError("concave_face")
    return best


class Mesh:
    def __init__(self, verts, faces, seams=None):
        self.verts = np.asarray(verts, dtype=np.float64).reshape(-1, 3)
        self.faces = [tuple(int(i) for i in f) for f in faces]
        self.seams = set(seams or ())  # UV seam hints, as edge() pairs

    def copy(self):
        return Mesh(self.verts.copy(), list(self.faces), set(self.seams))

    def moved(self, matrix):
        """This mesh under a 4x4 transform. Faces and seams are SHARED with self (read-only)."""
        out = Mesh.__new__(Mesh)
        out.verts = self.verts @ matrix[:3, :3].T + matrix[:3, 3]
        out.faces, out.seams = self.faces, self.seams
        return out

    def digest(self):
        """Collision-safe content key: 128-bit digest of the vertices and faces."""
        sizes = np.array([len(f) for f in self.faces], dtype=np.int64)
        flat = np.array([i for f in self.faces for i in f], dtype=np.int64)
        data = (np.array(self.verts.shape, dtype=np.int64).tobytes() + self.verts.tobytes()
                + sizes.tobytes() + flat.tobytes())
        return hashlib.blake2b(data, digest_size=16).digest()

    def points(self, face):
        return self.verts[list(face)]

    def normal(self, face):
        return unit(newell(self.points(face)))

    def area(self, face):
        return float(np.linalg.norm(newell(self.points(face)))) / 2

    def has_coincident_faces(self, weld):
        """True if two faces cover the same points."""
        grid = np.round(self.verts / weld).astype(np.int64).tolist()
        keys = {tuple(sorted(tuple(grid[i]) for i in f)) for f in self.faces}
        return len(keys) != len(self.faces)

    def edge_faces(self):
        """edge -> [face index, ...]"""
        out = {}
        for i, face in enumerate(self.faces):
            for a, b in pairs(face):
                out.setdefault(edge(a, b), []).append(i)
        return out

    def triangles(self):
        return [tuple(face[i] for i in t) for face in self.faces for t in fan(self.points(face))]

    def is_flat_and_convex(self, face, tol):
        points = self.points(face)
        normal = newell(points)
        length = np.linalg.norm(normal)
        if length < EPS:
            return False
        normal = normal / length
        if len(face) == 3:
            return True
        if np.abs((points - points.mean(axis=0)) @ normal).max() > tol:
            return False
        return max(corner_angles(points, normal)) < 180 - 1e-6

    def finalize(self, tol):
        """Split bent or concave faces into triangles and drop unused vertices."""
        faces = []
        for face in self.faces:
            if len(set(face)) != len(face) or len(face) < 3:
                raise KernelError("degenerate", "face repeats a vertex")
            if len(face) == 3 or self.is_flat_and_convex(face, tol):
                faces.append(face)
            else:
                faces += [tuple(face[i] for i in t) for t in fan(self.points(face))]
        used = sorted({i for f in faces for i in f})
        new = {old: i for i, old in enumerate(used)}
        seams = {edge(new[a], new[b]) for a, b in self.seams if a in new and b in new}
        out = Mesh(self.verts[used], [tuple(new[i] for i in f) for f in faces], seams)
        out.seams &= set(out.edge_faces())
        return out


def combine(meshes):
    verts, faces, seams, base = [], [], set(), 0
    for m in meshes:
        verts.append(m.verts)
        faces += [tuple(i + base for i in f) for f in m.faces]
        seams |= {(a + base, b + base) for a, b in m.seams}
        base += len(m.verts)
    return Mesh(np.vstack(verts), faces, seams)
