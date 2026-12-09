"""Modelling ops. Each takes a mesh and returns a new one, in the part's own space."""
import numpy as np

from .mesh import EPS, KernelError, Mesh, combine, edge, newell, pairs, unit


def rotation(degrees):
    """XYZ Euler, as in Blender: R = Rz @ Ry @ Rx."""
    out = np.eye(3)
    for axis, angle in enumerate(np.radians(degrees)):
        c, s = np.cos(angle), np.sin(angle)
        i, j = (axis + 1) % 3, (axis + 2) % 3
        m = np.eye(3)
        m[i, i] = m[j, j] = c
        m[j, i], m[i, j] = s, -s
        out = m @ out
    return out


def xform(mesh, p):
    out = mesh.copy()
    out.verts = (mesh.verts * np.array(p["scale"])) @ rotation(p["rotate"]).T + p["translate"]
    return out


def taper(mesh, axis, factor):
    a = "xyz".index(axis)
    out = mesh.copy()
    low, high = mesh.verts.min(axis=0), mesh.verts.max(axis=0)
    if high[a] - low[a] < EPS:
        raise KernelError("flat", axis)
    scale = 1 + (factor - 1) * (mesh.verts[:, a] - low[a]) / (high[a] - low[a])
    for b in range(3):
        if b != a:
            centre = (low[b] + high[b]) / 2
            out.verts[:, b] = centre + (mesh.verts[:, b] - centre) * scale
    return out


def _bisect(mesh, axis, value, weld):
    """Split every face crossing the plane. Returns (mesh, side of each vertex, cut faces)."""
    verts = list(mesh.verts)
    d = [float(v[axis] - value) for v in mesh.verts]
    d = [0.0 if abs(x) <= weld else x for x in d]
    new, seams = {}, set(mesh.seams)
    for a, b in sorted(mesh.edge_faces()):
        if d[a] * d[b] < 0:
            t = d[a] / (d[a] - d[b])
            new[a, b] = len(verts)
            verts.append(mesh.verts[a] + t * (mesh.verts[b] - mesh.verts[a]))
            d.append(0.0)
            if (a, b) in seams:
                seams.remove((a, b))
                seams |= {edge(a, new[a, b]), edge(new[a, b], b)}
    faces, cut = [], 0
    for face in mesh.faces:
        loop = []
        for a, b in pairs(face):
            loop.append(a)
            if edge(a, b) in new:
                loop.append(new[edge(a, b)])
        if any(d[i] < 0 for i in loop) and any(d[i] > 0 for i in loop):
            faces.append(tuple(i for i in loop if d[i] <= 0))
            faces.append(tuple(i for i in loop if d[i] >= 0))
            cut += 1
        else:
            faces.append(tuple(loop))
    return Mesh(verts, faces, seams), d, cut


def loopcut(mesh, axis, position, cfg):
    a = "xyz".index(axis)
    low, high = mesh.verts[:, a].min(), mesh.verts[:, a].max()
    out, _, cut = _bisect(mesh, a, low + position * (high - low), cfg["weld_distance_m"])
    if not cut:
        raise KernelError("no_cut", f"{axis} {position}")
    return out


def _offset_corner(point, before, after, normal, width):
    """Move a polygon corner inwards so that both its edges shift by width."""
    m1 = np.cross(normal, unit(point - before))
    m2 = np.cross(normal, unit(after - point))
    denominator = 1 + float(np.dot(m1, m2))
    if denominator < 1e-6:
        raise KernelError("degenerate", "corner folds back")
    return point + width * (m1 + m2) / denominator


def _check_not_inverted(old, new, code):
    """Every edge of the new loop must still point the way the old one did."""
    for i in range(len(old)):
        if np.dot(old[i] - old[i - 1], new[i] - new[i - 1]) <= EPS:
            raise KernelError(code)


def inset(mesh, selected, width):
    """Inset each selected face. Returns (mesh, indices of the inner faces)."""
    verts = list(mesh.verts)
    faces = list(mesh.faces)
    inner = []
    for i in selected:
        face = mesh.faces[i]
        points = mesh.points(face)
        normal = mesh.normal(face)
        n = len(face)
        moved = np.array([_offset_corner(points[k], points[k - 1], points[(k + 1) % n],
                                         normal, width) for k in range(n)])
        _check_not_inverted(points, moved, "inset_too_wide")
        if np.dot(newell(moved), normal) <= EPS:
            raise KernelError("inset_too_wide")
        ids = list(range(len(verts), len(verts) + n))
        verts += list(moved)
        faces[i] = tuple(ids)
        inner.append(i)
        faces += [(face[k], face[(k + 1) % n], ids[(k + 1) % n], ids[k]) for k in range(n)]
    return Mesh(verts, faces, mesh.seams), inner


def _regions(mesh, selected):
    """Split face indices into edge-connected groups."""
    chosen = set(selected)
    neighbours = {i: set() for i in selected}
    for fs in mesh.edge_faces().values():
        for a in fs:
            for b in fs:
                if a != b and a in chosen and b in chosen:
                    neighbours[a].add(b)
    seen, out = set(), []
    for start in selected:
        if start in seen:
            continue
        group, todo = [], [start]
        seen.add(start)
        while todo:
            i = todo.pop()
            group.append(i)
            for j in sorted(neighbours[i]):
                if j not in seen:
                    seen.add(j)
                    todo.append(j)
        out.append(sorted(group))
    return out


def extrude(mesh, selected, distance, mode, cfg):
    verts = list(mesh.verts)
    faces = list(mesh.faces)
    owner = {pair: i for i, f in enumerate(mesh.faces) for pair in pairs(f)}
    groups = _regions(mesh, selected) if mode == "region" else [[i] for i in selected]
    for group in groups:
        normals = {}
        for i in group:
            n = mesh.normal(mesh.faces[i])
            for v in mesh.faces[i]:
                normals.setdefault(v, []).append(n)
        new = {}
        for v in sorted(normals):
            matrix = np.array(normals[v])
            # shortest move that pushes every adjacent face plane out by distance
            d = np.linalg.lstsq(matrix, np.full(len(matrix), distance), rcond=1e-6)[0]
            if np.abs(matrix @ d - distance).max() > cfg["extrude_max_residual"] * abs(distance):
                raise KernelError("opposed_normals")
            if np.linalg.norm(d) > cfg["extrude_max_miter"] * abs(distance):
                raise KernelError("miter_limit")
            new[v] = len(verts)
            verts.append(mesh.verts[v] + d)
        directed = {pair for i in group for pair in pairs(mesh.faces[i])}
        starts = [a for a, b in directed if (b, a) not in directed]
        if len(starts) != len(set(starts)):
            raise KernelError("pinched_region", "region touches itself at a corner")
        for i in group:
            faces[i] = tuple(new[v] for v in mesh.faces[i])
        for i in group:
            for a, b in pairs(mesh.faces[i]):
                if (b, a) in directed:
                    continue
                wall = (a, b, new[b], new[a])
                outside = owner.get((b, a))
                if outside is not None and outside not in group:
                    points = np.array([verts[k] for k in wall])
                    if np.dot(unit(newell(points)), mesh.normal(mesh.faces[outside])) < -0.999:
                        raise KernelError("fold", "wall lies back on the neighbouring face")
                faces.append(wall)
    if distance < 0:  # a recess must stay inside the part it was cut from
        low, high = mesh.verts.min(axis=0), mesh.verts.max(axis=0)
        moved = np.array(verts[len(mesh.verts):])
        slack = cfg["weld_distance_m"]
        if len(moved) and ((moved < low - slack) | (moved > high + slack)).any():
            raise KernelError("pierce", "recess leaves the part's bounding box")
    return Mesh(verts, faces, mesh.seams)


def _around(mesh):
    """vertex -> its faces in rotation order, each as (face, previous vertex, next vertex)."""
    corners = {}
    for i, face in enumerate(mesh.faces):
        n = len(face)
        for k, v in enumerate(face):
            corners.setdefault(v, {})[face[(k + 1) % n]] = (i, face[k - 1], face[(k + 1) % n])
    out = {}
    for v, by_next in corners.items():
        ring = [by_next[min(by_next)]]
        while len(ring) < len(by_next):
            following = by_next.get(ring[-1][1])
            if following is None or following in ring:
                raise KernelError("non_manifold", "faces around a vertex do not form a fan")
            ring.append(following)
        out[v] = ring
    return out


def bevel(mesh, selected, width, segments, cfg):
    """Chamfer (1 segment) or round (2 segments) the selected edges."""
    verts = list(mesh.verts)

    def add(point):
        verts.append(point)
        return len(verts) - 1

    bent = set()  # faces sharing a corner moved along several edges: may no longer be flat
    corner = {}   # (face, old vertex) -> new vertex
    sectors = {}  # old vertex -> [new vertex, ...] in rotation order
    middle = {}   # (old vertex, {sector a, sector b}) -> vertex
    for v, ring in sorted(_around(mesh).items()):
        # ring[k] and ring[k + 1] share the edge (v, ring[k] previous)
        cuts = [k for k, (_, before, _) in enumerate(ring) if edge(v, before) in selected]
        if not cuts:
            continue
        if len(cuts) == 1:
            raise KernelError("bevel_open_end")
        n = len(ring)
        p = mesh.verts[v]
        sectors[v] = []
        for k, cut in enumerate(cuts):
            start = (cuts[k - 1] + 1) % n
            run = [ring[(start + j) % n] for j in range((cut - start) % n + 1)]
            a, b = run[0][2], run[-1][1]  # far ends of the two selected edges
            inside = [item[1] for item in run[:-1]]
            if not inside:
                position = _offset_corner(p, mesh.verts[b], mesh.verts[a],
                                          mesh.normal(mesh.faces[run[0][0]]), width)
            elif len(inside) == 1:
                along = mesh.verts[inside[0]] - p
                u = unit(along)
                angles = [np.arccos(np.clip(np.dot(u, unit(mesh.verts[x] - p)), -1, 1))
                          for x in (a, b)]
                sine = np.sin(sum(angles) / 2)
                if sine < 1e-6 or width / sine >= 0.5 * np.linalg.norm(along):
                    raise KernelError("bevel_too_wide")
                position = p + width / sine * u
            else:  # 2+ unselected edges: slide along their mean direction
                units = [unit(mesh.verts[x] - p) for x in inside]
                total = np.sum(units, axis=0)
                if np.linalg.norm(total) < 1e-6:
                    raise KernelError("bevel_complex_corner", "edges cancel out")
                u = total / np.linalg.norm(total)
                if min(float(np.dot(u, d)) for d in units) <= 0.1:
                    raise KernelError("bevel_complex_corner", "edges spread too wide")
                angles = [np.arccos(np.clip(np.dot(u, unit(mesh.verts[x] - p)), -1, 1))
                          for x in (a, b)]
                sine = np.sin(sum(angles) / 2)
                if sine < 1e-6:
                    raise KernelError("bevel_too_wide")
                position = p + width / sine * u
                if any(np.dot(position - p, d) >= 0.5 * np.linalg.norm(mesh.verts[x] - p)
                       for x, d in zip(inside, units)):
                    raise KernelError("bevel_too_wide")
                bent.update(face for face, _, _ in run)
            new = add(position)
            sectors[v].append(new)
            for face, _, _ in run:
                corner[face, v] = new

    faces = []
    for i, face in enumerate(mesh.faces):
        moved = tuple(corner.get((i, v), v) for v in face)
        new_points = np.array([verts[k] for k in moved])
        _check_not_inverted(mesh.points(face), new_points, "bevel_too_wide")
        if i in bent and len(moved) > 3:
            normal = newell(new_points)
            length = np.linalg.norm(normal)
            if length < EPS or np.abs((new_points - new_points.mean(axis=0))
                                      @ (normal / length)).max() > cfg["planar_tol_m"]:
                raise KernelError("bevel_complex_corner", "face would bend")
        faces.append(moved)

    def mid(v, a, b):
        key = (v, frozenset((a, b)))
        if key not in middle:
            middle[key] = add(0.25 * verts[a] + 0.5 * mesh.verts[v] + 0.25 * verts[b])
        return middle[key]

    owner = {pair: i for i, f in enumerate(mesh.faces) for pair in pairs(f)}
    for u, v in sorted(selected):
        f, g = owner[u, v], owner[v, u]
        fu, fv, gu, gv = corner[f, u], corner[f, v], corner[g, u], corner[g, v]
        if segments == 1:
            faces.append((fv, fu, gu, gv))
        else:
            mu, mv = mid(u, fu, gu), mid(v, fv, gv)
            faces += [(fv, fu, mu, mv), (mv, mu, gu, gv)]

    for v, ids in sorted(sectors.items()):
        if len(ids) < 3:
            continue
        if segments == 1:
            faces.append(tuple(ids))
        else:  # the rounded corner is not flat: fan it from its centre
            loop = []
            for k, a in enumerate(ids):
                loop += [a, mid(v, a, ids[(k + 1) % len(ids)])]
            centre = add(sum(verts[k] for k in loop) / len(loop))
            faces += [(centre, a, b) for a, b in pairs(loop)]

    seams = set()
    by_edge = mesh.edge_faces()
    for a, b in mesh.seams:
        if (a, b) not in selected:
            f = by_edge[a, b][0]
            seams.add(edge(corner.get((f, a), a), corner.get((f, b), b)))
    return Mesh(verts, faces, seams)


def mirror(mesh, axis, cfg):
    """Make the part symmetric about its own plane, keeping the + side if it crosses."""
    a = "xyz".index(axis)
    weld = cfg["weld_distance_m"]
    verts = mesh.verts.copy()
    verts[np.abs(verts[:, a]) <= weld, a] = 0.0
    mesh = Mesh(verts, mesh.faces, mesh.seams)
    d = verts[:, a]
    if (d < 0).any() and (d > 0).any():
        mesh, d, _ = _bisect(mesh, a, 0.0, weld)
        mesh.faces = [f for f in mesh.faces if not any(d[i] < 0 for i in f)]
        mesh.verts[np.abs(mesh.verts[:, a]) <= weld, a] = 0.0  # cut points are exactly 0
    faces = [f for f in mesh.faces if any(mesh.verts[i, a] != 0 for i in f)]
    points = list(mesh.verts)
    partner = {}
    for i in sorted({i for f in faces for i in f}):
        if points[i][a] == 0:
            partner[i] = i
        else:
            twin = points[i].copy()
            twin[a] = -twin[a]
            partner[i] = len(points)
            points.append(twin)
    reflected = [tuple(partner[i] for i in f[::-1]) for f in faces]
    seams = set(mesh.seams) | {edge(partner[x], partner[y]) for x, y in mesh.seams
                               if x in partner and y in partner}
    return Mesh(points, faces + reflected, seams)


def array(mesh, p):
    count = p["count"]
    copies = []
    for i in range(count):
        twin = mesh.copy()
        if p["mode"] == "linear":
            twin.verts = mesh.verts + i * np.array(p["offset"])
        else:
            angle = p["angle"]
            step = angle / count if angle == 360 else angle / (count - 1)
            degrees = [0.0, 0.0, 0.0]
            degrees["xyz".index(p["axis"])] = i * step
            twin.verts = mesh.verts @ rotation(degrees).T
        copies.append(twin)
    return combine(copies)
