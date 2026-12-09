"""Semantic selectors, evaluated on the part's mesh at the time of the op."""
from .mesh import KernelError

DIRECTIONS = {"top": (2, 1), "bottom": (2, -1), "side_+x": (0, 1), "side_-x": (0, -1),
              "side_+y": (1, 1), "side_-y": (1, -1)}


def _facing(mesh, name, cos):
    axis, sign = DIRECTIONS[name]
    return [i for i, f in enumerate(mesh.faces) if sign * mesh.normal(f)[axis] >= cos]


def faces(mesh, selector, cfg):
    """Face indices, in mesh order."""
    cos = cfg["selector_normal_cos"]
    if selector == "all":
        out = list(range(len(mesh.faces)))
    elif selector == "side":
        caps = set(_facing(mesh, "top", cos)) | set(_facing(mesh, "bottom", cos))
        out = [i for i in range(len(mesh.faces)) if i not in caps]
    else:
        out = _facing(mesh, selector, cos)
    if not out:
        raise KernelError("empty_selection", selector)
    return out


def _levels(mesh, gap):
    """vertex -> index of its height level, lowest first."""
    z = mesh.verts[:, 2]
    level, previous, out = -1, None, {}
    for i in sorted(range(len(z)), key=lambda i: (z[i], i)):
        if previous is None or z[i] - previous > gap:
            level += 1
        previous = z[i]
        out[i] = level
    return out


def edges(mesh, selector, cfg):
    """Set of edge pairs."""
    by_edge = mesh.edge_faces()
    if selector == "all":
        out = set(by_edge)
    elif selector in ("top_ring", "bottom_ring"):
        region = set(faces(mesh, selector.split("_")[0], cfg))
        out = {e for e, fs in by_edge.items() if sum(f in region for f in fs) == 1}
    else:
        wanted = int(selector.split("_")[1])
        level = _levels(mesh, cfg["weld_distance_m"])
        out = {(a, b) for a, b in by_edge if level[a] == wanted == level[b]}
    if not out:
        raise KernelError("empty_selection", selector)
    return out
