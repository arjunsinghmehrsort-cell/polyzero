"""Run a program: one world-space mesh per part, with the part's rigid frame (pivot).

`build(program, cfg, cache)` with a BuildCache is the M1.5 search path: each part's mesh is cached
BEFORE its pose (the translate of its last xform, and that xform's rotate when it is the last op),
so moving a part only re-places a cached mesh. Final results are always rebuilt without a cache.
"""
from dataclasses import dataclass
from itertools import combinations

import numpy as np

from ..ir.schema import IRError, Op
from ..ir.validator import analyse
from . import ops, prims, selectors
from .mesh import KernelError, Mesh


@dataclass
class PartMesh:
    name: str
    parent: str | None
    color: int
    mesh: Mesh         # world space
    frame: np.ndarray  # 4x4 rigid transform: the part's pivot
    key: bytes | None = None          # cached build only: digest of the pre-pose mesh (+ mirror axes)
    place: np.ndarray | None = None   # cached build only: isometry, mesh = place @ pre-pose mesh


class BuildCache:
    """Pre-pose part meshes (or the KernelError they raise), keyed by part name + ops with the pose
    taken out. Use one cache per cfg: cfg values are not part of the key."""

    def __init__(self, cfg):
        self.limit = cfg["build_cache_limit"]
        self.items = {}

    def get(self, key):
        return self.items.get(key)

    def put(self, key, value):
        if len(self.items) >= self.limit:
            self.items.clear()
        self.items[key] = value


_TOO_WIDE = {"inset_too_wide", "bevel_too_wide"}


def _clamped(run, width, cfg, mesh):
    """run(width) -> result. If width is too wide, use factor x the widest that builds (D22).

    Returns None (the op becomes a no-op) when the clamped width is below the floor or fails.
    The floor is the larger of min_m, the D21 sliver feature size and twice the weld distance.
    """
    try:
        return run(width)
    except KernelError as e:
        if e.code not in _TOO_WIDE:
            raise
    c = cfg["width_clamp"]
    low, high = 0.0, width  # low builds (zero is a no-op), high does not
    for _ in range(c["steps"]):
        mid = (low + high) / 2
        try:
            run(mid)
            low = mid
        except KernelError:  # any failure at a width the program never asked for means "too wide"
            high = mid
    diagonal = float(np.linalg.norm(mesh.verts.max(axis=0) - mesh.verts.min(axis=0)))
    floor = max(c["min_m"], cfg["sliver_min_feature_rel"] * diagonal, 2 * cfg["weld_distance_m"])
    use = low * c["factor"]
    if use < floor:
        return None
    try:
        return run(use)
    except KernelError:
        return None


def apply(mesh, op, cfg):
    """Run one op. Empty selections and too-wide insets/bevels are repaired, not errors (D22)."""
    try:
        return _apply(mesh, op, cfg)
    except KernelError as e:
        if e.code == "empty_selection" and op.kind in ("inset", "extrude", "bevel"):
            return mesh
        raise


def _apply(mesh, op, cfg):
    p = op.params
    if op.kind == "xform":
        return ops.xform(mesh, p)
    if op.kind == "taper":
        return ops.taper(mesh, p["axis"], p["factor"])
    if op.kind == "loopcut":
        return ops.loopcut(mesh, p["axis"], p["position"], cfg)
    if op.kind == "inset":
        chosen = selectors.faces(mesh, p["faces"], cfg)
        out = _clamped(lambda w: ops.inset(mesh, chosen, w)[0], p["width"], cfg, mesh)
        return mesh if out is None else out
    if op.kind == "extrude":
        chosen = selectors.faces(mesh, p["faces"], cfg)
        if p["inset"] > 0:
            both = _clamped(lambda w: ops.inset(mesh, chosen, w), p["inset"], cfg, mesh)
            if both is not None:
                mesh, chosen = both
        return ops.extrude(mesh, chosen, p["distance"], p["mode"], cfg)
    if op.kind == "bevel":
        chosen = selectors.edges(mesh, p["edges"], cfg)
        out = _clamped(lambda w: ops.bevel(mesh, chosen, w, p["segments"], cfg), p["width"], cfg, mesh)
        return mesh if out is None else out
    if op.kind == "mirror":
        return ops.mirror(mesh, p["axis"], cfg)
    return ops.array(mesh, p)


def _rigid(p):
    """The translate and rotate of an xform op; scale is not inherited."""
    out = np.eye(4)
    out[:3, :3] = ops.rotation(p["rotate"])
    out[:3, 3] = p["translate"]
    return out


def _local(part, cfg, ops=None):
    """The part's mesh in its parent's frame, and the rigid transform its xforms add."""
    rigid = np.eye(4)
    mesh = None
    for index, op in enumerate(part.ops if ops is None else ops):
        try:
            mesh = prims.make(op.params) if op.kind == "prim" else apply(mesh, op, cfg)
            mesh = mesh.finalize(cfg["planar_tol_m"])
            if mesh.has_coincident_faces(cfg["weld_distance_m"]):
                raise KernelError("coincident_faces")
        except KernelError as e:
            e.part, e.op_index = part.name, index
            raise
        if op.kind == "xform":
            rigid = _rigid(op.params) @ rigid
    return mesh, rigid


def _pose(part):
    """(index of the pose xform or None, whether its rotate is part of the pose).

    Same rule as search.params: the last xform, if no mirror op or radial array follows it (they
    work about the part's own origin); its rotate only if it is the last op (selectors after it
    depend on face normals). Every op that may follow is translation-equivariant, except the
    weld-grid rounding of `has_coincident_faces`, which the cached path runs on the pre-pose mesh:
    it can differ only for faces already within ~1 weld of each other (advisor: 0 of 1,800).
    """
    kinds = [op.kind for op in part.ops]
    if "xform" not in kinds:
        return None, False
    last = len(kinds) - 1 - kinds[::-1].index("xform")
    if any(op.kind == "mirror" or (op.kind == "array" and op.params["mode"] == "radial")
           for op in part.ops[last + 1:]):
        return None, False
    return last, last == len(kinds) - 1


def _frozen(value):
    if isinstance(value, dict):
        return tuple(sorted((k, _frozen(v)) for k, v in value.items()))
    if isinstance(value, (list, tuple)):
        return tuple(_frozen(v) for v in value)
    return value


def _cached(part, cfg, cache):
    """(pre-pose mesh, its rigid frame, pose 4x4, digest). mesh = pose @ pre-pose mesh."""
    index, with_rotate = _pose(part)
    ops, pose = part.ops, np.eye(4)
    if index is not None:
        p = ops[index].params
        pose = _rigid({"translate": p["translate"],
                       "rotate": p["rotate"] if with_rotate else [0.0, 0.0, 0.0]})
        stripped = dict(p, translate=[0.0, 0.0, 0.0])
        if with_rotate:
            stripped["rotate"] = [0.0, 0.0, 0.0]
        ops = list(ops)
        ops[index] = Op("xform", stripped)
    key = (part.name, tuple((op.kind, _frozen(op.params)) for op in ops))
    hit = cache.get(key)
    if hit is None:
        try:
            mesh, rigid = _local(part, cfg, ops)
            hit = (mesh, rigid, mesh.digest())
        except KernelError as e:
            hit = (e.code, e.detail, e.op_index)
        cache.put(key, hit)
    if len(hit) == 3 and isinstance(hit[0], str):
        error = KernelError(hit[0], hit[1])
        error.part, error.op_index = part.name, hit[2]
        raise error
    mesh, rigid, digest = hit
    return mesh, rigid, pose, digest


def _suffix(axes):
    return "".join(f".mirror_{a}" for a in sorted(axes))


def _reflection(axes):
    m = np.eye(4)
    for a in axes:
        i = "xy".index(a)
        m[i, i] = -1
    return m


def _reflected(item, axes):
    m = _reflection(axes)
    verts = item.mesh.verts * np.diag(m)[:3]
    faces = item.mesh.faces
    if len(axes) % 2:
        faces = [f[::-1] for f in faces]
    return Mesh(verts, faces, item.mesh.seams), m @ item.frame @ m


def build(program, cfg, cache=None) -> list:
    """Return [PartMesh]: parts by depth then name, each followed by its mirror copies.

    With a BuildCache, meshes equal the plain build up to float noise and carry key/place."""
    errors, program = analyse(program, cfg)
    if errors:
        raise IRError("; ".join(errors))
    by_name = {p.name: p for p in program.parts}

    def chain(part):
        while part is not None:
            yield part
            part = by_name.get(part.parent)

    order = sorted(program.parts, key=lambda p: (sum(1 for _ in chain(p)), p.name))
    frames, axes, out = {}, {}, []
    for part in order:
        outer = frames[part.parent] if part.parent else np.eye(4)
        if cache is None:
            mesh, rigid = _local(part, cfg)
            mesh.verts = mesh.verts @ outer[:3, :3].T + outer[:3, 3]
            key = place = None
        else:
            local, rigid, pose, key = _cached(part, cfg, cache)
            place = outer @ pose
            mesh = local.moved(place)
            rigid = pose @ rigid
        frames[part.name] = outer @ rigid
        axes[part.name] = {p.mirror for p in chain(part)} - {"none"}
        original = PartMesh(part.name, part.parent, part.color, mesh, frames[part.name], key, place)
        out.append(original)
        for size in range(1, len(axes[part.name]) + 1):
            for chosen in combinations(sorted(axes[part.name]), size):
                twin, frame = _reflected(original, chosen)
                parent = part.parent
                if parent:
                    parent += _suffix(set(chosen) & axes[parent])
                twin_key = twin_place = None
                if key is not None:  # faces are reversed for an odd count: axes go in the key
                    twin_key = key + "".join(chosen).encode()
                    twin_place = _reflection(chosen) @ place
                out.append(PartMesh(part.name + _suffix(chosen), parent, part.color,
                                    twin, frame, twin_key, twin_place))
    return out
