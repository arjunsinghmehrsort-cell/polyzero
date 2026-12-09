"""Run a program: one world-space mesh per part, with the part's rigid frame (pivot)."""
from dataclasses import dataclass
from itertools import combinations

import numpy as np

from ..ir.schema import IRError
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


def _local(part, cfg):
    """The part's mesh in its parent's frame, and the rigid transform its xforms add."""
    rigid = np.eye(4)
    mesh = None
    for index, op in enumerate(part.ops):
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


def _suffix(axes):
    return "".join(f".mirror_{a}" for a in sorted(axes))


def _reflected(item, axes):
    m = np.eye(4)
    for a in axes:
        i = "xy".index(a)
        m[i, i] = -1
    verts = item.mesh.verts * np.diag(m)[:3]
    faces = item.mesh.faces
    if len(axes) % 2:
        faces = [f[::-1] for f in faces]
    return Mesh(verts, faces, item.mesh.seams), m @ item.frame @ m


def build(program, cfg) -> list:
    """Return [PartMesh]: parts by depth then name, each followed by its mirror copies."""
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
        mesh, rigid = _local(part, cfg)
        outer = frames[part.parent] if part.parent else np.eye(4)
        mesh.verts = mesh.verts @ outer[:3, :3].T + outer[:3, 3]
        frames[part.name] = outer @ rigid
        axes[part.name] = {p.mirror for p in chain(part)} - {"none"}
        original = PartMesh(part.name, part.parent, part.color, mesh, frames[part.name])
        out.append(original)
        for size in range(1, len(axes[part.name]) + 1):
            for chosen in combinations(sorted(axes[part.name]), size):
                twin, frame = _reflected(original, chosen)
                parent = part.parent
                if parent:
                    parent += _suffix(set(chosen) & axes[parent])
                out.append(PartMesh(part.name + _suffix(chosen), parent, part.color,
                                    twin, frame))
    return out
