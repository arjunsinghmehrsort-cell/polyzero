"""M1.6 compaction pass (D38(4) + advisor step-5 rule 2): merge decomposed pieces into array and
mirror parts. Pure geometry on the fits; the builder keeps a merge only if fitness is not worse.

Pieces are alike when they have the same prim type, sizes within `compact.tol_vox` voxels (x/y
may be swapped for radial rings), the same taper (±0.1) and the same bottom z. Then, on disjoint
groups, in this order:
  radial: >= 3 alike pieces at equal radius (± tol) around a common centre, evenly spaced over a
          full circle -> prim at (r, 0), `array radial` about z, then rotate/translate into place;
  linear: >= 3 alike pieces in a row along x, y or z, evenly spaced -> `array linear`;
  mirror: 2 alike pieces mirrored about x = 0 or y = 0 -> the + side piece with `mirror: x|y`.
"""
import math

import numpy as np

from .decompose import part_ops


def _alike(a, b, tol, swap=False):
    sa, sb = a["hi"] - a["lo"], b["hi"] - b["lo"]
    same = np.all(np.abs(sa - sb) <= tol)
    if swap:
        same = same or np.all(np.abs(sa - sb[[1, 0, 2]]) <= tol)
    # box vs cyl is a coin-flip on a small square cross-section (a post at 45 degrees voxelises
    # squarer): such pieces count as the same type
    types = a["type"] == b["type"] or ({a["type"], b["type"]} == {"box", "cyl"}
                                       and abs(sa[0] - sa[1]) <= tol and abs(sb[0] - sb[1]) <= tol)
    return types and same and abs(a["taper"] - b["taper"]) <= 0.1 and abs(a["lo"][2] - b["lo"][2]) <= tol


def _majority(fits, g):
    """The most common prim type in a group (ties: the first member's)."""
    kinds = [fits[i]["type"] for i in g]
    return max(dict.fromkeys(kinds), key=kinds.count)


def _centre(f):
    return np.array([(f["lo"][0] + f["hi"][0]) / 2, (f["lo"][1] + f["hi"][1]) / 2, f["lo"][2]])


def _groups(fits, idx, tol, swap):
    """Greedy partition of `idx` into alike groups (first member is the reference)."""
    groups, left = [], list(idx)
    while left:
        ref = left.pop(0)
        g = [ref] + [j for j in left if _alike(fits[ref], fits[j], tol, swap)]
        left = [j for j in left if j not in g]
        groups.append(g)
    return groups


def _radial(fits, g, tol, cfg, blind):
    c = np.array([_centre(fits[i]) for i in g])
    centre = c[:, :2].mean(0)
    rel = c[:, :2] - centre
    r = np.linalg.norm(rel, axis=1)
    if r.mean() <= 2 * tol or np.any(np.abs(r - r.mean()) > tol):
        return None
    ang = np.degrees(np.arctan2(rel[:, 1], rel[:, 0])) % 360
    order = np.argsort(ang)
    ang = ang[order]
    n = len(g)
    gaps = np.diff(np.concatenate([ang, [ang[0] + 360]]))
    slack = max(math.degrees(tol / r.mean()), cfg["compact"]["angle_tol_deg"])
    if np.any(np.abs(gaps - 360 / n) > slack):
        return None
    # the base piece is sized as seen at angle 0: use the member nearest a multiple of 90 degrees
    k = int(np.argmin(np.abs(((ang + 45) % 90) - 45)))
    base = fits[g[order[k]]]
    size = base["hi"] - base["lo"]
    if round(ang[k] / 90) % 2 == 1:
        size = size[[1, 0, 2]]
    unit = dict(base, type=_majority(fits, g), lo=np.array([-size[0] / 2, -size[1] / 2, 0.0]),
                hi=np.array([size[0] / 2, size[1] / 2, size[2]]))
    ops = part_ops(unit, blind, cfg, translate=False)
    dec = cfg["canonical_decimals"]
    ops.append({"xform": {"translate": [round(float(r.mean()), dec), 0.0, round(float(c[0, 2]), dec) + 0.0]}})
    ops.append({"array": {"mode": "radial", "count": n, "axis": "z", "angle": 360}})
    turn = round(float(ang[0]) % (360 / n), 3)
    place = {}
    if abs(turn) > 1e-3:
        place["rotate"] = [0.0, 0.0, turn]
    if np.any(np.abs(np.round(centre, dec)) > 0):
        place["translate"] = [round(float(centre[0]), dec) + 0.0, round(float(centre[1]), dec) + 0.0, 0.0]
    if place:
        ops.append({"xform": place})
    return ops


def _linear(fits, g, tol, cfg, blind):
    c = np.array([_centre(fits[i]) for i in g])
    for axis in range(3):
        others = [a for a in range(3) if a != axis]
        if np.any(np.ptp(c[:, others], axis=0) > tol):
            continue
        order = np.argsort(c[:, axis])
        step = np.diff(c[order], axis=0)
        if np.linalg.norm(step.mean(0)) <= tol or np.any(np.abs(step - step.mean(0)) > tol):
            continue
        first = dict(fits[g[order[0]]], type=_majority(fits, g))
        ops = part_ops(first, blind, cfg)
        dec = cfg["canonical_decimals"]
        offset = [round(float(v), dec) + 0.0 for v in step.mean(0)]
        ops.append({"array": {"mode": "linear", "count": len(g), "offset": offset}})
        return ops, [g[i] for i in order]
    return None


def _mirror(fits, a, b, tol):
    ca, cb = _centre(fits[a]), _centre(fits[b])
    for axis, name in ((0, "x"), (1, "y")):
        twin = cb.copy()
        twin[axis] = -twin[axis]
        if abs(ca[axis]) > tol and np.all(np.abs(ca - twin) <= tol):
            return name, (a if ca[axis] > 0 else b)
    return None


def compact(fits, grid, blind, cfg):
    """fits (largest first) -> list of merges {members: [fit indices], part: part dict without a
    name}, disjoint, biggest groups first."""
    tol = cfg["compact"]["tol_vox"] * grid.size
    merges = []
    used = {i for i, f in enumerate(fits) if "R" in f}  # oriented fits (M1.8 step 2) are never merged
    for g in _groups(fits, [i for i in range(len(fits)) if i not in used], tol, swap=True):
        if len(g) >= 3:
            ops = _radial(fits, g, tol, cfg, blind)
            if ops:
                merges.append({"members": sorted(g), "kind": "radial", "part": {"color": 0, "ops": ops}})
                used |= set(g)
    for g in _groups(fits, [i for i in range(len(fits)) if i not in used], tol, swap=False):
        if len(g) >= 3:
            got = _linear(fits, g, tol, cfg, blind)
            if got:
                merges.append({"members": sorted(g), "kind": "linear", "part": {"color": 0, "ops": got[0]}})
                used |= set(g)
    left = [i for i in range(len(fits)) if i not in used]
    for i in left:
        if i in used:
            continue
        for j in left:
            if j <= i or j in used or not _alike(fits[i], fits[j], tol):
                continue
            m = _mirror(fits, i, j, tol)
            if m:
                axis, keep = m
                merges.append({"members": [i, j], "kind": "mirror",
                               "part": {"color": 0, "mirror": axis, "ops": part_ops(dict(fits[keep], type=fits[i]["type"]), blind, cfg)}})
                used |= {i, j}
                break
    merges.sort(key=lambda m: -len(m["members"]))
    return merges
