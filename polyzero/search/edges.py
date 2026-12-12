"""M1.8 outline cuts (Arjun's idea, 12 Dec: work from the uncoloured shape, its outlines, depth and
angles): where are the lines a person would draw on the object, from the renders alone (D39(1))?

In each view, an outline pixel is (a) on the silhouette contour, (b) at a depth jump between
4-neighbours larger than `edges.depth_jump_vox` voxels (one surface in front of another: a hoop rim,
a ledge), or (c) at a crease, where neighbouring normals turn by more than `edges.crease_deg`
(above the 60 deg facet angle of a 6-segment cyl, so low-poly round sides are not creases).
Outline lines are grown by half a voxel in pixels. A hull surface voxel seen in a view (depth
within `colour_vox.depth_eps_vox` voxels, as for colour) that lands on an outline pixel is an edge
voxel. `edge_cuts` then offers the layers where edge voxels pile up as cut candidates, and the
best-first gain rule decides as for every other cut. No colour: works for one-colour props and,
later, photos. numpy only (D29).
"""
import math

import numpy as np

from ..render.rig import project
from .carve import _grow, _shift
from .colour_vox import _surface


def outline_pixels(blind, grid, cfg):
    """-> bool (V, res, res): outline pixels per view (contour, depth jumps, creases), grown."""
    e = cfg["edges"]
    depth = np.asarray(blind.depth, np.float32)
    normal = np.asarray(blind.normal, np.float32)
    sil = np.isfinite(depth)
    jump = e["depth_jump_vox"] * grid.size
    cos_t = math.cos(math.radians(e["crease_deg"]))
    out = np.zeros_like(sil)
    for axis in (1, 2):
        for step in (1, -1):
            s2 = _shift(sil, step, axis, False)
            d2 = _shift(depth, step, axis, np.inf)
            n2 = np.stack([_shift(normal[..., c], step, axis, 0.0) for c in range(3)], -1)
            both = sil & s2
            out |= sil & ~s2  # contour
            near = np.abs(np.where(both, depth - np.where(both, d2, 0.0), 0.0)) > jump
            out |= both & near  # depth jump
            out |= both & ~near & ((normal * n2).sum(-1) < cos_t)  # crease
    voxel_px = grid.size * blind.res / (2 * blind.views[0]["half"])
    return _grow(out, max(1, math.ceil(voxel_px / 2)))


def edge_voxels(hull, grid, blind, cfg):
    """-> (edge bool (n^3,), seen bool (n^3,)): seen hull surface voxels, and those on an outline."""
    n = grid.n
    vol = np.asarray(hull, bool).reshape(n, n, n)
    edge, seen = np.zeros(n ** 3, bool), np.zeros(n ** 3, bool)
    if not vol.any():
        return edge, seen
    lines = outline_pixels(blind, grid, cfg)
    surf = np.flatnonzero(_surface(vol).reshape(-1))
    pts = grid.centres(surf)
    res = blind.res
    depth = np.asarray(blind.depth, np.float32)
    eps = cfg["colour_vox"]["depth_eps_vox"] * grid.size
    hit, saw = np.zeros(len(surf), bool), np.zeros(len(surf), bool)
    for k, v in enumerate(blind.views):
        px, py, pz = project(pts, [v], res)
        ix, iy = np.floor(px[0]).astype(np.int64), np.floor(py[0]).astype(np.int64)
        inside = (ix >= 0) & (ix < res) & (iy >= 0) & (iy < res)
        ix, iy = np.clip(ix, 0, res - 1), np.clip(iy, 0, res - 1)
        d = depth[k][iy, ix]
        s = inside & np.isfinite(d) & (np.abs(pz[0] - d) <= eps)
        saw |= s
        hit |= s & lines[k][iy, ix]
    seen[surf[saw]] = True
    edge[surf[hit]] = True
    return edge, seen


def edge_cuts(idx, coord, axis, cue, cfg):
    """Cut candidates of a piece along `axis` from its edge voxels: layers whose share of edge
    voxels among the seen ones (>= `edges.min_layer` seen) is a local peak above `edges.frac`;
    both cut positions around the edge layer are offered, best share first. -> list of layers."""
    e, d = cfg["edges"], cfg["decompose"]
    edge, seen = cue
    s = seen[idx]
    k = coord[s, axis]
    if len(k) < 2 * d["min_voxels"]:
        return []
    lo, hi = int(coord[:, axis].min()), int(coord[:, axis].max())
    nk = hi - lo + 1
    if nk < 2 * d["min_slab"]:
        return []
    cnt = np.bincount(k - lo, minlength=nk).astype(float)
    hits = np.bincount(k - lo, weights=edge[idx[s]].astype(float), minlength=nk)
    frac = np.where(cnt >= e["min_layer"], hits / np.maximum(cnt, 1), 0.0)
    found = {}
    for i in range(1, nk - 1):
        if frac[i] > e["frac"] and frac[i] >= frac[i - 1] and frac[i] >= frac[i + 1]:
            for layer in (lo + i, lo + i + 1):
                if layer - lo >= d["min_slab"] and hi + 1 - layer >= d["min_slab"]:
                    found[layer] = max(found.get(layer, 0.0), frac[i])
    order = sorted(found.items(), key=lambda t: (-t[1], t[0]))
    return [layer for layer, _ in order[:d["cut_candidates"]]]
