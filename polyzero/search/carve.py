"""M1.6 occupancy from renders (D38(3)): silhouette + depth space carving on a voxel grid.

The grid is the rig's frame cube (centre +- half) cut into G^3 voxels. A voxel is carved away
if, in any rig view, its centre projects outside the (grown) silhouette, or lies in front of the
rendered surface by more than `depth_eps` voxels (the nearest depth in a pixel window is
used, window = the voxel half-diagonal in pixels, so only clearly-empty space is carved). The silhouette is grown by the voxel's half-diagonal
in pixels so thin parts (poles, blades) survive. numpy only (D29: no scipy).
"""
import math

import numpy as np

from ..render import rasterise, triangle_soup
from ..render.rig import project


class Grid:
    """Voxel centres of the rig's frame cube. index (i, j, k) -> world point; i along world x."""

    def __init__(self, centre, half, n):
        self.n, self.centre, self.half = n, np.asarray(centre, float), float(half)
        self.size = 2 * self.half / n  # voxel edge (world units)
        axis = (np.arange(n) + 0.5) * self.size - self.half
        x, y, z = np.meshgrid(axis, axis, axis, indexing="ij")
        self.points = np.stack([x, y, z], -1).reshape(-1, 3) + self.centre

    def index(self, points):
        """World points -> (m, 3) int voxel indices (clipped into the grid)."""
        rel = (np.asarray(points, float) - self.centre + self.half) / self.size
        return np.clip(np.floor(rel).astype(int), 0, self.n - 1)


def _shift(a, d, axis, fill):
    """a shifted by d along axis (1 = rows, 2 = cols), filled with `fill` at the edge."""
    out = np.full_like(a, fill)
    n = a.shape[axis]
    src = [slice(None)] * a.ndim
    dst = [slice(None)] * a.ndim
    src[axis] = slice(max(-d, 0), n - max(d, 0))
    dst[axis] = slice(max(d, 0), n - max(-d, 0))
    out[tuple(dst)] = a[tuple(src)]
    return out


def _grow(mask, r):
    """Binary dilation of a (V, H, W) mask by a (2r+1)^2 square (separable, numpy shifts)."""
    out = mask
    for axis in (1, 2):
        acc = out.copy()
        for d in range(1, r + 1):
            acc |= _shift(out, d, axis, False) | _shift(out, -d, axis, False)
        out = acc
    return out


def _near(depth, r):
    """Nearest (smallest) depth in each pixel's (2r+1)^2 window; inf where nothing is drawn."""
    out = depth
    for axis in (1, 2):
        acc = out.copy()
        for d in range(1, r + 1):
            acc = np.minimum(acc, np.minimum(_shift(out, d, axis, np.inf), _shift(out, -d, axis, np.inf)))
        out = acc
    return out


def carve(silhouette, depth, views, res, grid, cfg):
    """-> bool (G^3,) occupancy. silhouette/depth: (V, res, res) numpy images in `views`."""
    c = cfg["carve"]
    voxel_px = grid.size * res / (2 * views[0]["half"])
    r = math.ceil(math.sqrt(3) / 2 * voxel_px)  # a voxel's half-diagonal, in pixels
    sil = _grow(np.asarray(silhouette, bool), r)
    near = _near(np.asarray(depth, float), r)
    eps = c["depth_eps_vox"] * grid.size
    occ = np.ones(len(grid.points), bool)
    for k, v in enumerate(views):
        px, py, pz = project(grid.points, [v], res)
        ix, iy = np.floor(px[0]).astype(int), np.floor(py[0]).astype(int)
        inside = (ix >= 0) & (ix < res) & (iy >= 0) & (iy < res)
        ix, iy = np.clip(ix, 0, res - 1), np.clip(iy, 0, res - 1)
        occ &= inside & sil[k][iy, ix]
        d = near[k][iy, ix]
        occ &= ~(np.isfinite(d) & (pz[0] < d - eps))  # no surface nearby: only the silhouette decides
    return occ


def target_hull(blind, grid, cfg):
    """Occupancy of a BlindTarget (its renders in its own rig)."""
    return carve(blind.silhouette, blind.depth, blind.views, blind.res, grid, cfg)


def model_hull(parts, blind, grid, cfg):
    """Occupancy of a built model, carved from ITS renders in the target's rig (like for like)."""
    if not parts:
        return np.zeros(len(grid.points), bool)
    depth, tri = rasterise(triangle_soup(parts), blind.views, blind.res, cfg)
    depth, tri = depth.cpu().numpy(), tri.cpu().numpy()
    return carve(tri >= 0, depth, blind.views, blind.res, grid, cfg)


def components(occ, n, min_voxels=1):
    """6-connected components of a (n^3,) occupancy -> int labels (n^3,), 0 = empty, 1.. by size
    (largest first). numpy min-label propagation."""
    vol = occ.reshape(n, n, n)
    big = np.iinfo(np.int64).max
    label = np.where(vol, np.arange(vol.size).reshape(vol.shape), big)
    while True:
        new = label.copy()
        for axis in range(3):
            for step in (1, -1):
                shifted = np.roll(label, step, axis)
                edge = [slice(None)] * 3
                edge[axis] = 0 if step == 1 else -1  # np.roll wraps: block the wrap-around
                shifted[tuple(edge)] = big
                new = np.where(vol, np.minimum(new, shifted), big)
        if np.array_equal(new, label):
            break
        label = new
    flat = label.reshape(-1)
    roots, inverse, counts = np.unique(flat, return_inverse=True, return_counts=True)
    order = np.argsort(-counts, kind="stable")
    rank = np.zeros(len(roots), int)
    out_label = 1
    for r in order:
        if roots[r] == big:
            continue
        if counts[r] >= min_voxels:
            rank[r] = out_label
            out_label += 1
    return rank[inverse]


def voxelise(parts, grid):
    """True occupancy of closed part meshes (union), by z-ray parity per voxel column. For tests
    and the hull volume bound only (the builder never sees the target's mesh)."""
    n = grid.n
    occ = np.zeros((n, n, n), bool)
    axis = (np.arange(n) + 0.5) * grid.size - grid.half
    cx, cy = axis + grid.centre[0], axis + grid.centre[1]
    zs = axis + grid.centre[2]
    X, Y = np.meshgrid(cx, cy, indexing="ij")
    px, py = X.reshape(-1), Y.reshape(-1)
    for p in parts:
        tri = triangle_soup([p])["verts"]
        inside = np.zeros((len(px), n), bool)
        for a, b, c in tri:
            v0, v1 = b - a, c - a
            det = v0[0] * v1[1] - v0[1] * v1[0]
            if abs(det) < 1e-15:
                continue
            dx, dy = px - a[0], py - a[1]
            u = (dx * v1[1] - dy * v1[0]) / det
            w = (v0[0] * dy - v0[1] * dx) / det
            hit = (u >= 0) & (w >= 0) & (u + w <= 1)
            if not hit.any():
                continue
            z = a[2] + u[hit] * v0[2] + w[hit] * v1[2]
            inside[hit] ^= zs[None, :] > z[:, None]  # parity: every surface crossing below flips
        occ |= inside.reshape(n, n, n)
    return occ.reshape(-1)
