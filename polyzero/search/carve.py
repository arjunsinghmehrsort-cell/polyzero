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

    def centres(self, idx, dtype=np.float64):
        """Flat voxel indices -> (m, 3) world voxel centres (computed on demand: the full 128^3
        array would be 50 MB, D29)."""
        ijk = np.stack(np.unravel_index(np.asarray(idx), (self.n,) * 3), 1).astype(dtype)
        return ((ijk + 0.5) * self.size - self.half + self.centre).astype(dtype)

    @property
    def points(self):
        """All voxel centres (tests only; builds the whole array)."""
        return self.centres(np.arange(self.n ** 3))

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
    near = _near(np.asarray(depth, np.float32), r)
    eps = c["depth_eps_vox"] * grid.size
    occ = np.zeros(grid.n ** 3, bool)
    for start in range(0, grid.n ** 3, c["block"]):  # blocks keep the peak small (D29)
        idx = np.arange(start, min(start + c["block"], grid.n ** 3))
        pts = grid.centres(idx)
        keep = np.ones(len(idx), bool)
        for k, v in enumerate(views):
            px, py, pz = project(pts[keep], [v], res)
            ix, iy = np.floor(px[0]).astype(np.int32), np.floor(py[0]).astype(np.int32)
            inside = (ix >= 0) & (ix < res) & (iy >= 0) & (iy < res)
            ix, iy = np.clip(ix, 0, res - 1), np.clip(iy, 0, res - 1)
            d = near[k][iy, ix]
            ok = inside & sil[k][iy, ix] & ~(np.isfinite(d) & (pz[0] < d - eps))  # no surface nearby: only the silhouette decides
            keep[np.flatnonzero(keep)[~ok]] = False
            if not keep.any():
                break
        occ[idx] = keep
    return occ


def target_hull(blind, grid, cfg):
    """Occupancy of a BlindTarget (its renders in its own rig)."""
    return carve(blind.silhouette, blind.depth, blind.views, blind.res, grid, cfg)


def model_hull(parts, blind, grid, cfg):
    """Occupancy of a built model, carved from ITS renders in the target's rig (like for like)."""
    if not parts:
        return np.zeros(grid.n ** 3, bool)
    depth, tri = rasterise(triangle_soup(parts), blind.views, blind.res, cfg)
    depth, tri = depth.cpu().numpy(), tri.cpu().numpy()
    return carve(tri >= 0, depth, blind.views, blind.res, grid, cfg)


def components(occ, n, min_voxels=1):
    """6-connected components of a (n^3,) occupancy -> int labels (n^3,), 0 = empty, 1.. by size
    (largest first; ties by lowest voxel index). numpy graph labelling: min-label hooking over the
    voxel adjacency edges with pointer jumping (a few dozen rounds even at 128^3)."""
    occ = np.asarray(occ, bool).reshape(-1)
    out = np.zeros(n ** 3, int)
    idx = np.flatnonzero(occ)
    if not len(idx):
        return out
    pos = np.full(n ** 3, -1, np.int32)
    pos[idx] = np.arange(len(idx), dtype=np.int32)
    coord = np.stack(np.unravel_index(idx, (n, n, n)), 1)
    ea, eb = [], []
    for axis, stride in enumerate((n * n, n, 1)):
        ok = coord[:, axis] < n - 1
        a = idx[ok]
        hit = occ[a + stride]
        ea.append(pos[a[hit]])
        eb.append(pos[a[hit] + stride])
    ea, eb = np.concatenate(ea), np.concatenate(eb)
    lab = np.arange(len(idx))
    while True:
        la, lb = lab[ea], lab[eb]
        lo, hi = np.minimum(la, lb), np.maximum(la, lb)
        new = lab.copy()
        np.minimum.at(new, hi, lo)  # hook the larger root onto the smaller
        while True:  # pointer jumping to the root
            nxt = new[new]
            if np.array_equal(nxt, new):
                break
            new = nxt
        if np.array_equal(new, lab):
            break
        lab = new
    roots, inverse, counts = np.unique(lab, return_inverse=True, return_counts=True)
    order = np.lexsort((roots, -counts))
    rank = np.zeros(len(roots), int)
    k = 1
    for r in order:
        if counts[r] >= min_voxels:
            rank[r] = k
            k += 1
    out[idx] = rank[inverse.reshape(-1)]
    return out


def label_sparse(idx, n, min_voxels=1):
    """6-connected components of the voxels at sorted flat indices `idx` of an n^3 grid -> int labels
    aligned with idx, 0 = dropped (< min_voxels), 1.. by size (largest first; ties by lowest voxel
    index), the same labels `components` gives, without any n^3 array (M1.8: many small blobs)."""
    idx = np.asarray(idx)
    if not len(idx):
        return np.zeros(0, int)
    coord = np.stack(np.unravel_index(idx, (n, n, n)), 1)
    ea, eb = [], []
    for axis, stride in enumerate((n * n, n, 1)):
        ok = np.flatnonzero(coord[:, axis] < n - 1)
        tgt = idx[ok] + stride
        pos = np.minimum(np.searchsorted(idx, tgt), len(idx) - 1)
        hit = idx[pos] == tgt
        ea.append(ok[hit])
        eb.append(pos[hit])
    ea, eb = np.concatenate(ea), np.concatenate(eb)
    lab = np.arange(len(idx))
    while True:
        la, lb = lab[ea], lab[eb]
        lo, hi = np.minimum(la, lb), np.maximum(la, lb)
        new = lab.copy()
        np.minimum.at(new, hi, lo)
        while True:
            nxt = new[new]
            if np.array_equal(nxt, new):
                break
            new = nxt
        if np.array_equal(new, lab):
            break
        lab = new
    roots, inverse, counts = np.unique(lab, return_inverse=True, return_counts=True)
    order = np.lexsort((roots, -counts))
    rank = np.zeros(len(roots), int)
    k = 1
    for r in order:
        if counts[r] >= min_voxels:
            rank[r] = k
            k += 1
    return rank[inverse.reshape(-1)]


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
