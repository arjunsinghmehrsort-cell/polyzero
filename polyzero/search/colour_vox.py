"""M1.8 (b) colour-aware decomposition: a palette colour for every hull voxel, from the renders.

Blind-legal (D39(1)): the rgb renders are flat palette colours. A hull surface voxel is seen in a
view when its centre projects inside the image onto a drawn pixel whose depth is within
`colour_vox.depth_eps_vox` voxels of the voxel centre's depth. Each view that sees it votes with
that pixel's palette index (nearest palette RGB); the voxel takes the most votes (ties: the lower
index = the more used colour). Hull voxels with no vote (interior, or never visible) take the
majority colour of their labelled 6-neighbours, by repeated dilation inside the hull.

`regions` then splits the hull into 6-connected same-colour regions, the decomposition's start
nodes (instead of the occupancy components): regions under `min_voxels` (the caller passes
max(decompose.min_voxels, colour_vox.min_share x hull voxels): hulls range from ~5k voxels (street
lamp) to ~430k (barrel), and carving leftovers in the barrel's top recess make clumps up to 0.43%)
merge into the neighbour they share the most faces with, then, while there are more regions than the start cap,
the smallest merges the same way. numpy only (D29).
"""
import numpy as np

from ..render.rig import project
from .carve import label_sparse


def _pal_rgb(pal):
    return np.array([[int(h[i:i + 2], 16) for i in (1, 3, 5)] for h in pal], float) / 255.0


def _surface(vol):
    """Hull voxels with at least one empty 6-neighbour (the grid edge counts as empty)."""
    pad = np.pad(vol, 1)
    inner = np.ones_like(vol)
    for axis in range(3):
        for step in (1, -1):
            inner &= np.roll(pad, step, axis)[1:-1, 1:-1, 1:-1]
    return vol & ~inner


def voxel_colours(hull, grid, blind, pal, cfg):
    """-> int (n^3,) palette index per voxel, -1 outside the hull."""
    c = cfg["colour_vox"]
    n = grid.n
    vol = np.asarray(hull, bool).reshape(n, n, n)
    out = np.full(n ** 3, -1, np.int64)
    if not vol.any() or not pal:
        return out
    prgb = _pal_rgb(pal)
    surf = np.flatnonzero(_surface(vol).reshape(-1))
    pts = grid.centres(surf)
    res = blind.res
    depth = np.asarray(blind.depth, np.float32)
    rgb = np.asarray(blind.rgb, float)
    eps = c["depth_eps_vox"] * grid.size
    votes = np.zeros((len(surf), len(pal)), np.int32)
    for k, v in enumerate(blind.views):
        px, py, pz = project(pts, [v], res)
        ix, iy = np.floor(px[0]).astype(np.int64), np.floor(py[0]).astype(np.int64)
        inside = (ix >= 0) & (ix < res) & (iy >= 0) & (iy < res)
        ix, iy = np.clip(ix, 0, res - 1), np.clip(iy, 0, res - 1)
        d = depth[k][iy, ix]
        seen = inside & np.isfinite(d) & (np.abs(pz[0] - d) <= eps)
        if not seen.any():
            continue
        col = rgb[k][iy[seen], ix[seen]]
        near = np.argmin(((col[:, None, :] - prgb[None]) ** 2).sum(-1), axis=1)
        np.add.at(votes, (np.flatnonzero(seen), near), 1)
    voted = votes.sum(1) > 0
    out[surf[voted]] = np.argmax(votes[voted], axis=1)  # argmax: ties go to the lower index
    _fill(out, vol, len(pal), c["max_fill_rounds"])
    return out


def _fill(lab, vol, k, rounds):
    """Give unlabelled hull voxels the majority label of their labelled 6-neighbours, in place,
    repeated until none is left or `rounds` (voxels still unlabelled then take label 0)."""
    n = vol.shape[0]
    nz = np.argwhere(vol)
    lo, hi = nz.min(0), nz.max(0) + 1  # work in the hull's box only
    box = tuple(slice(a, b) for a, b in zip(lo, hi))
    sub = lab.reshape(n, n, n)[box].copy()
    inside = vol[box]
    for _ in range(rounds):
        todo = inside & (sub < 0)
        if not todo.any():
            break
        pad = np.pad(sub, 1, constant_values=-1)
        count = np.zeros((k,) + sub.shape, np.int8)
        for axis in range(3):
            for step in (1, -1):
                nb = np.roll(pad, step, axis)[1:-1, 1:-1, 1:-1]
                for j in range(k):
                    count[j] += nb == j
        best = count.argmax(0)
        grow = todo & (count.max(0) > 0)
        if not grow.any():
            break
        sub[grow] = best[grow]
    sub[inside & (sub < 0)] = 0
    full = lab.reshape(n, n, n)
    full[box] = np.where(inside, sub, full[box])


def regions(colours, n, min_voxels, cap):
    """-> [(sorted flat voxel indices, palette index)], largest first (ties: lowest voxel index):
    the 6-connected same-colour regions of `colours` (-1 = empty), small ones merged (see module
    doc). A region with no neighbour that is under `min_voxels` is dropped (as `components` does)."""
    reg = np.zeros(n ** 3, np.int64)
    colour_of, size, k = {}, {}, 0
    for j in range(int(colours.max()) + 1 if (colours >= 0).any() else 0):
        idx = np.flatnonzero(colours == j)
        if not len(idx):
            continue
        lab = label_sparse(idx, n, 1)
        for b in range(1, lab.max() + 1):
            k += 1
            reg[idx[lab == b]] = k
            colour_of[k], size[k] = j, int((lab == b).sum())
    # face counts between regions
    vol = reg.reshape(n, n, n)
    adj = {r: {} for r in size}
    for axis in range(3):
        a = np.moveaxis(vol, axis, 0)[:-1].reshape(-1)
        b = np.moveaxis(vol, axis, 0)[1:].reshape(-1)
        m = (a > 0) & (b > 0) & (a != b)
        if not m.any():
            continue
        lo, hi = np.minimum(a[m], b[m]), np.maximum(a[m], b[m])
        pairs, counts = np.unique(np.stack([lo, hi], 1), axis=0, return_counts=True)
        for (p, q), cnt in zip(pairs.tolist(), counts.tolist()):
            adj[p][q] = adj[p].get(q, 0) + cnt
            adj[q][p] = adj[q].get(p, 0) + cnt
    parent = {r: r for r in size}
    alive = set(size)

    while True:
        small = [r for r in alive if size[r] < min_voxels]
        if small:
            r = min(small, key=lambda q: (size[q], q))
        elif len(alive) > cap:
            r = min(alive, key=lambda q: (size[q], q))
        else:
            break
        alive.discard(r)
        if not adj[r]:
            continue  # isolated: dropped (small) or beyond the cap
        into = max(adj[r], key=lambda q: (adj[r][q], size[q], -q))
        parent[r] = into
        size[into] += size[r]
        for q, cnt in adj[r].items():
            if q == into:
                continue
            adj[into][q] = adj[into].get(q, 0) + cnt
            adj[q][into] = adj[q].get(into, 0) + cnt
            adj[q].pop(r, None)
        adj[into].pop(r, None)
        adj[r] = {}

    def root(r):
        while parent[r] != r:
            r = parent[r]
        return r

    out = []
    for r in alive:
        members = [q for q in size if root(q) == r and (q == r or parent[q] != q)]
        idx = np.flatnonzero(np.isin(reg, members))
        out.append((idx, colour_of[r]))
    out.sort(key=lambda t: (-len(t[0]), int(t[0][0])))
    return out


def min_region(hull, cfg):
    """The smallest colour region kept as its own start node (see the module doc)."""
    return max(cfg["decompose"]["min_voxels"], int(round(cfg["colour_vox"]["min_share"] * int(np.sum(hull)))))
