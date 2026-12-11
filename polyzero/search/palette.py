"""M1.6 palette from the target renders (D38): the rgb images are flat palette colours (no
shading), so the visible palette is the set of unique colours inside the silhouette, ordered by
pixel count (most used first). More than `palette.max_colours` unique colours (a future shaded or
photographed target) -> weighted k-means down to that many, deterministic (init = the most-used
colours)."""
import numpy as np


def _hex(rgb):
    return "#" + "".join(f"{int(round(float(c) * 255)):02X}" for c in rgb)


def palette(blind, cfg):
    """-> list of '#RRGGBB', most-used first (ties: lowest code)."""
    sil = np.asarray(blind.silhouette, bool)
    rgb = np.asarray(blind.rgb, float)[sil]
    codes = np.round(np.clip(rgb, 0, 1) * 255).astype(np.int64)
    keys = (codes[:, 0] << 16) | (codes[:, 1] << 8) | codes[:, 2]
    uniq, counts = np.unique(keys, return_counts=True)
    order = np.lexsort((uniq, -counts))
    uniq, counts = uniq[order], counts[order]
    cols = np.stack([(uniq >> 16) & 255, (uniq >> 8) & 255, uniq & 255], 1) / 255.0
    k = cfg["palette"]["max_colours"]
    if len(cols) > k:
        cols = _kmeans(cols, counts.astype(float), k, cfg["palette"]["kmeans_iters"])
    return [_hex(c) for c in cols]


def _kmeans(cols, weights, k, iters):
    """Weighted k-means on unique colours; centres start at the k most-used colours."""
    centres = cols[:k].copy()
    for _ in range(iters):
        near = np.argmin(((cols[:, None, :] - centres[None]) ** 2).sum(-1), axis=1)
        new = centres.copy()
        for j in range(k):
            w = weights[near == j]
            if w.sum() > 0:
                new[j] = (cols[near == j] * w[:, None]).sum(0) / w.sum()
        if np.allclose(new, centres):
            break
        centres = new
    mass = np.array([weights[np.argmin(((cols[:, None, :] - centres[None]) ** 2).sum(-1), axis=1) == j].sum() for j in range(k)])
    return centres[np.argsort(-mass, kind="stable")]
