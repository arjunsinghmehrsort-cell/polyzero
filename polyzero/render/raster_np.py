"""CPU reference rasteriser: the classic per-triangle bounding-box loop. Slow, independent oracle
for the PyTorch one, and the fallback when no GPU is available."""
import numpy as np

from .rig import project


def rasterise(soup, views, res, cfg):
    """-> depth (V,res,res) float (inf = empty), tri (V,res,res) int (-1 = empty)."""
    tri = soup["verts"]
    px, py, pz = project(tri.reshape(-1, 3), views, res)
    count = len(tri)
    px, py, pz = (a.reshape(len(views), count, 3) for a in (px, py, pz))
    eps = cfg["render"]["edge_eps"]
    depth = np.full((len(views), res, res), np.inf)
    ids = np.full((len(views), res, res), -1, dtype=np.int64)
    for v in range(len(views)):
        for t in range(count):
            x, y, z = px[v, t], py[v, t], pz[v, t]
            area = (x[1] - x[0]) * (y[2] - y[0]) - (x[2] - x[0]) * (y[1] - y[0])
            if abs(area) < eps:
                continue
            x0, x1 = max(int(np.floor(x.min() - 0.5)), 0), min(int(np.ceil(x.max() - 0.5)), res - 1)
            y0, y1 = max(int(np.floor(y.min() - 0.5)), 0), min(int(np.ceil(y.max() - 0.5)), res - 1)
            if x1 < x0 or y1 < y0:
                continue
            gx, gy = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
            w0 = (x[2] - x[1]) * (gy - y[1]) - (y[2] - y[1]) * (gx - x[1])
            w1 = (x[0] - x[2]) * (gy - y[2]) - (y[0] - y[2]) * (gx - x[2])
            w2 = (x[1] - x[0]) * (gy - y[0]) - (y[1] - y[0]) * (gx - x[0])
            sign = 1.0 if area > 0 else -1.0
            inside = (w0 * sign >= 0) & (w1 * sign >= 0) & (w2 * sign >= 0)
            z_here = (w0 * z[0] + w1 * z[1] + w2 * z[2]) / area
            window = (slice(y0, y1 + 1), slice(x0, x1 + 1))
            better = inside & (z_here < depth[v][window])
            depth[v][window] = np.where(better, z_here, depth[v][window])
            ids[v][window] = np.where(better, t, ids[v][window])
    return depth, ids
