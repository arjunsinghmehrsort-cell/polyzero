"""PyTorch hard-edge rasteriser (works on ROCm and CPU): dense edge functions, z-buffer by min.

Every triangle is tested against every pixel in chunks. For the M1 meshes (at most 10k triangles)
that is plenty fast and has no dependency beyond torch.
"""
import numpy as np
import torch

from . import raster_np  # noqa: F401  (re-exported for callers that want the CPU oracle)
from .rig import project


def device(prefer="cuda"):
    return torch.device(prefer if prefer == "cpu" or torch.cuda.is_available() else "cpu")


def rasterise(soup, views, res, cfg, dev=None):
    """-> depth (V,res,res) float32 (inf = empty), tri (V,res,res) int64 (-1 = empty), on `dev`.

    Triangles are bucketed by the size of their pixel bounding box; each bucket tests a small
    window per triangle and writes the nearest hit with one scatter-min on a packed
    (quantised depth, triangle id) key.
    """
    dev = dev or device()
    sizes = list(cfg["render"]["bucket_sizes"])
    if any(not isinstance(v, int) or v <= 0 for v in sizes) or any(b <= a for a, b in zip(sizes, sizes[1:])):
        raise ValueError(f"render.bucket_sizes must be strictly increasing positive integers: {sizes}")
    tri = soup["verts"]
    count, nv = len(tri), len(views)
    px, py, pz = (torch.as_tensor(a.reshape(nv, count, 3), dtype=torch.float32, device=dev)
                  for a in project(tri.reshape(-1, 3), views, res))
    c = cfg["render"]
    eps, id_bits = c["edge_eps"], c["id_bits"]
    levels = float(2 ** (62 - id_bits))
    zlow = pz.amin(dim=(1, 2), keepdim=True)
    zspan = (pz.amax(dim=(1, 2), keepdim=True) - zlow).clamp(min=1e-6)
    pixels = res * res
    inf = torch.iinfo(torch.int64).max
    buffer = torch.full((nv * pixels,), inf, dtype=torch.int64, device=dev)

    x0 = (px.amin(dim=2) - 0.5).floor().clamp(min=0)
    x1 = (px.amax(dim=2) - 0.5).ceil().clamp(max=res - 1)
    y0 = (py.amin(dim=2) - 0.5).floor().clamp(min=0)
    y1 = (py.amax(dim=2) - 0.5).ceil().clamp(max=res - 1)
    size = torch.maximum(x1 - x0, y1 - y0) + 1
    area = (px[..., 1] - px[..., 0]) * (py[..., 2] - py[..., 0]) \
        - (px[..., 2] - px[..., 0]) * (py[..., 1] - py[..., 0])
    drawn = (size > 0) & (x1 >= x0) & (y1 >= y0) & (area.abs() >= eps)
    low_size = 0
    for window in list(c["bucket_sizes"]) + [res]:
        window = min(window, res)
        pick = drawn & (size > low_size) & (size <= window)
        low_size = window
        views_i, tris_i = pick.nonzero(as_tuple=True)
        if not len(views_i):
            continue
        step = max(1, int(c["chunk_elements"] // (window * window)))
        offsets = torch.arange(window, device=dev)
        for s0 in range(0, len(views_i), step):
            v, t = views_i[s0:s0 + step], tris_i[s0:s0 + step]
            x, y, z, ar = px[v, t], py[v, t], pz[v, t], area[v, t]
            gx = x0[v, t][:, None, None] + offsets[None, None, :]       # (n, 1, W)
            gy = y0[v, t][:, None, None] + offsets[None, :, None]       # (n, W, 1)
            ok = (gx <= x1[v, t][:, None, None]) & (gy <= y1[v, t][:, None, None])
            cx, cy = gx + 0.5, gy + 0.5

            def edge(i, j):
                return (x[:, j, None, None] - x[:, i, None, None]) * (cy - y[:, i, None, None]) \
                    - (y[:, j, None, None] - y[:, i, None, None]) * (cx - x[:, i, None, None])
            w0, w1, w2 = edge(1, 2), edge(2, 0), edge(0, 1)
            sign = torch.where(ar > 0, 1.0, -1.0)[:, None, None]
            hit = ok & (w0 * sign >= 0) & (w1 * sign >= 0) & (w2 * sign >= 0)
            depth = (w0 * z[:, 0, None, None] + w1 * z[:, 1, None, None]
                     + w2 * z[:, 2, None, None]) / ar[:, None, None]
            quant = (((depth - zlow[v]) / zspan[v]).clamp(0, 1) * (levels - 1)).long()
            key = (quant << id_bits) | t[:, None, None]
            flat = (v[:, None, None] * pixels + gy.long() * res + gx.long())
            buffer.scatter_reduce_(0, flat[hit], key[hit], reduce="amin", include_self=True)
    empty = buffer == inf
    ids = torch.where(empty, torch.full_like(buffer, -1), buffer & ((1 << id_bits) - 1))
    quant = (buffer >> id_bits).float() / (levels - 1)
    depth = quant.reshape(nv, pixels) * zspan[:, :, 0] + zlow[:, :, 0]
    depth = torch.where(empty.reshape(nv, pixels), torch.full_like(depth, float("inf")), depth)
    return depth.reshape(nv, res, res), ids.reshape(nv, res, res)


def channels(soup, depth, tri, dev=None):
    """Silhouette, part-ID, colour index and normal images from the triangle-ID image."""
    dev = depth.device
    hit = tri >= 0
    safe = tri.clamp(min=0)
    part = torch.as_tensor(soup["part"], device=dev)[safe]
    colour = torch.as_tensor(soup["colour"], device=dev)[safe]
    normal = torch.as_tensor(soup["normal"], dtype=torch.float32, device=dev)[safe]
    return {"silhouette": hit, "depth": depth, "tri": tri,
            "part": torch.where(hit, part, torch.full_like(part, -1)),
            "colour": torch.where(hit, colour, torch.full_like(colour, -1)),
            "normal": normal * hit[..., None]}
