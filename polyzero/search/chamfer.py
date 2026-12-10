"""Multi-view silhouette chamfer with an exact gradient, for the refinement's G stage (D31).

IoU is flat almost everywhere for one parameter at a time; this loss has a slope for every part
in every view (the idea behind FroDO's 2D chamfer and Soft Rasterizer / DiffCSG gradients):
  inside = mean over sample points of the target silhouette's distance transform at their
           projection (pulls geometry into the target outline)
  cover  = mean over target-silhouette pixels of the distance to the nearest projected triangle
           (0 when covered; pulls geometry out to fill the outline)
in pixels, averaged over the Target's views. Both are ~0 at the target (pixel rounding only).
Torch autograd gives d loss / d triangle vertices; the caller chains it to the parameters.
Runs on the CPU (D29): float64, no extra dependency.
"""
import numpy as np
import torch

# fixed sample points per triangle (barycentric), plus the corners
BARY = torch.tensor([[1 / 3, 1 / 3, 1 / 3], [.6, .2, .2], [.2, .6, .2], [.2, .2, .6]], dtype=torch.float64)


def _cross2(u, v):
    return u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]


class Chamfer:
    def __init__(self, target, cfg, seed=0):
        g = cfg["refine"]["gradient"]
        self.res = target.res
        sil = target.ch["silhouette"]
        self.dt = target._distance(sil).cpu().double()           # (views, res, res) pixels
        sil = sil.cpu()
        rng = torch.Generator().manual_seed(seed)
        self.pixels = []
        for k in range(len(sil)):
            ys, xs = torch.nonzero(sil[k], as_tuple=True)
            pts = torch.stack([xs, ys], 1).double() + 0.5            # pixel centres
            if len(pts) > g["pixels"]:
                pts = pts[torch.randperm(len(pts), generator=rng)[:g["pixels"]]]
            self.pixels.append(pts)
        self.views = [(torch.tensor(v["centre"], dtype=torch.float64), torch.tensor(v["right"], dtype=torch.float64),
                       torch.tensor(v["up"], dtype=torch.float64), float(v["half"])) for v in target.views]

    def _project(self, X, view):
        c, r, u, half = view
        rel = X - c
        return torch.stack([(rel @ r / (2 * half) + 0.5) * self.res, (0.5 - rel @ u / (2 * half)) * self.res], -1)

    def loss(self, tri):
        """tri: (t, 3, 3) float64 tensor of world triangles -> scalar tensor."""
        samples = torch.cat([torch.einsum("bk,tkj->tbj", BARY, tri).reshape(-1, 3), tri.reshape(-1, 3)])
        total = 0.0
        for k, view in enumerate(self.views):
            q = self._project(samples, view)
            grid = (q / self.res * 2 - 1)[None, None]
            inside = torch.nn.functional.grid_sample(self.dt[k][None, None], grid, align_corners=False,
                                                     padding_mode="border")[0, 0, 0]
            t2 = self._project(tri, view)                              # (t, 3, 2)
            pix = self.pixels[k][:, None]                              # (m, 1, 2)
            a, b, c = t2[:, 0], t2[:, 1], t2[:, 2]
            s1, s2, s3 = _cross2(b - a, pix - a), _cross2(c - b, pix - b), _cross2(a - c, pix - c)
            covered = ((s1 >= 0) & (s2 >= 0) & (s3 >= 0)) | ((s1 <= 0) & (s2 <= 0) & (s3 <= 0))

            def segment(x, y):
                xy = y - x
                t = (((pix - x) * xy).sum(-1) / (xy * xy).sum(-1).clamp(min=1e-12)).clamp(0, 1)
                return ((pix - (x + t[..., None] * xy)) ** 2).sum(-1).add(1e-12).sqrt()

            d = torch.minimum(torch.minimum(segment(a, b), segment(b, c)), segment(c, a))
            cover = torch.where(covered, torch.zeros_like(d), d).amin(1)
            total = total + inside.mean() + cover.mean()
        return total / len(self.views)

    def value_and_grad(self, tri):
        """numpy (t, 3, 3) -> (loss, d loss / d tri as numpy (t, 3, 3))."""
        t = torch.as_tensor(np.asarray(tri, float), dtype=torch.float64).requires_grad_(True)
        value = self.loss(t)
        value.backward()
        return float(value.detach()), t.grad.numpy()
