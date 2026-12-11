"""M1.6 blind rule (D38(1)): what a builder may see of a target.

`BlindTarget(target, budget)` exposes only the target RENDERS (silhouette, depth, normal, rgb as
numpy arrays, one image per rig view) and the rig, plus the budget tier. The target's part split,
colour indices, triangle ids, triangle count and true size are not reachable: any other attribute
raises AttributeError. The Judge keeps scoring with the real Target (sealed in the search).
"""
import numpy as np
import torch

from ..render import channels, rasterise, triangle_soup
from .soft import _rgb

RIG = ("views", "res", "half", "orbit", "top_bottom", "game", "mirror", "sym", "dt")
IMAGES = ("silhouette", "depth", "normal", "rgb")


def renders(parts, program, target, cfg, res):
    """The target's images at `res` in the target's own rig (made where the mesh is known, e.g.
    the bench; then sealed into a BlindTarget). -> dict of numpy (V, res, res[, 3])."""
    soup = triangle_soup(parts)
    depth, tri = rasterise(soup, target.views, res, cfg, target.dev)
    ch = channels(soup, depth, tri)
    rgb = torch.as_tensor(_rgb(program.palette), device=depth.device)
    ch["rgb"] = rgb[ch["colour"].clamp(min=0)]
    return {name: ch[name].detach().cpu().numpy() for name in IMAGES}


class BlindTarget:
    __slots__ = ("_rig", "_images", "budget")

    def __init__(self, target, budget, images=None):
        """images: renders(...) at a higher resolution for the builder (carving, D38(3)); else the
        Judge-resolution renders. `res` is the resolution of the images exposed."""
        rig = {}
        for name in RIG:
            value = getattr(target, name)
            if hasattr(value, "detach"):
                value = value.detach().cpu().numpy()
            rig[name] = value
        if images is None:
            images = {name: target.ch[name].detach().cpu().numpy() for name in IMAGES}
        else:
            images = {name: np.asarray(images[name]) for name in IMAGES}
            rig["res"] = images["silhouette"].shape[-1]
        object.__setattr__(self, "_rig", rig)
        object.__setattr__(self, "_images", images)
        object.__setattr__(self, "budget", budget)

    def __getattr__(self, name):
        rig = object.__getattribute__(self, "_rig")
        if name in rig:
            return rig[name]
        images = object.__getattribute__(self, "_images")
        if name in images:
            return images[name]
        raise AttributeError(f"BlindTarget hides {name!r} (D38 blind rule)")

    def __setattr__(self, name, value):
        raise AttributeError("BlindTarget is read-only")

    @property
    def centre(self):
        return np.asarray(self.views[0]["centre"], float)
