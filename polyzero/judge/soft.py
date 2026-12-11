"""M1.4 Judge v0 soft terms (D28): shape, economy, craft, palette; semantic and taste are absent.

A Target is rendered once; score() renders a candidate in the TARGET's rig (D25), at its absolute
size, so size cannot be gamed and the shape term agrees with the D11 gate metric (`mean_iou`).
All terms are computed on the device and copied to the CPU once.
"""
import numpy as np
import torch

from ..render import camera_rig, channels, frame, rasterise, triangle_soup
from ..render.raster import device
from .checks import Failure, check


def box_soup(verts):
    """12-triangle box around the bounding box of `verts` (the "one box" baseline)."""
    low, high = verts.min(axis=0), verts.max(axis=0)
    c = np.array([[x, y, z] for x in (low[0], high[0]) for y in (low[1], high[1])
                  for z in (low[2], high[2])])
    faces = [(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1),
             (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3)]
    tri = c[np.array(faces)]
    n = len(tri)
    return {"verts": tri, "part": np.zeros(n, int), "colour": np.zeros(n, int),
            "normal": np.zeros((n, 3))}


def mean_iou(a, b, count):
    """THE gate metric (D24): mean silhouette IoU over the first `count` views (the orbit).
    a, b: bool arrays (views, res, res). Shared by the Judge and the M1.7 gate."""
    a, b = a[:count], b[:count]
    return float(((a & b).sum(axis=(1, 2)) / np.maximum((a | b).sum(axis=(1, 2)), 1)).mean())


def _rgb(palette):
    return np.array([[int(h.lstrip("#")[i:i + 2], 16) / 255.0 for i in (0, 2, 4)]
                     for h in palette], dtype=np.float32)


def _iou(a, b):
    """Per-view IoU of bool tensors (V, H, W)."""
    return (a & b).sum(dim=(1, 2)).float() / (a | b).sum(dim=(1, 2)).clamp(min=1).float()


def _symmetry(sil):
    """IoU of each silhouette with its own left-right flip: (V,)."""
    return _iou(sil, sil.flip(-1))


class Target:
    """A target prop rendered once in its own rig, with everything score() reuses."""

    def __init__(self, parts, program, cfg, dev=None, economy="target"):
        """economy: "target" divides by the target's true triangle count (program targets, M1.5
        refine); "tier" by the budget tier's maximum (blind builds, D39: a blind Judge uses only
        what renders show, image targets have no triangle count)."""
        if economy not in ("target", "tier"):
            raise ValueError(f"economy must be 'target' or 'tier', not {economy!r}")
        self.dev = dev or device()
        self.cfg = cfg
        j = cfg["judge"]
        self.res = j["res"]
        soup = triangle_soup(parts)
        every = soup["verts"].reshape(-1, 3)
        self.diagonal = float(np.linalg.norm(every.max(axis=0) - every.min(axis=0)))  # D (M1.5 units)
        self.views = camera_rig(cfg, *frame(every))
        self.half = self.views[0]["half"]
        names = [v["name"] for v in self.views]
        count = cfg["render"]["orbit_views"]
        self.orbit = list(range(count))
        self.top_bottom = [names.index("top"), names.index("bottom")]
        self.shared = self.orbit + self.top_bottom
        self.game = names.index("game")
        self.mirror = [names.index("orbit_0"), names.index("top")]
        self.ch = self._render(soup, program)
        self.tris = len(soup["verts"])
        self.economy = economy
        self.economy_tris = self.tris if economy == "target" else cfg["budget_tiers"][program.budget]["tris"][1]
        sil = self.ch["silhouette"]
        self.sym = _symmetry(sil[self.mirror])
        self.dt = self._distance(sil[self.orbit])
        box = box_soup(soup["verts"].reshape(-1, 3))
        box_sil = rasterise(box, self.views, self.res, cfg, self.dev)[1] >= 0
        self.box_iou = float(_iou(box_sil[self.orbit], sil[self.orbit]).mean())
        self.threshold = cfg["m1"]["threshold"]

    def _render(self, soup, program):
        depth, tri = rasterise(soup, self.views, self.res, self.cfg, self.dev)
        ch = channels(soup, depth, tri)
        rgb = torch.as_tensor(_rgb(program.palette), device=self.dev)
        ch["rgb"] = rgb[ch["colour"].clamp(min=0)]
        return ch

    def _distance(self, sil):
        """Pixel distance from every pixel to the nearest target-silhouette pixel, per view."""
        res = self.res
        ys, xs = torch.meshgrid(torch.arange(res, device=self.dev), torch.arange(res, device=self.dev),
                                indexing="ij")
        grid = torch.stack([ys.reshape(-1), xs.reshape(-1)], 1).float()
        out = torch.full((len(sil), res * res), float(2 * res), device=self.dev)
        for k in range(len(sil)):
            inside = grid[sil[k].reshape(-1)]
            if not len(inside):
                continue
            for start in range(0, res * res, 2048):
                out[k, start:start + 2048] = torch.cdist(grid[start:start + 2048], inside).amin(dim=1)
        return out.reshape(len(sil), res, res)


def _empty(failures):
    out = {k: 0.0 for k in ("shape", "iou_orbit", "iou_tb", "depth", "normal", "pull", "economy",
                            "craft", "symmetry", "game_iou", "palette", "raw")}
    out.update(bevel=None, grid=None, semantic=None, taste=None, total=0.0, fitness=-1.0,
               failures=failures)
    return out


def part_visibility(ch, soup, count):
    """Share of each part's triangle area seen in some view of the id buffer: (count,) array.
    Free: it reuses the render score() already made (11 views at the Judge resolution)."""
    ids = ch["tri"].reshape(-1)
    seen = np.zeros(len(soup["part"]), bool)
    seen[torch.unique(ids[ids >= 0]).cpu().numpy()] = True
    v = soup["verts"]
    area = np.linalg.norm(np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]), axis=1) / 2
    total = np.bincount(soup["part"], weights=area, minlength=count)
    shown = np.bincount(soup["part"], weights=area * seen, minlength=count)
    return shown / np.maximum(total, 1e-30)


def score(parts, program, target, cfg, gates="fast", visibility=False):
    """Soft terms of a candidate against a Target.

    gates: "none" | "fast" (check without hidden and self-intersection, for the inner loop) |
    "search" (fast + self-intersection, which is cached per part content: the M1.5 inner loop) |
    "full" (every hard gate, for elites and the final result).
    Returns per-term values, raw (weighted sum over present terms), total (0 if a gate fails) and
    fitness (raw, or raw - 1 if a gate fails, so failures still rank below every passing candidate).
    visibility=True adds "visible": per-part seen area share (part_visibility), in `parts` order.
    """
    if not parts:
        return _empty([Failure("no_parts", None)])
    failures = []
    if gates != "none":
        full = gates == "full"
        failures = check(parts, program, cfg, hidden=full, intersect=full or gates == "search")
    j, sj, ej = cfg["judge"], cfg["judge"]["shape"], cfg["judge"]["economy"]
    soup = triangle_soup(parts)
    ch = target._render(soup, program)
    t = target.ch
    sc, st = ch["silhouette"], t["silhouette"]
    o, tb, sh = target.orbit, target.top_bottom, target.shared

    iou_views = _iou(sc, st)
    iou = iou_views[o].mean()
    iou_tb = iou_views[tb].mean()
    both = sc[sh] & st[sh]
    n_both = both.sum()
    gap = (ch["depth"][sh] - t["depth"][sh]).abs()
    depth_err = torch.where(both, gap, torch.zeros_like(gap)).sum() / n_both.clamp(min=1)
    depth = torch.where(n_both > 0, 1 - (depth_err / (sj["tau_depth"] * target.half)).clamp(max=1),
                        torch.zeros_like(depth_err))
    dot = (ch["normal"][sh] * t["normal"][sh]).sum(-1).clamp(min=0)
    normal = torch.where(n_both > 0, (dot * both).sum() / n_both.clamp(min=1), torch.zeros_like(depth))
    cand = sc[o]
    n_cand = cand.sum()
    pulled = (target.dt * cand).sum() / n_cand.clamp(min=1)
    pull = torch.where(n_cand > 0, 1 - (pulled / (sj["tau_pull"] * target.res)).clamp(max=1),
                       torch.zeros_like(pulled))
    shape = (sj["w_iou"] * iou + sj["w_top_bottom"] * iou_tb + sj["w_depth"] * depth
             + sj["w_normal"] * normal + sj["w_pull"] * pull)

    symmetry = 1 - (_symmetry(sc[target.mirror]) - target.sym).abs().mean()
    game_iou = iou_views[target.game]
    both_o = sc[o] & st[o]
    colour_gap = (ch["rgb"][o] - t["rgb"][o]).norm(dim=-1) / 3 ** 0.5
    n_o = both_o.sum()
    palette = torch.where(n_o > 0, 1 - (colour_gap * both_o).sum() / n_o.clamp(min=1),
                          torch.zeros_like(depth))
    values = torch.stack([shape, iou, iou_tb, depth, normal, pull, symmetry, game_iou, palette])
    (shape, iou, iou_tb, depth, normal, pull, symmetry, game_iou, palette) = values.cpu().tolist()

    ratio = len(soup["verts"]) / max(target.economy_tris, 1)
    economy = float(np.clip((ej["zero_ratio"] - ratio) / (ej["zero_ratio"] - ej["free_ratio"]), 0, 1))
    gate = float(np.clip((iou - target.box_iou) / max(target.threshold - target.box_iou, 1e-9), 0, 1))
    craft = (symmetry + game_iou) / 2  # bevel and grid are None in v0
    terms = {"shape": shape, "economy": economy * gate, "craft": craft * gate,
             "palette": palette * gate, "semantic": None, "taste": None}
    present = {k: v for k, v in terms.items() if v is not None}
    weights = {k: j["weights"][k] for k in present}
    raw = sum(weights[k] * present[k] for k in present) / sum(weights.values())
    visible = part_visibility(ch, soup, len(parts)) if visibility else None
    return {"visible": visible, "shape": shape, "iou_orbit": iou, "iou_tb": iou_tb, "depth": depth, "normal": normal,
            "pull": pull, "economy": terms["economy"], "craft": terms["craft"],
            "symmetry": symmetry, "game_iou": game_iou, "bevel": None, "grid": None,
            "palette": terms["palette"], "semantic": None, "taste": None, "raw": raw,
            "total": 0.0 if failures else raw, "fitness": raw - 1.0 if failures else raw,
            "failures": failures}
