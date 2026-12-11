"""M1.8 step 0 (D40(4)): report-only structure metrics of a build against its true program.

per-colour IoU: for each colour the TARGET uses, the IoU of that colour's pixels between target and
build, pooled over the orbit views at judge.res in the target's rig (D25). Build colours are matched
to the target palette by nearest RGB (blind palettes come from the renders, so usually exactly).
Mean over the target's used colours (unweighted) and the worst one. Never used by the builder.
"""
import numpy as np

from ..render import camera_rig, frame, rasterise, triangle_soup


def _rgb(palette):
    return np.array([[int(h[i:i + 2], 16) for i in (1, 3, 5)] for h in palette], float)


def _colour_images(soup, palette_map, views, res, cfg):
    _, ids = rasterise(soup, views, res, cfg)
    ids = ids.cpu().numpy()
    out = np.full(ids.shape, -1, np.int64)
    hit = ids >= 0
    out[hit] = palette_map[soup["colour"][ids[hit]]]
    return out


def colour_iou(truth_parts, truth_program, built_parts, built_program, cfg):
    """-> {"mean": float, "worst": float, "worst_colour": hex, "per": {hex: iou}}"""
    t_soup, b_soup = triangle_soup(truth_parts), triangle_soup(built_parts)
    views = camera_rig(cfg, *frame(t_soup["verts"].reshape(-1, 3)))[:cfg["render"]["orbit_views"]]
    res = cfg["judge"]["res"]
    t_pal, b_pal = _rgb(truth_program.palette), _rgb(built_program.palette)
    to_target = np.argmin(((b_pal[:, None, :] - t_pal[None]) ** 2).sum(-1), axis=1)
    t = _colour_images(t_soup, np.arange(len(t_pal)), views, res, cfg)
    b = _colour_images(b_soup, to_target, views, res, cfg)
    per = {}
    for c in np.unique(t[t >= 0]):
        tc, bc = t == c, b == c
        per[truth_program.palette[c]] = float((tc & bc).sum() / max((tc | bc).sum(), 1))
    worst = min(per, key=per.get)
    return {"mean": float(np.mean(list(per.values()))), "worst": per[worst], "worst_colour": worst, "per": per}
