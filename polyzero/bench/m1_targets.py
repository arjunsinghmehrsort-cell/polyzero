"""M1.2: pairwise silhouette similarity of the 20 target props, the box baseline, and T.

python -m polyzero.bench.m1_targets
IoU of a candidate against a target is the mean over the orbit views at 128 px, in the rig framed
from the TARGET (D25).
"""
from pathlib import Path

import numpy as np

from .. import ir
from ..config import load_config
from ..judge.checks import check
from ..kernel import build
from ..render import camera_rig, frame, rasterise, triangle_soup

ROOT = Path(__file__).resolve().parents[2]


def box_soup(verts):
    low, high = verts.min(axis=0), verts.max(axis=0)
    c = np.array([[x, y, z] for x in (low[0], high[0]) for y in (low[1], high[1])
                  for z in (low[2], high[2])])
    faces = [(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1),
             (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3)]
    tri = c[np.array(faces)]
    n = len(tri)
    return {"verts": tri, "part": np.zeros(n, int), "colour": np.zeros(n, int),
            "normal": np.zeros((n, 3))}


def silhouettes(soup, views, res, cfg):
    return (rasterise(soup, views, res, cfg)[1] >= 0).cpu().numpy()


def mean_iou(a, b, count):
    a, b = a[:count], b[:count]
    return float(((a & b).sum(axis=(1, 2)) / np.maximum((a | b).sum(axis=(1, 2)), 1)).mean())


def load_targets(cfg):
    out = []
    for path in sorted((ROOT / "targets" / "m1").glob("*.yaml")):
        program = ir.load(path)
        parts = build(program, cfg)
        out.append((path.stem, program, parts, triangle_soup(parts)))
    return out


def main():
    cfg = load_config()
    res, orbit = 128, cfg["render"]["orbit_views"]
    targets = load_targets(cfg)
    names = [t[0] for t in targets]
    for name, program, parts, _ in targets:
        assert check(parts, program, cfg) == [], name
    matrix = np.zeros((len(targets), len(targets)))
    baseline = []
    for i, (_, _, _, soup_i) in enumerate(targets):
        views = camera_rig(cfg, *frame(soup_i["verts"].reshape(-1, 3)))
        own = silhouettes(soup_i, views, res, cfg)
        for j, (_, _, _, soup_j) in enumerate(targets):
            matrix[i, j] = mean_iou(own, silhouettes(soup_j, views, res, cfg), orbit)
        baseline.append(mean_iou(own, silhouettes(box_soup(soup_i["verts"].reshape(-1, 3)),
                                                  views, res, cfg), orbit))
    off = matrix - np.eye(len(targets)) * 2
    i, j = np.unravel_index(off.argmax(), off.shape)
    cross = float(off.max())
    threshold = max(cfg["m1"]["threshold_floor"], cross + cfg["m1"]["threshold_margin"])
    print(f"targets: {len(targets)}")
    print(f"highest cross-prop IoU {cross:.3f} ({names[i]} rebuilt as {names[j]})")
    print(f"T = max({cfg['m1']['threshold_floor']}, cross + {cfg['m1']['threshold_margin']}) = {threshold:.3f}")
    worst = int(np.argmax(baseline))
    print(f"box baseline: max {max(baseline):.3f} ({names[worst]}), mean {np.mean(baseline):.3f}")
    over = [n for n, b in zip(names, baseline) if b >= threshold]
    print("baseline >= T:", over or "none")
    print("self IoU", matrix.diagonal().min())
    return threshold, over


if __name__ == "__main__":
    main()
