"""M1.2/D26: pairwise silhouette similarity of the 45 target props, the box baseline, and T.

python -m polyzero.bench.m1_targets
IoU of a candidate against a target is the mean over the orbit views at 128 px, in the rig framed
from the TARGET (D25).
"""
from pathlib import Path

import numpy as np

from .. import ir
from ..config import load_config
from ..judge.checks import check
from ..judge.soft import box_soup, mean_iou  # noqa: F401  (one shared gate metric, D28)
from ..kernel import build
from ..render import camera_rig, frame, rasterise, triangle_soup

ROOT = Path(__file__).resolve().parents[2]


def normalised(soup, target_soup):
    """Soup scaled and moved so its bounding sphere equals the target's (size cannot hide a
    likeness, and the search may rescale freely)."""
    tv, sv = target_soup["verts"].reshape(-1, 3), soup["verts"].reshape(-1, 3)
    (tc, tr), (sc, sr) = frame(tv), frame(sv)
    out = dict(soup)
    out["verts"] = (soup["verts"] - sc) * (tr / max(sr, 1e-9)) + tc
    return out


def silhouettes(soup, views, res, cfg):
    return (rasterise(soup, views, res, cfg)[1] >= 0).cpu().numpy()


def gallery(cfg, folder=None):
    """M1.7 identification gallery: per target name, its soup, own rig and orbit silhouettes at
    judge.res (the D26 matrix metric)."""
    out = {}
    for path in sorted((folder or ROOT / "targets" / "m1v2").glob("[0-9a-z]*.yaml")):
        if path.stem == "difficulty":
            continue
        soup = triangle_soup(build(ir.load(path), cfg))
        views = camera_rig(cfg, *frame(soup["verts"].reshape(-1, 3)))
        out[path.stem] = {"soup": soup, "views": views,
                          "sil": silhouettes(soup, views, cfg["judge"]["res"], cfg)}
    return out


def identify(soup, gal, own, cfg):
    """M1.7 (advisor plan): the candidate soup scaled to each gallery target's bounding sphere,
    rendered in that target's rig, mean orbit IoU. Identified only if its own target scores
    strictly highest (a tie is not identified). -> (identified, {name: iou}, runner_up, margin)."""
    orbit = cfg["render"]["orbit_views"]
    ious = {name: float(mean_iou(g["sil"], silhouettes(normalised(soup, g["soup"]), g["views"],
                                                         cfg["judge"]["res"], cfg), orbit))
            for name, g in gal.items()}
    runner = max((n for n in ious if n != own), key=lambda n: (ious[n], n))
    margin = ious[own] - ious[runner]
    return margin > 0, ious, runner, margin


def load_targets(cfg):
    out = []
    for path in sorted((ROOT / "targets" / "m1v2").glob("[0-9]*.yaml")):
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
            matrix[i, j] = mean_iou(own, silhouettes(normalised(soup_j, soup_i), views, res, cfg), orbit)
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
    ranked = sorted(((off[a, b], names[a], names[b]) for a in range(len(names))
                     for b in range(len(names)) if a != b), reverse=True)[:8]
    print("closest pairs (i seen as j):", *[f"{n1}~{n2} {v:.2f}" for v, n1, n2 in ranked], sep="\n  ")
    print("worst box baselines:", *[f"{n} {b:.2f}" for b, n in sorted(zip(baseline, names), reverse=True)[:8]], sep="\n  ")
    ident = [int(np.argmax(matrix[:, j])) == j for j in range(len(names))]
    import yaml
    tier = yaml.safe_load((ROOT / "targets" / "m1v2" / "difficulty.yaml").read_text(encoding="utf-8"))
    tris = [int(sum(len(f) - 2 for p in parts for f in p.mesh.faces)) for _, _, parts, _ in targets]
    for d in (1, 2, 3):
        pick = [k for k, n in enumerate(names) if tier[n] == d]
        print(f"tier {d}: {len(pick)} props, tris {min(tris[k] for k in pick)}-{max(tris[k] for k in pick)}, "
              f"parts {min(len(targets[k][2]) for k in pick)}-{max(len(targets[k][2]) for k in pick)}, "
              f"mean box baseline {np.mean([baseline[k] for k in pick]):.2f}")
    print("nearest-target identification (target j scores best against itself):", sum(ident), "/", len(names))
    return threshold, over


if __name__ == "__main__":
    main()
