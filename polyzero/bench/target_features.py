"""D40(2): structure features of a target set, so a new held-out set can match the 45's shares
(not stacked for or against a builder fix). Report only; reads true programs, never used by the builder.

  python -m polyzero.bench.target_features [--folder targets/m1v2] [--tiers 1 2]

Per prop: tilted (a part rotated about x or y by a non-multiple of 90 degrees), holes (orbit
views at judge.res whose silhouette encloses background, = open frames), small colour (a palette
colour seen on < `features.small_colour_share` of the object's orbit pixels), parts, tris.
"""
import argparse
from pathlib import Path

import numpy as np
import yaml

from .. import ir
from ..config import load_config
from ..kernel import build
from ..render import triangle_soup
from ..render.raster import rasterise
from ..render.rig import camera_rig, frame
from .refine_examples import ROOT


def tilted(program):
    """Parts whose xform rotates about x or y by a non-multiple of 90 degrees."""
    out = []
    for part in program.parts:
        for op in part.ops:
            rot = op.params.get("rotate") if op.kind == "xform" else None
            if rot and any(abs(a) % 90 > 1e-6 for a in rot[:2]):
                out.append(part.name)
                break
    return out


def holes(mask, min_px):
    """Enclosed background pixels of a (res, res) silhouette: background not 4-connected to the border."""
    bg = ~mask
    reach = np.zeros_like(bg)
    reach[0, :], reach[-1, :], reach[:, 0], reach[:, -1] = bg[0, :], bg[-1, :], bg[:, 0], bg[:, -1]
    while True:
        grown = reach.copy()
        grown[1:, :] |= reach[:-1, :]
        grown[:-1, :] |= reach[1:, :]
        grown[:, 1:] |= reach[:, :-1]
        grown[:, :-1] |= reach[:, 1:]
        grown &= bg
        if (grown == reach).all():
            break
        reach = grown
    enclosed = int((bg & ~reach).sum())
    return enclosed if enclosed >= min_px else 0


def features(program, cfg):
    f = cfg["features"]
    parts = build(program, cfg)
    soup = triangle_soup(parts)
    views = camera_rig(cfg, *frame(soup["verts"].reshape(-1, 3)))
    orbit = cfg["render"]["orbit_views"]
    _, ids = rasterise(soup, views[:orbit], cfg["judge"]["res"], cfg)
    ids = ids.cpu().numpy()
    hit = ids >= 0
    hole_views = sum(holes(hit[v], f["hole_min_px"]) > 0 for v in range(orbit))
    colours = soup["colour"][ids[hit]]
    share = np.bincount(colours, minlength=len(program.palette)) / max(len(colours), 1)
    used = sorted({p.color for p in parts})
    small = [int(c) for c in used if share[c] < f["small_colour_share"]]
    return {"tilted": tilted(program), "hole_views": int(hole_views), "small_colours": small,
            "parts": len(program.parts), "tris": len(soup["verts"]), "budget": program.budget}


def summary(rows, cfg):
    f = cfg["features"]
    n = len(rows)
    return {"n": n,
            "tilted": sum(bool(r["tilted"]) for r in rows),
            "open_frame": sum(r["hole_views"] >= f["open_frame_views"] for r in rows),
            "small_colour": sum(bool(r["small_colours"]) for r in rows),
            "parts_mean": round(float(np.mean([r["parts"] for r in rows])), 2) if rows else 0,
            "tris_mean": round(float(np.mean([r["tris"] for r in rows])), 1) if rows else 0}


def load_set(folder, tiers=None):
    folder = Path(folder)
    tier = yaml.safe_load((folder / "difficulty.yaml").read_text(encoding="utf-8"))
    names = sorted(p.stem for p in folder.glob("[0-9]*.yaml"))
    return [(n, tier[n], ir.load(folder / f"{n}.yaml")) for n in names if not tiers or tier[n] in tiers]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", default="targets/m1v2")
    ap.add_argument("--tiers", nargs="+", type=int)
    args = ap.parse_args(argv)
    cfg = load_config()
    rows = []
    for name, tier, prog in load_set(ROOT / args.folder, args.tiers):
        r = dict(name=name, tier=tier, **features(prog, cfg))
        rows.append(r)
        print(f"{name:26s} t{tier} tilted {len(r['tilted'])} hole_views {r['hole_views']} "
              f"small_colours {r['small_colours']} parts {r['parts']:2d} tris {r['tris']:4d} {r['budget']}", flush=True)
    for t in sorted({r["tier"] for r in rows}):
        print(f"tier {t}:", summary([r for r in rows if r["tier"] == t], cfg))
    print("all:", summary(rows, cfg))
    return rows


if __name__ == "__main__":
    main()
