"""GPU render time for the full rig: python -m polyzero.bench.render_time"""
import time
from pathlib import Path

import torch

from .. import ir
from ..config import load_config
from ..kernel import build
from ..render import camera_rig, frame, rasterise, triangle_soup


def main():
    cfg = load_config()
    root = Path(__file__).resolve().parents[2] / "examples"
    for res in cfg["render"]["resolutions"]:
        for name in ("crate", "well", "watchtower"):
            soup = triangle_soup(build(ir.load(root / f"{name}.yaml"), cfg))
            views = camera_rig(cfg, *frame(soup["verts"].reshape(-1, 3)))
            rasterise(soup, views, res, cfg)
            times = []
            for _ in range(5):
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                start = time.perf_counter()
                rasterise(soup, views, res, cfg)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                times.append((time.perf_counter() - start) * 1e3)
            print(f"{name:11s} {len(soup['verts']):5d} tris, {len(views)} views, {res}px: "
                  f"median {sorted(times)[2]:.1f} ms")


if __name__ == "__main__":
    main()
