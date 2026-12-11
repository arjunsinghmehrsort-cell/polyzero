"""M1.7 contact sheet (visuals only, no logic): target vs rebuild, game view + front, flat colour x
Lambert shade, one row per prop with a green / amber / red stripe. PNG written with stdlib zlib
(no new dependency, D29)."""
import struct
import zlib

import numpy as np

from ..judge.soft import _rgb
from ..render import camera_rig, frame, rasterise, triangle_soup
from ..render.raster import channels

LIGHT = np.array([0.4, -0.6, 0.7]) / np.linalg.norm([0.4, -0.6, 0.7])
STRIPE = {"green": (60, 170, 80), "amber": (230, 160, 30), "red": (210, 50, 50)}


def shade(soup, palette, views, px, cfg):
    """(len(views), px, px, 3) uint8 images: palette colour x (0.35 + 0.65 Lambert), white background."""
    depth, tri = rasterise(soup, views, px, cfg)
    ch = channels(soup, depth, tri)
    hit = ch["silhouette"].cpu().numpy()
    colour = ch["colour"].cpu().numpy().clip(min=0)
    normal = ch["normal"].cpu().numpy()
    rgb = _rgb(palette)[np.minimum(colour, len(palette) - 1)]
    lam = 0.35 + 0.65 * np.clip(normal @ LIGHT, 0, 1)
    img = np.where(hit[..., None], rgb * lam[..., None], 1.0)
    return (img * 255).round().astype(np.uint8)


def tile(target_parts, target_program, built_parts, built_program, px, cfg):
    """One row: target game, target front, rebuild game, rebuild front (all in the TARGET's rig, D25)."""
    t_soup = triangle_soup(target_parts)
    views = camera_rig(cfg, *frame(t_soup["verts"].reshape(-1, 3)))
    pick = [v for v in views if v["name"] in ("game", "orbit_0")]
    pick.sort(key=lambda v: v["name"] != "game")
    t = shade(t_soup, target_program.palette, pick, px, cfg)
    b = shade(triangle_soup(built_parts), built_program.palette, pick, px, cfg)
    return np.concatenate([t[0], t[1], b[0], b[1]], axis=1)


def sheet(rows, stripes, gap=4, stripe_px=10):
    """Stack row images (same width) with a coloured stripe on the left and a gap between rows."""
    out = []
    for img, colour in zip(rows, stripes):
        bar = np.empty((img.shape[0], stripe_px, 3), np.uint8)
        bar[:] = STRIPE[colour]
        out.append(np.concatenate([bar, img], axis=1))
        out.append(np.full((gap, img.shape[1] + stripe_px, 3), 255, np.uint8))
    return np.concatenate(out[:-1] or [np.full((1, 1, 3), 255, np.uint8)], axis=0)


def write_png(path, img):
    """(h, w, 3) uint8 -> 8-bit RGB PNG."""
    img = np.ascontiguousarray(img, np.uint8)
    h, w, _ = img.shape
    raw = b"".join(b"\x00" + img[y].tobytes() for y in range(h))

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
                + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))
