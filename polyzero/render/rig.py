"""Camera rig (D07): orbit views, top, bottom and a game camera, all orthographic.

The rig is framed once, from the TARGET (centre, radius), and reused for every candidate, so a
candidate cannot score by being drawn bigger or smaller.
"""
import math

import numpy as np


def frame(verts):
    """(centre, radius) of the bounding sphere of an (n, 3) vertex array."""
    low, high = verts.min(axis=0), verts.max(axis=0)
    centre = (low + high) / 2
    return centre, float(np.linalg.norm(verts - centre, axis=1).max())


def _view(name, azimuth, elevation, centre, half):
    az, el = math.radians(azimuth), math.radians(elevation)
    # -Y is forward (IR convention): azimuth 0 looks at the front, from -Y
    back = np.array([math.sin(az) * math.cos(el), -math.cos(az) * math.cos(el), math.sin(el)])
    up_hint = np.array([0.0, 1.0, 0.0]) if abs(elevation) > 89.0 else np.array([0.0, 0.0, 1.0])
    right = np.cross(up_hint, back)
    right /= np.linalg.norm(right)
    up = np.cross(back, right)
    return {"name": name, "right": right, "up": up, "back": back,
            "centre": np.asarray(centre, float), "half": float(half)}


def camera_rig(cfg, centre, radius):
    c = cfg["render"]
    half = max(radius, 1e-6) * c["frame_margin"]
    views = [_view(f"orbit_{k}", 360.0 * k / c["orbit_views"], c["orbit_elevation_deg"], centre, half)
             for k in range(c["orbit_views"])]
    for name, elevation in c["extra_views"].items():
        views.append(_view(name, 0.0, elevation, centre, half))
    g = c["game_camera"]
    views.append(_view("game", g["azimuth_deg"], g["elevation_deg"], centre, half))
    return views


def project(verts, views, res):
    """(n, 3) world points -> pixel x, pixel y, depth, each (views, n). Smaller depth = nearer."""
    out = []
    for v in views:
        rel = verts - v["centre"]
        x = rel @ v["right"] / (2 * v["half"]) + 0.5
        y = 0.5 - rel @ v["up"] / (2 * v["half"])
        out.append((x * res, y * res, -(rel @ v["back"])))
    return tuple(np.stack(a) for a in zip(*out))
