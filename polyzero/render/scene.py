"""Turn built parts into one triangle soup the rasterisers can draw."""
import numpy as np


def triangle_soup(parts):
    """dict: verts (T,3,3), part (T,) index into `parts`, colour (T,) palette index, normal (T,3)."""
    verts, part, colour = [], [], []
    for i, p in enumerate(parts):
        for f in p.mesh.faces:
            for k in range(1, len(f) - 1):
                verts.append(p.mesh.verts[[f[0], f[k], f[k + 1]]])
                part.append(i)
                colour.append(p.color)
    verts = np.array(verts, dtype=np.float64)
    n = np.cross(verts[:, 1] - verts[:, 0], verts[:, 2] - verts[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1), 1e-12)[:, None]
    return {"verts": verts, "part": np.array(part), "colour": np.array(colour), "normal": n}
