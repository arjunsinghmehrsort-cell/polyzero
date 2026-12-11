"""M1.6 proposals in voxel space (D38(4)): split an occupancy into prim-shaped pieces, no renders.

Best-first, within the tier's part cap: start from the 6-connected components; a piece may be cut
into slabs along x, y or z (z only for a whole component, `z_first`) wherever its cross-section
(voxel count or the other two extents) changes by more than `decompose.jump` against the slab so
far, each slab split into its own blobs; the cut that removes the most wrong voxels (prims XOR
occupancy) per extra piece is made next, until the cap or `min_gain`. Each
piece gets the prim (box, cyl, cone, uvsphere; z axis) with the best voxel IoU, sized by trimmed
extents, minus the measured hull overshoot on exposed faces (not on cut faces). Segments for round
prims come from the radius in Judge pixels (D36: stage E cannot fix segments from noisy states,
so the start must be sensible).
"""
import numpy as np

from .carve import components

ROUND = ("cyl", "cone", "uvsphere")
ALL_EXPOSED = np.ones((3, 2), bool)  # [axis][low side, high side]


def _inside(kind, lo, hi, pts, taper=1.0):
    """Voxel centres `pts` inside a z-axis prim spanning the box lo..hi (its BOTTOM x/y size when
    tapered: half-widths scale linearly from 1 at the bottom to `taper` at the top, kernel taper)."""
    c = (lo + hi) / 2
    inz = (pts[:, 2] >= lo[2]) & (pts[:, 2] <= hi[2])
    t = np.clip((pts[:, 2] - lo[2]) / max(hi[2] - lo[2], 1e-9), 0, 1)
    scale = 1 + (taper - 1) * t
    r = np.maximum((hi - lo) / 2, 1e-9)[None, :] * np.stack([scale, scale, np.ones_like(scale)], 1)
    if kind == "box":
        return inz & np.all(np.abs(pts[:, :2] - c[:2]) <= r[:, :2], axis=1)
    q = ((pts[:, 0] - c[0]) / r[:, 0]) ** 2 + ((pts[:, 1] - c[1]) / r[:, 1]) ** 2
    if kind == "cyl":
        return inz & (q <= 1)
    if kind == "cone":
        return inz & (np.sqrt(q) <= 1 - t)
    if kind == "uvsphere":
        return q + ((pts[:, 2] - c[2]) / r[:, 2]) ** 2 <= 1
    raise ValueError(kind)


def _box_index(grid, lo, hi):
    """Flat indices of the voxels whose centres lie in the world box lo..hi (a cropped slice, so
    no full-grid scan)."""
    n = grid.n
    a = np.clip(np.floor((np.asarray(lo) - grid.centre + grid.half) / grid.size - 0.5).astype(int), 0, n - 1)
    b = np.clip(np.ceil((np.asarray(hi) - grid.centre + grid.half) / grid.size - 0.5).astype(int), 0, n - 1)
    i, j, k = np.meshgrid(np.arange(a[0], b[0] + 1), np.arange(a[1], b[1] + 1), np.arange(a[2], b[2] + 1), indexing="ij")
    return ((i * n + j) * n + k).reshape(-1)


def _extents(blob, grid, cfg, exposed):
    """Hull-sized voxel-span box of a blob (trimmed on exposed faces)."""
    d = cfg["decompose"]
    pts = grid.centres(np.flatnonzero(blob))
    h = grid.size / 2
    lo, hi = pts.min(0) - h, pts.max(0) + h
    tlo = np.percentile(pts, d["trim"], axis=0) - h
    thi = np.percentile(pts, 100 - d["trim"], axis=0) + h
    lo = np.where(exposed[:, 0], tlo, lo)
    hi = np.where(exposed[:, 1], thi, hi)
    return lo, hi


def _shave(lo, hi, grid, cfg, exposed):
    """Take the hull overshoot off the exposed faces of a hull-sized box (never below `thin_keep`
    of the span: thin parts are only a few voxels in the hull)."""
    d = cfg["decompose"]
    sides = exposed.sum(1)
    cut = np.minimum(np.asarray(d["bias_vox"], float) * grid.size * sides, (hi - lo) * (1 - d["thin_keep"]))
    share = cut / np.maximum(sides, 1)
    return lo + share * exposed[:, 0], hi - share * exposed[:, 1]


def _taper_factor(blob, grid, cfg):
    """Top/bottom width ratio from a least-squares line through the per-layer x+y widths, or 1.0
    when the blob is too short or the line explains little."""
    d = cfg["decompose"]
    n = grid.n
    vol = blob.reshape(n, n, n)
    ks = np.flatnonzero(vol.any(axis=(0, 1)))
    if len(ks) < d["taper_min_layers"]:
        return 1.0
    widths = []
    for k in ks:
        a, b = np.nonzero(vol[:, :, k])
        widths.append(np.ptp(a) + np.ptp(b) + 2)
    t = (ks - ks[0]) / max(ks[-1] - ks[0], 1)
    slope, base = np.polyfit(t, np.asarray(widths, float), 1)
    if base <= 0 or base + slope <= 0:
        return 1.0
    f = (base + slope) / base
    return float(np.clip(f, d["taper_range"][0], d["taper_range"][1])) if abs(f - 1) >= d["taper_min"] else 1.0


def fit(blob, grid, cfg, exposed=ALL_EXPOSED, every=False):
    """Best z-axis prim for a blob (bool over the grid). -> dict(type, taper, iou, rlo, rhi: the
    HULL-sized prim box the type was chosen and scored with, lo, hi: the same box with the hull
    overshoot shaved off = the prim to build). Types are compared hull-to-hull: against a fat
    hull a shaved box always beats a shaved cyl (it covers more), whatever the true shape.
    `exposed`: (3, 2) bool, which faces are real surfaces (False = a cut against a sibling).
    every=True: every option (type x taper), best first (the residual loop render-scores them)."""
    d = cfg["decompose"]
    exposed = np.asarray(exposed, bool)
    lo, hi = _extents(blob, grid, cfg, exposed)
    pad = 2 * grid.size
    near = _box_index(grid, lo - pad, hi + pad)
    cand = grid.centres(near)
    mine = blob[near]
    outside = int(blob.sum() - mine.sum())  # blob voxels beyond the padded box are misses for every prim
    f = _taper_factor(blob, grid, cfg)
    options = [(kind, 1.0, lo, hi) for kind in d["prims"]]
    if f != 1.0:
        # lo/hi is the widest section; the prim's size is its BOTTOM section
        c = (lo + hi) / 2
        bottom_half = (hi - lo) / 2 * (1.0 if f < 1 else 1.0 / f)
        blo = np.array([c[0] - bottom_half[0], c[1] - bottom_half[1], lo[2]])
        bhi = np.array([c[0] + bottom_half[0], c[1] + bottom_half[1], hi[2]])
        options += [(kind, f, blo, bhi) for kind in d["taper_prims"]]
    found = []
    for kind, taper, plo, phi in options:
        occ = _inside(kind, plo, phi, cand, taper)
        union = (occ | mine).sum() + outside
        iou = (occ & mine).sum() / union if union else 0.0
        f = {"type": kind, "rlo": plo, "rhi": phi, "taper": taper, "iou": float(iou)}
        f["lo"], f["hi"] = _shave(plo, phi, grid, cfg, exposed)
        found.append(f)
    found.sort(key=lambda f: -f["iou"])  # stable: ties keep the option order
    return found if every else found[0]


def slabs(blob, grid, cfg, axis=2, coarse=1.0):
    """Cut a blob (bool over the grid) into slabs along `axis` -> list of (mask, (low exposed,
    high exposed)); a slab end is not exposed when it is a cut against the next slab."""
    d = cfg["decompose"]
    n, jump, floor = grid.n, d["jump"] * coarse, d["min_jump_vox"] * coarse
    vol = np.moveaxis(blob.reshape(n, n, n), axis, 2)
    layers = [k for k in range(n) if vol[:, :, k].any()]
    out, current, ref = [], [], None
    for k in layers:
        a, b = np.nonzero(vol[:, :, k])
        s = np.array([len(a), np.ptp(a) + 1, np.ptp(b) + 1], float)
        # a jump must be large relative AND absolute (count: floor voxels per unit of the width)
        big = np.abs(s - ref) > np.maximum(jump * ref, floor * np.array([max(ref[1], ref[2]), 1, 1])) if ref is not None else None
        gap = ref is not None and k != current[-1] + 1
        if gap or (ref is not None and len(current) >= d["min_slab"] and big.any()):
            out.append(current)
            current, ref = [], None
        current.append(k)
        ref = s if ref is None else (ref * (len(current) - 1) + s) / len(current)
    if current:
        out.append(current)
    masks = []
    for i, ks in enumerate(out):
        m = np.zeros_like(vol)
        m[:, :, ks] = vol[:, :, ks]
        below = i > 0 and out[i - 1][-1] == ks[0] - 1
        above = i + 1 < len(out) and out[i + 1][0] == ks[-1] + 1
        masks.append((np.moveaxis(m, 2, axis).reshape(-1), (not below, not above)))
    return masks


def _split(blob, exposed, grid, cfg, axis, room=None):
    """Pieces of a blob cut along one axis -> list of (mask, exposed). With `room`, cuts are made
    coarser (jump x 1.5 per try) until the pieces fit in the room left under the part cap."""
    coarse = 1.0
    while True:
        out = []
        for slab, (low, high) in slabs(blob, grid, cfg, axis, coarse):
            labels = components(slab, grid.n, cfg["decompose"]["min_voxels"])
            for b in range(1, labels.max() + 1):
                e = exposed.copy()
                e[axis] = (exposed[axis, 0] and low, exposed[axis, 1] and high)  # a cut face is never exposed
                out.append((labels == b, e))
        if room is None or len(out) <= room or coarse > 30:
            return out
        coarse *= 1.5


def _wrong(blob, fits, grid):
    """Voxels the pieces' prims get wrong against `blob` (missed + extra, extra counted only near
    the prims), i.e. |union of prims XOR blob|."""
    pred = np.zeros(grid.n ** 3, bool)
    for f in fits:  # hull-sized prims against the hull: like for like
        near = _box_index(grid, f["rlo"] - grid.size, f["rhi"] + grid.size)
        pred[near] |= _inside(f["type"], f["rlo"], f["rhi"], grid.centres(near), f["taper"])
    return int((pred ^ blob).sum())


class _Node:
    """One piece: its voxels, exposed faces, fit, wrong-voxel count, and its best split (lazy)."""

    def __init__(self, blob, exposed, depth, grid, cfg):
        self.idx = np.flatnonzero(blob).astype(np.int32)  # not the n^3 mask (D29: many nodes)
        self.n3, self.exposed, self.depth = blob.size, np.asarray(exposed, bool), depth
        self.fit = fit(blob, grid, cfg, self.exposed)
        self.wrong = _wrong(blob, [self.fit], grid)
        self.count = len(self.idx)
        self._split = None

    @property
    def blob(self):
        mask = np.zeros(self.n3, bool)
        mask[self.idx] = True
        return mask

    def best_split(self, grid, cfg, room=None):
        """-> (gain in wrong voxels, children) of the best single-axis cut, or (0, None)."""
        if self._split is not None and room is not None and self._split[1] is not None \
                and len(self._split[1]) > room:
            self._split = None  # the cached cut no longer fits under the part cap: recut coarser
        if self._split is None:
            d = cfg["decompose"]
            self._split = (0, None)
            if self.depth < d["max_depth"] and self.count >= 2 * d["min_voxels"]:
                axes = (2,) if self.depth == 0 and d["z_first"] else (2, 0, 1)
                for axis in axes:
                    parts = _split(self.blob, self.exposed, grid, cfg, axis, room)
                    if len(parts) < 2:
                        continue
                    kids = [_Node(m, e, self.depth + 1, grid, cfg) for m, e in parts]
                    gain = self.wrong - _wrong(self.blob, [k.fit for k in kids], grid)
                    if gain > self._split[0]:
                        self._split = (gain, kids)
        return self._split


def pieces(occ, grid, cfg, cap):
    """Best-first budgeted decomposition of an occupancy: start from its components, then keep
    making the single cut that removes the most wrong voxels per extra piece, while it removes at
    least `min_gain` of the occupancy and the piece count stays within `cap`.
    -> list of (voxel count, fit), largest first."""
    d = cfg["decompose"]
    labels = components(occ, grid.n, d["min_voxels"])
    nodes = [_Node(labels == k, ALL_EXPOSED, 0, grid, cfg) for k in range(1, labels.max() + 1)]
    nodes = nodes[:cap]
    floor = d["min_gain"] * max(int(occ.sum()), 1)
    while True:
        best, best_rate = None, 0.0
        for i, node in enumerate(nodes):
            gain, kids = node.best_split(grid, cfg, cap - len(nodes) + 1)
            if kids is None or len(nodes) - 1 + len(kids) > cap or gain < floor:
                continue
            rate = gain / (len(kids) - 1)
            if rate > best_rate:
                best, best_rate = i, rate
        if best is None:
            break
        nodes = nodes[:best] + nodes[best].best_split(grid, cfg, cap - len(nodes) + 1)[1] + nodes[best + 1:]
    out = [(n.count, n.fit) for n in nodes]
    out.sort(key=lambda p: -p[0])
    return out


def segments_for(radius_world, blind, cfg):
    """Round-prim segment count from its radius in Judge-resolution pixels."""
    px = radius_world * cfg["judge"]["res"] / (2 * blind.half)
    for limit, seg in cfg["decompose"]["segments_by_px"]:
        if px < limit:
            return seg
    return cfg["decompose"]["segments_by_px"][-1][1]


def part_ops(f, blind, cfg, translate=True):
    """A fit -> IR ops: prim (+ segments for round prims), z taper, xform translate (bottom
    centre; left out when it rounds to zero, the IR refuses a no-op xform)."""
    size = f["hi"] - f["lo"]
    prim = {"type": f["type"], "size": [float(v) for v in size]}
    if f["type"] in ROUND:
        prim["segments"] = segments_for(float(size[:2].mean() / 2), blind, cfg)
    ops = [{"prim": prim}]
    if f["taper"] != 1.0:
        ops.append({"taper": {"axis": "z", "factor": round(f["taper"], 3)}})  # taper_min keeps it off 1
    if translate:
        centre = (f["lo"] + f["hi"]) / 2
        move = [round(float(v), cfg["canonical_decimals"]) + 0.0 for v in (centre[0], centre[1], f["lo"][2])]
        if any(move):
            ops.append({"xform": {"translate": move}})
    return ops


def decompose(occ, grid, blind, cfg, cap=None):
    """Occupancy -> list of part dicts (name, color 0, ops), largest pieces first, at most `cap`
    (default: the tier's part cap)."""
    cap = cap or cfg["budget_tiers"][blind.budget]["max_parts"]
    return [{"name": f"p{i}", "color": 0, "ops": part_ops(f, blind, cfg)}
            for i, (_, f) in enumerate(pieces(occ, grid, cfg, cap))]


def _shift3(vol, axis, step):
    out = np.zeros_like(vol)
    src, dst = [slice(None)] * 3, [slice(None)] * 3
    src[axis] = slice(max(-step, 0), vol.shape[axis] - max(step, 0))
    dst[axis] = slice(max(step, 0), vol.shape[axis] - max(-step, 0))
    out[tuple(dst)] = vol[tuple(src)]
    return out


def opened(occ, n, k):
    """Morphological opening (6-neighbour erode k times, then dilate k times): removes slivers
    thinner than ~2k voxels (residual misalignment)."""
    vol = occ.reshape(n, n, n)
    for _ in range(k):
        e = vol.copy()
        for axis in range(3):
            for step in (1, -1):
                e &= _shift3(vol, axis, step)
        vol = e
    for _ in range(k):
        dl = vol.copy()
        for axis in range(3):
            for step in (1, -1):
                dl |= _shift3(vol, axis, step)
        vol = dl
    return vol.reshape(-1) & occ


def exposure(blob, other, grid, share=0.5):
    """(3, 2) bool: a face of `blob` is NOT exposed when at least `share` of the voxels just
    outside it belong to `other` (a residual piece's face against the model: no shave there)."""
    n = grid.n
    vol, oth = blob.reshape(n, n, n), other.reshape(n, n, n)
    out = np.ones((3, 2), bool)
    for axis in range(3):
        for side, step in ((0, -1), (1, 1)):
            layer = _shift3(vol, axis, step) & ~vol
            if layer.any() and (layer & oth).sum() >= share * layer.sum():
                out[axis, side] = False
    return out
