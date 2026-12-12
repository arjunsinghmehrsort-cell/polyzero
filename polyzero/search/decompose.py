"""M1.6 proposals in voxel space (D38(4)): split an occupancy into prim-shaped pieces, no renders.

Best-first, within the tier's part cap: start from the 6-connected components; a piece may be cut
ONCE at a slab boundary along x, y or z (z only for a whole component, `z_first`): a boundary is
where the cross-section (voxel count or the other two extents) changes by more than
`decompose.jump` against the slab so far; the `cut_candidates` biggest jumps per axis are tried,
each side split into its own blobs. The cut that removes the most wrong voxels (prims XOR
occupancy) per extra piece is made next, until the cap or `min_gain` (M1.8 step 1, advisor: the
old all-slabs-at-once cut was coarsened to fit the room, which merged the big bodies (cake tiers,
snowman spheres) and left open frames as one piece). Each
piece gets the prim (box, cyl, cone, uvsphere; z axis) with the best voxel IoU, sized by trimmed
extents, minus the measured hull overshoot on exposed faces (not on cut faces). Segments for round
prims come from the radius in Judge pixels (D36: stage E cannot fix segments from noisy states,
so the start must be sensible).
"""
import numpy as np

from . import colour_vox as V
from .edges import edge_cuts
from . import orient as O
from .carve import components, label_sparse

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


def _inside_all(kinds, lo, hi, pts, taper=1.0):
    """{kind: _inside(kind, lo, hi, pts, taper)} with the shared terms computed once."""
    c = (lo + hi) / 2
    inz = (pts[:, 2] >= lo[2]) & (pts[:, 2] <= hi[2])
    t = np.clip((pts[:, 2] - lo[2]) / max(hi[2] - lo[2], 1e-9), 0, 1)
    scale = 1 + (taper - 1) * t
    r = np.maximum((hi - lo) / 2, 1e-9)[None, :] * np.stack([scale, scale, np.ones_like(scale)], 1)
    out = {}
    if "box" in kinds:
        out["box"] = inz & np.all(np.abs(pts[:, :2] - c[:2]) <= r[:, :2], axis=1)
    if set(kinds) - {"box"}:
        q = ((pts[:, 0] - c[0]) / r[:, 0]) ** 2 + ((pts[:, 1] - c[1]) / r[:, 1]) ** 2
        for kind in kinds:
            if kind == "cyl":
                out[kind] = inz & (q <= 1)
            elif kind == "cone":
                out[kind] = inz & (np.sqrt(q) <= 1 - t)
            elif kind == "uvsphere":
                out[kind] = q + ((pts[:, 2] - c[2]) / r[:, 2]) ** 2 <= 1
            elif kind != "box":
                raise ValueError(kind)
    return out


def _box(grid, lo, hi):
    """(_box_index, the world centres of those voxels), the centres from per-axis coordinates (the
    same arithmetic as Grid.centres, no unravel)."""
    n = grid.n
    a = np.clip(np.floor((np.asarray(lo) - grid.centre + grid.half) / grid.size - 0.5).astype(int), 0, n - 1)
    b = np.clip(np.ceil((np.asarray(hi) - grid.centre + grid.half) / grid.size - 0.5).astype(int), 0, n - 1)
    ax = [np.arange(a[d], b[d] + 1) for d in range(3)]
    i, j, k = np.meshgrid(*ax, indexing="ij")
    near = ((i * n + j) * n + k).reshape(-1)
    w = [((v.astype(np.float64) + 0.5) * grid.size - grid.half + grid.centre[d]) for d, v in enumerate(ax)]
    X, Y, Z = np.meshgrid(*w, indexing="ij")
    return near, np.stack([X.reshape(-1), Y.reshape(-1), Z.reshape(-1)], 1)


def _box_index(grid, lo, hi):
    """Flat indices of the voxels whose centres lie in the world box lo..hi (a cropped slice, so
    no full-grid scan)."""
    n = grid.n
    a = np.clip(np.floor((np.asarray(lo) - grid.centre + grid.half) / grid.size - 0.5).astype(int), 0, n - 1)
    b = np.clip(np.ceil((np.asarray(hi) - grid.centre + grid.half) / grid.size - 0.5).astype(int), 0, n - 1)
    i, j, k = np.meshgrid(np.arange(a[0], b[0] + 1), np.arange(a[1], b[1] + 1), np.arange(a[2], b[2] + 1), indexing="ij")
    return ((i * n + j) * n + k).reshape(-1)


def _extents(pts, grid, cfg, exposed):
    """Hull-sized voxel-span box of a blob's voxel centres `pts` (trimmed on exposed faces)."""
    d = cfg["decompose"]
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
    pts = grid.centres(np.flatnonzero(blob))
    lo, hi = _extents(pts, grid, cfg, exposed)
    pad = 2 * grid.size
    near, cand = _box(grid, lo - pad, hi + pad)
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
    found, groups = [], {}
    for kind, taper, plo, phi in options:
        groups.setdefault((taper, tuple(plo), tuple(phi)), []).append(kind)
    masks = {key: _inside_all(kinds, np.array(key[1]), np.array(key[2]), cand, key[0]) for key, kinds in groups.items()}
    for kind, taper, plo, phi in options:
        occ = masks[(taper, tuple(plo), tuple(phi))][kind]
        union = (occ | mine).sum() + outside
        iou = (occ & mine).sum() / union if union else 0.0
        f = {"type": kind, "rlo": plo, "rhi": phi, "taper": taper, "iou": float(iou), "vox": near[occ]}
        f["lo"], f["hi"] = _shave(plo, phi, grid, cfg, exposed)
        found.append(f)
    found += _oriented(blob, pts, grid, cfg, pad)
    # an oriented prim must beat the upright ones by orient.margin_iou (a rotation is extra structure;
    # a near tie on a lumpy blob is noise: the table rail became an x cyl at .567 vs box .559)
    margin = cfg["orient"]["margin_iou"]
    found.sort(key=lambda f: -(f["iou"] - (margin if "R" in f else 0.0)))  # stable: ties keep the option order
    return found if every else found[0]


def _oriented(blob, pts, grid, cfg, pad):
    """M1.8 step 2: rod / disc prims along the blob's principal axis (orient.py), scored like the
    upright options (hull-sized prim vs the blob, voxel IoU), shaved in the local frame."""
    o = cfg["orient"]
    out = []
    total = int(blob.sum())
    for kinds, r in O.frames(pts, cfg):
        origin = pts.mean(0)
        q = O.to_local(pts, r, origin)
        lo, hi = q.min(0) - grid.size / 2, q.max(0) + grid.size / 2
        wlo, whi = O.world_box(r, origin, lo, hi)
        near, cand = _box(grid, wlo - pad, whi + pad)
        cand = O.to_local(cand, r, origin)
        mine = blob[near]
        outside = total - int(mine.sum())
        cut = np.minimum(np.asarray(o["bias_vox"], float) * grid.size, (hi - lo) * (1 - cfg["decompose"]["thin_keep"]) / 2)
        masks = _inside_all(kinds, lo, hi, cand)
        for kind in kinds:
            occ = masks[kind]
            union = (occ | mine).sum() + outside
            out.append({"type": kind, "rlo": lo, "rhi": hi, "taper": 1.0, "iou": float((occ & mine).sum() / union) if union else 0.0,
                        "R": r, "origin": origin, "wlo": wlo, "whi": whi, "lo": lo + cut, "hi": hi - cut, "vox": near[occ]})
    return out


def cuts(coord, axis, cfg):
    """Candidate single cuts of a blob given as (m, 3) voxel coordinates: the layers along `axis`
    where a new slab would start (cross-section jump, as above; slabs >= `min_slab` layers) and the
    necks (local minima of the cross-section), the `cut_candidates` biggest relative changes first.
    -> list of layer values (high side starts there)."""
    d = cfg["decompose"]
    k = coord[:, axis]
    o = [a for a in range(3) if a != axis]
    order = np.argsort(k, kind="stable")
    ks, start, count = np.unique(k[order], return_index=True, return_counts=True)
    if len(ks) < 2 * d["min_slab"]:
        return []
    a, b = coord[order][:, o[0]], coord[order][:, o[1]]
    ext_a = np.maximum.reduceat(a, start) - np.minimum.reduceat(a, start) + 1
    ext_b = np.maximum.reduceat(b, start) - np.minimum.reduceat(b, start) + 1
    stats = np.stack([count, ext_a, ext_b], 1).astype(float)
    found, ref, size = [], None, 0
    for layer, s in zip(ks, stats):
        if ref is not None and size >= d["min_slab"]:
            floor = d["min_jump_vox"] * np.array([max(ref[1], ref[2]), 1, 1])
            jump = np.abs(s - ref)
            if (jump > np.maximum(d["jump"] * ref, floor)).any():
                found.append((float((jump / np.maximum(ref, 1)).max()), int(layer)))
                ref, size = None, 0
        size += 1
        ref = s if ref is None else (ref * (size - 1) + s) / size
    # necks: layers where the cross-section (voxel count) is a local minimum, at least `jump` below the
    # largest layer on each side within `neck_window` layers (two stacked spheres meet at a neck, not at
    # a jump); both cut positions around the neck are offered
    w = d["neck_window"]
    for i in range(1, len(ks) - 1):
        c = count[i]
        if c > count[i - 1] or c > count[i + 1] or (c == count[i - 1] and c == count[i + 1]):
            continue
        low, high = count[max(0, i - w):i].max(), count[i + 1:i + 1 + w].max()
        depth = min(low, high) / max(c, 1) - 1
        if depth > d["jump"]:
            found += [(float(depth), int(ks[i])), (float(depth), int(ks[i]) + 1)]
    found = list({layer: (s, layer) for s, layer in sorted(found)}.values())  # one entry per layer, best score
    found = [f for f in found if f[1] - ks[0] >= d["min_slab"] and ks[-1] + 1 - f[1] >= d["min_slab"]]
    found.sort(key=lambda f: (-f[0], f[1]))
    return [layer for _, layer in found[:d["cut_candidates"]]]


def colour_cuts(idx, coord, axis, col, cfg):
    """M1.8 (b) "cuts" mode: layers along `axis` where the colour mix of the piece's seen surface
    voxels changes: total-variation distance between the colour histograms of the `cut_window`
    layers before and after > `cut_jump`, local maxima only. -> list of layer values."""
    c = cfg["colour_vox"]
    d = cfg["decompose"]
    colours, seen = col
    s = seen[idx]
    if s.sum() < 2 * d["min_voxels"]:
        return []
    k, v = coord[s, axis], colours[idx[s]]
    lo, hi = int(k.min()), int(k.max())
    nk, nc = hi - lo + 1, int(colours.max()) + 1
    if nk < 2 * d["min_slab"]:
        return []
    hist = np.zeros((nk, nc))
    np.add.at(hist, (k - lo, v), 1)
    w = c["cut_window"]
    cum = np.vstack([np.zeros(nc), np.cumsum(hist, 0)])
    tv = np.zeros(nk)
    for i in range(d["min_slab"], nk - d["min_slab"] + 1):  # cut before layer lo + i
        before = cum[i] - cum[max(0, i - w)]
        after = cum[min(nk, i + w)] - cum[i]
        if before.sum() and after.sum():
            tv[i % nk] = 0.5 * np.abs(before / before.sum() - after / after.sum()).sum()
    out = [(tv[i], lo + i) for i in range(1, nk - 1)
           if tv[i] > c["cut_jump"] and tv[i] >= tv[i - 1] and tv[i] >= tv[i + 1]]
    out.sort(key=lambda t: (-t[0], t[1]))
    return [layer for _, layer in out[:d["cut_candidates"]]]


def impurity(idx, col):
    """Seen surface voxels of a piece that are not its majority colour (each part has one flat
    colour, so a mixed piece is wrong as a part). 0 without colours."""
    if col is None:
        return 0
    colours, seen = col
    v = colours[idx[seen[idx]]]
    return int(len(v) - np.bincount(v).max()) if len(v) else 0


def _wrong(blob, fits, grid):
    """Voxels the pieces' prims get wrong against `blob` (missed + extra, extra counted only near
    the prims), i.e. |union of prims XOR blob|."""
    pred = np.zeros(grid.n ** 3, bool)
    for f in fits:  # hull-sized prims against the hull: like for like
        if "vox" in f:  # the voxels inside the hull-sized prim, kept by fit()
            pred[f["vox"]] = True
            continue
        if "R" in f:  # oriented (M1.8 step 2): test in its local frame
            near = _box_index(grid, f["wlo"] - grid.size, f["whi"] + grid.size)
            pred[near] |= _inside(f["type"], f["rlo"], f["rhi"], O.to_local(grid.centres(near), f["R"], f["origin"]), f["taper"])
            continue
        near = _box_index(grid, f["rlo"] - grid.size, f["rhi"] + grid.size)
        pred[near] |= _inside(f["type"], f["rlo"], f["rhi"], grid.centres(near), f["taper"])
    return int((pred ^ blob).sum())


class _Node:
    """One piece: its voxels (sorted flat indices), exposed faces, fit, wrong-voxel count, and its
    best single cut (lazy)."""

    def __init__(self, idx, exposed, depth, grid, cfg, colour=0, whole=True, col=None, cue=None):
        self.idx = np.asarray(idx, np.int64)  # not the n^3 mask (D29: many nodes)
        self.n3, self.exposed, self.depth = grid.n ** 3, np.asarray(exposed, bool), depth
        self.colour = colour  # palette index of its colour region (M1.8 (b)); 0 without colours
        self.whole = whole    # a whole occupancy component: `z_first` applies to its first cut
        self.col = col        # (colours, seen) in "cuts" mode (M1.8 (b)), else None
        self.cue = cue        # (edge, seen) outline voxels (search/edges.py), else None
        self.w_col = cfg["colour_vox"]["impurity_weight"] if col is not None else 0.0
        blob = self.blob
        self.fit = fit(blob, grid, cfg, self.exposed)
        self.wrong = _wrong(blob, [self.fit], grid) + self.w_col * impurity(self.idx, col)
        if col is not None:
            v = col[0][self.idx[col[1][self.idx]]]
            self.colour = int(np.bincount(v).argmax()) if len(v) else colour
        self.count = len(self.idx)
        self._split = None

    @property
    def blob(self):
        mask = np.zeros(self.n3, bool)
        mask[self.idx] = True
        return mask

    def best_split(self, grid, cfg, room=None):
        """-> (gain in wrong voxels, children) of the best single cut (most wrong voxels removed per
        extra piece, at most `room` children), or (0, None)."""
        if self._split is not None and room is not None and self._split[1] is not None \
                and len(self._split[1]) > room:
            self._split = None  # the cached cut no longer fits under the part cap: look again
        if self._split is None:
            d = cfg["decompose"]
            self._split = (0, None)
            if self.depth < d["max_depth"] and self.count >= 2 * d["min_voxels"]:
                n = grid.n
                coord = np.stack(np.unravel_index(self.idx, (n, n, n)), 1)
                blob, best = self.blob, 0.0
                axes = (2,) if self.depth == 0 and self.whole and d["z_first"] else (2, 0, 1)
                for axis in axes:
                    layers = cuts(coord, axis, cfg)
                    if self.col is not None:
                        layers = layers + [l for l in colour_cuts(self.idx, coord, axis, self.col, cfg) if l not in layers]
                    if self.cue is not None:
                        layers = layers + [l for l in edge_cuts(self.idx, coord, axis, self.cue, cfg) if l not in layers]
                    for layer in layers:
                        low = coord[:, axis] < layer
                        spec = []
                        for side, sel in ((0, low), (1, ~low)):
                            sub = self.idx[sel]
                            lab = label_sparse(sub, n, d["min_voxels"])
                            for b in range(1, lab.max() + 1 if len(lab) else 1):
                                e = self.exposed.copy()
                                e[axis] = (self.exposed[axis, 0], False) if side == 0 else (False, self.exposed[axis, 1])
                                spec.append((sub[lab == b], e))  # a cut face is never exposed
                        if len(spec) < 2 or (room is not None and len(spec) > room):
                            continue
                        kids = [_Node(i, e, self.depth + 1, grid, cfg, self.colour, col=self.col, cue=self.cue) for i, e in spec]
                        gain = self.wrong - _wrong(blob, [k.fit for k in kids], grid) \
                            - self.w_col * sum(impurity(k.idx, self.col) for k in kids)
                        if gain > 0 and gain / (len(kids) - 1) > best:
                            best, self._split = gain / (len(kids) - 1), (gain, kids)
        return self._split


def pieces(occ, grid, cfg, cap, regions=None, col=None, cue=None):
    """Best-first budgeted decomposition of an occupancy: start from its components (or from
    `regions` = colour_vox.regions(...), M1.8 (b)), then keep making the single cut that removes
    the most wrong voxels per extra piece (with `col` = (colours, seen): colour-boundary layers are
    extra cut candidates and wrong includes `impurity_weight` x colour impurity, M1.8 (b) "cuts";
    with `cue` = (edge, seen) from search/edges.py: outline layers are extra cut candidates), while it removes at least `min_gain` of the occupancy
    and the piece count stays within `cap`.
    -> list of (voxel count, fit), largest first; each fit carries its region's "colour"."""
    d = cfg["decompose"]
    if regions is None:
        labels = components(occ, grid.n, d["min_voxels"])
        nodes = [_Node(np.flatnonzero(labels == k), ALL_EXPOSED, 0, grid, cfg, col=col, cue=cue) for k in range(1, labels.max() + 1)]
    else:
        nodes = []
        for idx, j in regions:
            blob = np.zeros(grid.n ** 3, bool)
            blob[idx] = True
            e = exposure(blob, occ & ~blob, grid)  # a face mostly against another colour is a cut face: no shave
            nodes.append(_Node(idx, e, 0, grid, cfg, j, whole=bool(e.all())))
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
    out = [(n.count, dict(n.fit, colour=n.colour)) for n in nodes]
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
    if "R" in f:  # oriented (M1.8 step 2): one xform carries the rotation and the base position
        return ops + [{"xform": O.xform_of(f["R"], f["origin"], f["lo"], f["hi"], cfg["canonical_decimals"])}]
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
