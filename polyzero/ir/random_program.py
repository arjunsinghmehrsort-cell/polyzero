"""Random valid programs, for tests now and procedural generators later."""
from .schema import Op, Part, Program

PRIMS = ("box", "wedge", "cyl", "cone", "uvsphere", "icosphere", "torus")
OPS = ("xform", "extrude", "inset", "bevel", "loopcut", "taper", "mirror", "array")


def _snap(value, step):
    return round(round(value / step) * step, 6)


def _op(kind, rng, cfg, size):
    grid, angle = cfg["grid_snap_m"], cfg["angle_snap_deg"]
    small = min(size)

    def length(low, high):
        return max(grid, _snap(rng.uniform(low, high), grid))

    if kind == "xform":
        params = {"translate": [_snap(rng.uniform(-0.5, 0.5), grid) for _ in range(3)],
                  "rotate": [0.0, 0.0, _snap(rng.uniform(-180, 180), angle)]}
        params["translate"][0] += grid * 51  # never a no-op
        if rng.random() < 0.3:
            params["scale"] = [rng.choice([0.5, 1.0, 1.5]) for _ in range(3)]
        return Op(kind, params)
    if kind == "extrude":
        faces = rng.choice(["top", "bottom", "side", "side_+x", "side_-y", "all"])
        params = {"faces": faces, "distance": length(0.02, 0.4),
                  "mode": rng.choice(["region", "individual"])}
        if rng.random() < 0.3:
            params["inset"] = length(0.01, small * 0.15)
            if rng.random() < 0.5:
                params["distance"] = -length(0.01, small * 0.3)
        return Op(kind, params)
    if kind == "inset":
        return Op(kind, {"faces": rng.choice(["top", "side", "all"]),
                         "width": length(0.01, small * 0.15)})
    if kind == "bevel":
        return Op(kind, {"edges": rng.choice(["top_ring", "bottom_ring", "ring_0", "all"]),
                         "width": length(0.01, small * 0.15), "segments": rng.choice([1, 2])})
    if kind == "loopcut":
        return Op(kind, {"axis": rng.choice("xyz"), "position": rng.choice([0.25, 0.5, 0.75])})
    if kind == "taper":
        return Op(kind, {"axis": rng.choice("xyz"), "factor": rng.choice([0.5, 0.75, 1.5, 2.0])})
    if kind == "mirror":
        return Op(kind, {"axis": rng.choice("xy")})
    if rng.random() < 0.5:
        offset = [0.0, 0.0, 0.0]
        offset[rng.randrange(3)] = _snap(max(size) * 1.5, grid)
        return Op("array", {"mode": "linear", "count": rng.randint(2, 4), "offset": offset})
    return Op("array", {"mode": "radial", "count": rng.randint(2, 6), "axis": "z",
                        "angle": rng.choice([180.0, 360.0])})


def random_program(rng, cfg, max_parts=4, max_ops=3, budget="huge") -> Program:
    """rng is a random.Random. The program is valid IR; its geometry may still fail."""
    grid = cfg["grid_snap_m"]
    palette = ["#2B2D42", "#F2C14E", "#8D99AE"]
    parts = []
    for i in range(rng.randint(1, max_parts)):
        size = [_snap(rng.uniform(0.2, 1.5), grid) for _ in range(3)]
        params = {"type": rng.choice(PRIMS), "size": size}
        if params["type"] in ("cyl", "cone", "uvsphere", "torus"):
            params["segments"] = rng.randint(*cfg["limits"]["segments"])
        ops = [Op("prim", params)]
        for _ in range(rng.randint(0, max_ops)):
            op = _op(rng.choice(OPS), rng, cfg, size)
            if op.params.get("mode") == "radial":  # move off the axis first
                ops.append(Op("xform", {"translate": [_snap(max(size) * 1.5, grid), 0.0, 0.0]}))
            ops.append(op)
        parent = rng.choice(parts).name if parts and rng.random() < 0.6 else None
        mirror = rng.choice(["x", "y"]) if rng.random() < 0.1 else "none"
        parts.append(Part(f"part_{i}", ops, parent, rng.randrange(len(palette)), 0, mirror))
    return Program("random_object", cfg["polyir_version"], palette, budget, parts)
