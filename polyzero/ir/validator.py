"""Static checks on a program. Geometry checks (tri count etc.) belong to the kernel."""
import re

from ..config import load_config
from .ops import normalise
from .schema import Op, Part, Program

NAME = re.compile(r"[a-z][a-z0-9_]*")
HEX_COLOR = re.compile(r"#[0-9A-Fa-f]{6}")
PART_MIRRORS = ("none", "x", "y")


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _chain(part, by_name):
    """The part and its ancestors, plus True if the chain loops."""
    chain, seen = [], set()
    while part is not None:
        if id(part) in seen:
            return chain, True
        seen.add(id(part))
        chain.append(part)
        part = by_name.get(part.parent) if isinstance(part.parent, str) else None
    return chain, False


def analyse(program: Program, cfg=None):
    """Return (errors, normal form). The normal form is None if there are errors."""
    cfg = load_config() if cfg is None else cfg
    limits = cfg["limits"]
    errors = []

    def fail(path, message):
        errors.append(f"{path}: {message}")

    def check_name(path, value):
        if not (isinstance(value, str) and len(value) <= limits["name_max_len"]
                and NAME.fullmatch(value)):
            fail(path, f"name must be snake_case, at most {limits['name_max_len']} characters")

    version = cfg["polyir_version"]
    if not (_is_int(program.polyir_version) and program.polyir_version == version):
        fail("polyir_version", f"must be {version}")
    check_name("object", program.object)

    palette = program.palette
    if not (isinstance(palette, list) and 1 <= len(palette) <= limits["palette_max"]):
        fail("palette", f"must be a list of 1 to {limits['palette_max']} colours")
        palette = []
    for i, colour in enumerate(palette):
        if not (isinstance(colour, str) and HEX_COLOR.fullmatch(colour)):
            fail(f"palette[{i}]", "must look like #RRGGBB")

    tier = None
    if isinstance(program.budget, str):
        tier = cfg["budget_tiers"].get(program.budget)
    if tier is None:
        fail("budget", f"must be one of: {', '.join(cfg['budget_tiers'])}")

    by_name = {}
    for i, part in enumerate(program.parts):
        if isinstance(part.name, str):
            if part.name in by_name:
                fail(f"parts[{i}]({part.name}).name", "duplicate part name")
            else:
                by_name[part.name] = part

    parts, copies = [], 0
    for i, part in enumerate(program.parts):
        where = f"parts[{i}]({part.name})"
        check_name(f"{where}.name", part.name)

        chain, loops = _chain(part, by_name)
        if part.parent is not None:
            if not (isinstance(part.parent, str) and part.parent in by_name):
                fail(f"{where}.parent", f"no part named {part.parent!r}")
            elif loops:
                fail(f"{where}.parent", "parent chain has a cycle")
        # a mirrored part is copied together with its whole subtree
        copies += 2 ** len({p.mirror for p in chain if p.mirror in ("x", "y")})

        if not (_is_int(part.color) and 0 <= part.color < len(palette)):
            fail(f"{where}.color", "must be an index into the palette")
        if not (_is_int(part.material_slot) and part.material_slot == 0):
            fail(f"{where}.material_slot", "must be 0 in v1")
        if part.material != "":
            fail(f"{where}.material", "is reserved and must be empty in v1")
        if part.mirror not in PART_MIRRORS:
            fail(f"{where}.mirror", f"must be one of: {', '.join(PART_MIRRORS)}")

        if not part.ops or part.ops[0].kind != "prim":
            fail(f"{where}.ops", "the first op must be prim")
        if len(part.ops) > limits["max_ops_per_part"]:
            fail(f"{where}.ops", f"too many ops (max {limits['max_ops_per_part']})")

        ops = []
        for j, op in enumerate(part.ops):
            path = f"{where}.ops[{j}]({op.kind})"
            if j > 0 and op.kind == "prim":
                fail(path, "only one prim per part")
            params, problems = normalise(op.kind, op.params, cfg)
            for key, message in problems:
                fail(f"{path}.{key}" if key else path, message)
            ops.append(Op(op.kind, params))

        parts.append(Part(part.name, ops, part.parent, part.color,
                          part.material_slot, part.mirror, part.material))

    if tier is not None and copies > tier["max_parts"]:
        fail("parts", f"{copies} parts after mirroring, "
                      f"max {tier['max_parts']} for tier '{program.budget}'")

    if errors:
        return errors, None
    return [], Program(program.object, program.polyir_version,
                       [c.upper() for c in palette], program.budget,
                       sorted(parts, key=lambda p: p.name))


def validate(program: Program, cfg=None) -> list:
    """Return a list of problems; empty means valid."""
    return analyse(program, cfg)[0]
