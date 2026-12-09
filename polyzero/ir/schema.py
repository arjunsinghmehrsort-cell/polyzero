"""PolyIR data types. Standard library only, so Blender's Python can import it."""
import copy
from dataclasses import dataclass, field, fields


class IRError(ValueError):
    """The input is not a usable PolyIR program."""


@dataclass
class Op:
    kind: str
    params: dict = field(default_factory=dict)


@dataclass
class Part:
    name: str
    ops: list = field(default_factory=list)
    parent: str | None = None
    color: int = 0
    material_slot: int = 0
    mirror: str = "none"
    material: str = ""  # reserved, empty in v1


@dataclass
class Program:
    object: str
    polyir_version: int
    palette: list
    budget: str
    parts: list


PROGRAM_KEYS = tuple(f.name for f in fields(Program))
PART_KEYS = tuple(f.name for f in fields(Part))


def _mapping(value, where, allowed, required):
    if not isinstance(value, dict):
        raise IRError(f"{where}: expected a mapping")
    for key in value:
        if key not in allowed:
            raise IRError(f"{where}: unknown field {key!r}")
    for key in required:
        if key not in value:
            raise IRError(f"{where}: missing field {key!r}")


def _list(value, where):
    if not isinstance(value, list):
        raise IRError(f"{where}: expected a list")
    return value


def _op(value, where):
    if not (isinstance(value, dict) and len(value) == 1):
        raise IRError(f"{where}: an op is a mapping with exactly one key")
    (kind, params), = value.items()
    if not (isinstance(kind, str) and isinstance(params, dict)):
        raise IRError(f"{where}: an op looks like {{name: {{params}}}}")
    return Op(kind, copy.deepcopy(params))


def from_dict(data) -> Program:
    """Check the shape only; validate() checks the meaning."""
    _mapping(data, "program", PROGRAM_KEYS, PROGRAM_KEYS)
    parts = []
    for i, raw in enumerate(_list(data["parts"], "parts")):
        where = f"parts[{i}]"
        _mapping(raw, where, PART_KEYS, ("name", "ops"))
        values = dict(raw)
        values["ops"] = [_op(o, f"{where}.ops[{j}]")
                         for j, o in enumerate(_list(raw["ops"], f"{where}.ops"))]
        if values.get("parent") == "":
            values["parent"] = None
        parts.append(Part(**values))
    top = {key: copy.deepcopy(data[key]) for key in PROGRAM_KEYS if key != "parts"}
    return Program(parts=parts, **top)


def to_dict(program: Program) -> dict:
    parts = []
    for part in program.parts:
        out = {"name": part.name}
        if part.parent is not None:
            out["parent"] = part.parent
        out.update(color=part.color, material_slot=part.material_slot,
                   mirror=part.mirror, material=part.material,
                   ops=[{op.kind: copy.deepcopy(op.params)} for op in part.ops])
        parts.append(out)
    return {"object": program.object, "polyir_version": program.polyir_version,
            "palette": copy.deepcopy(program.palette), "budget": program.budget, "parts": parts}
