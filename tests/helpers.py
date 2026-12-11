"""Small builders shared by the geometry tests."""
from collections import Counter

import numpy as np
import pytest

from polyzero import ir
from polyzero.blender import run
from polyzero.config import load_config
from polyzero.kernel import build

CFG = load_config()
BLENDER = run.blender_path(CFG)
needs_blender = pytest.mark.skipif(not BLENDER.exists(), reason=f"no Blender at {BLENDER}")


def prim(type="box", size=(1, 1, 1), **extra):
    return {"prim": {"type": type, "size": list(size), **extra}}


def xform(**params):
    return {"xform": {k: list(v) for k, v in params.items()}}


def part(name="a", ops=None, **extra):
    return {"name": name, "ops": ops or [prim()], **extra}


def program(*parts, budget="large"):
    return ir.from_dict({"object": "t", "polyir_version": 1, "palette": ["#FFFFFF"],
                         "budget": budget, "parts": list(parts)})


def mesh(*ops):
    """Build a one-part program and return its mesh."""
    return build(program(part(ops=list(ops))), CFG)[0].mesh


def closed(m):
    """Every edge used exactly once in each direction."""
    seen = Counter((f[i - 1], f[i]) for f in m.faces for i in range(len(f)))
    return all(n == 1 and seen[b, a] == 1 for (a, b), n in seen.items())


def volume(m):
    v = m.verts
    return sum(float(np.dot(v[f[0]], np.cross(v[f[i]], v[f[i + 1]])))
               for f in m.faces for i in range(1, len(f) - 1)) / 6


def box_of(m):
    return m.verts.min(axis=0), m.verts.max(axis=0)
