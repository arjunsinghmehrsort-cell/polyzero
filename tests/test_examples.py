from pathlib import Path

import pytest

from helpers import CFG
from polyzero import ir
from polyzero.judge.checks import check
from polyzero.kernel import build

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
NAMES = ["barrel", "crate", "street_lamp", "sword", "table", "watchtower", "well"]


def test_the_examples_exist():
    assert sorted(p.stem for p in EXAMPLES.glob("*.yaml")) == NAMES


@pytest.mark.parametrize("name", NAMES)
def test_example_passes_every_gate_and_fits_its_tier(name):
    program = ir.load(EXAMPLES / f"{name}.yaml")
    assert program.object == name
    assert ir.validate(program, CFG) == []
    parts = build(program, CFG)
    assert check(parts, program, CFG) == []
    tris = sum(len(f) - 2 for p in parts for f in p.mesh.faces)
    low, high = CFG["budget_tiers"][program.budget]["tris"]
    assert low <= tris <= high, tris


def test_examples_exercise_the_shaping_ops():
    kinds = {op.kind for n in NAMES for part in ir.load(EXAMPLES / f"{n}.yaml").parts
             for op in part.ops}
    assert {"bevel", "extrude", "taper", "xform"} <= kinds
    mirrored = [p.mirror for n in NAMES for p in ir.load(EXAMPLES / f"{n}.yaml").parts]
    assert any(m != "none" for m in mirrored)
