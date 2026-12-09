"""M1.5 parameter extraction and write-back (D29)."""
import json
from pathlib import Path

import numpy as np

from helpers import CFG
from polyzero import ir
from polyzero.kernel import build
from polyzero.search.params import bounds_of, extract, to_program, write_back

EXAMPLES = sorted((Path(__file__).resolve().parents[1] / "examples").glob("*.yaml"))
TARGETS = sorted((Path(__file__).resolve().parents[1] / "targets" / "m1v2").glob("[0-9]*.yaml"))


def diagonal(program):
    verts = np.vstack([p.mesh.verts for p in build(program, CFG)])
    return float(np.linalg.norm(verts.max(0) - verts.min(0)))


def cases():
    for path in EXAMPLES + TARGETS:
        program = ir.load(path)
        yield path.stem, program, diagonal(program)


def test_zero_vector_writes_back_the_canonical_program_exactly():
    for name, program, d in cases():
        normal, params = extract(program, CFG, d)
        assert params, name
        back = write_back(normal, params, np.zeros(len(params)), CFG)
        assert json.dumps(back, sort_keys=True) == json.dumps(normal, sort_keys=True), name


def test_random_vectors_at_and_beyond_bounds_always_validate():
    rng = np.random.default_rng(0)
    for name, program, d in cases():
        normal, params = extract(program, CFG, d)
        low, high = bounds_of(params)
        for _ in range(25):
            x = rng.normal(0, 8, len(params))  # far past most bounds on purpose
            x[rng.random(len(params)) < 0.2] = 0  # and some exact starts (identity xform cases)
            back = write_back(normal, params, x, CFG)
            assert ir.validate(to_program(back), CFG) == [], name


def test_written_values_stay_in_bounds_positive_and_wrapped():
    rng = np.random.default_rng(1)
    for name, program, d in list(cases())[:20]:
        normal, params = extract(program, CFG, d)
        back = write_back(normal, params, rng.normal(0, 30, len(params)), CFG)
        parts = {p["name"]: p for p in back["parts"]}
        for param in params:
            op = parts[param.part]["ops"][param.op][param.kind]
            v = op[param.key] if param.comp is None else op[param.key][param.comp]
            if param.encoding == "log":
                assert np.sign(v) == np.sign(param.start)
                assert abs(v) <= abs(param.start) * CFG["refine"]["bounds"]["log_factor"] * 1.0001 + 1e-4
            if param.encoding == "deg":
                assert -180 <= v < 180
            if param.encoding == "lin":
                limit = CFG["refine"]["bounds"]["translate_rel"] * d
                assert abs(v - param.start) <= limit + 1e-4
            if param.key in ("size", "scale"):
                assert v > 0


def test_addresses_survive_part_sorting():
    # parts are found by name + op index, so a program whose YAML order differs from sorted order works
    program = ir.load(EXAMPLES[0])
    program.parts = list(reversed(program.parts))
    normal, params = extract(program, CFG, diagonal(program))
    back = write_back(normal, params, np.zeros(len(params)), CFG)
    assert json.dumps(back, sort_keys=True) == json.dumps(ir.canonical(program, CFG), sort_keys=True)
