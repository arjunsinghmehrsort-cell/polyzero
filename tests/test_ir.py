import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from polyzero import ir
from polyzero.config import load_config

ROOT = Path(__file__).resolve().parents[1]
LAMP = ROOT / "tests" / "data" / "street_lamp.yaml"
CFG = load_config()


def lamp():
    return ir.to_dict(ir.load(LAMP))


def check(d):
    return ir.validate(ir.from_dict(d), CFG)


def digest(d):
    return ir.canonical_hash(ir.from_dict(d), CFG)


def set_part(i, key, value):
    return lambda d: d["parts"][i].__setitem__(key, value)


def set_top(key, value):
    return lambda d: d.__setitem__(key, value)


def add_op(op):
    """Append an op to the pole (parts[1], becomes ops[3])."""
    return lambda d: d["parts"][1]["ops"].append(op)


def set_prim(**params):
    return lambda d: d["parts"][1]["ops"].__setitem__(0, {"prim": params})


def cyl(**over):
    return set_prim(**{"type": "cyl", "size": [1, 1, 1], **over})


BAD = {
    "version": (set_top("polyir_version", 2), "polyir_version"),
    "version_bool": (set_top("polyir_version", True), "polyir_version"),
    "object_name": (set_top("object", "Street Lamp"), "object"),
    "palette_empty": (set_top("palette", []), "palette"),
    "palette_hex": (set_top("palette", ["red"]), "palette[0]"),
    "palette_long": (set_top("palette", ["#000000"] * 17), "palette"),
    "budget": (set_top("budget", "giant"), "budget"),
    "budget_type": (set_top("budget", ["small"]), "budget"),
    "name_case": (set_part(0, "name", "Base"), "parts[0]"),
    "name_long": (set_part(1, "name", "a" * 65), "name"),
    "name_type": (set_part(1, "name", 5), "name"),
    "name_dup": (set_part(1, "name", "base"), "duplicate"),
    "parent_missing": (set_part(1, "parent", "nope"), "parent"),
    "parent_type": (set_part(1, "parent", ["base"]), "parent"),
    "cycle": (set_part(0, "parent", "pole"), "cycle"),
    "self_parent": (set_part(1, "parent", "pole"), "cycle"),
    "color_high": (set_part(0, "color", 3), "color"),
    "color_neg": (set_part(0, "color", -1), "color"),
    "color_bool": (set_part(0, "color", True), "color"),
    "material": (set_part(0, "material", "wood"), "material"),
    "material_slot": (set_part(0, "material_slot", 1), "material_slot"),
    "mirror_z": (set_part(0, "mirror", "z"), "mirror"),
    "no_ops": (set_part(1, "ops", []), "prim"),
    "prim_not_first": (set_part(1, "ops", [{"taper": {"axis": "z", "factor": 2}}]), "prim"),
    "second_prim": (add_op({"prim": {"type": "box", "size": [1, 1, 1]}}), "only one prim"),
    "unsupported": (add_op({"boolean": {}}), "not supported yet"),
    "unknown_op": (add_op({"spin": {}}), "unknown op"),
    "too_many_ops": (set_part(1, "ops", [{"prim": {"type": "box", "size": [1, 1, 1]}}]
                              + [{"mirror": {"axis": "x"}}] * 32), "too many ops"),
    "unknown_param": (cyl(radius=1), "unknown parameter"),
    "prim_type": (set_prim(type="blob", size=[1, 1, 1]), "type"),
    "size_len": (cyl(size=[1, 1]), "size"),
    "size_zero": (cyl(size=[1, 0, 1]), "size"),
    "size_neg": (cyl(size=[1, -1, 1]), "size"),
    "size_rounds_to_zero": (cyl(size=[1, 1e-6, 1]), "size"),
    "size_nan": (cyl(size=[1, float("nan"), 1]), "finite"),
    "size_inf": (cyl(size=[1, float("inf"), 1]), "finite"),
    "size_bool": (cyl(size=[1, True, 1]), "number"),
    "size_huge_int": (cyl(size=[1, 10**400, 1]), "finite"),
    "segments_low": (cyl(segments=2), "segments"),
    "segments_high": (cyl(segments=17), "segments"),
    "segments_float": (cyl(segments=8.0), "integer"),
    "segments_bool": (cyl(segments=True), "integer"),
    "box_segments": (set_prim(type="box", size=[1, 1, 1], segments=8), "segments"),
    "ico_segments": (set_prim(type="icosphere", size=[1, 1, 1], segments=8), "segments"),
    "ico_subdiv": (set_prim(type="icosphere", size=[1, 1, 1], subdiv=3), "subdiv"),
    "rings_low": (set_prim(type="uvsphere", size=[1, 1, 1], rings=2), "rings"),
    "torus_thick": (set_prim(type="torus", size=[1, 1, 1], thickness=0.5), "thickness"),
    "torus_minor": (set_prim(type="torus", size=[1, 1, 1], minor_segments=9), "minor_segments"),
    "xform_identity": (add_op({"xform": {"translate": [0, 0, 0]}}), "does nothing"),
    "xform_full_turn": (add_op({"xform": {"rotate": [360, 0, 0]}}), "does nothing"),
    "xform_scale": (add_op({"xform": {"scale": [-1, 1, 1]}}), "scale"),
    "extrude_zero": (add_op({"extrude": {"faces": "top", "distance": 0}}), "distance"),
    "extrude_inset": (add_op({"extrude": {"faces": "top", "distance": 1, "inset": -1}}), "inset"),
    "extrude_mode": (add_op({"extrude": {"faces": "top", "distance": 1, "mode": "x"}}), "mode"),
    "extrude_edge_selector": (add_op({"extrude": {"faces": "top_ring", "distance": 1}}), "faces"),
    "inset_width": (add_op({"inset": {"faces": "top", "width": 0}}), "width"),
    "bevel_face_selector": (add_op({"bevel": {"edges": "top", "width": 0.1}}), "edges"),
    "bevel_ring_zero_pad": (add_op({"bevel": {"edges": "ring_02", "width": 0.1}}), "edges"),
    "bevel_segments": (add_op({"bevel": {"edges": "all", "width": 0.1, "segments": 3}}), "segments"),
    "bevel_no_width": (add_op({"bevel": {"edges": "all"}}), "width"),
    "loopcut_lo": (add_op({"loopcut": {"axis": "z", "position": 0}}), "position"),
    "loopcut_hi": (add_op({"loopcut": {"axis": "z", "position": 1}}), "position"),
    "taper_one": (add_op({"taper": {"axis": "z", "factor": 1}}), "does nothing"),
    "taper_zero": (add_op({"taper": {"axis": "z", "factor": 0}}), "factor"),
    "taper_big": (add_op({"taper": {"axis": "z", "factor": 5}}), "factor"),
    "mirror_op_z": (add_op({"mirror": {"axis": "z"}}), "axis"),
    "array_count_lo": (add_op({"array": {"mode": "linear", "count": 1, "offset": [1, 0, 0]}}), "count"),
    "array_count_hi": (add_op({"array": {"mode": "linear", "count": 33, "offset": [1, 0, 0]}}), "count"),
    "array_zero_offset": (add_op({"array": {"mode": "linear", "count": 2, "offset": [0, 0, 0]}}), "offset"),
    "array_linear_angle": (add_op({"array": {"mode": "linear", "count": 2, "offset": [1, 0, 0],
                                             "angle": 90}}), "angle"),
    "array_angle_zero": (add_op({"array": {"mode": "radial", "count": 2, "axis": "z", "angle": 0}}), "angle"),
    "array_angle_big": (add_op({"array": {"mode": "radial", "count": 2, "axis": "z", "angle": 361}}), "angle"),
    "array_radial_offset": (add_op({"array": {"mode": "radial", "count": 2, "axis": "z",
                                              "offset": [1, 0, 0]}}), "offset"),
}


@pytest.mark.parametrize("mutate, expected", BAD.values(), ids=BAD.keys())
def test_validator_rejects(mutate, expected):
    d = lamp()
    mutate(d)
    errors = check(d)
    assert any(expected in e for e in errors), errors


GOOD_OPS = [
    {"extrude": {"faces": "side_+x", "distance": -0.1, "mode": "individual"}},
    {"inset": {"faces": "side", "width": 0.01}},
    {"bevel": {"edges": "ring_0", "width": 0.01, "segments": 2}},
    {"loopcut": {"axis": "z", "position": 0.5}},
    {"mirror": {"axis": "y"}},
    {"array": {"mode": "linear", "count": 3, "offset": [1, 0, 0]}},
    {"array": {"mode": "radial", "count": 32, "axis": "z"}},
]


@pytest.mark.parametrize("op", GOOD_OPS, ids=lambda op: next(iter(op)))
def test_validator_accepts_op(op):
    d = lamp()
    add_op(op)(d)
    assert check(d) == []


@pytest.mark.parametrize("kind", ["box", "wedge", "cyl", "cone", "uvsphere", "icosphere", "torus"])
def test_validator_accepts_prim_with_defaults(kind):
    d = lamp()
    set_prim(type=kind, size=[1, 1, 1])(d)
    assert check(d) == []


def test_example_is_valid():
    assert ir.validate(ir.load(LAMP), CFG) == []


def test_error_message_carries_path():
    d = lamp()
    d["parts"][1]["ops"][2]["taper"]["factor"] = -1
    assert "parts[1](pole).ops[2](taper).factor: must be > 0" in check(d)


def box_part(name, **extra):
    return {"name": name, "ops": [{"prim": {"type": "box", "size": [1, 1, 1]}}], **extra}


@pytest.mark.parametrize("parts, ok", [
    ([box_part(f"p{i}") for i in range(12)], True),
    ([box_part(f"p{i}") for i in range(13)], False),
    ([box_part(f"p{i}", mirror="x") for i in range(6)], True),
    ([box_part(f"p{i}", mirror="x") for i in range(7)], False),
    # children inherit the parent's mirror: 7 parts x 2
    ([box_part("root", mirror="x")] + [box_part(f"p{i}", parent="root") for i in range(6)], False),
    # the same axis twice along a chain does not double again: 6 x 2
    ([box_part("root", mirror="x")]
     + [box_part(f"p{i}", parent="root", mirror="x") for i in range(5)], True),
    # two axes give four copies
    ([box_part("root", mirror="x")]
     + [box_part(f"p{i}", parent="root", mirror="y") for i in range(3)], False),
])
def test_part_cap_counts_mirrored_copies(parts, ok):
    d = lamp()
    d.update(budget="tiny", parts=parts)
    errors = check(d)
    assert (errors == []) if ok else any("max 12" in e for e in errors), errors


@pytest.mark.parametrize("mutate", [
    set_top("extra", 1),
    lambda d: d.pop("parts"),
    set_top("parts", {}),
    set_top("parts", ["pole"]),
    set_part(0, "extra", 1),
    set_part(0, "ops", {}),
    add_op("bevel"),
    add_op({"bevel": {}, "taper": {}}),
    add_op({"bevel": [1]}),
], ids=["top_key", "no_parts", "parts_map", "part_str", "part_key",
        "ops_map", "op_str", "op_two_keys", "params_list"])
def test_from_dict_rejects_bad_shape(mutate):
    d = lamp()
    mutate(d)
    with pytest.raises(ir.IRError):
        ir.from_dict(d)


def test_from_dict_rejects_non_mapping():
    with pytest.raises(ir.IRError):
        ir.from_dict([1])


def test_yaml_json_round_trip(tmp_path):
    program = ir.load(LAMP)
    ir.save(program, tmp_path / "a.json")
    ir.save(ir.load(tmp_path / "a.json"), tmp_path / "b.yaml")
    assert ir.load(tmp_path / "b.yaml") == program
    saved = yaml.safe_load((tmp_path / "b.yaml").read_text())
    assert saved["parts"][1]["ops"][2] == {"taper": {"axis": "z", "factor": 0.7}}


def test_yaml_y_axis_and_x_mirror_stay_strings(tmp_path):
    path = tmp_path / "p.yaml"
    path.write_text(LAMP.read_text().replace("axis: z", "axis: y")
                    .replace("  - name: base", "  - name: base\n    mirror: x"))
    program = ir.load(path)
    assert program.parts[0].mirror == "x"
    assert program.parts[1].ops[2].params["axis"] == "y"


@pytest.mark.parametrize("name, text", [
    ("nan.json", '{"object": NaN}'),
    ("syntax.json", "{"),
    ("syntax.yaml", "a: ["),
    ("empty.yaml", ""),
    ("program.txt", "x"),
])
def test_load_errors_are_ir_errors(tmp_path, name, text):
    path = tmp_path / name
    path.write_text(text)
    with pytest.raises(ir.IRError):
        ir.load(path)


CANONICAL_LAMP = {
    "object": "street_lamp",
    "polyir_version": 1,
    "palette": ["#2B2D42", "#F2C14E", "#8D99AE"],
    "budget": "small",
    "parts": [
        {"name": "base", "color": 0, "material_slot": 0, "mirror": "none", "material": "",
         "ops": [{"prim": {"type": "cyl", "size": [0.5, 0.5, 0.15], "segments": 8}},
                 {"bevel": {"edges": "top_ring", "width": 0.03, "segments": 1}}]},
        {"name": "pole", "parent": "base", "color": 0, "material_slot": 0, "mirror": "none",
         "material": "",
         "ops": [{"prim": {"type": "cyl", "size": [0.08, 0.08, 3.0], "segments": 6}},
                 {"xform": {"translate": [0.0, 0.0, 0.15], "rotate": [0.0, 0.0, 0.0],
                            "scale": [1.0, 1.0, 1.0]}},
                 {"taper": {"axis": "z", "factor": 0.7}}]},
    ],
}


def test_canonical_form():
    got = ir.canonical(ir.load(LAMP), CFG)
    # compare as text so 3 and 3.0 are told apart
    assert json.dumps(got, sort_keys=True) == json.dumps(CANONICAL_LAMP, sort_keys=True)


def test_canonical_is_idempotent():
    once = ir.canonical(ir.load(LAMP), CFG)
    assert ir.canonical(ir.from_dict(once), CFG) == once


def lower_palette(d):
    d["palette"] = [c.lower() for c in d["palette"]]


def spell_out_defaults(d):
    d["parts"][1]["ops"][1]["xform"].update(rotate=[0, 0, 0], scale=[1, 1, 1])
    d["parts"][0].update(mirror="none", material="", material_slot=0, parent="")


@pytest.mark.parametrize("mutate", [
    lambda d: d["parts"].reverse(),
    lambda d: d["parts"][1]["ops"][0]["prim"].__setitem__("size", [0.08, 0.08, 3]),
    lambda d: d["parts"][1]["ops"][1]["xform"].__setitem__("translate", [-0.0, 0, 0.15]),
    lambda d: d["parts"][1]["ops"][1]["xform"].__setitem__("translate", [0, 0, 0.150000001]),
    lambda d: d["parts"][1]["ops"][1]["xform"].__setitem__("rotate", [360, -360, 0]),
    lower_palette,
    spell_out_defaults,
], ids=["part_order", "int_float", "neg_zero", "float_noise", "full_turns",
        "palette_case", "defaults"])
def test_hash_ignores_spelling(mutate):
    d = lamp()
    mutate(d)
    assert digest(d) == digest(lamp())


def test_hash_sees_op_order_and_params():
    swapped, changed = lamp(), lamp()
    ops = swapped["parts"][1]["ops"]
    ops[1], ops[2] = ops[2], ops[1]
    changed["parts"][1]["ops"][2]["taper"]["factor"] = 0.8
    assert len({digest(lamp()), digest(swapped), digest(changed)}) == 3


def test_canonical_refuses_invalid_program():
    d = lamp()
    d["budget"] = "giant"
    with pytest.raises(ir.IRError):
        digest(d)


def run_cli(*args):
    return subprocess.run([sys.executable, "-m", "polyzero.ir", *map(str, args)],
                          capture_output=True, text=True, cwd=ROOT)


def test_cli_validate(tmp_path):
    assert run_cli("validate", LAMP).returncode == 0
    bad = tmp_path / "bad.yaml"
    bad.write_text(LAMP.read_text().replace("budget: small", "budget: giant"))
    result = run_cli("validate", bad)
    assert result.returncode == 1
    assert "budget" in result.stderr


def test_cli_convert_and_canon(tmp_path):
    out = tmp_path / "lamp.json"
    assert run_cli("convert", LAMP, out).returncode == 0
    assert ir.load(out) == ir.load(LAMP)
    assert json.loads(run_cli("canon", out).stdout) == CANONICAL_LAMP


def test_blender_python_gives_same_hash(tmp_path):
    python = Path(os.environ.get(
        "POLYZERO_BLENDER_PY", ROOT / "tools/blender/4.5/python/bin/python3.11"))
    if not python.exists():
        pytest.skip(f"no Blender Python at {python}")
    ir.save(ir.load(LAMP), tmp_path / "lamp.json")
    (tmp_path / "cfg.json").write_text(json.dumps(CFG))
    code = ("import sys, json; sys.path.insert(0, sys.argv[1]); from polyzero import ir; "
            "print(ir.canonical_hash(ir.load(sys.argv[2]), json.load(open(sys.argv[3]))))")
    result = subprocess.run(
        [str(python), "-I", "-c", code, str(ROOT), str(tmp_path / "lamp.json"),
         str(tmp_path / "cfg.json")], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == ir.canonical_hash(ir.load(LAMP), CFG)


def test_golden_hash():
    # A change here means the canonical form changed: bump CANONICAL_VERSION.
    assert ir.canonical_hash(ir.load(LAMP), CFG) == (
        "dc268472253e7c3e17157561e56fb6e188d3b591c25b5e541971d4acded8ad18")


def test_save_unwritable_value_is_ir_error(tmp_path):
    path = tmp_path / "date.yaml"
    path.write_text(LAMP.read_text().replace("object: street_lamp", "object: 2026-01-01"))
    with pytest.raises(ir.IRError):
        ir.save(ir.load(path), tmp_path / "out.json")


def test_load_non_utf8_is_ir_error(tmp_path):
    path = tmp_path / "binary.json"
    path.write_bytes(b"\xff\xfe\x00")
    with pytest.raises(ir.IRError):
        ir.load(path)


def test_to_dict_keeps_wrong_typed_palette():
    d = lamp()
    d["palette"] = None
    assert ir.to_dict(ir.from_dict(d))["palette"] is None
