import json
from pathlib import Path
import subprocess

import pytest

from helpers import CFG, part, prim, program, xform
from polyzero import ir
from polyzero.blender import parity, run

pytestmark = pytest.mark.skipif(not run.blender_path(CFG).exists(), reason="no Blender")

INSPECT = """
import bpy, json
bpy.context.view_layer.update()
print("INSPECT" + json.dumps({o.name: {
    "parent": o.parent.name if o.parent else None,
    "pivot": [round(v, 4) for v in o.matrix_world.translation],
    "materials": [m.name for m in o.data.materials],
    "smooth": any(p.use_smooth for p in o.data.polygons),
    "seams": any(e.use_seam for e in o.data.edges)} for o in bpy.data.objects}))
"""


def test_compile_writes_blend_and_glb(tmp_path):
    long_name = "a" * CFG["limits"]["name_max_len"]
    source = tmp_path / "p.yaml"
    ir.save(program(
        part(long_name, [prim(), xform(translate=(2, 0, 0))], mirror="x"),
        part("b", [prim(), xform(translate=(0, 0, 1))], parent=long_name)), source)
    blend, glb = tmp_path / "out.blend", tmp_path / "out.glb"
    run.compile_program(source, [blend, glb], CFG)
    assert glb.read_bytes()[:4] == b"glTF"
    result = subprocess.run(
        [str(run.blender_path(CFG)), "-b", str(blend), "--python-expr", INSPECT],
        capture_output=True, text=True, check=True)
    line = next(x for x in result.stdout.splitlines() if x.startswith("INSPECT"))
    objects = json.loads(line[len("INSPECT"):])
    assert set(objects) == {long_name, long_name + ".mirror_x", "b", "b.mirror_x"}
    assert objects["b.mirror_x"]["parent"] == long_name + ".mirror_x"
    assert objects["b"]["pivot"] == [2, 0, 1]
    assert objects["b.mirror_x"]["pivot"] == [-2, 0, 1]
    for o in objects.values():
        assert o["materials"] == ["pz_0_FFFFFF"]
        assert not o["smooth"] and o["seams"]


def test_compile_reports_geometry_errors(tmp_path):
    source = tmp_path / "bad.yaml"
    ir.save(program(part("a", [prim(), {"loopcut": {"axis": "z", "position": 0.5}},
                                   {"loopcut": {"axis": "z", "position": 0.5}}])), source)
    with pytest.raises(run.BlenderError, match="no_cut"):
        run.compile_program(source, [tmp_path / "x.glb"], CFG)


def test_parity_on_fifty_programs():
    report = parity.run_parity(50, CFG)
    assert report["mismatches"] == []
    assert report["compared"] == 50
    assert report["glb_checked"] >= 2
    assert report["reject_share"] <= CFG["parity"]["max_topology_reject_share"], report


def test_preview_png(tmp_path):
    png = tmp_path / "crate.png"
    run.compile_program(Path(__file__).parents[1] / "examples" / "crate.yaml", [png], CFG)
    data = png.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    assert len(data) > 5000  # not a blank frame
