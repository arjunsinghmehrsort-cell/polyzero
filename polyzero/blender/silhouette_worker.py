"""Runs INSIDE Blender: Workbench silhouettes of a built program from the given camera rig."""
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import bpy  # noqa: E402
import mathutils  # noqa: E402
import numpy as np  # noqa: E402

from polyzero import ir  # noqa: E402
from polyzero.blender.compile import create_objects  # noqa: E402
from polyzero.kernel import build  # noqa: E402


def silhouette(view, res, folder):
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.render.resolution_x = scene.render.resolution_y = res
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = True
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.display.render_aa = "OFF"  # hard edges, like our rasteriser
    scene.display.shading.light = "FLAT"
    scene.display.shading.color_type = "SINGLE"
    camera = bpy.data.objects.get("pz_camera")
    if camera is None:
        camera = bpy.data.objects.new("pz_camera", bpy.data.cameras.new("pz_camera"))
        scene.collection.objects.link(camera)
    camera.data.type = "ORTHO"
    camera.data.ortho_scale = 2 * view["half"]
    camera.data.clip_start, camera.data.clip_end = 0.01, 1000.0
    right, up, back = (mathutils.Vector(view[k]) for k in ("right", "up", "back"))
    centre = mathutils.Vector(view["centre"])
    matrix = mathutils.Matrix([[right[i], up[i], back[i], (centre + back * 20.0)[i]]
                               for i in range(3)] + [[0, 0, 0, 1]])
    camera.matrix_world = matrix
    scene.camera = camera
    path = str(Path(folder) / "s.png")
    scene.render.filepath = path
    bpy.ops.render.render(write_still=True)
    image = bpy.data.images.load(path)
    pixels = np.array(image.pixels[:], dtype=np.float32).reshape(res, res, 4)
    bpy.data.images.remove(image)
    return pixels[::-1, :, 3] > 0.5  # Blender rows run bottom-up


def main(job_path, out_path):
    job = json.loads(Path(job_path).read_text(encoding="utf-8"))
    cfg, res = job["config"], job["res"]
    out = []
    with tempfile.TemporaryDirectory() as folder:
        for entry in job["programs"]:
            program = ir.from_dict(entry)
            bpy.ops.wm.read_factory_settings(use_empty=True)
            create_objects(build(program, cfg), program.palette)
            out.append(np.stack([silhouette(v, res, folder) for v in job["views"]]))
    np.save(out_path, np.stack(out))


if __name__ == "__main__":
    main(*sys.argv[sys.argv.index("--") + 1:])
