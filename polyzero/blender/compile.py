"""Runs INSIDE Blender: turns a PolyIR job into objects (D20: same kernel as the host).

blender -b --python polyzero/blender/compile.py -- job.json out.glb [out.blend]
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import bpy  # noqa: E402
import numpy as np  # noqa: E402
from mathutils import Matrix  # noqa: E402

from polyzero import ir  # noqa: E402
from polyzero.kernel import build  # noqa: E402
from polyzero.kernel.mesh import edge  # noqa: E402


def _linear(c):
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def material(index, colour):
    name = f"pz_{index}_{colour[1:]}"
    mat = bpy.data.materials.get(name)
    if mat is None:
        mat = bpy.data.materials.new(name)
        rgba = (*[_linear(int(colour[i:i + 2], 16) / 255) for i in (1, 3, 5)], 1.0)
        mat.diffuse_color = rgba
        mat.use_nodes = True
        bsdf = mat.node_tree.nodes["Principled BSDF"]
        bsdf.inputs["Base Color"].default_value = rgba
        bsdf.inputs["Roughness"].default_value = 0.8
    return mat


def create_objects(parts, palette):
    """One object per PartMesh, origin at its pivot. Parents come first in parts."""
    objects = []
    by_name = {}
    for part in parts:
        inverse = np.linalg.inv(part.frame)
        local = part.mesh.verts @ inverse[:3, :3].T + inverse[:3, 3]
        data = bpy.data.meshes.new(part.name)
        data.from_pydata(local.tolist(), [], [list(f) for f in part.mesh.faces])
        data.update()
        for polygon in data.polygons:
            polygon.use_smooth = False
        for e in data.edges:
            e.use_seam = edge(*e.vertices) in part.mesh.seams
        data.materials.append(material(part.color, palette[part.color]))
        obj = bpy.data.objects.new(part.name, data)
        bpy.context.scene.collection.objects.link(obj)
        if part.parent:
            obj.parent = by_name[part.parent]
        obj.matrix_world = Matrix(part.frame.tolist())
        bpy.context.view_layer.update()  # children need the parent's matrix
        by_name[part.name] = obj
        objects.append(obj)
    return objects


def preview(path, size, view):
    """Flat-colour 3/4 view of everything in the scene."""
    from mathutils import Vector

    scene = bpy.context.scene
    corners = [obj.matrix_world @ Vector(c) for obj in bpy.data.objects for c in obj.bound_box]
    low = Vector([min(c[i] for c in corners) for i in range(3)])
    high = Vector([max(c[i] for c in corners) for i in range(3)])
    centre, radius = (low + high) / 2, (high - low).length / 2
    camera = bpy.data.objects.new("preview_camera", bpy.data.cameras.new("preview_camera"))
    scene.collection.objects.link(camera)
    camera.data.lens = 50
    fov = 2 * np.arctan(camera.data.sensor_width / (2 * camera.data.lens))
    direction = Vector(view).normalized()
    camera.location = centre + direction * radius / np.sin(fov / 2) * 1.15
    camera.rotation_euler = (centre - camera.location).to_track_quat("-Z", "Y").to_euler()
    scene.camera = camera
    scene.world = bpy.data.worlds.new("preview_world")
    scene.world.color = (0.75, 0.78, 0.82)
    scene.render.engine = "BLENDER_WORKBENCH"
    shading = scene.display.shading
    shading.light, shading.color_type, shading.show_cavity = "STUDIO", "MATERIAL", True
    scene.render.resolution_x = scene.render.resolution_y = size
    scene.render.filepath = path
    bpy.ops.render.render(write_still=True)


def export(path):
    if path.lower().endswith(".png"):
        preview(path, 512, (-0.7, -1.0, 0.55))
    elif path.lower().endswith(".glb"):
        bpy.ops.export_scene.gltf(filepath=path, export_format="GLB")
    else:
        bpy.ops.wm.save_as_mainfile(filepath=path)


def main(argv):
    job_path, outputs = argv[0], argv[1:]
    if not job_path.endswith(".json"):
        raise SystemExit("compile.py takes a JSON job; use: python -m polyzero.blender")
    job = json.loads(Path(job_path).read_text(encoding="utf-8"))
    program = ir.from_dict(job["program"])
    parts = build(program, job["config"])
    bpy.ops.wm.read_factory_settings(use_empty=True)
    create_objects(parts, program.palette)
    for path in outputs:
        export(path)


if __name__ == "__main__":
    main(sys.argv[sys.argv.index("--") + 1:])
