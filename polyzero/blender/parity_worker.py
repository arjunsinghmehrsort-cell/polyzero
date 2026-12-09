"""Runs INSIDE Blender: builds the given programs and reports what Blender really holds."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import bmesh  # noqa: E402
import bpy  # noqa: E402

from polyzero import ir  # noqa: E402
from polyzero.blender.compile import create_objects, export  # noqa: E402
from polyzero.kernel import KernelError, build  # noqa: E402


def shells(bm):
    """[(signed volume, centroid)] per edge-connected shell, from bmesh's own connectivity."""
    seen, out = set(), []
    for start in bm.faces:
        if start.index in seen:
            continue
        seen.add(start.index)
        stack, volume, points = [start], 0.0, set()
        while stack:
            face = stack.pop()
            vs = [v.co for v in face.verts]
            points.update(face.verts)
            for k in range(1, len(vs) - 1):
                volume += vs[0].dot(vs[k].cross(vs[k + 1])) / 6
            for edge in face.edges:
                for other in edge.link_faces:
                    if other.index not in seen:
                        seen.add(other.index)
                        stack.append(other)
        centre = [sum(v.co[a] for v in points) / len(points) for a in range(3)]
        out.append((volume, centre))
    return out


def read_back(obj):
    """Raw mesh data, then Blender's own opinion of it (bmesh)."""
    data = obj.data
    out = {
        "name": obj.name,
        "parent": obj.parent.name if obj.parent else None,
        "matrix": [list(row) for row in obj.matrix_world],
        "verts": [list(v.co) for v in data.vertices],
        "faces": [list(p.vertices) for p in data.polygons],
        "seams": sorted(sorted(e.vertices) for e in data.edges if e.use_seam),
    }
    bm = bmesh.new()
    bm.from_mesh(data)
    bm.normal_update()
    out["bad_edges"] = any(not (e.is_manifold and e.is_contiguous) for e in bm.edges)
    out["bad_verts"] = any(not v.is_manifold for v in bm.verts)
    out["areas"] = [f.calc_area() for f in bm.faces]
    out["shells"] = shells(bm)
    before = [f.normal.copy() for f in bm.faces]
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    bm.normal_update()
    out["flipped"] = sum(f.normal.dot(n) < 0 for f, n in zip(bm.faces, before))
    bm.free()
    return out


def clear():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def glb_triangles(path):
    export(path)
    clear()
    bpy.ops.import_scene.gltf(filepath=path)
    total = 0
    for obj in bpy.data.objects:
        if obj.type == "MESH":
            obj.data.calc_loop_triangles()
            total += len(obj.data.loop_triangles)
    return total


def main(job_path, out_path):
    job = json.loads(Path(job_path).read_text(encoding="utf-8"))
    cfg = job["config"]
    results = []
    for entry in job["programs"]:
        program = ir.from_dict(entry["program"])
        try:
            parts = build(program, cfg)
        except KernelError as e:
            results.append({"error": e.code})
            continue
        clear()
        objects = create_objects(parts, program.palette)
        result = {"parts": [read_back(o) for o in objects]}
        if entry["accepted"]:  # validate() may change the mesh, so it comes last
            result["validate_changed"] = any([o.data.validate() for o in objects])
        if entry["glb"]:
            result["glb_triangles"] = glb_triangles(str(Path(out_path).with_suffix(".glb")))
        results.append(result)
    Path(out_path).write_text(json.dumps(results), encoding="utf-8")


if __name__ == "__main__":
    main(*sys.argv[sys.argv.index("--") + 1:])
