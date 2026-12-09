"""Parity gate: Blender must hold exactly what the kernel produced (D20).

python -m polyzero.blender.parity --count 1000
"""
import argparse
import json
import random
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

from .. import ir
from ..config import load_config
from ..ir.random_program import random_program
from ..judge.checks import topology
from ..kernel import KernelError, build
from .run import run_blender

WORKER = Path(__file__).with_name("parity_worker.py")


def _generate(count, cfg):
    """Programs until `count` of them build with sound topology."""
    rng = random.Random(cfg["parity"]["seed"])
    entries, accepted = [], 0
    while accepted < count:
        program = random_program(rng, cfg)
        entry = {"program": ir.canonical(program, cfg), "accepted": False, "glb": False}
        try:
            entry["parts"] = build(ir.from_dict(entry["program"]), cfg)
        except KernelError as e:
            entry["error"] = e.code
        else:
            entry["topology"] = [topology(p.mesh, cfg["weld_distance_m"]) for p in entry["parts"]]
            if not any(entry["topology"]):
                entry["accepted"] = True
                entry["glb"] = accepted % cfg["parity"]["glb_every"] == 0
                accepted += 1
        entries.append(entry)
    return entries


def _shells(mesh):
    """[(signed volume, centroid)] per edge-connected shell of the kernel mesh."""
    parent = list(range(len(mesh.faces)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for fs in mesh.edge_faces().values():
        for j in fs[1:]:
            parent[find(j)] = find(fs[0])
    groups = {}
    for i in range(len(mesh.faces)):
        groups.setdefault(find(i), []).append(i)
    out = []
    for ids in groups.values():
        volume = sum(float(np.dot(mesh.verts[f[0]], np.cross(mesh.verts[f[k]], mesh.verts[f[k + 1]])))
                     for f in (mesh.faces[i] for i in ids) for k in range(1, len(f) - 1)) / 6
        used = sorted({v for i in ids for v in mesh.faces[i]})
        out.append((volume, mesh.verts[used].mean(axis=0)))
    return out


def shells_match(ours, theirs, tol):
    """Pair shells by volume and centroid, not by index; every shell needs a partner."""
    theirs = [(v, np.array(c)) for v, c in theirs]
    if len(ours) != len(theirs):
        return False
    for volume, centre in ours:
        for k, (v, c) in enumerate(theirs):
            if abs(volume - v) <= tol * max(1.0, abs(volume)) and np.abs(centre - c).max() <= tol:
                del theirs[k]
                break
        else:
            return False
    return True


def _compare_part(part, codes, got, accepted, tol):
    """Return the names of the properties that differ."""
    mesh = part.mesh
    bad = []
    if (got["name"], got["parent"]) != (part.name, part.parent):
        bad.append("name_or_parent")
    if got["faces"] != [list(f) for f in mesh.faces]:
        return bad + ["faces"]
    if got["seams"] != sorted(list(e) for e in mesh.seams):
        bad.append("seams")
    matrix = np.array(got["matrix"], dtype=np.float64)
    world = np.array(got["verts"], dtype=np.float64) @ matrix[:3, :3].T + matrix[:3, 3]
    if world.shape != mesh.verts.shape or np.abs(world - mesh.verts).max() > tol:
        bad.append("positions")
    if accepted:
        areas = np.array([mesh.area(f) for f in mesh.faces])
        if np.abs(areas - got["areas"]).max() > tol * max(1.0, areas.max()):
            bad.append("areas")
        theirs = [(v, matrix[:3, :3] @ np.array(c) + matrix[:3, 3]) for v, c in got["shells"]]
        if not shells_match(_shells(mesh), theirs, tol):
            bad.append("volume")
        if got["bad_edges"] or got["bad_verts"]:
            bad.append("bmesh_non_manifold")
        if got["flipped"]:
            bad.append("bmesh_flipped_normals")
    else:  # Blender must agree that a rejected mesh is broken
        if "non_manifold_edge" in codes and not got["bad_edges"]:
            bad.append("oracle_edges")
        if "non_manifold_vertex" in codes and not (got["bad_verts"] or got["bad_edges"]):
            bad.append("oracle_verts")
    return bad


def _compare(entry, result, cfg):
    if "error" in entry or "error" in result:
        same = entry.get("error") == result.get("error")
        return [] if same else [f"error {entry.get('error')} != {result.get('error')}"]
    parts, got = entry["parts"], result["parts"]
    if len(parts) != len(got):
        return ["part_count"]
    bad = []
    for part, codes, item in zip(parts, entry["topology"], got):
        bad += [f"{part.name}: {x}" for x in
                _compare_part(part, codes, item, entry["accepted"], cfg["parity_tolerance"])]
    if result.get("validate_changed"):
        bad.append("mesh.validate() changed the mesh")
    if entry["glb"]:
        expected = sum(len(f) - 2 for p in parts for f in p.mesh.faces)
        if result.get("glb_triangles") != expected:
            bad.append(f"glb triangles {result.get('glb_triangles')} != {expected}")
    return bad


def run_parity(count, cfg=None) -> dict:
    cfg = load_config() if cfg is None else cfg
    entries = _generate(count, cfg)
    job = {"config": cfg, "programs": [{k: e[k] for k in ("program", "accepted", "glb")}
                                       for e in entries]}
    with tempfile.TemporaryDirectory() as folder:
        job_path, out_path = Path(folder) / "job.json", Path(folder) / "out.json"
        job_path.write_text(json.dumps(job), encoding="utf-8")
        run_blender(WORKER, [job_path, out_path], cfg)
        results = json.loads(out_path.read_text(encoding="utf-8"))

    mismatches = []
    if len(results) != len(entries):
        mismatches.append((None, [f"{len(results)} results for {len(entries)} programs"]))
    for i, (entry, result) in enumerate(zip(entries, results)):
        bad = _compare(entry, result, cfg)
        if bad:
            mismatches.append((i, bad))
    built = [e for e in entries if "error" not in e]
    rejected = [e for e in built if not e["accepted"]]
    return {
        "generated": len(entries),
        "built": len(built),
        "compared": sum(e["accepted"] for e in entries),
        "glb_checked": sum(e["glb"] for e in entries),
        "kernel_errors": dict(Counter(e["error"] for e in entries if "error" in e)),
        "topology_rejects": dict(Counter(c for e in rejected
                                         for c in {c for codes in e["topology"] for c in codes})),
        "reject_share": len(rejected) / max(1, len(built)),
        "mismatches": mismatches,
    }


def main() -> int:
    parser = argparse.ArgumentParser(prog="python -m polyzero.blender.parity")
    parser.add_argument("--count", type=int, default=1000)
    args = parser.parse_args()
    cfg = load_config()
    report = run_parity(args.count, cfg)
    errors = report["generated"] - report["built"]
    for key, value in report.items():
        if key != "mismatches":
            print(f"{key}: {value}")
    print(f"kernel_error_rate: {errors / report['generated']:.1%}")
    print(f"mismatching programs: {len(report['mismatches'])}")
    for i, bad in report["mismatches"][:15]:
        print(f"  #{i}: {bad[:4]}")
    ok = (not report["mismatches"] and report["compared"] == args.count
          and report["reject_share"] <= cfg["parity"]["max_topology_reject_share"])
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
