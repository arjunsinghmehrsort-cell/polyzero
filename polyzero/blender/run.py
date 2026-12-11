"""Host side: validate a program, hand Blender a JSON job, collect the files."""
import json
import os
import subprocess
import tempfile
from pathlib import Path

from .. import ir
from ..config import load_config

ROOT = Path(__file__).resolve().parents[2]
COMPILE = Path(__file__).with_name("compile.py")


class BlenderError(RuntimeError):
    pass


def blender_path(cfg) -> Path:
    path = Path(os.environ.get("POLYZERO_BLENDER") or ROOT / cfg["blender"]["path"])
    if os.name == "nt" and not path.exists():  # Windows: tools/blender/blender -> blender.exe
        exe = path.with_name(path.name + ".exe")
        if exe.exists():
            return exe
    return path


def run_blender(script, args, cfg) -> str:
    command = [str(blender_path(cfg)), "-b", "--factory-startup", "--python-exit-code", "1",
               "--python", str(script), "--", *map(str, args)]
    result = subprocess.run(command, capture_output=True, text=True,
                            timeout=cfg["blender"]["timeout_s"])
    if result.returncode:
        raise BlenderError(f"Blender exited with {result.returncode}\n"
                           f"{result.stderr[-3000:]}\n{result.stdout[-2000:]}")
    return result.stdout


def compile_program(source, outputs, cfg=None) -> None:
    """Build source (.yaml/.json) into the given .blend and/or .glb files."""
    cfg = load_config() if cfg is None else cfg
    outputs = [Path(o).resolve() for o in outputs]
    job = {"program": ir.canonical(ir.load(source), cfg), "config": cfg}
    with tempfile.TemporaryDirectory() as folder:
        job_path = Path(folder) / "job.json"
        job_path.write_text(json.dumps(job), encoding="utf-8")
        run_blender(COMPILE, [job_path, *outputs], cfg)
    missing = [str(o) for o in outputs if not o.exists()]
    if missing:
        raise BlenderError(f"Blender did not write {', '.join(missing)}")


SILHOUETTES = Path(__file__).with_name("silhouette_worker.py")


def blender_silhouettes(programs, views, res, cfg=None):
    """Blender Workbench silhouettes: bool array (programs, views, res, res).

    programs are IR dicts; views come from polyzero.render.camera_rig.
    """
    import numpy as np

    cfg = load_config() if cfg is None else cfg
    plain = [{k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in view.items()}
             for view in views]
    job = {"programs": programs, "views": plain, "res": res, "config": cfg}
    with tempfile.TemporaryDirectory() as folder:
        job_path, out_path = Path(folder) / "job.json", Path(folder) / "out.npy"
        job_path.write_text(json.dumps(job), encoding="utf-8")
        run_blender(SILHOUETTES, [job_path, out_path], cfg)
        return np.load(out_path)
