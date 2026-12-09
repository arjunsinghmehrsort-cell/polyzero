"""M1.4 Judge timing (D28): score() with the fast gates on the 45 targets.

python -m polyzero.bench.judge_time
Cases: warm (candidate already seen: gate cache hit), one part changed, cold (every gate cache
cleared), and the M1.5 search step: every pose translate moved by N(0, 0.02 D) and built with a
warm BuildCache ("all parts rigidly moved": score() only, p95 < 20 ms; "build, poses moved":
build() only, p95 < 5 ms). D = target bounding-box diagonal.
"""
import dataclasses
import time

import numpy as np
import torch

from ..config import load_config
from ..judge import checks
from ..judge.soft import Target, score
from ..kernel import Mesh
from ..kernel.build import BuildCache, build
from ..search import params as P
from .m1_targets import load_targets


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _time(fn):
    _sync()
    start = time.perf_counter()
    fn()
    _sync()
    return (time.perf_counter() - start) * 1000


def rigid_moves(program, parts, target, cfg, rng, count=5):
    """ms lists (score, build) for `count` candidates with every pose translate moved."""
    every = np.vstack([p.mesh.verts for p in parts])
    diagonal = float(np.linalg.norm(every.max(axis=0) - every.min(axis=0)))
    normal, params = P.extract(program, cfg, diagonal)
    cache = BuildCache(cfg)
    score(build(program, cfg, cache), program, target, cfg)  # the search starts warm
    sigma = 0.02 * diagonal / (cfg["refine"]["units"]["translate_rel"] * diagonal)  # in units
    scores, builds = [], []
    for _ in range(count):
        x = np.array([rng.normal(0, sigma) if p.role == "pose" and p.key == "translate" else 0.0
                      for p in params])
        moved = P.to_program(P.write_back(normal, params, x, cfg))
        out = []
        builds.append(_time(lambda: out.append(build(moved, cfg, cache))))
        scores.append(_time(lambda: score(out[0], moved, target, cfg)))
    return scores, builds


def main():
    cfg = load_config()
    rng = np.random.default_rng(0)
    rows = {"warm (best of 3)": [], "one part changed": [], "cold": [],
            "all parts rigidly moved": [], "build, poses moved": []}
    for name, program, parts, _ in load_targets(cfg):
        target = Target(parts, program, cfg)
        score(parts, program, target, cfg)
        rows["warm (best of 3)"].append(min(_time(lambda: score(parts, program, target, cfg)) for _ in range(3)))
        i = int(rng.integers(len(parts)))
        p = parts[i]
        changed = list(parts)
        changed[i] = dataclasses.replace(p, mesh=Mesh(p.mesh.verts + rng.normal(0, 1e-3, 3),
                                                      p.mesh.faces, p.mesh.seams))
        rows["one part changed"].append(_time(lambda: score(changed, program, target, cfg)))
        checks._PROFILES.clear()
        checks._TOUCHES.clear()
        rows["cold"].append(_time(lambda: score(parts, program, target, cfg)))
        moved_score, moved_build = rigid_moves(program, parts, target, cfg, rng)
        rows["all parts rigidly moved"] += moved_score
        rows["build, poses moved"] += moved_build
    out = {}
    for case, ms in rows.items():
        ms = np.array(ms)
        out[case] = (float(np.median(ms)), float(np.percentile(ms, 95)), float(ms.max()))
        print(f"{case:24s} median {out[case][0]:5.1f} ms  p95 {out[case][1]:5.1f} ms  max {out[case][2]:5.1f} ms")
    return out


if __name__ == "__main__":
    main()
