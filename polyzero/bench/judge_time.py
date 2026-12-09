"""M1.4 Judge timing (D28): score() with the fast gates on the 45 targets.

python -m polyzero.bench.judge_time
Three cases: warm (candidate already seen: gate cache hit), one part changed (the usual search step),
cold (every gate cache cleared: e.g. CMA-ES moving every part at once).
"""
import dataclasses
import time

import numpy as np
import torch

from ..config import load_config
from ..judge import checks
from ..judge.soft import Target, score
from ..kernel import Mesh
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


def main():
    cfg = load_config()
    rng = np.random.default_rng(0)
    rows = {"warm (best of 3)": [], "one part changed": [], "cold": []}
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
    out = {}
    for case, ms in rows.items():
        ms = np.array(ms)
        out[case] = (float(np.median(ms)), float(np.percentile(ms, 95)), float(ms.max()))
        print(f"{case:18s} median {out[case][0]:5.1f} ms  p95 {out[case][1]:5.1f} ms  max {out[case][2]:5.1f} ms")
    return out


if __name__ == "__main__":
    main()
