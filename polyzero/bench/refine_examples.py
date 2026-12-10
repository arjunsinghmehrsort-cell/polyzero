"""M1.5 pass test: refine the 7 examples from randomised starts.

python -m polyzero.bench.refine_examples [example ...] [--seeds 0 1 2]
Noise only on the free params: N(0, sigma units) clipped to +-clip, resampled (at most `tries`
times) until it builds and the start IoU is inside test_noise.start_iou. sigma starts at
test_noise.sigma and is scaled by `shrink` after a draw below the window (thin props such as the
sword fall to IoU 0.13-0.36 at 1 unit) and by `grow` after one above it. The start must also pass
every hard gate except contact (floating / grounding), so refinement never starts from a
structurally broken program (D31); broken contact is kept because M1.6 will produce it. Pass: every run
reaches IoU >= 0.95 (gate metric on a plain build()) and passes the full gates.
"""
import argparse
import time
from pathlib import Path

import numpy as np

from .. import ir
from ..config import load_config
from ..ir.schema import IRError
from ..judge.checks import check
from ..judge.soft import Target, score
from ..kernel import KernelError, build
from ..search import params as P
from ..search.refine import SOFT, refine

ROOT = Path(__file__).resolve().parents[2]
PASS_IOU = 0.95


def noisy_start(program, target, cfg, rng):
    """-> (start program, its IoU, sigma used). RuntimeError if no draw lands in the window."""
    tn = cfg["refine"]["test_noise"]
    normal, params = P.extract(program, cfg, target.diagonal)
    low, high = tn["start_iou"]
    sigma = tn["sigma"]
    for _ in range(tn["tries"]):
        x = np.clip(rng.normal(0, sigma, len(params)), -tn["clip"], tn["clip"])
        start = P.to_program(P.write_back(normal, params, x, cfg))
        try:
            parts = build(start, cfg)
        except (KernelError, IRError):
            continue
        iou = score(parts, start, target, cfg, gates="none")["iou_orbit"]
        if not low <= iou <= high:
            sigma *= tn["shrink"] if iou < low else tn["grow"]
            continue
        if not {f.code for f in check(parts, start, cfg)} - SOFT:
            return start, iou, sigma
    raise RuntimeError(f"{program.object}: no noisy start in {tn['start_iou']} after {tn['tries']} tries")


def run(name, seed, cfg):
    program = ir.load(ROOT / "examples" / f"{name}.yaml")
    target = Target(build(program, cfg), program, cfg)
    start, start_iou, sigma = noisy_start(program, target, cfg, np.random.default_rng(seed))
    result = refine(start, target, cfg, seed=seed)
    ok = result.passed and result.iou >= PASS_IOU
    return result, start_iou, sigma, ok


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*")
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    args = ap.parse_args(argv)
    cfg = load_config()
    names = args.names or sorted(p.stem for p in (ROOT / "examples").glob("*.yaml"))
    rows, began = [], time.perf_counter()
    for name in names:
        for seed in args.seeds:
            result, start_iou, sigma, ok = run(name, seed, cfg)
            rows.append(ok)
            stages = " ".join(f"{s[0].split()[0]}:{s[1]}/{s[2]:.3f}/{s[3]:.0f}s"
                              + (f"/{1000 * s[3] / s[1]:.0f}ms" if s[1] else "") for s in result.stages)
            print(f"{name:12s} seed {seed}  noise {sigma:.2f}  start {start_iou:.3f} -> {result.iou:.3f}  "
                  f"gates {'ok' if result.passed else 'FAIL'}{' FLAGGED' if result.flagged else ''}  "
                  f"feasible {result.feasible:.0%} repaired {result.repaired} repairs {result.repairs} rollbacks {result.rollbacks}  "
                  f"{result.evals} evals {result.seconds:5.1f} s (final {result.final_seconds:.0f} s)  "
                  f"[{stages}]  {'PASS' if ok else 'MISS'}", flush=True)
    print(f"{sum(rows)}/{len(rows)} reach IoU >= {PASS_IOU} with full gates "
          f"({time.perf_counter() - began:.0f} s)")
    return rows


if __name__ == "__main__":
    main()
