"""M1.6 go/no-go spike (D38 order of work, step 3): carve the target from its renders, decompose
the occupancy into prims, build a program with NO search, report the Judge IoU per example.
Run: python -m polyzero.bench.spike_decompose [--save DIR]"""
import argparse
import time

from .. import ir
from ..config import load_config
from ..judge.blind import BlindTarget, renders
from ..judge.soft import Target, score
from ..kernel import build
from ..search import carve as C
from ..search.decompose import decompose
from .refine_examples import ROOT

GO = 0.75


def spike(name, cfg):
    program = ir.load(ROOT / "examples" / f"{name}.yaml")
    target = Target(build(program, cfg), program, cfg)
    blind = BlindTarget(target, program.budget, renders(build(program, cfg), program, target, cfg, cfg["carve"]["res"]))
    began = time.time()
    grid = C.Grid(blind.centre, blind.half, cfg["carve"]["grid"])
    hull = C.target_hull(blind, grid, cfg)
    parts = decompose(hull, grid, blind, cfg)
    guess = ir.from_dict({"object": name, "polyir_version": 1, "palette": ["#FFFFFF"],
                          "budget": program.budget, "parts": parts})
    seconds = time.time() - began
    s = score(build(guess, cfg), guess, target, cfg, gates="none")
    return guess, s["iou_orbit"], seconds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--save")
    args = ap.parse_args()
    cfg = load_config()
    names = sorted(p.stem for p in (ROOT / "examples").glob("*.yaml"))
    worst = 1.0
    for name in names:
        guess, iou, seconds = spike(name, cfg)
        worst = min(worst, iou)
        print(f"{name:12s} parts {len(guess.parts):3d}  IoU {iou:.3f}  {seconds:5.1f}s  "
              + " ".join(sorted({str(p.ops[0]) [:12] for p in guess.parts})[:0]))
        if args.save:
            ir.save(guess, f"{args.save}/{name}.yaml")
    print(f"worst IoU {worst:.3f} -> {'GO' if worst >= GO else 'NO-GO (fix proposals first)'}")


if __name__ == "__main__":
    main()
