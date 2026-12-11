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
from ..search.compact import compact
from ..search.decompose import decompose, part_ops, pieces
from .refine_examples import ROOT

GO = 0.75


def spike(name, cfg, merge=False):
    program = ir.load(ROOT / "examples" / f"{name}.yaml")
    target = Target(build(program, cfg), program, cfg)
    blind = BlindTarget(target, program.budget, renders(build(program, cfg), program, target, cfg, cfg["carve"]["res"]))
    began = time.time()
    grid = C.Grid(blind.centre, blind.half, cfg["carve"]["grid"])
    hull = C.target_hull(blind, grid, cfg)
    if merge:  # D38 step-5 compaction pass, every merge applied (the builder keeps only non-worse ones)
        fits = [f for _, f in pieces(hull, grid, cfg, cfg["budget_tiers"][blind.budget]["max_parts"])]
        merges = compact(fits, grid, blind, cfg)
        used = {i for m in merges for i in m["members"]}
        parts = [m["part"] for m in merges] + [{"color": 0, "ops": part_ops(f, blind, cfg)}
                                               for i, f in enumerate(fits) if i not in used]
        parts = [dict(p, name=f"p{i}") for i, p in enumerate(parts)]
    else:
        parts = decompose(hull, grid, blind, cfg)
    guess = ir.from_dict({"object": name, "polyir_version": 1, "palette": ["#FFFFFF"],
                          "budget": program.budget, "parts": parts})
    seconds = time.time() - began
    s = score(build(guess, cfg), guess, target, cfg, gates="none")
    return guess, s["iou_orbit"], seconds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--save")
    ap.add_argument("--compact", action="store_true", help="apply the compaction pass (arrays, mirrors)")
    args = ap.parse_args()
    cfg = load_config()
    names = sorted(p.stem for p in (ROOT / "examples").glob("*.yaml"))
    worst = 1.0
    for name in names:
        guess, iou, seconds = spike(name, cfg, args.compact)
        worst = min(worst, iou)
        print(f"{name:12s} parts {len(guess.parts):3d}  IoU {iou:.3f}  {seconds:5.1f}s  "
              + " ".join(sorted(f"{p.mirror}" for p in guess.parts if p.mirror != "none")
                         + [f"{op.params['mode']}x{op.params['count']}" for p in guess.parts for op in p.ops if op.kind == "array"]))
        if args.save:
            ir.save(guess, f"{args.save}/{name}.yaml")
    print(f"worst IoU {worst:.3f} -> {'GO' if worst >= GO else 'NO-GO (fix proposals first)'}")


if __name__ == "__main__":
    main()
