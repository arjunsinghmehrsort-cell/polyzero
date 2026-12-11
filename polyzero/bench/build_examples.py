"""M1.6 bench (D38 order of work, step 6): build every example BLIND from its renders.
Run: python -m polyzero.bench.build_examples [--seeds 0 1 2] [--names crate ...] [--save DIR]"""
import argparse

from .. import ir
from ..config import load_config
from ..judge.blind import BlindTarget, renders
from ..judge.soft import Target, score
from ..kernel import build
from ..search.add import SealedJudge, build_from_target
from .refine_examples import PASS_IOU, ROOT


def run(name, seed, cfg):
    truth = ir.load(ROOT / "examples" / f"{name}.yaml")
    parts = build(truth, cfg)
    target = Target(parts, truth, cfg)
    blind = BlindTarget(target, truth.budget, renders(parts, truth, target, cfg, cfg["carve"]["res"]))
    judge = SealedJudge(target, cfg)
    prog, report = build_from_target(blind, judge, cfg, seed)
    s = score(build(prog, cfg), prog, target, cfg, gates="full")
    ok = not s["failures"] and s["iou_orbit"] >= PASS_IOU
    return prog, s, ok, report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--names", nargs="+")
    ap.add_argument("--save")
    args = ap.parse_args()
    cfg = load_config()
    names = args.names or sorted(p.stem for p in (ROOT / "examples").glob("*.yaml"))
    passed = total = 0
    for name in names:
        for seed in args.seeds:
            prog, s, ok, rep = run(name, seed, cfg)
            passed, total = passed + ok, total + 1
            st = " ".join(f"{x['stage']}:{x['evals']}" for x in rep["stages"])
            print(f"{name:12s} s{seed} IoU {s['iou_orbit']:.3f} {'PASS' if ok else 'FAIL'} parts {len(prog.parts):2d} "
                  f"evals {rep['evals']:5d}/{rep['budget']} {rep['seconds']:6.1f}s  merges {rep['merges']} pruned {len(rep['pruned'])} "
                  f"added {len(rep['added'])}  [{st}]" + ("" if not s["failures"] else f"  gates {[f.code for f in s['failures']]}"),
                  flush=True)
            if args.save:
                ir.save(prog, f"{args.save}/{name}_s{seed}.yaml")
    print(f"{passed}/{total} pass (IoU >= {PASS_IOU} and every full gate)")


if __name__ == "__main__":
    main()
