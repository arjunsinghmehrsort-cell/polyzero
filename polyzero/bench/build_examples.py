"""M1.6 bench (D38 order of work, step 6): build every example BLIND from its renders.
Run: python -m polyzero.bench.build_examples [--seeds 0 1 2] [--names crate ...] [--save DIR]"""
import argparse
from pathlib import Path

from .. import ir
from ..config import load_config
from ..judge.blind import BlindTarget, renders
from ..judge.soft import Target, score
from ..kernel import build
from ..search.add import SealedJudge, build_from_target
from .colour_iou import colour_iou
from .refine_examples import ROOT, environment


def blind_build(truth, cfg, seed):
    """Blind build of a true program from its renders (D38; tier economy + hull D, D39).
    -> (program, report incl. d_ratio = builder D / true D, full-gate score vs the real Target)."""
    parts = build(truth, cfg)
    target = Target(parts, truth, cfg, economy="tier")
    blind = BlindTarget(target, truth.budget, renders(parts, truth, target, cfg, cfg["carve"]["res"]))
    prog, report = build_from_target(blind, SealedJudge(target, cfg), cfg, seed)
    report["d_ratio"] = round(report["d_blind"] / target.diagonal, 4)
    return prog, report, score(build(prog, cfg), prog, target, cfg, gates="full")


def run(name, seed, cfg, folder=None):
    truth = ir.load((folder or ROOT / "examples") / f"{name}.yaml")
    prog, report, s = blind_build(truth, cfg, seed)
    ok = not s["failures"] and s["iou_orbit"] >= cfg["m1"]["threshold"]  # the M1.6 gate is T (D38)
    return prog, s, ok, report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--names", nargs="+")
    ap.add_argument("--save")
    ap.add_argument("--set", choices=["examples", "m1v2"], default="examples",
                    help="m1v2: the report-only smoke set (D38(10)); see --tier1")
    ap.add_argument("--tier1", type=int, default=5, help="with --set m1v2: the first N tier-1 targets")
    ap.add_argument("--threads", type=int, help="torch.set_num_threads (CPU runs: also CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=n)")
    args = ap.parse_args()
    if args.threads:
        import torch
        torch.set_num_threads(args.threads)
    print(environment(), flush=True)
    cfg = load_config()
    folder = ROOT / "examples"
    names = args.names or sorted(p.stem for p in folder.glob("*.yaml"))
    if args.set == "m1v2":
        import yaml
        folder = ROOT / "targets" / "m1v2"
        tier = yaml.safe_load((folder / "difficulty.yaml").read_text(encoding="utf-8"))
        names = args.names or [n for n in sorted(tier) if tier[n] == 1][:args.tier1]
    passed = total = 0
    T = cfg["m1"]["threshold"]
    ious, rows = {}, []
    for name in names:
        for seed in args.seeds:
            prog, s, ok, rep = run(name, seed, cfg, folder)
            passed, total = passed + ok, total + 1
            ious.setdefault(name, []).append(s["iou_orbit"])
            tris = sum(len(p.mesh.faces) for p in build(prog, cfg))
            st = " ".join(f"{x['stage']}:{x['evals']}" for x in rep["stages"])
            clock = [x["stage"] + ("(clock)" if x.get("clock_out") else "") + ("(final-cap)" if x.get("final_out_of_time") else "")
                     + ("(E-cap)" if x.get("enum_out_of_time") else "") for x in rep["stages"]
                     if x.get("clock_out") or x.get("final_out_of_time") or x.get("enum_out_of_time")]
            st += ("  CLOCK " + ",".join(clock)) if clock else ""
            ref = next((x for x in rep["stages"] if x["stage"] == "refine"), {})
            if rep.get("start_kept"):
                st += f"  start kept {rep['start_kept']}"
            if rep.get("start_dropped"):
                st += f"  start dropped {rep['start_dropped']}"
            st += f"  refine passed {ref.get('passed')} repaired {ref.get('repaired')}"
            look = "  LOOK(< T+0.03)" if s["iou_orbit"] < T + 0.03 else ""
            truth = ir.load(folder / f"{name}.yaml")
            ci = colour_iou(build(truth, cfg), truth, build(prog, cfg), prog, cfg)  # M1.8 step 0, report only
            floor = cfg["build"]["floors"].get(name) if args.set == "examples" else None
            if floor is not None and s["iou_orbit"] < floor:
                look += f"  BELOW-FLOOR({floor})"
            print(f"{name:12s} s{seed} IoU {s['iou_orbit']:.3f} {'PASS' if ok else 'FAIL'}{look} parts {len(prog.parts):2d} faces {tris:4d} "
                  f"evals {rep['evals']:5d}/{rep['budget']} {rep['seconds']:6.1f}s  merges {rep['merges']} pruned {len(rep['pruned'])}+{len(rep.get('final_pruned', []))} "
                  f"added {len(rep['added'])}  D {rep['d_ratio']:.3f}  cIoU {ci['mean']:.3f} (worst {ci['worst']:.3f}) "
                  f"part ratio {len(prog.parts) / len(truth.parts):.2f}  [{st}]" + ("" if not s["failures"] else f"  gates {[f.code for f in s['failures']]}"),
                  flush=True)
            if args.save:
                Path(args.save).mkdir(parents=True, exist_ok=True)
                ir.save(prog, f"{args.save}/{name}_s{seed}.yaml")
    allv = [v for vs in ious.values() for v in vs]
    for name, vs in ious.items():
        print(f"  {name:12s} min {min(vs):.3f} mean {sum(vs) / len(vs):.3f}")
    print(f"quality (not gated): {sum(v >= T + cfg['m1']['threshold_margin'] for v in allv)}/{total} >= "
          f"{T + cfg['m1']['threshold_margin']:.2f}, {sum(v >= 0.95 for v in allv)}/{total} >= 0.95")
    print(f"GATE {passed}/{total} pass (IoU >= T = {T} and every full gate)")


if __name__ == "__main__":
    main()
