"""Blind build with the time backstop off (budget-limited = the gate machine's result). Usage: noclock.py SET NAME SEED OUT"""
import os, sys, json
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import torch; torch.set_num_threads(4)
from polyzero import ir
from polyzero.config import load_config
from polyzero.bench.build_examples import blind_build
from polyzero.bench.refine_examples import ROOT
from polyzero.render import triangle_soup
from polyzero.kernel import build
setname, name, seed, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
cfg = load_config()
cfg["build"]["s_per_eval_cpu4"] = 1000.0
cfg["refine"]["final_max_seconds"] = {k: 1.0e6 for k in cfg["refine"]["final_max_seconds"]}
folder = ROOT / ("targets/m1v2" if setname == "m1v2" else "examples")
truth = ir.load(folder / f"{name}.yaml")
prog, report, s = blind_build(truth, cfg, seed)
clock = [x["stage"] for x in report.get("stages", []) if x.get("clock_out") or x.get("final_out_of_time") or x.get("enum_out_of_time")]
row = {"name": name, "seed": seed, "final_pruned": report.get("final_pruned"), "pruned": report.get("pruned"), "iou": round(s["iou_orbit"], 4), "pass": s["iou_orbit"] >= cfg["m1"]["threshold"] and not s["failures"],
       "failures": [f.code for f in s["failures"]], "parts": len(prog.parts), "evals": report["evals"], "budget": report["budget"],
       "clock": clock, "seconds": round(report["seconds"], 1)}
row["part_ratio"] = round(len(prog.parts) / len(truth.parts), 3)
if setname == "m1v2":
    from polyzero.bench.m1_targets import gallery, identify
    ok, _, runner, margin = identify(triangle_soup(build(prog, cfg)), gallery(cfg, folder), name, cfg)
    row.update(identified=bool(ok), runner_up=runner, margin=round(margin, 4))
floors = cfg["build"].get("floors", {})
if name in floors:
    row["floor"] = floors[name]; row["below_floor"] = s["iou_orbit"] < floors[name]
with open(out, "a") as f:
    f.write(json.dumps(row) + "\n")
print(json.dumps(row), flush=True)
