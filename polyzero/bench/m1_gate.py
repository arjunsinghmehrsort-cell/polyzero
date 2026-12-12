"""M1.7 — the D11 kill gate (advisor plan 11 Dec, D39). Blind build of every target from its
renders, one seed, then: reach T (absolute-size mean orbit IoU, D28), identification (size-normalised
nearest target, strict), every full gate + Blender export, wall time per prop.

  python -m polyzero.bench.m1_gate --out out/m1_gate/gpu_s0 --export
  python -m polyzero.bench.m1_gate --set examples --names crate sword --allow-dirty   (dry run)
  python -m polyzero.bench.m1_gate --set h1 --out out/h1/<run>   (D40: held-out H1; identification
      gallery = the 45 + H1 union, H1-only reported as a second line; no smoke-seen props)

Kill rule on tiers m1.gate_tiers (32 props): reach >= need(reach_fraction), identified >=
need(identify_fraction), no gate/export failure -> else KILL (D11). Wall > gate_max_seconds -> FAIL-time.
Tier 3 is reported only. Results append to results.jsonl after each prop (--resume continues).
"""
import argparse
import hashlib
import json
import math
import platform
import subprocess
import time
from pathlib import Path

import yaml

from .. import ir
from ..config import load_config
from ..judge.soft import score
from ..kernel import build
from ..render import triangle_soup
from . import contact_sheet as CS
from .build_examples import blind_build
from .colour_iou import colour_iou
from .m1_targets import gallery, identify
from .refine_examples import ROOT, environment

CONFIG = ROOT / "polyzero" / "configs" / "default.yaml"


def need(fraction, n):
    """Smallest count reaching the fraction (rounded first: 0.8 * 30 is 24.000000000000004)."""
    return math.ceil(round(fraction * n, 9))


def verdict(rows, cfg, exported=True):
    """rows: dicts with tier, reach, identified, failures, export_ok, seconds. -> dict."""
    m = cfg["m1"]
    gate = [r for r in rows if r["tier"] in m["gate_tiers"]]
    n = len(gate)
    reach = sum(r["reach"] for r in gate)
    ident = sum(r["identified"] for r in gate)
    broken = [r["name"] for r in gate if r["failures"] or (exported and r.get("export_ok") is False)]
    slow = [r["name"] for r in gate if r["seconds"] > m["gate_max_seconds"]]
    out = {"n": n, "reach": reach, "reach_need": need(m["reach_fraction"], n), "identified": ident,
           "identified_need": need(m["identify_fraction"], n), "broken": broken, "slow": slow}
    if reach < out["reach_need"] or ident < out["identified_need"] or broken:
        out["verdict"] = "KILL"
    elif slow:
        out["verdict"] = "FAIL-time"
    elif not exported:
        out["verdict"] = "INCOMPLETE (no export)"
    else:
        out["verdict"] = "PASS"
    return out


def _git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def manifest_ok(folder):
    path = folder / "MANIFEST.sha256"
    if not path.exists():
        return None
    listed = dict(line.split()[::-1] for line in path.read_text().splitlines())
    return all(hashlib.sha256((folder / n).read_bytes()).hexdigest() == h for n, h in listed.items())


def _flat(d, prefix=""):
    out = {}
    for k, v in (d or {}).items():
        if isinstance(v, dict):
            out.update(_flat(v, f"{prefix}{k}."))
        else:
            out[f"{prefix}{k}"] = v
    return out


def config_changes(tag):
    """Dotted config keys whose value differs from the config at `tag` (D40: the H1 baseline may differ
    from the gate code only in features.* and build.s_per_eval_cpu4)."""
    old = _git("show", f"{tag}:polyzero/configs/default.yaml")
    if not old:
        return None
    a, b = _flat(yaml.safe_load(old)), _flat(yaml.safe_load(CONFIG.read_text(encoding="utf-8")))
    return sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))


def machine():
    """D37: results must state the hardware."""
    cpu = platform.processor()
    try:
        cpu = next(line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                   if line.startswith("model name"))
    except (OSError, StopIteration):
        pass
    gpu = None
    try:
        import torch
        if torch.cuda.is_available():
            gpu = torch.cuda.get_device_name(0)
    except ImportError:
        pass
    return {"env": environment(), "cpu": cpu, "gpu": gpu, "commit": _git("rev-parse", "HEAD"),
            "dirty": bool(_git("status", "--porcelain", "--untracked-files=no")),
            "config_sha256": hashlib.sha256(CONFIG.read_bytes()).hexdigest(),
            "code_changed_since_gate_tag": _git("diff", "--name-only", "m1.7-gate", "--", "polyzero").split(),
            "config_keys_changed_since_gate_tag": config_changes("m1.7-gate")}


def _tiers(folder, names, set_name):
    if set_name == "examples":
        return {n: 1 for n in names}
    return yaml.safe_load((folder / "difficulty.yaml").read_text(encoding="utf-8"))


def _row(name, tier, prog, s, report, ident, cfg, seen, ident_own=None, truth=None):
    ok, _, runner, margin = ident
    clock = [x["stage"] for x in report.get("stages", []) if x.get("clock_out") or x.get("final_out_of_time")
             or x.get("enum_out_of_time")]
    built = build(prog, cfg)
    extra = {}
    if truth is not None:  # M1.8 step 0 (report only): per-colour IoU and built/true part ratio
        ci = colour_iou(build(truth, cfg), truth, built, prog, cfg)
        extra = {"colour_iou": round(ci["mean"], 4), "colour_iou_worst": round(ci["worst"], 4),
                 "part_ratio": round(len(prog.parts) / len(truth.parts), 3)}
    return {"name": name, "tier": tier, "budget": prog.budget, "iou": round(s["iou_orbit"], 4),
            "reach": s["iou_orbit"] >= cfg["m1"]["threshold"], "failures": [f.code for f in s["failures"]],
            "identified": bool(ok), "runner_up": runner, "margin": round(margin, 4),
            "parts": len(prog.parts), "tris": len(triangle_soup(built)["verts"]),
            "evals": report.get("evals"), "eval_budget": report.get("budget"),
            "seconds": round(report.get("seconds", 0.0), 1), "clock": clock,
            "d_ratio": report.get("d_ratio"), "seen_in_smoke": name in seen,
            "start_kept": report.get("start_kept", []), "start_dropped": report.get("start_dropped", 0),
            "final_pruned": len(report.get("final_pruned", [])),
            "start_refine_passed": next((x.get("passed") for x in report.get("stages", []) if x["stage"] == "refine"), None),
            "start_refine_repaired": next((x.get("repaired") for x in report.get("stages", []) if x["stage"] == "refine"), None),
            **({} if ident_own is None else {"identified_own_set": bool(ident_own[0]), "runner_up_own_set": ident_own[2],
                                              "margin_own_set": round(ident_own[3], 4)}), **extra}


def _line(r, T):
    look = "  LOOK" if r["margin"] < 0.02 or r["iou"] < T + 0.03 else ""
    return (f"{r['name']:28s} t{r['tier']} IoU {r['iou']:.3f} {'T' if r['reach'] else '-'} "
            f"{'ID' if r['identified'] else '--'} (2nd {r['runner_up']} {r['margin']:+.3f}) parts {r['parts']:2d} "
            f"tris {r['tris']:4d} evals {r['evals']}/{r['eval_budget']} {r['seconds']:6.1f}s"
            + (f" cIoU {r['colour_iou']:.3f} ratio {r['part_ratio']:.2f}" if "colour_iou" in r else "")
            + (f"  CLOCK {','.join(r['clock'])}" if r["clock"] else "")
            + (f"  gates {r['failures']}" if r["failures"] else "")
            + ("" if r.get("export_ok") is not False else "  EXPORT-FAIL") + look)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=["m1v2", "examples", "h1"], default="m1v2")
    ap.add_argument("--names", nargs="+")
    ap.add_argument("--threads", type=int)
    ap.add_argument("--out", default="out/m1_gate/run")
    ap.add_argument("--resume", action="store_true", help="skip props already in results.jsonl (same commit)")
    ap.add_argument("--rescore", action="store_true", help="score + identify the saved programs only")
    ap.add_argument("--export", action="store_true", help="Blender .glb + .blend per prop (gate condition)")
    ap.add_argument("--allow-dirty", action="store_true", help="dry runs on --set examples only")
    args = ap.parse_args(argv)
    if args.threads:
        import torch
        torch.set_num_threads(args.threads)
    cfg = load_config()
    m = cfg["m1"]
    T = m["threshold"]
    folder = ROOT / {"m1v2": "targets/m1v2", "h1": "targets/h1", "examples": "examples"}[args.set]
    env = machine()
    if env["dirty"] and not (args.allow_dirty and args.set == "examples"):
        raise SystemExit("refusing: the working tree has uncommitted changes (freeze the code first)")
    if args.set in ("m1v2", "h1") and not manifest_ok(folder):
        raise SystemExit(f"refusing: {folder.relative_to(ROOT)} no longer matches MANIFEST.sha256")
    print(env["env"], f"\n# cpu {env['cpu']}  gpu {env['gpu']}  commit {env['commit'][:10]}"
          f"{' DIRTY' if env['dirty'] else ''}  config {env['config_sha256'][:10]}", flush=True)

    own = gallery(cfg, folder)
    gal = {**gallery(cfg, ROOT / "targets" / "m1v2"), **own} if args.set == "h1" else own  # D40: union for H1
    tiers = _tiers(folder, list(own), args.set)
    names = args.names or sorted(own, key=lambda n: (tiers[n] not in m["gate_tiers"], n))
    seen = set(sorted(n for n in tiers if tiers[n] == 1)[:5]) if args.set == "m1v2" else set()
    out = ROOT / args.out
    (out / "progs").mkdir(parents=True, exist_ok=True)
    log = out / "results.jsonl"
    done = {}
    if (args.resume or args.rescore) and log.exists():
        for line in log.read_text().splitlines():
            r = json.loads(line)
            if r.get("commit") == env["commit"] or args.rescore:
                done[r["name"]] = r
    if args.rescore:
        log.write_text("")
    rows = []
    for name in names:
        if name in done and not args.rescore:
            rows.append(done[name])
            print(_line(done[name], T), " (resumed)", flush=True)
            continue
        truth = ir.load(folder / f"{name}.yaml")
        if args.rescore:
            prog = ir.load(out / "progs" / f"{name}.yaml")
            from ..judge.soft import Target
            s = score(build(prog, cfg), prog, Target(build(truth, cfg), truth, cfg, economy="tier"), cfg, gates="full")
            report = {k: done.get(name, {}).get(k) for k in ("evals", "seconds", "d_ratio")}
            report.update(budget=done.get(name, {}).get("eval_budget"), seconds=done.get(name, {}).get("seconds", 0.0))
        else:
            prog, report, s = blind_build(truth, cfg, m["gate_seed"])
            ir.save(prog, out / "progs" / f"{name}.yaml")
        soup = triangle_soup(build(prog, cfg))
        r = _row(name, tiers[name], prog, s, report, identify(soup, gal, name, cfg), cfg, seen,
                 identify(soup, own, name, cfg) if gal is not own else None, truth)
        if args.export:
            (out / "blend").mkdir(exist_ok=True)
            try:
                from ..blender.run import compile_program
                compile_program(out / "progs" / f"{name}.yaml", [out / "blend" / f"{name}.glb", out / "blend" / f"{name}.blend"], cfg)
                r["export_ok"] = True
            except Exception as e:  # noqa: BLE001  (any export failure fails the gate; the text is kept)
                r["export_ok"], r["export_error"] = False, str(e)[-300:]
        r["commit"] = env["commit"]
        with log.open("a") as f:
            f.write(json.dumps(r) + "\n")
        rows.append(r)
        print(_line(r, T), flush=True)

    v = verdict(rows, cfg, exported=args.export)
    for t in sorted({r["tier"] for r in rows}):
        rs = [r for r in rows if r["tier"] == t]
        print(f"tier {t}: reach {sum(r['reach'] for r in rs)}/{len(rs)}, identified {sum(r['identified'] for r in rs)}/{len(rs)}, "
              f"mean IoU {sum(r['iou'] for r in rs) / len(rs):.3f}, max wall {max(r['seconds'] for r in rs):.0f}s"
              + (f", mean cIoU {sum(r['colour_iou'] for r in rs) / len(rs):.3f}, mean part ratio "
                 f"{sum(r['part_ratio'] for r in rs) / len(rs):.2f}" if all("colour_iou" in r for r in rs) else ""))
    unseen = [r for r in rows if r["tier"] in m["gate_tiers"] and not r["seen_in_smoke"]]
    if seen:
        print(f"without the 5 smoke props (not gated): reach {sum(r['reach'] for r in unseen)}/{len(unseen)}, "
              f"identified {sum(r['identified'] for r in unseen)}/{len(unseen)}")
    if gal is not own:
        g = [r for r in rows if r["tier"] in m["gate_tiers"]]
        print(f"identified in the {len(own)}-prop own set only (second line, not the verdict): "
              f"{sum(r['identified_own_set'] for r in g)}/{len(g)} (union gallery of {len(gal)}: "
              f"{sum(r['identified'] for r in g)}/{len(g)})")
    print(f"GATE tiers {m['gate_tiers']}: reach {v['reach']}/{v['n']} (need {v['reach_need']}), identified "
          f"{v['identified']}/{v['n']} (need {v['identified_need']}), gate/export failures {len(v['broken'])} {v['broken']}, "
          f"max wall {max((r['seconds'] for r in rows), default=0):.0f}s (limit {m['gate_max_seconds']}) -> {v['verdict']}")

    rows_by_tier = {}
    for r in rows:
        rows_by_tier.setdefault(r["tier"], []).append(r)
    for t, rs in sorted(rows_by_tier.items()):
        imgs, stripes, legend = [], [], []
        for r in rs:
            truth = ir.load(folder / f"{r['name']}.yaml")
            prog = ir.load(out / "progs" / f"{r['name']}.yaml")
            imgs.append(CS.tile(build(truth, cfg), truth, build(prog, cfg), prog, m["sheet_px"], cfg))
            good = r["reach"] and r["identified"] and not r["failures"]
            stripes.append("green" if good else "amber" if (r["reach"] or r["identified"]) and not r["failures"] else "red")
            legend.append(f"{len(legend) + 1:2d} {stripes[-1]:5s} {r['name']} IoU {r['iou']:.3f}"
                          f"{' identified' if r['identified'] else ' NOT identified'}")
        CS.write_png(out / f"sheet_tier{t}.png", CS.sheet(imgs, stripes))
        (out / f"sheet_tier{t}.txt").write_text("columns: target game, target front, rebuild game, rebuild front\n"
                                               + "\n".join(legend) + "\n", encoding="utf-8")
    (out / "results.json").write_text(json.dumps({"machine": env, "seed": m["gate_seed"], "verdict": v,
                                                  "smoke_seen": sorted(seen), "props": rows}, indent=1), encoding="utf-8")
    return v


if __name__ == "__main__":
    main()
