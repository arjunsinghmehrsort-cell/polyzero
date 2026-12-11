"""D40(2): check a held-out target set (H1) before its freeze. Report only; true programs only.

  python -m polyzero.bench.heldout --folder targets/h1 [--export] [--write]

Per prop: full hard gates, optional Blender export (.glb + .blend), structure features
(bench.target_features), box baseline (M1.2), distinctness = highest size-normalised cross IoU
both ways against every other prop of the 45 (m1v2), the set itself and the 7 examples.
Then the quota table against the 45 (same code, per tier; numbers in features.quotas).
--write saves features.json (the quota table + per-prop rows) in the folder.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from .. import ir
from ..config import load_config
from ..judge.checks import check
from ..judge.soft import box_soup, mean_iou
from ..kernel import build
from ..render import triangle_soup
from . import target_features as TF
from .m1_targets import gallery, normalised, silhouettes
from .refine_examples import ROOT


def box_baseline(g, cfg):
    """M1.2: a box around the prop's own bounding box, mean orbit IoU in its own rig."""
    sil = silhouettes(box_soup(g["soup"]["verts"].reshape(-1, 3)), g["views"], cfg["judge"]["res"], cfg)
    return float(mean_iou(g["sil"], sil, cfg["render"]["orbit_views"]))


def cross(a, b, cfg):
    """b's soup scaled to a's bounding sphere, in a's rig, mean orbit IoU vs a (a seen as b)."""
    sil = silhouettes(normalised(b["soup"], a["soup"]), a["views"], cfg["judge"]["res"], cfg)
    return float(mean_iou(a["sil"], sil, cfg["render"]["orbit_views"]))


def distinctness(own, others, cfg):
    """{name: (highest cross IoU either way, closest name)} for each prop of `own` against
    every other prop in own + others."""
    pool = {**others, **own}
    out = {}
    for n, a in own.items():
        best = max(((max(cross(a, b, cfg), cross(b, a, cfg)), m) for m, b in pool.items() if m != n))
        out[n] = best
    return out


def rows_for(folder, cfg, tiers=None, export_dir=None):
    rows = []
    for name, tier, prog in TF.load_set(folder, tiers):
        parts = build(prog, cfg)
        r = dict(name=name, tier=tier, **TF.features(prog, cfg, parts))
        r["failures"] = [f.code for f in check(parts, prog, cfg)]
        if export_dir is not None:
            from ..blender.run import compile_program
            export_dir.mkdir(parents=True, exist_ok=True)
            try:
                compile_program(folder / f"{name}.yaml", [export_dir / f"{name}.glb", export_dir / f"{name}.blend"], cfg)
                r["export_ok"] = True
            except Exception as e:  # noqa: BLE001  (report the failure, the set is not frozen)
                r["export_ok"], r["export_error"] = False, str(e)[-300:]
        rows.append(r)
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", default="targets/h1")
    ap.add_argument("--export", action="store_true", help="Blender .glb + .blend of every true program")
    ap.add_argument("--write", action="store_true", help="save features.json in the folder")
    args = ap.parse_args(argv)
    cfg = load_config()
    folder = ROOT / args.folder
    ref_folder = ROOT / "targets" / "m1v2"
    tiers = sorted(set(cfg["m1"]["gate_tiers"]))
    rows = rows_for(folder, cfg, export_dir=ROOT / "out" / "heldout_export" / folder.name if args.export else None)
    ref = rows_for(ref_folder, cfg, tiers)
    own_gal = gallery(cfg, folder)
    others = {**gallery(cfg, ref_folder), **{f"ex_{k}": v for k, v in gallery(cfg, ROOT / "examples").items()}}
    dist = distinctness(own_gal, others, cfg)
    ref_gal = gallery(cfg, ref_folder)
    for r in rows:
        r["box_baseline"] = round(box_baseline(own_gal[r["name"]], cfg), 4)
        r["cross_max"], r["closest"] = round(dist[r["name"]][0], 4), dist[r["name"]][1]
    for r in ref:
        r["box_baseline"] = round(box_baseline(ref_gal[r["name"]], cfg), 4)
    for r in rows:
        print(f"{r['name']:26s} t{r['tier']} gates {'OK' if not r['failures'] else r['failures']}"
              + ("" if "export_ok" not in r else f" export {'OK' if r['export_ok'] else 'FAIL'}")
              + f" | tilted {len(r['tilted'])} holes {r['hole_views']}v/{r['hole_px']}px small {r['small_colours']}"
              f" thin {len(r['thin'])} parts {r['parts']} tris {r['tris']} {r['budget']}"
              f" | box {r['box_baseline']:.3f} cross {r['cross_max']:.3f} ({r['closest']})", flush=True)
    table = TF.quota_table(rows, ref, cfg)
    print(f"\n{'quota':34s} {'tier':5s} {'set':>10s} {'45':>10s}  rule")
    for q in table:
        print(f"{q['quota']:34s} {str(q['tier']):5s} {str(q['value']):>10s} {str(q['ref']):>10s}  {q['rule']:24s} {'PASS' if q['ok'] else 'MISS'}")
    bad_gates = [r["name"] for r in rows if r["failures"] or r.get("export_ok") is False]
    q = cfg["features"]["quotas"]
    over_cross = [r["name"] for r in rows if r["cross_max"] > q["cross_max"]]
    print(f"\ngates/export failures: {bad_gates or 'none'}; cross > {q['cross_max']}: {over_cross or 'none'}; "
          f"quota misses: {[x['quota'] + ' t' + str(x['tier']) for x in table if not x['ok']] or 'none'}")
    ok = not bad_gates and not over_cross and all(x["ok"] for x in table)
    print("SET", "READY" if ok else "NOT READY")
    if args.write:
        (folder / "features.json").write_text(json.dumps({"rows": rows, "quota_table": table, "ready": ok},
                                                         indent=1, sort_keys=True) + "\n")
    return rows, table, ok


if __name__ == "__main__":
    main()
