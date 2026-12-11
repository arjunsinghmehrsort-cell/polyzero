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
from ..search import discrete as E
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


def moved_field(name, seed, cfg):
    """The exact example with ONE discrete field moved (count +-2 or one allowed segments step,
    picked by the seed). -> (program, target, field, old, moved, moved program) or None."""
    program = ir.load(ROOT / "examples" / f"{name}.yaml")
    target = Target(build(program, cfg), program, cfg)
    normal = ir.canonical(program, cfg)
    fields = E.fields(normal)
    if not fields:
        return None
    rng = np.random.default_rng(seed)
    field = fields[int(rng.integers(len(fields)))]
    old = E.value_of(normal, field)
    if field[3] == "count":
        options = [v for v in (old - 2, old + 2) if cfg["limits"]["array_count"][0] <= v]
    else:
        options = E.neighbours(field, old, cfg)
    moved = options[int(rng.integers(len(options)))]
    return program, target, field, old, moved, ir.from_dict(E.with_value(normal, field, moved))


def discrete_run(name, seed, cfg):
    """--discrete (report only, D36): one discrete field moved, then stage E alone.
    -> (field, old, moved, result value, report)."""
    got = moved_field(name, seed, cfg)
    if got is None:
        return None
    _, target, field, old, moved, start = got
    out, _, report = E.enumerate_program(start, target, cfg, seed)
    return field, old, moved, E.value_of(out, field), report


def noisy_discrete_run(name, seed, cfg):
    """--discrete --noisy (D36 known limit, M1.6 task 1): one discrete field moved AND continuous
    noise (the bench noisy start), then the full refine (search, final rule, stage E).
    -> (field, old, moved, result value, Result, start IoU)."""
    got = moved_field(name, seed, cfg)
    if got is None:
        return None
    _, target, field, old, moved, prog = got
    start, start_iou, _ = noisy_start(prog, target, cfg, np.random.default_rng(seed))
    result = refine(start, target, cfg, seed=seed)
    return field, old, moved, E.value_of(result.program, field), result, start_iou


def environment():
    import platform
    import sys
    try:
        import torch
        t = f"torch {torch.__version__} threads {torch.get_num_threads()} cuda {torch.cuda.is_available()}"
    except ImportError:
        t = "no torch"
    return f"# python {sys.version.split()[0]}  {t}  {platform.platform()}"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*")
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    ap.add_argument("--threads", type=int, help="torch.set_num_threads (also set OMP_NUM_THREADS)")
    ap.add_argument("--discrete", action="store_true", help="stage E recovery report (D36)")
    ap.add_argument("--noisy", action="store_true", help="with --discrete: add continuous noise and run the full refine")
    args = ap.parse_args(argv)
    if args.threads:
        import torch
        torch.set_num_threads(args.threads)
    print(environment(), flush=True)
    cfg = load_config()
    names = args.names or sorted(p.stem for p in (ROOT / "examples").glob("*.yaml"))
    if args.discrete and args.noisy:
        return noisy_discrete_main(names, args.seeds, cfg)
    if args.discrete:
        return discrete_main(names, args.seeds, cfg)
    rows, began, e_accepts, e_late, f_late, overrun = [], time.perf_counter(), 0, 0, 0, 0.0
    for name in names:
        for seed in args.seeds:
            result, start_iou, sigma, ok = run(name, seed, cfg)
            rows.append(ok)
            e_accepts += len(result.enum_accepts or [])
            e_late += bool((result.enum_report or {}).get("out_of_time"))
            f_late += result.final_out_of_time
            overrun = max(overrun, result.search_overrun)
            stages = " ".join(f"{s[0].split()[0]}:{s[1]}/{s[2]:.3f}/{s[3]:.0f}s"
                              + (f"/{1000 * s[3] / s[1]:.0f}ms" if s[1] else "") for s in result.stages)
            print(f"{name:12s} seed {seed}  noise {sigma:.2f}  start {start_iou:.3f} -> {result.iou:.3f}  "
                  f"gates {'ok' if result.passed else 'FAIL'}{' FLAGGED' if result.flagged else ''}  "
                  f"feasible {result.feasible:.0%} repaired {result.repaired} repairs {result.repairs} rollbacks {result.rollbacks}  "
                  f"{result.evals} evals {result.seconds:5.1f} s (final {result.final_seconds:.0f} s "
                  f"{result.final_checks} checks {result.final_skipped} skipped"
                  f"{' FINAL-OUT-OF-TIME' if result.final_out_of_time else ''}, overrun {result.search_overrun:.0f} s, "
                  f"repair {result.repair_seconds:.0f} s)  "
                  f"E {result.pre_enum_iou:.3f}->{result.iou:.3f} accepts {result.enum_accepts or []} "
                  f"{(result.enum_report or {}).get('gains') or ''} "
                  f"{result.enum_seconds:.0f} s {(result.enum_report or {}).get('evals', 0)} ev"
                  f"{' E-OUT-OF-TIME' if (result.enum_report or {}).get('out_of_time') else ''}"
                  f"{' E-ERROR' if (result.enum_report or {}).get('error') else ''}  "
                  f"[{stages}]  {'PASS' if ok else 'MISS'}", flush=True)
    print(f"{sum(rows)}/{len(rows)} reach IoU >= {PASS_IOU} with full gates "
          f"({time.perf_counter() - began:.0f} s); stage E: {e_accepts} accepts "
          f"(every one is false: starts have the target structure), {e_late} out of time; "
          f"final out of time {f_late}; max search overrun {overrun:.0f} s")
    return rows


def discrete_main(names, seeds, cfg):
    rows, began = [], time.perf_counter()
    for name in names:
        for seed in seeds:
            out = discrete_run(name, seed, cfg)
            if out is None:
                continue
            field, old, moved, got, report = out
            ok = got == old
            rows.append(ok)
            print(f"{name:12s} seed {seed}  {field[0]}.{field[3]} {old} -> {moved} -> {got}  "
                  f"accepts {report['accepts']} tried {report['tried']} skipped {report['skipped']} "
                  f"polished {report['polished']} controls {report['controls']} evals {report['evals']} gains {report['gains']}"
                  f"{' OUT OF TIME' if report['out_of_time'] else ''}"
                  f"{' ERROR ' + report['error'] if report.get('error') else ''}  {report['seconds']:.0f} s  "
                  f"{'RECOVERED' if ok else 'NOT RECOVERED'}", flush=True)
    print(f"{sum(rows)}/{len(rows)} recovered ({time.perf_counter() - began:.0f} s)")
    return rows


def noisy_discrete_main(names, seeds, cfg):
    rows, began = [], time.perf_counter()
    for name in names:
        for seed in seeds:
            out = noisy_discrete_run(name, seed, cfg)
            if out is None:
                continue
            field, old, moved, got, result, start_iou = out
            report = result.enum_report or {}
            recovered = got == old
            ok = result.passed and result.iou >= PASS_IOU
            rows.append((recovered, ok))
            print(f"{name:12s} seed {seed}  {field[0]}.{field[3]} {old} -> {moved} -> {got}  "
                  f"start {start_iou:.3f} -> E {result.pre_enum_iou:.3f}->{result.iou:.3f} "
                  f"gates {'ok' if result.passed else 'FAIL'}  accepts {result.enum_accepts or []} "
                  f"gains {report.get('gains')} no_gain {report.get('no_gain')} polished {report.get('polished')} "
                  f"{'E-OUT-OF-TIME ' if report.get('out_of_time') else ''}{result.seconds:.0f} s  "
                  f"{'RECOVERED' if recovered else 'NOT RECOVERED'} {'PASS' if ok else 'MISS'}", flush=True)
    print(f"{sum(r for r, _ in rows)}/{len(rows)} recovered, {sum(o for _, o in rows)}/{len(rows)} reach "
          f"IoU >= {PASS_IOU} ({time.perf_counter() - began:.0f} s)")
    return rows


if __name__ == "__main__":
    main()
