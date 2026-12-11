"""For each noisy case: refine with stage E off, then for EVERY neighbour polish it (40 evals) and a
control polish of the same part; print gain over control and full-IoU change. Is the right move
separable after a polish?"""
import copy, sys, time
import numpy as np
from polyzero.bench import refine_examples as B
from polyzero.config import load_config
from polyzero.search import discrete as E
from polyzero.search import params as P
from polyzero.search.refine import _Search, refine
from polyzero import ir
cfg = load_config()
off = copy.deepcopy(cfg); off["refine"]["enum"]["passes"] = 0
names = sys.argv[1:] or sorted(p.stem for p in (B.ROOT / "examples").glob("*.yaml"))
for name in names:
    for seed in (0, 1, 2):
        got = B.moved_field(name, seed, cfg)
        if got is None:
            continue
        _, target, field, old, moved, prog = got
        start, _, _ = B.noisy_start(prog, target, cfg, np.random.default_rng(seed))
        res = refine(start, target, off, seed=seed)
        s = _Search(ir.from_dict(res.program), target, cfg, seed)
        inc = s.candidate(np.zeros(len(s.params)))
        inc_full = s.full_score(inc)
        base = s.normal
        rows = []
        for k, fld in enumerate(E.fields(base)):
            o = E.value_of(base, fld)
            for new in E.neighbours(fld, o, cfg):
                tr = E.with_value(base, fld, new)
                try:
                    P.to_program(tr)
                except Exception:
                    continue
                s.set_structure(tr)
                c0 = s.candidate(E._warm_start(s, fld, o, new, inc.x))
                if c0 is None or c0.hard:
                    s.set_structure(base); continue
                c = s.snap(E._polish(s, fld, c0, 1000 + k))
                full = s.full_score(c)
                s.set_structure(base)
                ctrl = s.snap(E._polish(s, fld, inc, 1000 + k))
                cf = s.full_score(ctrl)
                if full is None or cf is None or inc_full is None:
                    continue
                right = fld[0] == field[0] and fld[3] == field[3] and new == old
                rows.append((right, fld[0], fld[3], o, new, round(c0.fitness - inc.fitness, 5),
                             round(c.fitness - ctrl.fitness, 5), round(full["iou_orbit"] - cf["iou_orbit"], 5)))
        rows.sort(key=lambda r: -r[6])
        print(f"== {name} s{seed} {field[0]}.{field[3]} {old}->{moved}  refined IoU {res.iou:.3f}", flush=True)
        for r in rows[:5] + [r for r in rows[5:] if r[0]]:
            print(f"   {'RIGHT' if r[0] else '     '} {r[1]}.{r[2]} {r[3]}->{r[4]}  unpol {r[5]:+.5f}  vs-control {r[6]:+.5f}  dIoU-vs-control {r[7]:+.5f}", flush=True)
