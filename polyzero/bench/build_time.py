"""Build/check timing on the examples and 300 random programs: python -m polyzero.bench.build_time"""
import time, random, glob, collections
from polyzero.config import load_config
from polyzero.ir.files import load
from polyzero.kernel.build import build
from polyzero.judge.checks import check
from polyzero.ir.random_program import random_program
cfg = load_config()
def t(f, n):
    s=time.perf_counter()
    for _ in range(n): f()
    return (time.perf_counter()-s)/n*1000
for p in sorted(glob.glob("examples/*.yaml")):
    prog = load(p)
    parts = build(prog,cfg)
    print(p, len(prog.parts),"parts", "build %.1f ms"%t(lambda: build(prog,cfg),20), "check %.1f ms"%t(lambda: check(parts,prog,cfg),5))
rng=random.Random(1); b=[];c=[];fails=collections.Counter()
for _ in range(300):
    prog=random_program(rng,cfg)
    s=time.perf_counter()
    try: parts=build(prog,cfg)
    except Exception as e:
        fails[getattr(e,'code',str(e)[:30])]+=1; continue
    b.append(time.perf_counter()-s)
    s=time.perf_counter(); check(parts,prog,cfg); c.append(time.perf_counter()-s)
import statistics as st
print("random ok",len(b),"median build %.2f ms"%(st.median(b)*1e3),"median check %.2f ms"%(st.median(c)*1e3))
print('failed %d/300'%sum(fails.values()), fails.most_common(6))
