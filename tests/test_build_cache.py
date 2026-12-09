"""M1.5 speed fix: per-part build cache (pose taken out) and the gate caches keyed by it."""
import os
import random
from pathlib import Path

import numpy as np
import pytest

from helpers import CFG, part, prim, program, xform
from polyzero import ir
from polyzero.ir.random_program import random_program
from polyzero.judge import checks
from polyzero.kernel import KernelError, build
from polyzero.kernel.build import BuildCache
from polyzero.search.params import extract, to_program, write_back

# The plan's full counts (300 / 343 random programs, ~95 s) run with POLYZERO_FULL_TESTS=1.
FULL = bool(os.environ.get("POLYZERO_FULL_TESTS"))
EXAMPLES = sorted((Path(__file__).resolve().parents[1] / "examples").glob("*.yaml"))


def same(plain, cached, tol=1e-9):
    assert [p.name for p in plain] == [p.name for p in cached]
    for a, b in zip(plain, cached):
        assert a.parent == b.parent and a.color == b.color
        assert a.mesh.faces == b.mesh.faces, a.name
        assert np.abs(a.mesh.verts - b.mesh.verts).max() <= tol, a.name
        assert np.abs(a.frame - b.frame).max() <= tol, a.name
        assert b.key is not None and b.place is not None


def fresh_check(parts, prog):
    checks._PROFILES.clear()
    checks._TOUCHES.clear()
    return codes(checks.check(parts, prog, CFG, hidden=False, intersect=False))


def codes(failures):
    return sorted((f.code, f.part) for f in failures)


def moved_examples(seed=0, count=3, sigma=1.0):
    """(start program, moved program) pairs: every pose param (translate and rotate) moved."""
    rng = np.random.default_rng(seed)
    for path in EXAMPLES:
        start = ir.load(path)
        verts = np.vstack([p.mesh.verts for p in build(start, CFG)])
        normal, params = extract(start, CFG, float(np.linalg.norm(verts.max(0) - verts.min(0))))
        for _ in range(count):
            x = np.array([rng.normal(0, sigma) if p.role == "pose" else 0.0 for p in params])
            yield path.stem, start, to_program(write_back(normal, params, x, CFG))


def test_cached_build_equals_plain_build_on_examples():
    for path in EXAMPLES:
        prog = ir.load(path)
        cache = BuildCache(CFG)
        same(build(prog, CFG), build(prog, CFG, cache))
        same(build(prog, CFG), build(prog, CFG, cache))  # second time: every part a cache hit


def test_moved_poses_hit_the_cache_and_equal_plain_build():
    for name, start, moved in moved_examples():
        cache = BuildCache(CFG)
        build(start, CFG, cache)
        filled = len(cache.items)
        out = build(moved, CFG, cache)
        assert len(cache.items) == filled, f"{name}: a pose move missed the cache"
        same(build(moved, CFG), out)
        assert fresh_check(out, moved) == fresh_check(build(moved, CFG), moved), name


def test_cached_build_agrees_on_random_programs():
    rng = random.Random(7)
    agree = total = 0
    for _ in range(300 if FULL else 60):
        prog = random_program(rng, CFG)
        outcome = []
        for cache in (None, BuildCache(CFG)):
            try:
                outcome.append(build(prog, CFG, cache))
            except KernelError as e:
                outcome.append((e.code, e.part, e.op_index))
        total += 1
        plain, cached = outcome
        if isinstance(plain, tuple) or isinstance(cached, tuple):
            agree += plain == cached
            continue
        try:
            same(plain, cached)
            agree += 1
        except AssertionError:
            pass
    assert agree / total >= 0.995, f"{agree}/{total}"


def test_check_with_key_equals_without_on_random_programs():
    rng = random.Random(11)
    compared = 0
    for _ in range(343 if FULL else 70):
        prog = random_program(rng, CFG)
        try:
            plain = build(prog, CFG)
            cached = build(prog, CFG, BuildCache(CFG))
        except KernelError:
            continue
        reference = fresh_check(plain, prog)
        # caches now hold world-digest entries from the plain build: mixing must not leak
        assert codes(checks.check(cached, prog, CFG, hidden=False, intersect=False)) == reference
        assert fresh_check(cached, prog) == reference
        compared += 1
    assert compared > (200 if FULL else 40)


def test_moved_poses_on_random_programs_equal_plain_build():
    """Every pose param moved (sigma 1 and 3 units), warm caches: selectors, taper, loopcut and
    bevel after a moved pose on varied programs. Same outcome, mesh and fast-gate codes. The one
    allowed difference is the documented weld-grid case (coincident_faces), at most 0.5%."""
    rng, nrng = random.Random(5), np.random.default_rng(5)
    compared = grid_cases = total = 0
    for sigma in (1.0, 3.0):
        for _ in range(150 if FULL else 20):
            start = random_program(rng, CFG)
            try:
                verts = np.vstack([p.mesh.verts for p in build(start, CFG)])
            except KernelError:
                continue
            normal, params = extract(start, CFG, float(np.linalg.norm(verts.max(0) - verts.min(0))))
            cache = BuildCache(CFG)
            build(start, CFG, cache)
            for _ in range(3):
                x = np.array([nrng.normal(0, sigma) if p.role == "pose" else 0.0 for p in params])
                moved = to_program(write_back(normal, params, x, CFG))
                outcome = []
                for c in (None, cache):
                    try:
                        outcome.append(build(moved, CFG, c))
                    except KernelError as e:
                        outcome.append((e.code, e.part, e.op_index))
                plain, cached = outcome
                total += 1
                if isinstance(plain, tuple) or isinstance(cached, tuple):
                    if plain != cached:
                        failed = plain if isinstance(plain, tuple) else cached
                        assert failed[0] == "coincident_faces", (plain, cached)
                        grid_cases += 1
                    continue
                same(plain, cached)
                warm = codes(checks.check(cached, moved, CFG, hidden=False, intersect=False))
                assert warm == fresh_check(plain, moved)
                compared += 1
    assert compared > (500 if FULL else 60)
    assert grid_cases <= 0.005 * total, f"{grid_cases}/{total}"


def test_cached_kernel_error_is_raised_again_with_its_place():
    prog = program(part(ops=[prim(), {"loopcut": {"axis": "z", "position": 0.5}},
                             {"loopcut": {"axis": "z", "position": 0.5}}]))
    with pytest.raises(KernelError) as plain:
        build(prog, CFG)
    cache = BuildCache(CFG)
    for _ in range(2):
        with pytest.raises(KernelError) as cached:
            build(prog, CFG, cache)
        assert (cached.value.code, cached.value.part, cached.value.op_index) == \
            (plain.value.code, plain.value.part, plain.value.op_index)


def stack(base_z=0.0, top_z=1.0, top_x=0.0):
    return program(part("base", [prim(), xform(translate=(0, 0, base_z) if base_z else (0.5, 0, 0))]),
                   part("top", [prim(size=(0.5, 0.5, 0.5)), xform(translate=(top_x, 0, top_z))],
                        parent="base"))


def test_touch_cache_follows_relative_placement():
    cache = BuildCache(CFG)
    checks._TOUCHES.clear()
    start = stack()
    parts = build(start, CFG, cache)
    assert codes(checks.check(parts, start, CFG, hidden=False, intersect=False)) == []
    touches = len(checks._TOUCHES)
    # top lifted off the base: must float, though base/top contents are cached as touching
    lifted = stack(top_z=1.1)
    assert ("floating_part", "top") in codes(
        checks.check(build(lifted, CFG, cache), lifted, CFG, hidden=False, intersect=False))
    # top slid sideways but still on the base: touching, a new relative placement
    slid = stack(top_x=0.2)
    assert codes(checks.check(build(slid, CFG, cache), slid, CFG, hidden=False, intersect=False)) == []
    # the whole stack moved sideways (the child follows its parent): same relative placement
    count = len(checks._TOUCHES)
    moved = program(part("base", [prim(), xform(translate=(0.9, 0, 0))]),
                    part("top", [prim(size=(0.5, 0.5, 0.5)), xform(translate=(0, 0, 1))],
                         parent="base"))
    assert codes(checks.check(build(moved, CFG, cache), moved, CFG, hidden=False, intersect=False)) == []
    assert len(checks._TOUCHES) == count, "a rigid move of both parts missed the touch cache"
    assert touches >= 1
