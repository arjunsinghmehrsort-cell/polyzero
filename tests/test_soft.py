"""M1.4 Judge v0 soft terms (D28)."""
import dataclasses
import math
from pathlib import Path

import numpy as np
import pytest

from helpers import CFG, part, prim, program, xform
from polyzero import ir
from polyzero.bench import m1_targets
from polyzero.bench.m1_targets import load_targets
from polyzero.judge import soft
from polyzero.judge.soft import Target, score
from polyzero.kernel import Mesh, build

EXAMPLES = sorted((Path(__file__).resolve().parents[1] / "examples").glob("*.yaml"))
T = CFG["m1"]["threshold"]


def moved(p, offset=None, scale=None):
    v = p.mesh.verts
    if scale is not None:
        c = (v.min(0) + v.max(0)) / 2
        v = c + (v - c) * scale
    if offset is not None:
        v = v + offset
    return dataclasses.replace(p, mesh=Mesh(v, p.mesh.faces, p.mesh.seams))


def volume(p):
    return float(np.ptp(p.mesh.verts, axis=0).prod())


def sweep(parts, prog, target, which, kind):
    out = []
    for k in range(6):
        if kind == "scale":
            q = moved(parts[which], scale=1 + 0.1 * k)
        else:
            d = 0.02 * k * target.half
            q = moved(parts[which], offset=np.array([d if kind == "x" else 0, 0, d if kind == "z" else 0]))
        ps = list(parts)
        ps[which] = q
        r = score(ps, prog, target, CFG, gates="none")
        out.append((r["shape"], r["iou_orbit"]))
    return out


@pytest.fixture(scope="module")
def examples():
    out = []
    for path in EXAMPLES:
        prog = ir.load(path)
        parts = build(prog, CFG)
        out.append((path.stem, prog, parts, Target(parts, prog, CFG)))
    return out


def test_every_target_and_example_scores_itself_one(examples):
    cases = [(n, g, p, Target(p, g, CFG)) for n, g, p, _ in load_targets(CFG)] + examples
    for name, prog, parts, target in cases:
        r = score(parts, prog, target, CFG)
        assert r["shape"] >= 1 - 1e-6 and r["iou_orbit"] == 1.0, name
        assert r["total"] == pytest.approx(1.0) and r["failures"] == [], name


def test_moving_or_growing_the_largest_part_lowers_shape_monotonically(examples):
    for name, prog, parts, target in examples:
        big = max(range(len(parts)), key=lambda i: volume(parts[i]))
        for kind in ("x", "z", "scale"):
            seq = sweep(parts, prog, target, big, kind)
            for a, b in zip(seq, seq[1:]):
                assert b[0] <= a[0] + 1e-3 and b[1] <= a[1] + 1e-3, (name, kind, seq)
            assert seq[0][0] - seq[-1][0] >= 0.01, (name, kind, seq)


def test_perturbing_the_smallest_part_never_scores_above_the_original(examples):
    # A tiny part can be hidden at 128 px (e.g. the watchtower pole inside the tower), so only
    # "never better than the target" is asserted here.
    for name, prog, parts, target in examples:
        small = min(range(len(parts)), key=lambda i: volume(parts[i]))
        for kind in ("x", "z", "scale"):
            assert all(s <= 1 + 1e-9 for s, _ in sweep(parts, prog, target, small, kind)), name


def test_dropping_parts_lowers_shape(examples):
    for name, prog, parts, target in examples:
        if len(parts) < 2:
            continue
        r = score(parts[:1], prog, target, CFG, gates="none")
        assert r["shape"] < 1.0 and r["iou_orbit"] < 1.0, name


def test_shape_agrees_with_the_gate_metric(examples):
    points = []
    for name, prog, parts, target in examples:
        for which in range(len(parts)):
            for kind in ("x", "z", "scale"):
                points += [(i, s) for s, i in sweep(parts, prog, target, which, kind)]
    data = load_targets(CFG)
    targets = [Target(p, g, CFG) for _, g, p, _ in data]
    for i, target in enumerate(targets):
        for j, (_, prog, parts, _) in enumerate(data):
            if i != j:
                r = score(parts, prog, target, CFG, gates="none")
                points.append((r["iou_orbit"], r["shape"]))
    p = np.array(points)

    def rank(x):
        return np.argsort(np.argsort(x))

    assert np.corrcoef(rank(p[:, 0]), rank(p[:, 1]))[0, 1] >= 0.95
    # shape_at_T separates I >= T + 0.05 from I <= T - 0.05. At +-0.03 it cannot: a scaled-up
    # barrel hoop has I = 0.893 but shape 0.870 (it hurts top/bottom and depth more than the orbit).
    at_t, margin = CFG["judge"]["shape_at_T"], 0.05
    assert (p[p[:, 0] >= T + margin, 1] >= at_t).all()
    assert (p[p[:, 0] <= T - margin, 1] < at_t).all()


def test_judge_and_gate_share_one_iou_function(examples):
    assert m1_targets.mean_iou is soft.mean_iou
    name, prog, parts, target = examples[0]
    other = examples[1][2]
    r = score(other, examples[1][1], target, CFG, gates="none")
    from polyzero.render import rasterise, triangle_soup
    sil = (rasterise(triangle_soup(other), target.views, target.res, CFG)[1] >= 0).cpu().numpy()
    own = target.ch["silhouette"].cpu().numpy()
    assert r["iou_orbit"] == pytest.approx(soft.mean_iou(own, sil, len(target.orbit)), abs=1e-6)


def test_empty_and_off_screen_candidates_score_zero_without_nan(examples):
    name, prog, parts, target = examples[0]
    r = score([], prog, target, CFG)
    assert r["shape"] == 0 and r["fitness"] < 0
    far = [moved(p, offset=np.array([100.0, 0, 0])) for p in parts]
    r = score(far, prog, target, CFG, gates="none")
    assert r["shape"] == 0 and not any(isinstance(v, float) and math.isnan(v) for v in r.values())


def test_pull_rises_as_a_disjoint_candidate_moves_closer(examples):
    name, prog, parts, target = examples[0]
    pulls = []
    for d in (0.9, 0.7, 0.5):
        shifted = [moved(p, offset=np.array([d * 2 * target.half, 0, 0])) for p in parts]
        r = score(shifted, prog, target, CFG, gates="none")
        pulls.append(r["pull"])
    assert pulls[0] > 0 and pulls[0] < pulls[1] < pulls[2]


def test_one_box_program_earns_no_economy_craft_or_palette(examples):
    for name, prog, parts, target in examples:
        verts = np.vstack([p.mesh.verts for p in parts])
        low, high = verts.min(0), verts.max(0)
        centre = ((low[0] + high[0]) / 2, (low[1] + high[1]) / 2, low[2])
        ops = [prim("box", tuple(high - low))] + ([xform(translate=centre)] if any(centre) else [])
        box = program(part("box", ops), budget="tiny")
        r = score(build(box, CFG), box, target, CFG, gates="none")
        assert r["economy"] == 0 and r["craft"] == 0 and r["palette"] == 0, name


def test_a_failing_gate_zeroes_total_but_keeps_a_ranking(examples):
    name, prog, parts, target = examples[0]
    sunk = [moved(p, offset=np.array([0, 0, -0.5])) for p in parts]  # below ground: not_grounded
    r = score(sunk, prog, target, CFG)
    assert any(f.code == "not_grounded" for f in r["failures"])
    assert r["total"] == 0 and r["fitness"] < 0 and r["fitness"] == pytest.approx(r["raw"] - 1)


def test_economy_reference_tris(examples):
    """D39: default (program targets) divides by the target's tris, unchanged; 'tier' by the tier max."""
    name, prog, parts, target = examples[0]
    assert target.economy == "target" and target.economy_tris == target.tris
    tier = Target(parts, prog, CFG, economy="tier")
    assert tier.economy_tris == CFG["budget_tiers"][prog.budget]["tris"][1]
    assert score(parts, prog, tier, CFG)["economy"] == pytest.approx(score(parts, prog, target, CFG)["economy"])
    with pytest.raises(ValueError):
        Target(parts, prog, CFG, economy="true")


def test_tier_economy_ignores_the_true_triangle_count():
    """A candidate with >= 2x the target's tris (economy 0 by the target) but within the tier max
    keeps full economy (times the IoU ramp) against a tier-economy Target."""
    small = program(part("a", [prim(type="cyl", size=(1, 1, 1), segments=6)]), budget="tiny")
    big = program(part("a", [prim(type="cyl", size=(1, 1, 1), segments=16)]), budget="tiny")
    ps, pb = build(small, CFG), build(big, CFG)
    assert sum(len(p.mesh.faces) for p in pb) >= 2 * sum(len(p.mesh.faces) for p in ps)
    exact = score(pb, big, Target(ps, small, CFG), CFG)
    tier = score(pb, big, Target(ps, small, CFG, economy="tier"), CFG)
    assert exact["economy"] == 0.0
    assert tier["economy"] > 0.5 and tier["iou_orbit"] == exact["iou_orbit"]
