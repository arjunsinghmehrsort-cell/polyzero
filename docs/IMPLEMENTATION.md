# PolyZero — IMPLEMENTATION

Status: **M0 built, waiting for the gate:** advisor PASS, then Arjun's visual check of the 5 examples (`docs/previews/*.png`, `out/examples/*.blend`).
Full design doc: https://claude.ai/artifact/ENcKRehCa5bUKSQ8quniTt — the essentials are copied here.

---
## 1. Architecture summary

PolyZero plans modelling moves, sees each result, and learns from every build.

1. **Target encoder** — frozen SigLIP-class image–text encoder; prompt and image share one embedding.
2. **Library** — learned macros (repeated op sequences, MDL-selected, DreamCoder-style) + exemplars (solved objects, retrieval warm-start).
3. **Brain** (~50–150M params) — canvas CNN over renders + graph network over part tree + compact fusion core; heads: policy (op type, part/selector, param bins), continuous residual, value (final Judge score), stop.
4. **Search** — 3 levels: Blockout (≤8 parts, silhouette) → Detail → Polish (bevels, snapping, cleanup, no new parts). PUCT with policy prior + value leaves; progressive widening for params; transpositions on canonical programs; continuous refinement (soft renderer gradients or CMA-ES); repair moves from failed Judge checks; Gumbel AlphaZero-style sampling for low budgets. Modes: Fast (policy only ~1 s), Standard (~800 sims/level), Deep (~10k).
5. **PolyKernel** — executes PolyIR on a half-edge mesh; GPU renderer; validity checks; exact parity with Blender.
6. **Judge** — hard gates × weighted soft terms (see §4).
7. **Blender export** — .blend/.glb/.fbx + PolyIR file; pivots, colliders, optional LODs.
8. **Self-play training** — reconstruct targets, train policy toward search visit counts and value toward final score; nightly sleep (library learning); taste critic from human votes.

## 2. PolyIR (the modelling language)
- Conventions: 1 unit = 1 m, Z up, −Y forward, origin at base centre, grid snap 0.01 m, angles snapped to 7.5° until polish.
- Program = tree of named parts. Part fields: `name` (semantic, e.g. `wheel_front_left`), `parent`, `material_slot`, `color` (palette index), `mirror` (none/x/y), `material` (reserved, empty in v1), `ops`.
- Top-level: `object`, `polyir_version`, `palette` (hex list), `budget` (tier), `parts`.
- Ops v1: `prim` (box, cyl, cone, uvsphere, icosphere, wedge, torus; segments 3–16; size xyz), `xform` (translate/rotate/scale), `extrude` (face selector, distance, inset), `inset`, `bevel` (edge selector, width, segments 1–2), `loopcut`, `taper`, `mirror`, `array` (linear/radial), `boolean` (union/diff, sparing), `move_verts` (polish only), `call` (library macro).
- Cleanup ops (polish): `merge`, `cull_hidden`, `weld` (1 mm). Organic ops v1.5: `sweep`, `loft`, `lattice`.
- **Selectors are semantic** (top, bottom, side_+x, ring_2, top_ring), never raw indices.
- Every primitive emits UV seam hints (texture-ready). Every face carries material slot + part label.
- Network tokenisation: op-type token + params quantised to 64 bins + continuous residual.

Example:
```yaml
object: street_lamp
polyir_version: 1
palette: ["#2B2D42", "#F2C14E", "#8D99AE"]
budget: small
parts:
  - name: base
    color: 0
    ops:
      - prim: {type: cyl, segments: 8, size: [0.5, 0.5, 0.15]}
      - bevel: {edges: top_ring, width: 0.03, segments: 1}
  - name: pole
    parent: base
    color: 0
    ops:
      - prim: {type: cyl, segments: 6, size: [0.08, 0.08, 3.0]}
      - xform: {translate: [0, 0, 0.15]}
      - taper: {axis: z, factor: 0.7}
```

### PolyIR v1 rules (from T2, advisor-reviewed)
- Op params and limits: `polyzero/ir/ops.py`, numbers in `polyzero/configs/default.yaml`. One `prim` per part, first.
- `prim.size` is the full bounding box. Face selectors: top, bottom, side, side_±x, side_±y, all. Edge selectors: top_ring, bottom_ring, ring_N, all.
- `boolean`, `move_verts`, `call`, `merge`, `cull_hidden`, `weld` are rejected as not supported yet.
- No-op `xform` / `taper` are invalid. Canonical form: defaults filled, 4 decimals, parts sorted by name, op order kept.
- CLI: `python -m polyzero.ir validate|canon|convert <in> [out]`.

### Commands
```bash
.venv/bin/python -m pytest                      # ~40 s, includes Blender tests
.venv/bin/python -m polyzero.ir validate|canon|convert in.yaml [out]
.venv/bin/python -m polyzero.blender examples/crate.yaml out/crate.glb out/crate.blend docs/previews/crate.png
.venv/bin/python -m polyzero.blender.parity --count 1000   # ~5 min
```
Limits: parts' names ≤45 characters (Blender cuts names at 63; mirror copies add 18).

### T3 must follow (D18)
- Selection by face normal (`selector_normal_cos`) in the part's local space at that op.
- `taper`/`loopcut` measure along the current bounding box; taper is 1 at the min end, `factor` at the max end.
- `extrude` mode region (default) or individual. Wedge slope rises toward +Y.
- Radial array: copies at i·angle/count if angle is 360, else i·angle/(count−1). Copies stay in the same part (floating check is per part).
- Process parts by tree depth, then name (deterministic order for parity).
- Blender gets JSON: a host runner writes `{program: canonical, config}`; `compile.py` uses stdlib json only.

## 3. Budget tiers
| Tier | Tris | Max parts |
|---|---|---|
| Tiny | 100–500 | 12 |
| Small | 500–2,000 | 24 |
| Medium | 2,000–5,000 | 48 |
| Large | 5,000–10,000 | 96 |
| Huge | 10,000–20,000 | 160 |
Build in quads/n-gons; count tris after triangulation.

## 4. Judge
Hard gates (fail → 0): exports without error; no non-manifold/zero-area faces; no floating parts; within tri budget; within size bounds; no sliver or collapsed faces (rule D21; numbers in config); < 10% tris hidden from all cameras.
Soft terms (weights): shape match 0.30 (multi-view silhouette IoU + depth/normal), semantic match 0.20, economy 0.15, craft 0.15 (symmetry, game-cam silhouette, bevel consistency, grid), taste 0.15 (Bradley–Terry critic), palette 0.05.
Anti-hacking: held-out semantic encoder for eval only; weekly human audit; Judge version pinned per run.

## 5. Repo layout (target)
```
polyzero/
  ir/        schema, validator, canonical form
  kernel/    mesh engine (python ref; rust later)
  render/    hard + soft renderers, camera rig
  blender/   compile.py, export, session recorder add-on
  judge/     gates, soft terms, taste critic
  model/     encoders, core, heads
  search/    MCTS, widening, refinement, repair
  library/   macro mining, exemplar index
  train/     bootstrap, imitation, selfplay, sleep, preference
  bench/     PolyBench, Elo
  configs/   ALL tunable numbers live here
docs/        HANDOFF.md, DECISIONS.md, IMPLEMENTATION.md
tests/
```

---
## 6. M0 — Task List → Implementation Plan → Verification

### Task List
- [x] T0 Environment check (sudo, render/video groups, rocminfo gfx1200, venv, ROCm PyTorch sees GPU, Blender 4.x headless works). Write results to `docs/ENV.md`.
- [x] T1 Repo skeleton + `pyproject.toml` + `configs/default.yaml` + pytest.
- [x] T2 PolyIR schema (pydantic or dataclasses), YAML/JSON load/save, validator, canonical form + hash.
- [x] T3 Python reference kernel: half-edge (or simple indexed) mesh; ops prim, xform, extrude, inset, bevel(1–2 seg), taper, mirror, array, loopcut; semantic selectors; part tree transforms.
- [x] T4 Validity checks: non-manifold, zero-area, flipped normals, floating parts, tri count, bbox, sliver angle.
- [x] T5 `blender/compile.py`: same PolyIR → bpy objects (one per part, palette materials, flat shading) → .blend/.glb.
- [x] T6 Parity (D20): 1,000 programs that build with sound topology; Blender holds the kernel's faces index by index, positions ≤1e-4, seams, GLB triangle count, plus bmesh oracles (manifold, area, volume, normals, `validate()` unchanged).
- [x] T7 5 hand-written example programs (crate, barrel, street lamp, table, sword) + rendered previews.

### Implementation Plan
- Pure Python/numpy kernel first; no GPU needed in M0.
- Blender runs headless: `blender -b --python blender/compile.py -- in.yaml out.glb`.
- Random program generator (for T6) lives in `ir/random_program.py`; reused later by procedural generators.
- Keep every tolerance/limit in `configs/default.yaml`.

### Verification (M0 gate)
- `pytest` green; parity test passes on 1,000 random programs.
- The 5 example objects open in Blender and look correct (Arjun checks visually).

## 7. M1 — next after M0 (summary)
Renderer (PyTorch, camera rig, silhouette/depth/normal/colour/part-ID at 128/512 px) → Judge v0 (gates + shape/economy/craft/palette; semantic via SigLIP) → search-only builder (CMA-ES over params + greedy part addition) → **Gate:** rebuild 20 simple props from renders/images recognisably. Also record Meshy/Tripo baseline (D12).

## 8. Remaining milestones
M2 procedural generators (3 categories) + imitation policy · M3 MCTS + self-play on props (+100 Elo gate) · M4 Library learning (−20% program length) · M5 taste critic, PolyBench, Elo server, public v0.1 · M6 Rust kernel, more categories, organic ops, Imagine step, texture stage design.

---
## 9. Change log (what Claude changed)
- 2026-12-09: Design only. Created docs trio. No code.
- 2026-12-09: T1 skeleton, config, LICENSE. T2 `polyzero/ir` (143 tests pass). Fixed street_lamp example (pole translate 1.65 → 0.15, D18). Added `.claude/agents/advisor.md`. Local `git init` (no remote).
- 2026-12-09: T3 `polyzero/kernel`, T4 `polyzero/judge/checks.py`, `ir/random_program.py`. 274 tests. Known limits: bevel raises on corners with 2+ unselected edges between selected ones (e.g. icosphere); self-intersection inside a part is only guarded for recesses that leave the bounding box (`pierce`); two shells touching at one point after `mirror` is left to the gate; `< 10% hidden tris` gate waits for the M1 renderer.
- 2026-12-09 (pre-M1 #1): measured build time. Before: crate 16 ms, random median 14 ms build + 22 ms check. 80% was `np.cross` in `corner_angles`/`newell`. Replaced with a row-wise `_cross` and vectorised angles in `kernel/mesh.py`: crate 8 ms, random median 7 ms build, 12 ms check. 292 tests pass (incl. Blender). Still above the ~5 ms target; what is left is Python call overhead (`finalize` runs after every op). Rust hot path stays for later (D15).
- 2026-12-09 (pre-M1 #6): parity oracle now compares volume per shell. Shells = edge-connected face groups; bmesh groups its own faces (`parity_worker.shells`), kernel side in `parity._shells`; paired by volume + centroid (not index) in `shells_match`. Replaces the single `bm.calc_volume`. 2 new tests (any order passes; swapped volumes with equal total fail). 294 tests pass.
- 2026-12-09 (pre-M1 #2, D22): `kernel/build.py` `apply` drops empty-selection ops; `_clamped` shrinks too-wide inset/bevel (also the inset inside `extrude`). 5 tests changed to the new rules (empty selection no-op, clamped inset/bevel; the Blender error test now uses a double loopcut → `no_cut`). Failure rate on 300 random programs: 70 (23%), top: bevel_complex_corner 31 (item 3), coincident_faces 12, no_cut 10. Median build 11 ms now because more programs finish and bisection costs extra; `bench/build_time.py` prints the breakdown. Target <10% needs item 3.
- 2026-12-09 (pre-M1 #3): `ops.bevel` now handles corner sectors with 2+ unselected edges: slide along the mean direction of those edges (same width/sine rule as the 1-edge case). Refuses with `bevel_complex_corner` when the edges cancel (sum < 1e-6), spread wider than ~84° from the mean, or when a quad touched by such a corner would bend (> `planar_tol_m`). Too-wide check uses the projection onto each inside edge. Advisor reviewed plan and diff (tests were thin: fixed with a flat-quad case, a bend case, a spread case). Random programs: bevel_complex_corner 29 → 6 of 300; failures 45/300 (15%) in the bench, 12.0% in the parity generator; parity 1,000 programs 0 mismatches. 308 tests pass. Remaining top failures: coincident_faces 12, no_cut 10, fold 5, concave_face 5.
- 2026-12-09 (pre-M1 #4, D23): `judge/checks.py` `self_intersects` (+ `_edges_cross`, `_surfaces_cross`): sweep along the longest axis, per-axis bbox, shared-edge skip, plane prefilter that ignores shared vertices, then edge-pierce and plane-line interval-overlap tests. New config `intersect_tol_m`. First version missed symmetric overlaps (all crossings on edges); the advisor's interval test fixed it. 14 new tests incl. mirrored icospheres, array copies, tip-to-tip ridges, edge-to-edge, edge resting on a face, and the aligned-overlap limit. 319 tests pass; 5 examples clean; 4.2% of 527 buildable random programs fail; 34–43 ms for 5–6k tris.
- 2026-12-09 (pre-M1 #5): two more examples, `examples/well.yaml` (Small, 548 tris, 9 parts) and `examples/watchtower.yaml` (Medium, 2,754 tris, 8 parts), with previews and .blend/.glb in `out/examples`. Both pass every gate including self-intersection and fit their tier; `tests/test_examples.py` now covers 7 examples. Found while writing them: bevel after an individual side extrude is refused (`bevel_complex_corner`, face would bend), so bevel first, then extrude.
- 2026-12-09: T5 `polyzero/blender` (compile, run, preview, parity), T7 `examples/` + `docs/previews/`. Kernel now also refuses `coincident_faces` and recess `pierce`. PyTorch GPU check passed (T0 done).
