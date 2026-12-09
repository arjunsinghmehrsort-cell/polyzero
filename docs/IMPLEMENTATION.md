# PolyZero — IMPLEMENTATION

Status: **M0 built (advisor PASS); pre-M1 list done; M1 planned (§7), step M1.1 next.** Arjun still to check the previews (7) and review D18/D20/D21/D23/D24.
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

## 7. M1 — Task List → Implementation Plan → Verification (advisor plan, 9 Dec; D24)
Renderer → Judge v0 → search-only builder → **D11 kill gate**. One session per step; riskiest first.

### Task List
- [x] **M1.1 Renderer spike on ROCm (done 9 Dec).** `render/raster.py`: pure-PyTorch hard-edge rasteriser (edge functions per tile, z-buffer by `scatter_reduce(amin)` on packed depth+triangle ID); outputs silhouette, depth, normal, colour, part-ID at 128 and 512 px for the full camera rig (D07). `render/raster_np.py`: numpy CPU fallback, same API. No nvdiffrast/pytorch3d (no supported ROCm/gfx1200 path); meshes ≤10k tris. **Pass:** on the 7 examples GPU vs CPU part-ID agree on ≥99.5% of pixels; silhouette IoU vs a Blender Workbench render ≥0.98; all 10 views at 128 px <15 ms on GPU for the watchtower.
- [x] **M1.2 Target set and the "recognisable" number (done 9 Dec).** 20 Tiny/Small props in `targets/m1/*.yaml`, written by Claude (stool, chest, mailbox, bench, … 1–10 parts), held out: the 7 examples are the only tuning set. Freeze with a sha256 manifest before M1.5. Ground truth = kernel renders. Recognisable = mean silhouette IoU over the orbit views at 128 px ≥ T **and** nearest-target identification correct (the rebuild's best mean IoU is with its own target). T = max(0.85, highest IoU between two different props + 0.05); a single-box baseline must score below T. T goes in `default.yaml`. **Pass:** all 20 pass the hard gates; T recorded.
- [ ] **M1.3 Hidden-triangle gate.** A triangle is visible if, in any rig view, its centroid or a vertex is in frame, faces the camera and its depth ≤ z-buffer + eps (sub-pixel triangles are not counted hidden). **Pass:** 7 examples <10% hidden; a box inside a box fails; a coplanar volume overlap fails (covers the D23 limit); a 0.5 px triangle is not counted hidden.
- [ ] **M1.4 Judge v0 soft terms.** Shape (silhouette IoU + depth L1 + normal), economy, craft, palette; semantic is a stub (None); weights renormalise over present terms. **Pass:** a target scores itself 1.0 on shape; perturbations lower it monotonically; Judge without self-intersection <20 ms.
- [ ] **M1.5 CMA-ES refinement** (`cma`, BSD; add to `pyproject.toml`): continuous params on a fixed program structure, discrete params enumerated. **Pass:** on the 7 examples with randomised params, recovers IoU ≥0.95.
- [ ] **M1.6 Greedy part addition.** Candidates from the residual silhouette (target minus current), try each prim type, CMA-ES each new part, then refine all jointly. Palette = k-means of target colour; part colour = majority colour in its part-ID region. **Pass:** the 7 examples reach ≥T.
- [ ] **M1.7 D11 gate.** `python -m polyzero.bench.m1_gate`, run blind on the 20 targets.

### Implementation Plan
- Logic in `render/`, `judge/`, `search/`; contact sheets in `bench/`, apart from the logic. All numbers (views, resolutions, eps, sigma, T, budgets) in `default.yaml`.
- Inner loop = build (~8 ms) + 128 px render + soft terms. Self-intersection (~40 ms), hidden-triangle gate and 512 px renders only on elites and the final result.
- If the GPU path fails, use the numpy fallback (slow but correct).

### Verification (D11 gate)
- ≥16 of 20 props reach IoU ≥ T, ≥18 of 20 identified correctly, every output passes all hard gates, each prop ≤10 min, `pytest` green. A contact sheet (target vs rebuild) is saved for Arjun (not blocking). **Fail = stop and redesign (D11).** The advisor runs the gate before any PASS.
- Notes: §7's old wording "renders/images" is renders only for the gate (D11). D12 (Meshy/Tripo baseline) stays Arjun's and does not block the gate.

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
- 2026-12-09 (M1.1): `polyzero/render/` = `rig.py` (orthographic rig, D25), `scene.py` (triangle soup), `raster_np.py` (independent per-triangle CPU oracle), `raster.py` (PyTorch; triangles bucketed by pixel bounding box, one `scatter_reduce(amin)` on a packed quantised-depth+id key, runs on ROCm). `blender/silhouette_worker.py` + `run.blender_silhouettes` render Workbench silhouettes. Config `render:`. **Results:** GPU vs numpy part-ID agreement ≥99.5% on all 7 examples once exact depth ties (float32 noise, coincident surfaces, e.g. barrel) are excused; silhouette IoU vs Blender Workbench ≥0.9997 on all 7; 11 views at 128 px = 7.1–8.4 ms, at 512 px = 146–178 ms (large triangles fall into the dense full-image bucket; fine for finals). First dense version took 390 ms: bucketing fixed it. 334 tests pass. `python -m polyzero.bench.render_time` re-measures.
- 2026-12-09 (M1.2): 20 held-out props in `targets/m1/` (stool, chair, mailbox, bench, lantern, mushroom, pine tree, traffic cone, hydrant, goblet, ladder, campfire, signpost, bucket, anvil, candle, birdhouse, mug, gravestone, rocket; 2–5 parts, 36–192 tris), frozen with `MANIFEST.sha256` (a test fails if any file changes). All pass every hard gate incl. self-intersection. `python -m polyzero.bench.m1_targets`: highest cross-prop IoU 0.626 (bucket seen as traffic cone) → **T = max(0.85, 0.626 + 0.05) = 0.85**, recorded as `m1.threshold`; box-of-the-bounding-box baseline max 0.665 (mug) < T; self IoU 1.0. Looks checked on hydrant, anvil, mug (crude but readable). Previews in `out/targets/` (git-ignored). Bounds for step 7: props are Tiny-sized (<200 tris), so the gate tests the search, not large budgets. 336 tests pass.
- 2026-12-09: T5 `polyzero/blender` (compile, run, preview, parity), T7 `examples/` + `docs/previews/`. Kernel now also refuses `coincident_faces` and recess `pierce`. PyTorch GPU check passed (T0 done).
