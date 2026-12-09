# PolyZero — HANDOFF

**Project:** PolyZero — an open-source, AlphaZero-style AI that builds clean, flat-coloured low-poly 3D models in Blender from a text prompt or image, and improves itself by search + self-play. Owner: Arjun (Sharv Studio). Licence: Apache-2.0.
**Design doc (source of truth):** https://claude.ai/artifact/ENcKRehCa5bUKSQ8quniTt (key parts copied into IMPLEMENTATION.md).

## Where we started (9 Dec 2026)
Arjun asked for a small self-evolving AI that builds 3D objects in Blender: low-poly meshes only, flat colours, editable output, better than Claude in this one niche, open source, trainable on his own PC. Design went through 4 critique rounds.

## Where we are now (9 Dec 2026, evening)
- **M0 done** (advisor PASS). **Pre-M1 list done.** **M1.1–M1.4 done, each with advisor PASS:** renderer (D25), 45 game-asset targets in `targets/m1v2/` with T = 0.85 (D26), hidden-geometry gate (D27), Judge v0 soft terms (D28). 366 tests pass.
- **M1.5 (CMA-ES refinement) is IN PROGRESS.** Step 3 speed fix done (D30, advisor PASS): `build(program, cfg, BuildCache(cfg))`, rigid-move score p95 18.7 ms, pose-moved build p95 0.5 ms; 373 tests pass. Also done: `cma` 4.6.0 installed in `.venv` and in `pyproject.toml` (Arjun approved; D29), `polyzero/search/cmaes.py` (ask/tell wrapper, `tests/test_cmaes.py`), `polyzero/search/params.py` (extract / write-back with the advisor's encodings, bounds and nudges, `tests/test_params.py`), `refine:` block in default.yaml. The full advisor plan is in IMPLEMENTATION.md §7 under "M1.5 detailed plan".
- **Goal (D29):** PolyZero must run on low-end PCs (weak or no GPU). Prefer light deps, keep CPU paths, measure on CPU too.
- **Git:** GitHub `main` was pushed by Arjun with `scripts/push_to_github.sh` (wizard: short-lived token, hidden entry, checks the token first, verifies the push). Later commits are local until he runs it again. Author is still the placeholder `Arjun <arjun@users.noreply.invalid>`.

## Where we left off — exact next step (M1.5, follow the plan in IMPLEMENTATION.md §7)
1. ~~Speed fix~~ done (D30).
2. **NEXT: `search/refine.py`**: stages A (poses) / B (per-part blocks) / C (polish), IPOP, snap step for contact and grounding, D28 final-result rule with full gates on the archive. Advisor notes from the D30 gate: one `BuildCache` per cfg (clear `checks._PROFILES`/`_TOUCHES` if cfg changes); check the start program first and use `cache=None` for that run if only the cached build fails (D30 grid case); elites and the final result go through plain `build()` + full gates, and a KernelError there is a rejection. The rigid-move score p95 is 18.7 ms vs a 20 ms budget: thin margin.
3. **Discrete enumeration** (segments, array count ±1).
4. **`bench/refine_examples.py`** (21 runs: 7 examples × seeds 0–2, noise in units, start IoU 0.40–0.88) and pytest (crate + sword, seed 0, ≤ 60 s). Pass: all 21 reach IoU ≥ 0.95 and pass the full gates.
5. Advisor gate → docs → commit. Then M1.6 (greedy part addition) and M1.7 (D11 gate).
- Not measured yet: anything on CPU only (D29). Do it for the Judge and the refinement before M1.7.

## Queue for Arjun (needs him, not Claude)
1. Look at `docs/previews/*.png` and `out/targets2/*.png` (45 targets); open `.blend` files in Blender when you can.
2. Run `./scripts/push_to_github.sh` whenever you want the latest commits on GitHub; delete the token afterwards (and any old ones pasted in chat).
2. Review D18, D20, D21 in DECISIONS.md.
3. Pick the git author name/email (change before pushing, or history must be rewritten later).
4. Log out and in once (render/video groups). GPU already works.
5. D12: run 10 of your prompts on Meshy and Tripo free tiers and save the results (M1 baseline).

## Last 10 decisions (full list in DECISIONS.md)
- D21 Sliver gate judges authored faces. **Arjun to review.**
- D22 Kernel repairs (clamps too-wide widths, drops empty selections).
- D23 Self-intersection gate per part.
- D24 M1 plan; D25 renderer (orthographic, framed from the target).
- D26 45 game-asset targets, T = 0.85, D11 judged on the 32 tier 1+2 props. **Arjun to review** (Claude-written props).
- D27 Hidden-geometry gate (area-based, contact faces excused).
- D28 Judge v0 soft terms; final-result rule picks by IoU, not total.
- D29 Low-end-PC goal; `cma` via a thin wrapper.
- D30 Speed fix: pre-pose build cache; `analyse` kept; known `coincident_faces` grid case (≤ 0.5%).

## Known issues
- Kernel limits: bevel fails on corners with 2+ unselected edges; self-intersection inside a part only guarded for recesses (`pierce`).
- Not in M0: colliders, LODs, FBX export.
- ROCm on RDNA4: GPU works; log out/in still pending. Claude desktop on Linux is beta. Weekly limit is tight: one milestone step per session.

## Standing rules (Arjun's)
- Simple, actionable solutions. Plans in **Task List → Implementation Plan → Verification**.
- Read existing files first; minimal diffs. ALL tunable numbers in `polyzero/configs/default.yaml`.
- Logic separate from visuals. Update DECISIONS.md, IMPLEMENTATION.md, HANDOFF.md every turn of real work.
- Context meter line `Context ~XXK / 300K used, ~YYK left` on every 3rd message and when asked "context?". Near 300K: finish the task, rewrite this file.
- Say plainly when something was not run.
- Datasets: only CC0 or CC-BY, licence recorded. Never force-push. Never type or use credentials/tokens; Arjun does the login himself. No sudo without asking with the exact command. Don't activate cloud credits until Arjun says so.
- Working model: Sonnet builds; Opus `advisor` reviews plans, helps after 2–3 failures, gates milestones (no milestone is done without PASS).

## Read order
`HANDOFF.md → DECISIONS.md → IMPLEMENTATION.md → only the code files for the next step`
