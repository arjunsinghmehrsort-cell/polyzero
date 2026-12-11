# PolyZero — HANDOFF

**Project:** PolyZero — an open-source, AlphaZero-style AI that builds clean, flat-coloured low-poly 3D models in Blender from a text prompt or image, and improves itself by search + self-play. Owner: Arjun (Sharv Studio). Licence: Apache-2.0.
**North star (Arjun + Claude's shared plan, Claude's design):** the best untextured, flat-coloured low-poly 3D model maker — better than Claude and every market tool (Meshy, Tripo, …) in this one niche, hard to beat there — running locally on any PC (D29). Judge every change by: does it make the low-poly output better, or keep it running on any PC?
**Design doc (source of truth):** https://claude.ai/artifact/ENcKRehCa5bUKSQ8quniTt (key parts copied into IMPLEMENTATION.md).

## Where we started (9 Dec 2026)
Arjun asked for a small self-evolving AI that builds 3D objects in Blender: low-poly meshes only, flat colours, editable output, better than Claude in this one niche, open source, trainable on his own PC. Design went through 4 critique rounds.

## Where we are now (11 Dec 2026, overnight, native Linux)
- **M0, pre-M1, M1.1–M1.5 done** (advisor PASS each), **plus the M1.5 carry-overs (D37, advisor PASS)**. M1.5 = continuous refinement (D31) + discrete enumeration stage E (D36): refine bench 21/21 on the GPU (min .973), stage E 0 false accepts, `--discrete` 14/15. **400 tests pass (~4.5 min).**
- **Low-end PC (D29, D37):** the CPU-only refine now passes 3/3 (watchtower/well/barrel seed 0) at 16 AND at 4 threads (.980/.959/.992 and .979/.959/.989). The fix: `render.bucket_sizes` up to 384 (bit-identical output; hidden gate 4–8× faster on CPU, 3–6× on GPU). One full-gate check is now ~1–2 s on CPU (~4 s for a watchtower final check). The D28 final rule is budgeted (safe first, IoU prune, cap 15/30 s as a safety net: final ≤ cap + one check), repair/rollback stop at the search cap. **Results still depend on the clock** (CPU well stops in stage P at .959 vs .974 on GPU) → M1.6 makes eval budgets the main limit.
- How the refine works (D31 + D36 + D37): graded search fitness → start snap → A joint pose CMA-ES → P adaptive compass → G gradient rounds + P; hidden parts repaired / rolled back and watched; budgeted D28 final rule; then stage E. Files: `search/refine.py`, `search/contact.py`, `search/chamfer.py`, `search/discrete.py`; bench `python -m polyzero.bench.refine_examples` (`--discrete` for stage-E recovery; prints final checks/skipped/out-of-time, search overrun, stage-E evals).
- One search eval on the well: GPU 0.039 s, CPU 16 threads 0.053 s, CPU 4 threads ~0.07 s.
- **Planned, not built (D32):** multi-view user input — 1 / 2 / 4 / 6 views; steps + milestone hooks in IMPLEMENTATION.md §8.1.
- **Git:** `main` = d4cfab7 (M1.5 stage E + D37 + push launcher), **pushed to GitHub by Arjun on 11 Dec morning** and verified. M1.6 work is on `wip/m1.6` (local). To push later: in Claude's app run `cd /home/arjun/polyzero && PUSH_BRANCH=main ./scripts/push_to_github.sh` (Run button), or double-click "Push PolyZero to GitHub" on the Desktop.
- **Windows side (D33):** WSL1 Ubuntu 26.04 set up; WSL2 blocked until **SVM (AMD-V) is on in the BIOS**; WSL1 ~8–10× slower than native. **Use native Linux for real runs.**

## Where we left off — exact next step
1. **M1.6 in progress on branch `wip/m1.6`** (plan: `docs/M1.6_PLAN_DRAFT.md` + the binding advisor changes in **D38**). Done: task 1 noisy-state bench (stage E 4/15 from noisy states; advisor: no guard, limit recorded in D36; proposals must pick sensible segment counts). **Step 2 DONE (11 Dec, commits 9a3dd16, 12ffcfa): `judge/blind.py` + `search/carve.py`, 17 tests; the builder carves from 512 px renders (D38(3)).** **Do next, in this order (advisor):** ~~(2) `BlindTarget` (only silhouette/depth/normal/rgb + rig fields + tier; other attributes raise; Judge keeps the real Target in a sealed closure; builder D from the hull box) + `search/carve.py` (64³ grid; silhouette grown by the voxel half-diagonal; depth carving eps 1.5 voxels; components) with tests: ≥ 99% surface containment, hull volume ≤ 1.3× true, self-residual < 0.5%, cube ± 1 voxel;~~ ~~(3) go/no-go spike~~ **DONE 11 Dec: GO, worst 0.770 (street_lamp), see D38.** ~~(4) palette~~ **DONE 11 Dec (exact on 7/7).** Advisor checked the spike (APPROVE WITH CHANGES, done: memory ≤ 150 MB, fingerprint + floors). Step 5a compaction pass DONE (`search/compact.py`). 5b eval budgets in refine and 5c `search/add.py` build loop DONE (crate blind 0.996 PASS). Seed-0 build bench: 5/7 (lamp 0.910, well 0.916 FAIL, structure-limited; see IMPLEMENTATION log). Advisor: the gate is IoU ≥ T = 0.85 (bench fixed; 0.95 was the M1.5 bar) → seed 0 is 7/7 by the gate; lamp/well gap recorded as a known limit (D38). Step 6 DONE: GPU 21/21 ≥ T (15/21 ≥ 0.95), floors recorded. **NEXT →** step 7: `CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=16 python -m polyzero.bench.build_examples --seeds 0 1 2 --threads 16`, same with 4, then `--set m1v2` smoke (report only), regression (21-run refine bench, `--discrete`), then step 8 advisor gate; all per the **binding step-5 rules at the end of D38** (cap_start 75%, compaction pass array/mirror, start gates, eval-budgeted refine, prune, colours, residual loop, budget split 45/40/15; rotated cyls → M1.7). Old step-3 text: **go/no-go spike:** voxel decomposition (slab cuts at > 25% cross-section jumps, trimmed-extent prim fits by voxel IoU, arrays for ≥ 3 alike components, mirror only at x/y = 0 ± 1 voxel) → program with NO search on the 7 examples; any IoU < 0.75 → fix proposals first; (4) palette (unique colours by count; exact recovery on the 7 examples); (5) greedy loop (new-part polish, no control; ≤ 1 voxel overlap; repair once on hidden failure; accept gain + full gates + IoU +0.002; flat hierarchy; joint refine with eval budgets `refine.p_evals`/`g_steps` + tier build budget; stop rules D38(8); then D28/D37 final + stage E); (6) `bench/build_examples` GPU seeds 0–2; (7) CPU 16/4 threads, determinism with a huge clock, 5-target m1v2 smoke; (8) advisor gate 63/63 ≥ T. Regression each time: 21-run bench and `--discrete` 14/15 unchanged. **Open for Arjun/before M1.7 (D38(2)):** the Judge's economy term uses the target's true triangle count (a leak for blind builds): tier-based economy, or report it as a known leak.
2. Then **M1.7** D11 gate on the 45 targets (numbers must state hardware and thread count).
3. **Work modes (D33):** PC when Arjun is here; Colab (`notebooks/colab_polyzero.ipynb`) for heavy runs; a Claude Code cloud session when the PC is off; GitHub is the hand-off.

## Queue for Arjun (needs him, not Claude)
0. Delete the `polyzero-push` GitHub token if not done (github.com/settings/personal-access-tokens).
1. Look at `docs/previews/*.png` and `out/targets2/*.png` (45 targets); open `.blend` files in Blender when you can.
2. Run `./scripts/push_to_github.sh` whenever you want the latest commits on GitHub; delete the token afterwards (and any old ones pasted in chat).
2. Review D18, D20, D21 in DECISIONS.md.
3. Pick the git author name/email (change before pushing, or history must be rewritten later).
4. Log out and in once (render/video groups). GPU already works.
5. D12: run 10 of your prompts on Meshy and Tripo free tiers and save the results (M1 baseline).
8. Read `docs/ARCHITECTURE_V2.md` (D34) and approve or change it; it shapes M2 onward (M1 unchanged).
6. Review D31 (M1.5 as built; the bench start is easier than planned) and say whether discrete enumeration may move to M1.6.
7. Run `./scripts/push_to_github.sh` to push the M1.5 commit when you want it on GitHub.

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
- D34 (proposal) Architecture v2, `docs/ARCHITECTURE_V2.md`: durable core + swappable brain, characters as Track C after M3, Nano sized by measurement, Judge ≤ 10 ms on 4 cores before v0.1. **Arjun to review.**
- D37 CPU speed (render buckets up to 384, identical output) + budgeted D28 final rule (safe first, IoU prune, cap as safety net) + repair/rollback under the search cap (advisor PASS 11 Dec).
- D36 M1.5 stage E discrete enumeration (advisor PASS 11 Dec): score all neighbours → polish the gaining ones by gain → accept vs a control polish, IoU no drop. Known limit + trigger before M1.6.
- D35 Personal layer: region editing (select + remove/patch/add/replace), flaw catalogue (where big models fail), session log → local profile (then deleted), ~30–40 game style cards. Logging from M2, ships with v0.1.
- D31 M1.5 continuous refinement as built (schedule, gradient stage, repair/watch, per-part units, tier time caps, easier bench harness). **Arjun to review.**
- D32 (planned, not built) Multi-view input: user picks 1 / 2 / 4 / 6 views (front; +back; +left/right; +top/bottom). After the M1.7 gate, with image targets. Untextured, flat colours. Steps + milestone hooks in IMPLEMENTATION.md §8.1 — every later milestone (M2, M3, M5, M6) must include its multi-view item. (D31 is reserved for the M1.5 refine decisions.)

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
