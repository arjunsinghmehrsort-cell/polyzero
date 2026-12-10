# PolyZero — HANDOFF

**Project:** PolyZero — an open-source, AlphaZero-style AI that builds clean, flat-coloured low-poly 3D models in Blender from a text prompt or image, and improves itself by search + self-play. Owner: Arjun (Sharv Studio). Licence: Apache-2.0.
**North star (Arjun + Claude's shared plan, Claude's design):** the best untextured, flat-coloured low-poly 3D model maker — better than Claude and every market tool (Meshy, Tripo, …) in this one niche, hard to beat there — running locally on any PC (D29). Judge every change by: does it make the low-poly output better, or keep it running on any PC?
**Design doc (source of truth):** https://claude.ai/artifact/ENcKRehCa5bUKSQ8quniTt (key parts copied into IMPLEMENTATION.md).

## Where we started (9 Dec 2026)
Arjun asked for a small self-evolving AI that builds 3D objects in Blender: low-poly meshes only, flat colours, editable output, better than Claude in this one niche, open source, trainable on his own PC. Design went through 4 critique rounds.

## Where we are now (11 Dec 2026, overnight, native Linux)
- **M0, pre-M1, M1.1–M1.5 done** (advisor PASS each). **M1.5 is ticked (11 Dec):** continuous refinement (D31, 21/21 ≥ 0.95, min 0.973) + **discrete enumeration as stage E (D36, advisor PASS)**: score every neighbour (segments / array count) once → polish only the ones that gain, best first, ≤ 6 × 40 evals → accept if it beats the incumbent AND a control polish, full gates pass and IoU does not drop. Refine bench 21/21 (same IoUs) with 0 stage-E accepts and 0 time-outs; `--discrete --seeds 0 1 2` recovers 14/15 (the miss, watchtower pole 6→8, is invisible at 128 px). **395 tests pass (~5 min).**
- How the refine works (D31 + D36): graded search fitness → start snap → A joint pose CMA-ES → P adaptive compass → G gradient rounds + P; hidden parts repaired / rolled back and watched; D28 final rule; then stage E. Files: `search/refine.py`, `search/contact.py`, `search/chamfer.py`, `search/discrete.py`; bench `python -m polyzero.bench.refine_examples` (`--discrete` for stage-E recovery).
- Speed (11 Dec, the well): one search eval GPU 0.037 s, CPU 16 threads 0.065 s, CPU 4 threads 0.074 s. **A full-gate check (hidden-geometry gate, 19 views at 512 px) is ~7 s on CPU vs ~0.5 s on GPU** — the CPU rasteriser on big triangles is the D29 bottleneck to look at next.
- **Goal (D29):** PolyZero must run on low-end PCs (weak or no GPU). Prefer light deps, keep CPU paths, measure on CPU too.
- **Planned, not built (D32):** multi-view user input — 1 / 2 / 4 / 6 views; steps + milestone hooks in IMPLEMENTATION.md §8.1.
- **Git:** stage E merged into local `main` (merge commit after the gate; branch `wip/m1.5-stage-e` kept). **Not pushed:** this Linux side has no GitHub credential, so Arjun must push (`./scripts/push_to_github.sh` or from Windows). GitHub `main` is still 45898de; `origin/wip/m1.5-stage-e` is 398f851.
- **Windows side (D33 mode "PC on Windows"):** WSL1 Ubuntu 26.04 set up (`~/polyzero`, `.venv`, torch CPU, Blender 4.5.17). WSL2 blocked until **SVM (AMD-V) is on in the BIOS**. WSL1 is ~8–10× slower than native (0.3 s/eval vs 0.037). **Use native Linux for real runs.**

## Where we left off — exact next step
1. **Before M1.7 (advisor carry-overs, now the next step):** run the refine CPU-only (hide CUDA/HIP: `HIP_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES=`) on watchtower, well, barrel seed 0 and report IoU (D29; time caps decide most runs); also with `OMP_NUM_THREADS=4 ... --threads 4` (weak-PC check) incl. stage E seconds/out-of-time. Count `repair()` and `final()` inside a time cap (watchtower s0: final 32 s, repair 28 s; target final < 30 s). Likely fix for CPU: the hidden-gate rasteriser cost (~7 s per full check on CPU). Ask the advisor before changing the plan. Note: watchtower runs hit the medium search cap, so results depend on machine load (seen tonight: the same run accepted/didn't accept in stage E under the old rule).
2. **M1.6** greedy part addition. **Before M1.6 relies on stage E from noisy states (D36 known limit):** add a bench mode that moves one discrete field AND adds continuous noise; measure missed recoveries; add a guard only if some are missed.
3. Then **M1.7** D11 gate on the 45 targets.
4. **Work modes (D33):** PC when Arjun is here; Colab (`notebooks/colab_polyzero.ipynb`) for heavy runs; a Claude Code cloud session for coding when the PC is off; GitHub is the hand-off (commit + push before switching).

## Queue for Arjun (needs him, not Claude)
0. **Push tonight's work:** local `main` has M1.5 stage E merged (not on GitHub yet). Run `./scripts/push_to_github.sh` (or push `main` and `wip/m1.5-stage-e`).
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
