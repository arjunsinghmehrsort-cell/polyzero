# PolyZero — HANDOFF

**Project:** PolyZero — an open-source, AlphaZero-style AI that builds clean, flat-coloured low-poly 3D models in Blender from a text prompt or image, and improves itself by search + self-play. Owner: Arjun (Sharv Studio). Licence: Apache-2.0.
**North star (Arjun + Claude's shared plan, Claude's design):** the best untextured, flat-coloured low-poly 3D model maker — better than Claude and every market tool (Meshy, Tripo, …) in this one niche, hard to beat there — running locally on any PC (D29). Judge every change by: does it make the low-poly output better, or keep it running on any PC?
**Design doc (source of truth):** https://claude.ai/artifact/ENcKRehCa5bUKSQ8quniTt (key parts copied into IMPLEMENTATION.md).

## Where we started (9 Dec 2026)
Arjun asked for a small self-evolving AI that builds 3D objects in Blender: low-poly meshes only, flat colours, editable output, better than Claude in this one niche, open source, trainable on his own PC. Design went through 4 critique rounds.

## Where we are now (10 Dec 2026, late)
- **M0, pre-M1, M1.1–M1.4 done** (advisor PASS each). **M1.5 continuous refinement done (D31, advisor PASS): 21/21 bench runs reach IoU ≥ 0.95 with every full gate, min 0.973, 17 runs ≥ 0.99.** M1.5 checkbox stays open only for discrete enumeration. 386 tests pass (~4.5 min).
- How the refine works (D31): graded search fitness (contact gap as a slope) → start snap → A joint pose CMA-ES → P adaptive compass → G gradient rounds on a multi-view silhouette chamfer (`search/chamfer.py`) + P again; hidden parts are repaired in place, else rolled back and "watched". Files: `search/refine.py`, `search/contact.py`, `search/chamfer.py`; bench `python -m polyzero.bench.refine_examples`.
- **Goal (D29):** PolyZero must run on low-end PCs (weak or no GPU). Prefer light deps, keep CPU paths, measure on CPU too.
- **Planned, not built (D32):** multi-view user input — 1 / 2 / 4 / 6 views; steps + milestone hooks in IMPLEMENTATION.md §8.1. Every later milestone must include its multi-view item.
- **Git:** GitHub `main` = 45898de (D35, everything up to here is pushed). **Stage E work in progress is on branch `wip/m1.5-stage-e`** (not merged; one test fails, see below). Author is still the placeholder `Arjun <arjun@users.noreply.invalid>`.
- **Windows side (10 Dec evening session, D33 mode "PC on Windows"):** this PC dual-boots. On Windows, WSL1 Ubuntu 26.04 is set up (`~/polyzero`, `.venv` via `uv`, torch 2.15.0+cpu, Blender 4.5.17 in `tools/blender`). WSL2 is blocked: **SVM (AMD-V) is off in the BIOS**; turn it on to get WSL2 (`wsl --set-version Ubuntu 2`). WSL1 quirks: Ubuntu 26.04's GNU tar/dpkg fail (`openat2` missing), so `apt install` does not work there; Blender's missing `libSM`/`libICE` were unpacked from `.deb`s into `tools/blender/lib`. WSL1 is ~10× slower than native for the test suite (54 tests in 9 min, all passed, then stopped). git push from Windows/WSL uses a token stored in Windows Credential Manager for this repo only. **Use native Linux for real runs.**

## Where we left off — exact next step
1. **Finish stage E (discrete enumeration, D36) on branch `wip/m1.5-stage-e`.** Built: `polyzero/search/discrete.py`, wired into `search/refine.py` after `final()`, config `refine.enum`, tests `tests/test_discrete.py`, bench `refine_examples --discrete` and new columns (repair s, pre/post-E IoU, accepts, E s), `--threads N`. Advisor approved the plan (changes applied, recorded in D36).
   **First result (WSL1, CPU only):** 4/5 tests pass (fields, neighbours, segments, **exact target → zero accepts**); `test_well_stone_count_returns_to_12` FAILS: `out_of_time` after 2 tries. Cause: fields go largest part first, so `wall` (segments 12: neighbours 10 and 16, 100-eval polish each at ~0.3 s/eval) uses the whole 60 s small-tier cap before `stones` is reached. Not yet run: `test_well_wall_segments_return_to_12`, `test_same_seed_gives_the_same_program`.
   **Do next:** (a) on native Linux run `pytest tests/test_discrete.py -x --durations=0` and measure s/eval; (b) fix the budget: score EVERY neighbour of every field unpolished first (1 eval each), then polish in order of unpolished fitness gain (best first) until the cap, instead of field-by-field; consider polish evals 100 → 40; ask the advisor before changing the plan; (c) full `pytest` (expect 386 + new tests green); (d) bench `python -m polyzero.bench.refine_examples` (21 runs, must stay 21/21 ≥ 0.95, **every accept is a false accept** since starts have the target structure) and `--discrete --seeds 0 1 2`; (e) advisor gate → tick M1.5 → merge the branch into `main` (no force-push).
2. **Before M1.7 (advisor carry-overs):** run the refine CPU-only (hide CUDA) on watchtower, well, barrel seed 0 and report IoU (D29; the time caps decide most runs, CPU is 2–3× slower); count `repair()` and `final()` inside the time cap (watchtower final phase 33 s vs < 30 s target). `Result.repair_seconds` / `final_seconds` are now printed by the bench; for the weak-PC check also run with `OMP_NUM_THREADS=4 ... --threads 4` (advisor: a 32-thread 5950X is not a low-end PC). Compare CPU vs GPU by pass count, min IoU and time spread, not run by run.
3. Then **M1.6** greedy part addition, then **M1.7** D11 gate on the 45 targets.
4. **Work modes (D33):** PC when Arjun is here; Colab for heavy runs and a Claude Code cloud session for coding when the PC is off; GitHub is the hand-off (commit + push before switching). **Colab** (Arjun's free T4 / CPU): `notebooks/colab_polyzero.ipynb` (open from GitHub in Colab, set MODE, run all). Good for the CPU-only (weak PC) check and for runs while this PC is busy; not faster than this PC for M1 work (2 vCPUs vs 16 cores). First CPU-only point: sword s0 same result, 100 s vs 49 s on the GPU here.

## Queue for Arjun (needs him, not Claude)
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
