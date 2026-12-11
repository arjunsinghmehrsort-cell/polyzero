# PolyZero — HANDOFF

**Project:** PolyZero — an open-source, AlphaZero-style AI that builds clean, flat-coloured low-poly 3D models in Blender from a text prompt or image, and improves itself by search + self-play. Owner: Arjun (Sharv Studio). Licence: Apache-2.0.
**North star (Arjun + Claude's shared plan, Claude's design):** the best untextured, flat-coloured low-poly 3D model maker — better than Claude and every market tool (Meshy, Tripo, …) in this one niche, hard to beat there — running locally on any PC (D29). Judge every change by: does it make the low-poly output better, or keep it running on any PC?
**Design doc (source of truth):** https://claude.ai/artifact/ENcKRehCa5bUKSQ8quniTt (key parts copied into IMPLEMENTATION.md).

## Where we started (9 Dec 2026)
Arjun asked for a small self-evolving AI that builds 3D objects in Blender: low-poly meshes only, flat colours, editable output, better than Claude in this one niche, open source, trainable on his own PC. Design went through 4 critique rounds.

## Where we are now (11 Dec 2026, night, native Linux)
- **M1.7 D11 kill gate: PASS (advisor PASS), at the boundary.** One blind attempt on all 45 (GPU, 1.6 h).
  - Tiers 1+2: reach **26/32** (need 26), identified **31/32** (need 29), 0 gate/export failures, max 271 s/prop.
  - 38_grindstone passed by 3e-5 (≈ 1 pixel).
  - The 27 props never seen in smoke reach 21/27 = 77.8% (< 80%, not gated).
  - Contact sheets: shapes right, structure often wrong (tilted thin parts lost, open frames filled, small colour parts lost, ~1.5–2× parts). D39 (f)–(h).
  - Evidence: `docs/m1_gate/`.
  - Merged to local `main`, tag `m1.7`.
- **M0, pre-M1, M1.1–M1.6 done** (advisor PASS each). **M1.6 = blind build from renders** (D38): carve the target hull from 512 px renders → best-first slab decomposition → compaction (arrays/mirrors) → eval-budgeted refine → prune → residual additions → final refine + stage E. Gate 63/63 ≥ T (7 examples × seeds 0–2 × GPU / CPU-16 / CPU-4), step-8 advisor PASS on 1619335 (D38 lists 4 deviations as built). Regression: refine bench 21/21, `--discrete` 14/15. **451 tests pass (~6 min).**
- **Low-end PC (D29, D37):** CPU-4 runs give the same results as the GPU run for run (eval budgets, not the clock, end the search), except 43_burger in the M1.7 check (refine clock backstop, D39 f; fix = D40(1)). Windows 11 CPU-only run (WINDOWS_REPORT.md) matched Linux; its two test problems are fixed (`.gitattributes` LF, `needs_blender` skip guard, `blender.exe`).
- Files: builder `search/add.py` (+ `carve.py`, `decompose.py`, `compact.py`, `palette.py`), refine `search/refine.py` (+ `discrete.py`, `contact.py`, `chamfer.py`), Judge `judge/soft.py`, `judge/blind.py`. Benches: `python -m polyzero.bench.build_examples [--seeds 0 1 2] [--threads 4]`, `python -m polyzero.bench.refine_examples [--discrete]`.
- **Planned, not built (D32):** multi-view user input (1/2/4/6 views), after M1.8 (D40). **Later ideas (Arjun, 11 Dec, after M3, not now):** a family of narrow models (mesh → texture → animation → coding, e.g. a Godot-first game-code model) and an app to publish niche models; Arjun has ~3–5 months (last semester).
- **Git:** `main` (local) = M1.7 merge + tags `m1.6`, `m1.7-gate`, `m1.7`; GitHub `main` is still d4cfab7 (nothing pushed). Post-gate work on `wip/m1.8` (local). To push: in Claude's app run `cd /home/arjun/polyzero && PUSH_BRANCH=main ./scripts/push_to_github.sh` (Run button), or double-click "Push PolyZero to GitHub" on the Desktop; tags: `git push origin m1.6 m1.7-gate m1.7` after.
- **Windows side (D33):** native Windows works for CPU runs (WINDOWS_RUN.md); WSL2 needs SVM in the BIOS. Use native Linux for real runs.

## Where we left off — exact next step
Plan D40 (advisor, M1.7 gate review). Branch `wip/m1.8` from `main`. In order:
1. ~~Burger clock fix~~ **DONE** (7c80ae5): `s_per_eval_cpu4` 0.17; re-check passed (CPU-4 burger 3500 evals .939, no CLOCK; GPU byte-identical; pytest 453).
   - Also done: H1 tooling (`bench.target_features`, `bench.heldout`), `m1_gate --set h1`, M1.8 step 0 metrics (cIoU, part ratio; 45 baseline in `docs/m1_gate/gpu_s0_step0_metrics.json`).
2. **Held-out set H1** (D40(2)):
   - The advisor approved the quotas and list with changes (D40 i–ix).
   - **A fresh subagent is writing it now; Claude must not open H1 files, previews or baseline sheets until the M1.8 verdict.**
   - Write 32 props (12 tier 1 + 20 tier 2) in `targets/h1/`.
   - Hard gates on the true programs, distinctness on the 77-prop gallery, sha256 manifest, freeze.
   - Never used for development.
3. **H1 baseline** with the frozen `m1.7-gate` code (`git worktree` at the tag), GPU seed 0, report only (~1.5 h).
4. **M1.8 "builder structure"** (D40(4)), time-boxed to 2 sessions:
   - Plan, then advisor review, then code.
   - Report-only metrics first.
   - Then rotated prims → colour-aware decomposition → part economy → open frames.
   - Bar pre-registered before code.
5. **STOP before M2.** It needs Arjun: approve D34 (`docs/ARCHITECTURE_V2.md`) and pick the 3 generator categories. D32 multi-view is optional after M1.8 (logic + rendered-view bench only).
6. **Work modes (D33):** PC when Arjun is here; Colab (`notebooks/colab_polyzero.ipynb`) for heavy runs; a Claude Code cloud session when the PC is off; GitHub is the hand-off.

## Queue for Arjun (needs him, not Claude)
- **New 11 Dec night, read first:** D11 passed **at the boundary**.
  - Grindstone passed by +3e-5; the 27 unseen props reach 21/27 = 77.8%.
  - Look at the 3 contact sheets: `docs/m1_gate/gpu_s0_sheet_tier1.png`, `…tier2.png`, `…tier3.png` (columns: target game view, target front, rebuild game view, rebuild front).
  - Then review D40, the post-gate plan: fix builder structure on a fresh held-out set before M2.
- **Needed before M2 (Claude stops there):** approve or change D34 / `docs/ARCHITECTURE_V2.md`, and pick the 3 generator categories for M2 (e.g. the props your game needs first).
- Push `main` + tags `m1.6 m1.7-gate m1.7` when you want them on GitHub.
- 11 Dec: review D39 (Claude/advisor decided the economy leak: tier-based economy for blind builds, one-line undo).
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
- D40 Post-gate plan (advisor): burger clock fix, held-out H1 (32 props, frozen), H1 baseline, M1.8 builder structure (rotated prims, colour-aware split, part economy, open frames) with a pre-registered bar; stop before M2.
- D39 M1.7 gate protocol (pre-registered) + **result: PASS at the boundary** (26/32, 31/32; deviations f–h).
- D38 M1.6 blind build (advisor PASS 11 Dec, 63/63; deviations recorded).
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
