# PolyZero — HANDOFF

**Project:** PolyZero — an open-source, AlphaZero-style AI that builds clean, flat-coloured low-poly 3D models in Blender from a text prompt or image, and improves itself by search + self-play. Owner: Arjun (Sharv Studio). Licence: Apache-2.0.
**Design doc (source of truth):** https://claude.ai/artifact/ENcKRehCa5bUKSQ8quniTt (key parts copied into IMPLEMENTATION.md).

## Where we started (9 Dec 2026)
Arjun asked for a small self-evolving AI that builds 3D objects in Blender: low-poly meshes only, flat colours, editable output, better than Claude in this one niche, open source, trainable on his own PC. Design went through 4 critique rounds.

## Where we are now (9 Dec 2026)
- **M0 is built and committed (T0–T7)**: PolyIR, Python kernel, validity checks, Blender compiler, parity test, 5 example objects. 292 tests pass. Parity: 1,000 programs, 0 mismatches. PyTorch 2.14.1 ROCm sees the RX 9060 XT.
- **Advisor gate for M0: PASS** (commit f05137d). **M0 is not closed until Arjun** has done the visual check and reviewed D18/D20/D21.
- **Git:** local repo on `main`, 5 commits on top of GitHub's "Initial commit". Remote `origin` = https://github.com/arjunsinghmehrsort-cell/polyzero.git. **PUSHED 9 Dec 2026** (Arjun ran `git push`; remote `main` = b84a624, includes pre-M1 #1, #6, #2). The Claude GitHub connector is read-only (403 on writes), so pushes stay with Arjun in the Terminal. Arjun gave permission to push. Claude can't type the login, so Arjun runs the push himself (see "Where we left off").
- Author on commits is a placeholder: `Arjun <arjun@users.noreply.invalid>`.

## Where we left off — exact next step
1. **Push to GitHub (Arjun, in the Terminal panel):** the last tries failed (403 = token has no write access; once the token was typed into the Username field). Fix: make a **classic** token with the `repo` scope (GitHub → Settings → Developer settings → Personal access tokens → Tokens (classic)), then
   `cd ~/polyzero && git push -u origin main` — Username `arjunsinghmehrsort-cell`, Password = the token. Then tell Claude, who checks that the 59 files and history are on GitHub.
2. **Revoke the old token** that was pasted into the chat (it is exposed). Never paste tokens into chat.
3. **M1** (renderer → Judge v0 → search-only builder; kill checkpoint D11: rebuild 45 props (D11 judged on the 32 tier 1+2, D26)). Advisor plans it first. Do first the advisor's pre-M1 list (below).

## Advisor's list before M1
**Order (advisor, 9 Dec): 6 (done), 2 (done, D22), 3 (done), 4 (done, D23), 5 (done). **Pre-M1 list is complete. M1 is planned in IMPLEMENTATION.md §7 (D24); M1.1 (renderer on ROCm) is DONE (D25). M1.2 redone (D26: 45 game-asset props in `targets/m1v2/`, T = 0.85, frozen manifest; advisor first said FAIL on hidden triangles, which M1.3 must define by area and calibrate on these props) is DONE. M1.3 (hidden-geometry gate, D27, `judge/hidden.py`) is DONE. M1.4 (Judge v0 soft terms, D28, `judge/soft.py`) is DONE (advisor PASS after two cache fixes). Next step is M1.5 (CMA-ES refinement; add `cma` to pyproject), one step per session.** Item 1 is DONE: build 16→8 ms (crate), `python -m polyzero.bench.build_time`; don't defer `finalize` (changes output). Traps — #6: shells = connected components after weld, match by sorted (volume, centroid). #2: clamp to ~0.45 of the face limit, log a new D-number, empty selection → decide error vs dropped no-op, re-measure failures (<10%). #3: test icosphere + cylinder caps. #4: in judge checks with a broadphase, skip triangle pairs sharing a vertex/edge. #5: new examples must pass #4.
1. ~~Measure kernel build time~~ (done)
2. ~~40.6% of random programs fail to build~~ (done, D22: now 23% in the bench, 17% in the parity generator; parity 1,000 programs 0 mismatches; advisor reviewed, 3 fixes applied). Top remaining: bevel_complex_corner (item 3), coincident_faces, no_cut.
3. ~~Bevel corners with 2+ unselected edges~~ (done: 29 → 6 of 300; kernel failure 15% bench / 12% parity generator; target <10% needs no_cut / coincident_faces work, not required for M1).
4. ~~Self-intersection check inside a part~~ (done, D23).
5. ~~Add one Small and one Medium example~~ (done: well, watchtower).
6. ~~Parity oracle: volume per shell~~ (done; 1,000-program parity: 0 mismatches, PASS).

## Queue for Arjun (needs him, not Claude)
1. Look at `docs/previews/*.png` (now 7, incl. well and watchtower) and open `out/examples/*.blend` in Blender.
2. Review D18, D20, D21 in DECISIONS.md.
3. Pick the git author name/email (change before pushing, or history must be rewritten later).
4. Log out and in once (render/video groups). GPU already works.
5. D12: run 10 of your prompts on Meshy and Tripo free tiers and save the results (M1 baseline).

## Last 10 decisions (full list in DECISIONS.md)
- D12 Baseline: Arjun tests 10 prompts on Meshy/Tripo free tiers.
- D13 All building happens in Claude Code inside the project folder.
- D14 Data: procedural generators first; CC0/CC-BY only, licence per item.
- D15 Python first (PyTorch on ROCm); Rust later only for hot paths.
- D16 Timeline: wk1 M0–M1, wk2–3 M2, wk4–6 M3, wk7–10 M4–M5 (v0.1).
- D17 Opus advisor designs and reviews; Sonnet builds.
- D18 Geometry conventions (prim origin bottom-centre; xform order; mirror copies subtree; Blender gets JSON). **Arjun to review.**
- D19 While Arjun is away: work without waiting; queue what needs permission.
- D20 Parity: Blender runs the same numpy kernel; bmesh is the independent oracle. **Arjun to review.**
- D21 Sliver gate judges authored faces, not triangles. **Arjun to review.**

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
