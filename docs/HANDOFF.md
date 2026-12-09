# PolyZero — HANDOFF

**Project:** PolyZero — an open-source, AlphaZero-style AI that builds clean, flat-coloured low-poly 3D models in Blender from a text prompt or image, and improves itself by search + self-play. Owner: Arjun (Sharv Studio). Licence: Apache-2.0.

**Full design doc (source of truth for architecture):** https://claude.ai/artifact/ENcKRehCa5bUKSQ8quniTt
(Key parts are copied into IMPLEMENTATION.md in case the link can't be opened.)

## Where we started (9 Dec 2026)
Arjun asked for a small self-evolving AI that builds 3D objects in Blender. Over one chat it narrowed to:
low-poly meshes only, flat colours (texture later), editable output, better than Claude in this one niche,
open source, trainable on his own PC. Design went through 4 critique rounds (artist, game dev, ML, end user).

## Where we are now
- Design complete (v2, after review). **M0 built** (T0–T7): IR, kernel, checks, Blender compiler, parity, 5 examples. See IMPLEMENTATION.md.
- Waiting on: advisor PASS for the M0 gate, and Arjun's visual check (`docs/previews/*.png`, open `out/examples/*.blend`). Arjun also reviews D18, D20, D21, and picks a git author name/email (repo-local placeholder now).
- Git repo on `main`; remote `origin` = github.com/arjunsinghmehrsort-cell/polyzero (Arjun gave the URL and go-ahead 2026-12-09). Local history sits on top of GitHub's "Initial commit"; Arjun runs `git push -u origin main` himself (no saved login on this PC; Claude never types credentials). Commit only when Arjun asks; never force-push.

## Where we left off — exact next step
**M0 gate, then M1 (renderer → Judge v0 → search-only builder; kill checkpoint D11: rebuild 20 simple props).** Advisor plans M1 first. Arjun does D12 (10 prompts on Meshy/Tripo) around M1. Log out/in once so the `render`/`video` groups apply (GPU already works).

## Last 10 decisions (full list in DECISIONS.md)
- D12 Baseline: Arjun tests 10 prompts on Meshy/Tripo free tiers → PolyBench baseline.
- D13 All building happens in Claude Code inside the project folder.
- D14 Data: procedural generators first; CC0/CC-BY assets only, licence recorded per item.
- D15 Python first (PyTorch on ROCm); Rust later only for proven hot paths (PyO3).
- D16 Timeline: wk1 M0–M1, wk2–3 M2, wk4–6 M3, wk7–10 M4–M5 (v0.1).
- D17 Opus advisor designs and reviews; Sonnet builds.
- D18 Geometry conventions: prim origin bottom-centre; xform scale→rotate→translate; children inherit translate+rotate; part mirror copies subtree; Blender gets JSON. **Arjun to review.**
- D19 While Arjun is away: work without waiting; queue what needs permission.
- D20 Parity: Blender runs the same numpy kernel; bmesh is the independent oracle. **Arjun to review.**
- D21 Sliver gate judges authored faces, not triangles. **Arjun to review.**

## Known issues / risks
- ROCm on RDNA4 (gfx1200) may need a recent ROCm; verify before writing GPU code. CPU fallback must work.
- Claude desktop on Linux is beta.
- Arjun's weekly Claude limit is tight → keep sessions focused, one milestone step at a time.
- Many sites block downloads from cloud sandboxes; asset packs may need manual download.

## Standing rules (Arjun's)
- Simple, actionable solutions over elaborate patterns. Direct, task-focused replies.
- Plans in **Task List → Implementation Plan → Verification** format.
- Read existing files first; minimal diffs. All tunable numbers in ONE config file (`polyzero/config.py` or `configs/*.yaml`), never scattered.
- Keep logic separate from visuals (kernel/judge vs renderer/UI).
- Keep `docs/DECISIONS.md`, `docs/IMPLEMENTATION.md`, `docs/HANDOFF.md` updated every turn of real work.
- Context meter line `Context ~XXK / 300K used, ~YYK left` on every 3rd message and when he asks "context?". Near 300K: finish task, rewrite HANDOFF.md.
- If something was not actually executed, say so plainly (e.g. "Not run (static check only)").
- Don't publish releases / push to public GitHub / activate cloud credits until Arjun says so.
- Datasets: only CC0 or properly licensed CC-BY; record licence per item.

## Working model (D17)
- Sonnet builds: code, commands, tests, docs. Opus `advisor` subagent reviews the plan before each task, helps after 2–3 failures, and gates milestones (no milestone is done without its PASS).
- Ask Arjun before any sudo command and give the exact line to type. Brief report after each task.

## Read order
`HANDOFF.md → DECISIONS.md → IMPLEMENTATION.md → only the code files for the next step`

## M0 gate (2026-12-09)
Advisor ran it on commit f05137d: **PASS** (289 tests; parity 1,000 built / 0 mismatches / 0 topology rejects). **M0 is not closed until Arjun** has done the visual check and reviewed D18/D20/D21.

Advisor's list before M1 (one line each):
1. Measure kernel build time per program (CMA-ES needs thousands of builds); target ~5 ms for a tiny program.
2. 40.6% of random programs fail to build (inset_too_wide 224, empty_selection 153): cheap selection check, clamp inset/bevel width.
3. Bevel corners with 2+ unselected edges (`bevel_complex_corner`, 86/1684).
4. Self-intersection check inside a part (the M1 hidden-triangle gate needs it).
5. Add one Small and one Medium example (all five are Tiny).
6. Parity oracle: compare volume per shell, not per mesh.

## Queue for Arjun (needs them, not Claude)
1. Look at `docs/previews/*.png` and open `out/examples/*.blend` in Blender (crate, barrel, street_lamp, table, sword).
2. Review D18, D20, D21 (advisor decided while away).
3. Pick the git author name/email (repo-local placeholder now: `Arjun <arjun@users.noreply.invalid>`).
4. Log out and in once (render/video groups). GPU already works.
5. D12: run 10 of your prompts on Meshy and Tripo free tiers and save the results (needed for the M1 baseline).
6. Start a new Claude Code session for M1 (this one is near its context limit); `advisor` is then available by name.
