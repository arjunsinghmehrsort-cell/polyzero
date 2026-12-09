# PolyZero — HANDOFF

**Project:** PolyZero — an open-source, AlphaZero-style AI that builds clean, flat-coloured low-poly 3D models in Blender from a text prompt or image, and improves itself by search + self-play. Owner: Arjun (Sharv Studio). Licence: Apache-2.0.

**Full design doc (source of truth for architecture):** https://claude.ai/artifact/ENcKRehCa5bUKSQ8quniTt
(Key parts are copied into IMPLEMENTATION.md in case the link can't be opened.)

## Where we started (9 Dec 2026)
Arjun asked for a small self-evolving AI that builds 3D objects in Blender. Over one chat it narrowed to:
low-poly meshes only, flat colours (texture later), editable output, better than Claude in this one niche,
open source, trainable on his own PC. Design went through 4 critique rounds (artist, game dev, ML, end user).

## Where we are now
- Design complete (v2, after review). **M0 in progress:** T1 and T2 done (`polyzero/ir`, 143 tests pass).
- T0: all checked except ROCm PyTorch (see `docs/ENV.md`).
- Local git repo on `main` (2026-12-09). No remote. Commit only when Arjun asks; never push without their say.

## Where we left off — exact next step
**M0 T3: Python reference kernel.** Send the plan to the advisor first; rules T3 must follow are in IMPLEMENTATION.md §2.
- Finish T0: PyTorch GPU check, update `docs/ENV.md`.
- Then T4 validity checks → T5 Blender compiler → T6 parity → T7 examples.

## Last 10 decisions (full list in DECISIONS.md)
- D06 Triangle budget tiers 100–20,000 (Tiny/Small/Medium/Large/Huge), budget is an input.
- D07 Review fixes adopted: camera rig, cleanup + organic ops, Imagine step, style/palette lock, pivots/colliders, Gumbel search, keep-rate metric.
- D08 Build on Ubuntu (his desktop). Windows is a fallback only.
- D09 M0–M2 on home PC; AMD Developer Cloud credits only from M3. Do not activate credits earlier (30-day expiry).
- D10 No multi-account credit farming. Friends join as real contributors with their own accounts.
- D11 Kill checkpoints: M1 must rebuild 20 simple props; M3 must beat M2 by +100 Elo.
- D12 Baseline: Arjun tests 10 prompts on Meshy/Tripo free tiers → PolyBench baseline.
- D13 All building happens in Claude Code inside the project folder.
- D14 Data: procedural generators first; CC0/CC-BY assets only, licence recorded per item.
- D15 Python first (PyTorch on ROCm); Rust later only for proven hot paths (PyO3).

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
