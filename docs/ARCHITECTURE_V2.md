# PolyZero — Architecture v2 (D34; proposal for Arjun's review, advisor-critiqued)

**Goal:** become the best maker of low-poly, flat-coloured 3D models: props, buildings and vehicles first, then **characters and creatures (rigged, animated)**. It runs locally on any PC (D29), learns by itself, and is built to last 5–10 years. "Best" is the target we measure against (PolyBench vs Meshy/Tripo, D12), not a claim.
**Status:** written 10 Dec 2026, revised after an advisor critique the same day. Nothing here is built yet. **M1 and its D11 kill gate are unchanged.** v2 shapes M2 onward, and characters are a separate track that starts after M3 passes (§7).

---
## 0. The idea in one paragraph
PolyZero writes **programs** (PolyIR) that build models, the way an artist works in Blender. A strict **Judge** checks every result. A small **brain** proposes steps, **search** tries many and keeps the best, and the passing results become training data. The brain then learns to propose what the search found (expert iteration). The parts meant to last are the language, the Judge, the benchmarks and the stored data, which keeps raw Judge measures and versions so it can be rescored later. Any network inside is replaceable and can be retrained from that data. The design does not bet on one network; it bets on a loop that improves whichever network sits in it.

## 1. Design values (every later choice is checked against these)
1. **Programs, not polygons.** Output is an editable recipe with named parts, pivots, clean topology and (for characters) a rig. Mesh generators such as MeshAnything and DeepMesh already produce artist-like meshes. What they lack is the editable history, parts and rig that a game artist needs.
2. **The Judge is the teacher.** Learning only chases verified scores. Every new gate gets attack tests (as in M1.3) before anything trains on it, because self-play exploits every Judge flaw.
3. **Anytime quality.** Fast mode gives a result in seconds, and more thinking gives a better result, never a worse one. A weak PC thinks longer; it is never locked out.
4. **Durable core, swappable brain.** Permanent: PolyIR (versioned), the Judge, PolyBench, the stored data. Plug-ins with fixed interfaces: encoders, networks, search details, kernel implementation.
5. **Learn from what passes.** Search results that pass every gate become training data after simplification (§3.6 L2). Failing programs never become imitation targets.
6. **Low-end first.** Every feature has a CPU path. Speed is measured on a 4-core laptop with no GPU, and the Judge, not the network, is the first bottleneck to fix (§4).
7. **Never ship a worse model.** A new brain ships only if it is not worse beyond its confidence interval in any PolyBench category and significantly better overall (the ratchet).
8. **Style is data, not code.** A new art style is a small adapter plus a macro library plus geometric style statistics, not a core rewrite.

## 2. What lasts vs what gets replaced
| Lasts (5–10 years) | Replaced when something better exists |
|---|---|
| PolyIR language (`polyir_version` + automatic migrations) | Brain network |
| Judge gates, PolyBench (frozen per version, sha256), ratchet | Image/text encoder (SigLIP-class today, frozen) |
| Stored data: (target, simplified program, renders, **raw Judge measures**, Judge/PolyIR/kernel versions, votes) | Search details (PUCT/Gumbel today) |
| Macro libraries (learned skills, per style) | Kernel/renderer (numpy → Rust; a numpy oracle is kept for Blender parity, D20) |
| Export: glb/glTF, .blend, FBX | Runtime (ONNX Runtime today) |

## 3. Components
### 3.1 PolyIR v2 — one language, props and characters
- **Hard-surface layer** (exists): prim, xform, extrude, inset, bevel, loopcut, taper, mirror, array, boolean, move_verts, call.
- **Character layer** (Track C; on paper in M2, built after M3):
  - `skeleton`: a bone tree from a template (biped, quadruped, winged, serpent, multi-leg, custom). Templates include clavicle, pelvis and **twist bones**, and use **standard bone names** (Unity Humanoid / Unreal mannequin mapping) so engine retargeting works. Bone lengths, rest angles and **pose** are continuous parameters. The pose lets the search fit posed reference images; output is always in rest pose.
  - `body`: a loft of n-gon rings (4–8 sides) along the spine with per-ring width and depth (torso, neck, tail, snake body). It has **named socket rings** (shoulder_l, hip_r, neck, tail_root).
  - `limb`: grows out of a socket ring by box-modelling extrusion along a bone chain, so **the character is one welded, manifold shell**. That keeps it compatible with the hidden-geometry (D27) and shell-overlap (D23) gates, which are not weakened. Edge loops are placed automatically at every joint.
  - `membrane`: a wing or fin surface spanning several bone chains.
  - `attach`: for **rigid** parts only (horns, weapons, helmets); a two-bone variant for armour that crosses a joint.
  - Detail: `move_verts` on named rings and loops, symmetric by default; `mirror` swaps L/R bones; palette faces for eyes and mouths; shape keys later.
  - Lattice (D07) is deferred; `sweep` is kept for rigid curved parts.
- **Rig by construction:** each vertex records the bone segment that created it. This is a strong starting point, because the skeleton is never guessed (learned auto-riggers like UniRig and Puppeteer exist for meshes whose skeleton is unknown; ours never are). It is not enough by itself, so the weights get:
  - heat-diffusion smoothing inside joint bands only (shoulder/armpit, hip/crotch);
  - membrane weights blended across the bounding chains;
  - clothing weights (skirts, capes) copied from the nearest body surface;
  - edits after the build (`move_verts`, mirror) keep or swap provenance;
  - normalisation, at most 4 influences per vertex, and per-tier **bone budgets** (extends the D06 tiers).
- Every op ships with a CPU kernel, Blender parity (geometry **and** armature + weights + glb skin export), Judge rules and tests.

### 3.2 Kernel, renderer and Judge speed (the real low-end bottleneck)
- Measured today on 4 cores: Judge score p95 82 ms (rigid moves). **Target: ≤ 10 ms per evaluation on 4 cores before v0.1** (M5).
- The Rust (PyO3) kernel and checks move **before M5**; the numpy kernel stays as the oracle that Blender runs (D20), with parity tests between the two.
- Renderer: CPU tile rasteriser at 64–128 px. An optional integrated-GPU path (wgpu/moderngl) is new renderer code: ONNX Runtime does not rasterise.

### 3.3 Judge v2
- Hard gates (exist): budget, size, grounding, floating, slivers, self-intersection, hidden geometry, topology.
- Character gates (Track C): pose through the standard clips and check:
  - self-intersection **within a volume tolerance** (low-poly linear-blend skinning always clips a little at extreme poses);
  - joint volume (no candy-wrapper or collapse);
  - edge loops at bending joints;
  - readable silhouette at game-camera distance.
  - Foot contact is guaranteed by the IK gait generator, not learned.
- Soft terms:
  - shape (1/2/4/6 views, D32);
  - semantic (encoder);
  - economy;
  - craft;
  - palette;
  - **style** = distance on geometric statistics (segment counts, bevel use, proportions, triangle density, palette) plus the embedding (embeddings alone are weak for flat-colour low-poly);
  - **taste** = a critic trained on human pairwise votes.
- Consensus selection among passing candidates for ambiguous targets (one image, text).

### 3.4 PolyBrain (sized by measurement, not by hope)
- **Inputs:**
  - **part tokens**: each built part encoded once and **cached by its D30 digest**, ≤ 48 tokens;
  - about 64 **canvas tokens** from a tiny CNN over the low-res renders and the difference from the target;
  - a few **condition tokens** (text / image / multi-view embedding, computed once per query; style token).
- A transformer trunk plus a light action decoder. Heads:
  - policy (op, selector, parameter bins);
  - continuous residual;
  - value (final Judge score);
  - stop;
  - blueprint (parts, skeleton template, budget).
- **Sizes:**
  - **Nano**: about 5–15M parameters, int8, CPU. The final size is set by an **M2 latency spike**, judged by batched leaf evaluations per second on 4 cores, not single-call latency.
  - **Base**: about 100–150M, mid GPU.
  - No 1B cloud teacher. **The teacher is Deep search with Base**, and expert iteration distils it into the networks. Cloud credits (D09, 30-day expiry) go to self-play throughput.
- Runtime promised: **ONNX Runtime** (CPU everywhere, GPU where available).
- Blueprint first (parts, skeleton, proportions, budget), then part by part. An external LLM blueprint can be an optional prior; offline is the default.

### 3.5 Search
- Levels: blueprint → blockout → detail → polish.
- PUCT/Gumbel with policy prior and value leaves, transpositions on canonical programs, progressive widening.
- Inner continuous loop: the M1.5 refiner (D31). Repair moves from Judge failures; consensus selection at the end.
- Anytime: Fast / Standard / Deep, or a time limit.

### 3.6 Learning — the flywheel
- **L1 Expert iteration (AlphaZero):** the policy is trained toward search choices and the value toward final scores. Search is distilled into the weights, so each generation starts smarter. Recent CAD work does the same: [GIFT](https://arxiv.org/abs/2603.27448) folds test-time search into the model.
- **L2 Hindsight data, cleaned:** only gate-passing programs, simplified first (dead-op elimination, canonical form, shortest equivalent program by MDL), weighted by Judge score, and capped as a share of each batch against real targets. One render can come from many programs, and the simplest one is the label. ([PLLM](https://arxiv.org/abs/2602.12561) self-trains CAD synthesis from executed programs.)
- **L3 Library learning:** compress solved programs into macros (DreamCoder/Stitch-style, MDL). Props first; character macros (`make_leg`, `dragon_wing`) only once Track C produces characters.
- **L4 Auto-curriculum:** sample targets at the edge of ability (prioritised level replay).
- **L5 Taste:** human pairwise votes train the critic, and the critic reaches the policy through search and expert iteration (one path, no separate DPO on the policy).
- **L6 Style adapters:** a style embedding plus a small LoRA adapter plus a style library, learned from a few examples. How few is to be measured, not promised.
- **L7 Safe continual learning:** a replay buffer of past targets, frozen PolyBench, the ratchet (§1.7), and stored raw measures so old data is **rescored** when the Judge changes.
- **L8 Local "sleep" (optional):** the user's accepted models feed hindsight data, library updates and an adapter fine-tune overnight on their own PC.

### 3.7 Animation (Track C)
- Skeleton templates carry clip sets: idle, walk, run, jump, attack, death.
- Procedural IK gaits for any leg count (phase-offset cycles: dragons, spiders, centipedes).
- Retargeting by standard bone names; mocap/CC0 clips only with a recorded licence.
- Output: glb with armature, weights (≤ 4 per vertex) and clips.

### 3.8 Data (CC0 / CC-BY only, licence per item, D14)
- Procedural generators.
- Kenney, Quaternius (incl. animated characters), Poly Pizza (CC0/CC-BY), Objaverse CC subset.
- Arjun's Blender sessions.
- Self-generated data (L2, with versions and raw measures), human votes.

### 3.9 Personal layer (D35): editing freedom, memory, styles
The goal is that each user feels PolyZero understands them, so they stay because it fits them (earned loyalty), never because they are locked in.

**A. Editing with full freedom** (works even when the AI misunderstands words)
- **Select:** click a part, or paint or lasso an area with a brush or pencil, on any view. The screen selection maps to exact faces and parts through the id buffer the renderer already makes (part id + triangle id per pixel), then to a semantic PolyIR selector (`part: head, faces: region_7`).
- **Say or pick what to do:**
  - remove;
  - remove and patch: the hole is filled and cleaned into a plain, polished surface (cap, bridge loops, then Judge cleanup);
  - add or replace something here ("put a horn here");
  - make bigger or smaller, smooth, flatten, recolour.
  - Both ways work: words only ("remove the left horn"), selection only, or a selection plus words.
- **Every edit is a program edit:** exact, undoable, re-runnable. This is where programs beat mesh generators, which can only regenerate a whole blob. Every edit passes the Judge before it is shown.
- **Every edit is a lesson:** (model before, selection, instruction, model after, accepted or undone) is stored as training data (§C). This is the most valuable personal data there is.

**B. Fix what big AI models get wrong** (flaw-focused training)
- A **flaw catalogue** of where AI 3D generators fail and where players and critics look first:
  - eyes and faces (mushy, uneven, wrong spacing);
  - hands and fingers (fused, missing, wrong count);
  - thin parts (straps, antennae, weapon tips, hair strands) lost or broken;
  - broken symmetry;
  - an invented, wrong back side;
  - messy triangle-soup topology with no edge loops at joints (bad for animation);
  - parts melted together instead of separate;
  - floating bits;
  - wrong scale or pivot.
- Each flaw gets:
  - a **Judge check** (e.g. eye symmetry and spacing within style rules, finger count per style, joint edge loops, thin-part survival);
  - a **PolyBench category**, measured against the Meshy/Tripo baseline (D12);
  - **extra training weight** in the curriculum (L4), so self-play practises exactly these regions.
- The catalogue grows from user edits: the places users fix most often become new checks and practice targets.

**C. Memory: session file → long-term profile** (the AI does not forget the user)
- During a session, a **temporary session log** on the user's PC records commands, selections, accepted and undone results, and chosen styles.
- When the session ends, a **distil step** turns it into:
  1. the **user profile**: a small, readable, editable local file with favourite styles, proportions, palettes, budgets and repeated rules ("thicker legs", "no tiny details", "eyes like this");
  2. a **compact training set** for the optional overnight learning (L8), size-capped.

  Then the session log is **deleted**, so disk use stays small.
- **Ask before remembering:** "Remember this for always, or only for this model?" One bad day must not rewrite the profile. The user can open, edit, export or wipe the profile at any time. It stays private, on their PC.
- Every new session loads the profile first, so PolyZero starts already knowing the user.

**D. Style library: the common game art styles**
- Game art shares common styles. Most games in a style share about 90% of its conventions and add about 10% of their own signature (like most pixel-art games). PolyZero learns the conventions and lets the user add their own signature.
- Each style is a **style card**:
  - proportions (head-to-body ratio, limb thickness);
  - how eyes, faces and hands are built;
  - facet density and edge sharpness;
  - palette rules;
  - triangle budget;
  - silhouette rules.
- A style card is also a PolyIR field, so a whole game can be locked to one style for consistency.
- Start with roughly 30–40 common styles, among them flat-shaded faceted, chibi, retro PS1-era, voxel/blocky, modular kit, stylised mobile RPG, toon, and minimal geometric.
- Examples per style come from our own generators, openly licensed models (Kenney, Quaternius, Poly Pizza, licence per item, D14) and the user's own art. We learn styles and conventions; we do not ingest commercial game assets or reproduce a specific game's look.
- **New styles learn fast:** because it already knows ~40, a new style is usually a mix or small change of known ones (a style adapter plus card edits from a few examples, L6). The user can also build a style from their own drawings or models.

**Interfaces:** profile and style cards are versioned files (§6 rules); edits and sessions feed the same flywheel store as everything else (raw measures + versions).

## 4. Low-end targets (unmeasured goals; 4-core laptop CPU, no GPU)
| Task | Fast | Deep |
|---|---|---|
| Small prop (≤ 500 tris) | ≤ 30 s | ≤ 5 min |
| Building / vehicle (≤ 3k tris) | ≤ 2 min | ≤ 15 min |
| Rigged character (≤ 5k tris), clips checked | ≤ 5 min | ≤ 30 min |

Preconditions: Judge ≤ 10 ms/eval (§3.2) and Nano throughput from the M2 spike. Each row becomes a measured number before it is quoted as a feature.

## 5. Characters — Track C (starts after the M3 pass, with its own kill gate)
1. **C-a:** character-layer kernel ops, Blender parity for geometry + armature + weights, glb skin export, bone budgets.
2. **C-b kill gate (search only, like D11):** rebuild N held-out characters in rest pose to IoU ≥ T_c. The benchmark is held-out Quaternius/Kenney characters frozen by sha256 (like D26) plus a Meshy/Tripo character baseline (both auto-rig humanoids now). Fail = redesign the character layer before going further.
3. **C-c:** deformation gates, procedural gaits, clip sets.
4. **C-d:** creatures (wings via `membrane`, tails, many legs); posed-image targets (pose fitting).
5. **C-e:** faces and expressions (shape keys, palette faces).

The hardest parts are junction deformation (armpits, hips, wing roots) and organic silhouette quality. The low-poly style and building on a skeleton make both tractable, though not easy.

## 6. Future-proofing rules
- Fixed interfaces, replaceable insides. Stored data in an open format with versions and raw measures, so any future network can be trained from it and any future Judge can rescore it.
- PolyBench is frozen per version; new categories are added, never edited.
- New ops come through an op registry: kernel, Blender parity, Judge rules, tests, migration for old programs.

## 7. Milestones (M1 untouched; the props kill gates stay props-only)
- **M1:** unchanged (D11).
- **M2:** props per D16, imitation policy, plus:
  - flywheel logging with raw measures and versions;
  - the **Nano latency spike** (fixes Nano's size);
  - the character-layer spec **on paper only**;
  - multi-view hooks (D32).
- **M3:** props-only self-play (expert iteration, cleaned hindsight, auto-curriculum); **+100 Elo gate unchanged**.
- **Track C** (after the M3 pass): C-a → C-b kill gate → C-c → C-d → C-e (§5).
- **M4:** library learning on props (−20% length), style adapters; character macros once Track C produces characters.
- **Personal layer (D35):** from M2, log every edit and session in the flywheel store and add `style` (style card) to PolyIR on paper; M4 adds the first style cards and the flaw catalogue checks for props; **M5 ships region editing (select + remove/patch/add/replace), the session log → profile distil step and the style picker with v0.1**; character flaw checks (eyes, hands, joints) join Track C.
- **Before M5:** Rust kernel + Judge ≤ 10 ms/eval on 4 cores (numpy oracle kept for parity).
- **M5:** taste critic, PolyBench (props, then characters as Track C delivers; 1/2/4/6 views), ratchet, **v0.1 with Nano on CPU**.
- **M6+:** more categories, texture stage design, local sleep (L8), C-d/C-e if not done.

## 8. Risks and honest limits
- Track C adds months beyond D16; it has its own kill gate so it cannot sink the props product.
- The Judge is the ceiling: every gate needs attack tests before training on it.
- No single network can be promised to stay ahead for 5–10 years. That is reached only through §2 (durable core, stored data, swappable brain).
- All speed numbers in §4 are targets until measured on a 4-core CPU.
