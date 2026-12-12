# PolyZero — approach log

Every approach we try, with its numbers and verdict, so we learn where the next step should go (D41, Arjun's rule: when an approach is not helping, switch; when stuck, ask the advisor for several different approaches). Newest last within each milestone. "Start IoU" = the decomposition's first program before any search (the 7 tuning examples); gate numbers are full builds.

Verdicts: **kept** (in the builder), **dropped** (tried, made things worse or did nothing), **rejected** (decided against before building), **open** (still being measured).

## M1.8 — builder structure

| # | Approach | Result | Verdict |
|---|---|---|---|
| A1 | All-slab z cut, coarsened to fit the part cap (M1.6/M1.7 builder) | Advisor's root cause: big bodies merged (cake tiers, snowman spheres), open frames left as one part | dropped (replaced by A2) |
| A2 | Binary best-first cuts: one cut at a time, most wrong voxels removed per extra piece | 6 candidate cuts per axis lost the well (start .810); 12 (= try all) fixed it. Neck candidates added for round bodies; the 2-stacked-spheres case still cuts at the wrong height (strict xfail) | kept |
| A3 | Oriented prims: PCA rods/discs as tilted cyl/cone/box in `fit()` | Axis exact, radius +0.3–0.9 voxel. Table s1 fell to .935 (< floor .95): a tilted cyl beat the rail's box by .008 | kept, with A4 |
| A4 | Orientation margin: a tilted fit must beat the axis-aligned one by .03 voxel IoU | Table back to .980–.982; 7 examples 21/21, CPU-4 = GPU | kept |
| A5 | Guarded thin split for tilted thin parts | Not needed: 1.5–2.4-voxel tilted rods already come back as tilted cyls (axis error <= 0.1°) | rejected (no need) |
| A6 | Part economy as a Judge term | Advisor: as a Judge term it acts as a de-facto 6-part cap | rejected (builder-only prune planned instead) |
| A7 | Colour regions as the only start nodes | Start IoU better on barrel .945→.967, sword .826→.867, watchtower .900→.927; worse on table .947→.845, street lamp .783→.720 (colour regions are not prim-shaped: rails + legs spend the part cap on poor fits) | dropped (replaced by A10) |
| A8 | Colour vote needs >= 2 views | Worse: merged the crate's skids into the lid, grew a hoop region on the barrel | dropped |
| A9 | 1-voxel opening per colour (remove colour slivers) | Removed the street lamp's small coloured part; barrel still kept clumps | dropped |
| A9b | Region size threshold relative to the hull (0.5% of hull voxels) | Clean regions on all 7 (barrel wood + 2 hoops, crate body + lid + 2 skids); advisor: the threshold should count seen voxels (0.5% of hull voxels is above the 0.003 small-colour floor) | replaced by A13 |
| A10 | Build both starts (plain and colour regions); the Judge keeps the fitter | Start IoU never below plain: table .947, lamp .783 keep plain; barrel, sword, watchtower take colour. Advisor review: the choice used total fitness, so the crate won on palette alone (6 parts vs 4) | changed (A11–A13) |
| A11 | Interior fill by ray agreement (advisor): along each axis, nearest surface colours before and after must agree | The old nearest-surface fill grew the crate lid into a 40k-voxel pyramid (true lid ~8k); now the lid region is <= 1.5x the true lid (test) | kept |
| A12 | Keep the colour start on the Judge's shape term only (> .002), with no more full-gate failures than plain | 1e-4 margin let the crate keep 6 parts for +.0005 shape; colour starts of sword, watchtower, well had floating pieces (search gates only penalise floating; the start check then cut the sword to 2 parts, .457). With the rule only the barrel keeps colour (.945 -> .960) | kept inside A10 |
| A12b | Region faces count as cut faces (not shaved) at 5% contact instead of 50% | Floating gone, but the hull overshoot stays on every face: sword start .903 -> .791, all 7 worse | dropped |
| A13 | Region size threshold in seen (voted surface) voxels, 0.5% of all seen | Barrel clump 62 seen vs hoops ~2.4k; keeps the lamp bulb (18 of ~2.5k) | kept |
| A14 | Colour boundaries as cut candidates (advisor alternative 1): layers where the seen-surface colour mix changes become extra cut positions, and colour impurity (seen voxels off the piece's majority colour) counts in the cut gain | Start IoU vs plain: barrel .945 -> .969 (5 parts, both colours), well .864 -> .871 (18 -> 15 parts), table shape up, crate/lamp/sword same, watchtower .900 -> .902. Never below plain; better than A10 everywhere. `cut_jump` .3/.5 same; impurity weight 3: watchtower .927 but well .860, so 1 kept | open: default mode, 7 examples on GPU next |
| A15 | **Outline cuts (Arjun's idea, 12 Dec):** work from the uncoloured shape. In each render, outline pixels = silhouette contour, depth jumps between neighbours (> 1.5 voxels: one surface in front of another) and creases (normals turn > 65°, above low-poly facet angles); seen surface voxels on outline pixels are edge voxels; layers where they pile up become cut candidates; the usual gain rule decides | Start IoU (plain / colour cuts / **outline** / both): barrel .945/.969/**.973**/.976, lamp .783/.783/**.793**/.793, sword .826/.826/**.849**/.849, watchtower .900/.902/**.909**/.911, well .864/.871/**.858**/.850, crate and table equal. Mean .892/.897/**.901**/.901. **Identical with every prop recoloured to one colour**: needs no colour, so it also suits one-colour props and later photos. More parts (sword 5 -> 9) | open: GPU check on the 7 next (outline only vs both) |
| A16 | **Start check keeps floating-only parts** (bed regression, 12 Dec): the start check dropped the smallest part on any full-gate failure. On 09_four_poster_bed every start part fails only `floating_part` (carve gaps of ~1 voxel); the drops removed the 4 posts/rails (mirror pairs, smallest) and left the canopy still floating, so the refine's contact term dragged it down: refine IoU .715 -> .512, final .520 (M1.7 .753; same mechanism in M1.7 .69 -> .646, recovered by additions). Rule: if every start failure is in `build.start_keep_codes` [floating_part], keep the start (the refine's start snap / contact term repairs gaps); other failures drop as before. Bed (CPU-4 s0, = GPU): refine .715 -> .805, final **.873** on A16 alone (2379587); **.837** with the colour/outline merge (wip/m1.8-next). Affected: 24 of the 45 + the well (docs/m1_8/start_scan_next.json); those 24 average +.026 (+.013 without the bed), 10 of 24 below their early-run IoU; unaffected 21 average +.001. Candelabra (-.052) is not affected (start check passes): its drop is from the colour/outline merge. Advisor 12 Dec: APPROVE WITH CHANGES (D42) | kept (D42) |

### Queued (advisor alternatives, 12 Dec; ranked by expected value per hour)

| # | Approach | Cheap first test |
|---|---|---|
| Q1 | ~~Crease cuts~~ — done as A15 (Arjun's outline idea covers it) | — |
| Q2 | Depth-error proposals: back-project pixels where the target is nearer than the build, cluster, fit prims as residual candidates (parts 2–3 voxels thick never survive the opened residual) | street_lamp, well: error clusters over the true small parts vs the opened-residual components |
| Q3 | Symmetry-first decomposition: detect x/y mirror (reflected-hull IoU >= .95) or radial symmetry, decompose one half/sector, emit mirror/array ops | reflected-hull IoU on the 7 and the 45 (report only); then table/crate half + mirror vs plain |
| Q4 | Local fine carve at 2x resolution only where the coarse fit error clusters | smallest true part's voxels at 128 vs local 256 on watchtower/well; CPU-4 memory and time |

### Measured on the 45 (regression/report only)
- Steps 1+2 (A2-A4), GPU s0: tiers 1+2 reach 30/32 (M1.7 26), mean IoU .913 (.891), tilted-9 .9425 (.8796). One regression: 09_four_poster_bed .753 -> .520 (open frame; start poor in every version, loss comes later in the search).
