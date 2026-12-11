# PolyZero on Windows: run report (WINDOWS_RUN.md §7)

Run 11 Dec 2026 by Claude Code on Arjun's Windows side of the dual-boot PC, branch `wip/m1.6` at 6ded049, fresh clone in `C:\Users\Arjun\polyzero`. No code was changed. Only this report is committed. The logs stay in the ignored `out\` folder.

## 1. The PC
- CPU AMD Ryzen 9 5950X (16 cores / 32 threads), RAM 31.9 GB, GPU AMD Radeon RX 9060 XT (no NVIDIA, so the CPU PyTorch build), Windows 11 Pro 10.0.26300.
- Bench line: `# python 3.12.10  torch 2.15.0+cpu threads 4 cuda False  Windows-11-10.0.26300-SP0`
- Python 3.12.10 was installed with the Python install manager (`py install 3.12`, approved by Arjun). 3.14.7 was already present and was not used.

## 2. Step 3 check
`2.15.0+cpu False` (plus cma's harmless "Could not import matplotlib.pyplot" warning). `pip install -e ".[dev]"` and the CPU torch install were clean.

## 3. Tests
`4 failed, 432 passed, 5 skipped in 753.55s (0:12:33)` (`pytest -q -p no:warnings`). Neither failure type is a logic bug:
- **`tests/test_targets.py::test_manifest_matches_files`**: `AssertionError: 01_kite_shield_stand.yaml changed after the manifest was frozen` (`7536b0c4…` expected, `2f7989ea…` found). Cause: Git for Windows ships `core.autocrlf=true` (system gitconfig), so every file is checked out with CRLF endings and the bytes change. Converted back to LF, the file hashes to exactly the manifest value `7536b0c4…`. Fix ideas (not applied): a `.gitattributes` line such as `targets/** -text` or `* text=auto eol=lf`, or hash the file with `\r\n` → `\n`, or clone with `git clone -c core.autocrlf=false`.
- **`tests/test_render.py::test_silhouette_matches_blender_workbench[barrel|well|watchtower]`**: `FileNotFoundError: [WinError 2] The system cannot find the file specified` from `subprocess` in `blender_silhouettes`. Cause: Blender is not installed, and unlike `tests/test_blender.py` (which has `skipif(not run.blender_path(CFG).exists())`), this test has no skip guard, so it fails instead of skipping. It would fail the same way on any PC without Blender. On Windows the default path `tools/blender/blender` also lacks `.exe`.

**Fixed in b553d0e + the next commit (11 Dec, advisor-approved):** `.gitattributes` (`* text=auto eol=lf`) keeps LF on Windows, so the byte manifest holds; the test now names a CRLF-only mismatch. A shared `needs_blender` skip guard covers the render-parity tests, and `blender_path` finds `blender.exe` on Windows. Clones made before the fix need the re-checkout in WINDOWS_RUN.md §2.

## 4. Builds (step 5, 4 threads, `OMP_NUM_THREADS=4`)
| Example | Windows | Linux (CPU 4) |
|---|---|---|
| crate s0 | IoU 0.998 PASS, parts 4, faces 24, evals 2436/4000, **131.5 s** | 0.998, 2436/4000, ~80 s |
| barrel s0 | IoU 0.968 PASS, parts 2, faces 28, evals 2775/4000, **270.5 s** | 0.968 |
| street_lamp, sword, table, watchtower, well | **not run**: the full run was stopped after barrel when Arjun switched to Linux | .910 .980 .980 .972 .915 |

- The crate's IoU, eval count, parts and faces match Linux exactly; only the time differs, about 1.6× slower on Windows. The barrel IoU matches too. No `GATE 7/7` line, because the run stopped early (the crate alone printed `GATE 1/1`). No `CLOCK` or `BELOW-FLOOR` flags in the two finished builds.

## 5. Windows-specific problems
- CRLF checkout breaks the frozen sha256 manifest (above).
- The Blender comparison tests don't skip without Blender (above). The default Blender path has no `.exe`.
- pip warned during the editable install: "folders in your working directory with the same name as your package may take precedence during imports". It's harmless here because the folder *is* the package.
- Nothing else: paths, the UTF-8 read of `difficulty.yaml`, `--save out\win` and the threads flag all worked.

**Fixed:** both problems above (see §3). The pip warning needs nothing.

## 6. Not run
- Step 5: street_lamp, sword, table, watchtower and well at seed 0, so no `GATE n/7` line.
- Step 5 optional: the m1v2 tier-1 five-shape set.
- Step 6: Blender viewing (Blender is not installed on Windows).
