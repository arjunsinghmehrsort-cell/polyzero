# PolyZero on Windows: set up, test, build

This file is written for Claude Code (or a person) on a Windows PC. Follow it in order.
It checks that PolyZero runs on an ordinary PC with no special GPU (D29: low-end PCs).

## Rules while you do this
- Do not push, commit, merge or change branches other than the switch below. Report only.
- Do not type or handle passwords or tokens. If Git asks to sign in, Arjun does it himself in the browser window that opens.
- Do not change code. If something fails, copy the exact error into the report, say what you think causes it, and stop that step.
- Say plainly which steps you did not run.
- Use PowerShell. All commands run from the `polyzero` folder.

## 1. Check the tools
```powershell
py --list
git --version
```
- Need Python **3.11 or newer** (3.12 is safest for PyTorch wheels). If missing: install from python.org (tick "Add to PATH") or `winget install Python.Python.3.12`.
- Need Git. If missing: `winget install Git.Git`.
- Ask Arjun before installing anything.

## 2. Get the code
```powershell
git clone https://github.com/arjunsinghmehrsort-cell/polyzero.git
cd polyzero
git switch wip/m1.6
```
(After the M1.6 advisor PASS the work moves to `main`; then use `git switch main`.)

**A clone made before the `.gitattributes` fix (commit b553d0e) has CRLF line endings** and fails `test_manifest_matches_files`. Pull, then check out again. This throws away uncommitted edits, so commit or stash them first (the ignored `out\` and `.venv` folders are kept):
```powershell
git pull
git rm --cached -r . -q
git reset --hard
git ls-files --eol targets/m1v2 | findstr crlf
```
The last command must print nothing. New clones need none of this.

## 3. Make the Python environment
```powershell
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install --upgrade pip
.venv\Scripts\python -m pip install -e ".[dev]"
```
Then PyTorch. Pick ONE:
- **No NVIDIA GPU (AMD, Intel, or none): CPU build.** This is the low-end-PC case we care about most.
  ```powershell
  .venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
  ```
- **NVIDIA GPU** (`nvidia-smi` works): the CUDA build, e.g.
  ```powershell
  .venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
  ```
PolyZero uses the GPU when PyTorch sees one, and falls back to the CPU by itself.

Check:
```powershell
.venv\Scripts\python -c "import torch, numpy, yaml, cma; print(torch.__version__, torch.cuda.is_available())"
```

## 4. Run the tests
```powershell
.venv\Scripts\python -m pytest -q -p no:warnings
```
- Expected: 0 failures. Without Blender the Blender tests (`test_blender.py` and the 3 Workbench silhouette tests in `test_render.py`) are skipped (that is fine); the skip reason shows the path that was looked for. Blender is found at `tools\blender\blender.exe` or through `POLYZERO_BLENDER`.
- Some tests are slow on a CPU (minutes). Report the last summary line and any failures with their error text.

## 5. Build models from pictures (the M1.6 blind builder)
Count the CPU threads first: `$n = [Environment]::ProcessorCount; $n`. Use 4 threads for the low-end check.

One quick build (about 1–2 minutes):
```powershell
$env:OMP_NUM_THREADS = "4"
.venv\Scripts\python -m polyzero.bench.build_examples --names crate --seeds 0 --threads 4 --save out\win
```
Expected (Linux, same settings): `crate s0 IoU 0.998 PASS parts 4 faces 24 evals 2436/4000`, about 80 s at 4 threads.
The IoU and eval count should match exactly or almost exactly; only the seconds should differ.

All 7 examples, one seed (about 20–30 minutes at 4 threads):
```powershell
.venv\Scripts\python -m polyzero.bench.build_examples --seeds 0 --threads 4 --save out\win
```
Linux results for seed 0 (CPU 4 threads): barrel .968, crate .998, street_lamp .910, sword .980, table .980, watchtower .972, well .915; `GATE 7/7`.
Look for: `GATE n/7`, any `FAIL`, any `CLOCK` flag (a stage stopped on time, not on its eval budget), any `BELOW-FLOOR`.

Optional, five new shapes it never trained on (report only):
```powershell
.venv\Scripts\python -m polyzero.bench.build_examples --set m1v2 --tier1 5 --seeds 0 --threads 4 --save out\win
```
Linux: kite_shield_stand .973, pillory_stocks .982, coat_rack .892, oak_tree .943, saguaro .949.

## 6. Optional: look at a model in Blender
Install Blender 4.5 LTS from blender.org, then:
```powershell
$env:POLYZERO_BLENDER = "C:\Program Files\Blender Foundation\Blender 4.5\blender.exe"
.venv\Scripts\python -m polyzero.blender out\win\crate_s0.yaml out\win\crate.glb out\win\crate.png
```
Open `out\win\crate.png` (or the `.glb` in any 3D viewer, e.g. Windows 3D Viewer).

## 7. Report back to Arjun
Give one short report with:
1. The PC: CPU model, threads, RAM, GPU, Windows version; the `# python ... torch ...` line the bench prints.
2. Step 3 check line.
3. Test summary line, and every failure with its error.
4. Each build line (IoU, PASS/FAIL, evals, seconds) and the `GATE` line; compare with the Linux numbers above.
5. Anything Windows-specific that broke (paths, encoding, install), with the exact error.
6. Which steps you did not run.
