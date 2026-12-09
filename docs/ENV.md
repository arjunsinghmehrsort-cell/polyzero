# PolyZero — ENV (M0 T0)

Checked 2026-12-09.

| Item | Result |
|---|---|
| OS / kernel | Ubuntu 26.04 LTS, 7.0.0-31 |
| CPU / RAM / free disk | 32 threads, 30 GiB, 87 GB free at start |
| sudo | Works (Arjun ran `usermod` himself) |
| Groups | `render` and `video` added; **active only after log out / in** |
| GPU | RX 9060 XT, `rocminfo` shows gfx1200 |
| Python | 3.14.4, venv in `.venv` |
| PyTorch | **PENDING** (2.14.1+rocm7.2, 6.2 GB download) |
| Blender (project) | 4.5.17 LTS in `tools/blender` (checksum verified), Python 3.11, numpy 1.26, **no PyYAML** |
| Blender (system) | 5.3.0 snap; not used |

## Setup from scratch
```bash
python3 -m venv .venv
.venv/bin/pip install -e '.[dev]'
.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/rocm7.2
.venv/bin/python -m pytest
```
Blender: official `blender-4.5.17-linux-x64.tar.xz` from download.blender.org, unpacked to `tools/blender`.

If the PyTorch download keeps restarting, fetch the wheel with `curl -C -` and `pip install` the file.
