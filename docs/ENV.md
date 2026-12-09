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
| PyTorch | 2.14.1+rocm7.2 in `.venv`; sees `AMD Radeon RX 9060 XT`; GPU matmul checked correct |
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

The wheel is 6.2 GB and pip restarted the download when the connection dropped. What worked: `curl -C -` the wheel in a retry loop, check its sha256 (shown on the index page), then
`.venv/bin/pip install ./torch-*.whl --extra-index-url https://download.pytorch.org/whl/rocm7.2` (`triton-rocm` is only on that index).
