"""M1.7 gate bench (advisor plan, D39): counting, identification, verdict, contact-sheet PNG."""
import struct
import zlib

import numpy as np

from helpers import CFG
from polyzero.bench import contact_sheet as CS
from polyzero.bench.m1_gate import need, verdict
from polyzero.bench.m1_targets import ROOT, gallery, identify


def test_need_rounds_before_ceil():
    assert need(0.8, 32) == 26 and need(0.9, 32) == 29
    assert need(0.8, 30) == 24  # 0.8 * 30 = 24.000000000000004 would give 25


def _row(name, tier=1, reach=True, identified=True, failures=(), seconds=100.0, export_ok=True):
    return {"name": name, "tier": tier, "reach": reach, "identified": identified,
            "failures": list(failures), "seconds": seconds, "export_ok": export_ok}


def test_verdict_rules():
    good = [_row(f"p{i}") for i in range(32)]
    assert verdict(good, CFG)["verdict"] == "PASS"
    assert verdict(good + [_row("t3", tier=3, reach=False, identified=False, failures=["x"], seconds=9999)],
                   CFG)["verdict"] == "PASS"  # tier 3 is reported only
    assert verdict(good[:-1] + [_row("bad", failures=["floating"])], CFG)["verdict"] == "KILL"
    assert verdict(good[:-1] + [_row("bad", export_ok=False)], CFG)["verdict"] == "KILL"
    assert verdict(good[:-1] + [_row("slow", seconds=601)], CFG)["verdict"] == "FAIL-time"
    miss = [_row(f"m{i}", reach=False) for i in range(7)]
    assert verdict(good[:25] + miss, CFG)["verdict"] == "KILL"  # 25 < 26
    assert verdict(good[:26] + miss[:6], CFG)["verdict"] == "PASS"
    assert verdict(good, CFG, exported=False)["verdict"].startswith("INCOMPLETE")


def test_examples_identify_themselves_and_a_tie_does_not():
    gal = gallery(CFG, ROOT / "examples")
    assert len(gal) == 7
    for name, g in gal.items():
        ok, ious, _, margin = identify(g["soup"], gal, name, CFG)
        assert ok and ious[name] > 0.99, (name, margin)
    twin = dict(gal, crate_copy=gal["crate"])
    ok, _, runner, margin = identify(gal["crate"]["soup"], twin, "crate", CFG)
    assert not ok and runner == "crate_copy" and margin == 0


def test_png_decodes_to_the_right_size(tmp_path):
    img = np.zeros((7, 11, 3), np.uint8)
    img[2, 3] = (10, 20, 30)
    CS.write_png(tmp_path / "a.png", img)
    data = (tmp_path / "a.png").read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    w, h = struct.unpack(">II", data[16:24])
    assert (w, h) == (11, 7)
    n = struct.unpack(">I", data[33:37])[0]
    raw = zlib.decompress(data[41:41 + n])
    assert len(raw) == h * (1 + 3 * w)
    assert raw[2 * (1 + 3 * w) + 1 + 3 * 3: 2 * (1 + 3 * w) + 1 + 3 * 3 + 3] == bytes([10, 20, 30])
