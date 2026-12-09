"""The M1 target props are frozen (D24) and must stay valid, distinct and not box-like."""
import hashlib
from pathlib import Path

import pytest

from helpers import CFG
from polyzero.bench import m1_targets

DIR = Path(__file__).resolve().parents[1] / "targets" / "m1"


def test_manifest_matches_files():
    listed = dict(line.split()[::-1] for line in (DIR / "MANIFEST.sha256").read_text().splitlines())
    files = sorted(p.name for p in DIR.glob("*.yaml"))
    assert len(files) == 20 and sorted(listed) == files
    for name in files:
        assert hashlib.sha256((DIR / name).read_bytes()).hexdigest() == listed[name], \
            f"{name} changed after the manifest was frozen"


def test_threshold_is_derived_from_the_set(capsys):
    threshold, over = m1_targets.main()  # also asserts every target passes the hard gates
    assert threshold == pytest.approx(CFG["m1"]["threshold"])
    assert over == []  # a box of the target's own bounding box never reaches T
