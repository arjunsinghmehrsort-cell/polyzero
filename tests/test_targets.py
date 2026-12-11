"""The M1 target props (v2, D26) are frozen and must stay valid, distinct and not box-like."""
import hashlib
from pathlib import Path

import pytest
import yaml

from helpers import CFG
from polyzero.bench import m1_targets

DIR = Path(__file__).resolve().parents[1] / "targets" / "m1v2"


def test_manifest_matches_files():
    listed = dict(line.split()[::-1] for line in (DIR / "MANIFEST.sha256").read_text().splitlines())
    files = sorted(p.name for p in DIR.glob("*.yaml"))
    assert len(files) == 46 and sorted(listed) == files  # 45 props + difficulty.yaml
    for name in files:
        data = (DIR / name).read_bytes()
        if hashlib.sha256(data).hexdigest() == listed[name]:
            continue  # the freeze is on raw bytes; a CRLF-only change still fails below
        if hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest() == listed[name]:
            pytest.fail(f"{name}: line endings changed (CRLF). Check out again with the repo's "
                        ".gitattributes (eol=lf) or core.autocrlf=false; see docs/WINDOWS_RUN.md")
        pytest.fail(f"{name} changed after the manifest was frozen")


def test_difficulty_mix():
    tier = yaml.safe_load((DIR / "difficulty.yaml").read_text())
    assert len(tier) == 45
    assert [list(tier.values()).count(d) for d in (1, 2, 3)] == [12, 20, 13]
    assert set(tier) == {p.stem for p in DIR.glob("[0-9]*.yaml")}


def test_set_is_distinct_and_not_box_like(capsys):
    threshold, over = m1_targets.main()  # also asserts every prop passes the hard gates
    assert threshold == pytest.approx(CFG["m1"]["threshold"])
    assert over == []  # a box around a prop's own bounding box never reaches T
    out = capsys.readouterr().out
    assert "identification (target j scores best against itself): 45 / 45" in out
    cross = float(out.split("highest cross-prop IoU ")[1].split()[0])
    assert cross <= 0.80  # size-normalised; keeps T at the 0.85 floor
