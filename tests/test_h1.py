"""H1, the held-out builder set (D40(2)): frozen, valid, distinct, not box-like, and matched to the
45's structure quotas by the same code. Used only for the M1.7-code baseline and the one M1.8 gate run."""
import hashlib
import json
from pathlib import Path

import yaml

from polyzero import ir
from polyzero.bench import heldout

DIR = Path(__file__).resolve().parents[1] / "targets" / "h1"
REF = Path(__file__).resolve().parents[1] / "targets" / "m1v2"


def _props(folder):
    return sorted(p for p in folder.glob("[0-9a-z]*.yaml") if p.stem != "difficulty")


def test_manifest_matches_files():
    listed = dict(line.split()[::-1] for line in (DIR / "MANIFEST.sha256").read_text().splitlines())
    files = sorted(p.name for p in DIR.glob("*.yaml")) + ["features.json"]
    assert len(files) == 34 and sorted(listed) == sorted(files)  # 32 props + difficulty.yaml + features.json
    for name in files:
        assert hashlib.sha256((DIR / name).read_bytes()).hexdigest() == listed[name], f"{name} changed after the freeze"


def test_difficulty_mix():
    tier = yaml.safe_load((DIR / "difficulty.yaml").read_text())
    assert [list(tier.values()).count(d) for d in (1, 2)] == [12, 20] and len(tier) == 32
    assert set(tier) == {p.stem for p in _props(DIR)}


def _style(folder):
    prims, kinds, bad = set(), set(), []
    for path in _props(folder):
        prog = ir.load(path)
        for part in prog.parts:
            if part.parent:
                bad.append(f"{path.stem}/{part.name}: parent")
            for op in part.ops:
                kinds.add(op.kind)
                if op.kind == "prim":
                    prims.add(op.params["type"])
                if op.kind == "array" and op.params["mode"] == "radial" and op.params["axis"] != "z":
                    bad.append(f"{path.stem}/{part.name}: radial array about {op.params['axis']}")
    return prims, kinds, bad


def test_style_matches_the_45():
    prims, kinds, bad = _style(DIR)
    ref_prims, ref_kinds, _ = _style(REF)
    assert bad == []
    assert prims <= ref_prims and kinds <= ref_kinds


def test_set_is_ready_and_matches_its_frozen_quota_table():
    rows, table, ok = heldout.main(["--folder", "targets/h1"])  # also runs the full gates on every prop
    assert ok
    frozen = json.loads((DIR / "features.json").read_text())
    assert frozen["ready"] and frozen["quota_table"] == json.loads(json.dumps(table))
