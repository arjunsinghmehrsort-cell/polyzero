"""blender_path finds blender.exe on Windows; elsewhere the path is used as given (no Blender needed)."""
from types import SimpleNamespace

from helpers import CFG
from polyzero.blender import run


def test_windows_adds_exe_only_when_the_plain_path_is_missing(monkeypatch, tmp_path):
    plain = tmp_path / "blender-4.5"
    (tmp_path / "blender-4.5.exe").touch()  # with_suffix would have made blender-4.exe
    env = {"POLYZERO_BLENDER": str(plain)}
    monkeypatch.setattr(run, "os", SimpleNamespace(name="nt", environ=env))
    assert run.blender_path(CFG) == tmp_path / "blender-4.5.exe"
    monkeypatch.setattr(run, "os", SimpleNamespace(name="posix", environ=env))
    assert run.blender_path(CFG) == plain
    plain.touch()  # an existing plain path always wins
    monkeypatch.setattr(run, "os", SimpleNamespace(name="nt", environ=env))
    assert run.blender_path(CFG) == plain
