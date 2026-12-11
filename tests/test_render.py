"""Renderer: GPU (torch) against the independent numpy reference, on every example."""
from pathlib import Path

import numpy as np
import pytest
import torch

from helpers import CFG, needs_blender
from polyzero import ir
from polyzero.kernel import build
from polyzero.render import camera_rig, channels, frame, rasterise, triangle_soup
from polyzero.render import raster_np

EXAMPLES = sorted((Path(__file__).resolve().parents[1] / "examples").glob("*.yaml"))


def scene(path):
    parts = build(ir.load(path), CFG)
    soup = triangle_soup(parts)
    centre, radius = frame(soup["verts"].reshape(-1, 3))
    return soup, camera_rig(CFG, centre, radius)


def test_rig_has_orbit_top_bottom_and_game_views():
    _, views = scene(EXAMPLES[0])
    names = [v["name"] for v in views]
    assert len(views) == CFG["render"]["orbit_views"] + 3
    assert {"top", "bottom", "game"} <= set(names)
    for v in views:  # orthonormal camera basis
        basis = np.array([v["right"], v["up"], v["back"]])
        assert np.allclose(basis @ basis.T, np.eye(3), atol=1e-9)


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda p: p.stem)
def test_torch_matches_numpy_reference(path):
    soup, views = scene(path)
    ref_d, ref_t = raster_np.rasterise(soup, views, 64, CFG)
    d, t = rasterise(soup, views, 64, CFG)
    t = t.cpu().numpy()
    ref_part = np.where(ref_t >= 0, soup["part"][np.maximum(ref_t, 0)], -1)
    part = np.where(t >= 0, soup["part"][np.maximum(t, 0)], -1)
    # coincident surfaces from two parts tie in depth (float32 noise): either winner is right
    tied = np.abs(np.where(np.isinf(d.cpu().numpy()), 0, d.cpu().numpy())
                  - np.where(np.isinf(ref_d), 0, ref_d)) < 1e-5
    assert ((part == ref_part) | tied).mean() >= 0.995
    assert (part == ref_part).mean() >= 0.97
    assert ((t >= 0) == (ref_t >= 0)).mean() >= 0.998  # silhouette
    both = (t >= 0) & (ref_t >= 0)
    assert np.abs(d.cpu().numpy()[both] - ref_d[both]).max() < 1e-3 * 100


def test_torch_cpu_and_gpu_agree():
    soup, views = scene(EXAMPLES[-1])
    dev = [torch.device("cpu")] + ([torch.device("cuda")] if torch.cuda.is_available() else [])
    ids = [rasterise(soup, views, 128, CFG, d)[1].cpu() for d in dev]
    assert all((ids[0] == other).float().mean() > 0.999 for other in ids[1:])


def test_channels_are_consistent():
    soup, views = scene(EXAMPLES[0])
    depth, tri = rasterise(soup, views, 64, CFG)
    ch = channels(soup, depth, tri)
    assert ch["silhouette"].any()
    assert (ch["part"][~ch["silhouette"]] == -1).all()
    assert (ch["normal"][~ch["silhouette"]] == 0).all()
    assert torch.isinf(depth[~ch["silhouette"]]).all()
    top = [i for i, v in enumerate(views) if v["name"] == "top"][0]
    assert ch["silhouette"][top].float().mean() > 0.05


@needs_blender
@pytest.mark.parametrize("name", ["barrel", "well", "watchtower"])
def test_silhouette_matches_blender_workbench(name):
    from polyzero.blender.run import blender_silhouettes
    program = ir.load(next(p for p in EXAMPLES if p.stem == name))
    soup = triangle_soup(build(program, CFG))
    centre, radius = frame(soup["verts"].reshape(-1, 3))
    views = camera_rig(CFG, centre, radius)
    ours = (rasterise(soup, views, 128, CFG)[1] >= 0).cpu().numpy()
    theirs = blender_silhouettes([ir.canonical(program, CFG)], views, 128, CFG)[0]
    iou = (ours & theirs).sum(axis=(1, 2)) / (ours | theirs).sum(axis=(1, 2))
    assert iou.min() >= 0.98, dict(zip((v["name"] for v in views), iou.round(4)))


def test_bucket_sizes_must_be_strictly_increasing():
    """An unsorted list would silently drop triangles (the `size > low_size` filter, D37)."""
    import copy
    soup = triangle_soup(build(ir.load(Path(__file__).parent.parent / "examples" / "crate.yaml"), CFG))
    views = camera_rig(CFG, *frame(soup["verts"].reshape(-1, 3)))
    for bad in ([4, 16, 8], [4, 4, 8], [0, 8], [4.0, 8], [True, 8]):
        cfg = copy.deepcopy(CFG)
        cfg["render"]["bucket_sizes"] = bad
        with pytest.raises(ValueError):
            rasterise(soup, views, 64, cfg, torch.device("cpu"))
