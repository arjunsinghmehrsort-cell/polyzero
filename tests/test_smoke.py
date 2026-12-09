import importlib
import subprocess
import sys

import pytest

from polyzero.config import load_config

SUBPACKAGES = ["ir", "kernel", "render", "blender", "judge", "model",
               "search", "library", "train", "bench"]


@pytest.mark.parametrize("name", SUBPACKAGES)
def test_subpackage_imports(name):
    importlib.import_module(f"polyzero.{name}")


def test_budget_tiers_match_d06():
    tiers = load_config()["budget_tiers"]
    got = {k: (tuple(v["tris"]), v["max_parts"]) for k, v in tiers.items()}
    assert got == {
        "tiny": ((100, 500), 12),
        "small": ((500, 2000), 24),
        "medium": ((2000, 5000), 48),
        "large": ((5000, 10000), 96),
        "huge": ((10000, 20000), 160),
    }


def test_ir_imports_without_yaml_numpy_or_torch():
    # Blender's Python has no PyYAML.
    code = ("import sys\n"
            "for m in ('yaml', 'numpy', 'torch'): sys.modules[m] = None\n"
            "import polyzero.ir")
    subprocess.run([sys.executable, "-c", code], check=True)
