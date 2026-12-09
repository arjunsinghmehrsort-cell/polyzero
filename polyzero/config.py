"""Load the tunable numbers from configs/default.yaml."""
from pathlib import Path

DEFAULT_PATH = Path(__file__).parent / "configs" / "default.yaml"


def load_config(path=None) -> dict:
    import yaml  # not available in Blender's Python; pass it a resolved dict there

    with open(path or DEFAULT_PATH, encoding="utf-8") as f:
        return yaml.safe_load(f)
