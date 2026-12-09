"""Load and save programs as YAML or JSON."""
import json
from pathlib import Path

from .schema import IRError, Program, from_dict, to_dict

YAML_SUFFIXES = (".yaml", ".yml")


def _yaml():
    try:
        import yaml
    except ImportError as e:
        raise IRError("PyYAML is not available here; "
                      "run `python -m polyzero.ir convert in.yaml out.json` first") from e
    return yaml


def _suffix(path):
    suffix = path.suffix.lower()
    if suffix != ".json" and suffix not in YAML_SUFFIXES:
        raise IRError(f"{path}: expected .yaml, .yml or .json")
    return suffix


def _reject_constant(name):
    raise IRError(f"{name} is not allowed")


def load(path) -> Program:
    path = Path(path)
    suffix = _suffix(path)
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError as e:
        raise IRError(f"{path}: not UTF-8 text") from e
    if suffix == ".json":
        try:
            data = json.loads(text, parse_constant=_reject_constant)
        except json.JSONDecodeError as e:
            raise IRError(f"{path}: {e}") from e
    else:
        yaml = _yaml()
        try:
            data = yaml.safe_load(text)
        except yaml.YAMLError as e:
            raise IRError(f"{path}: {e}") from e
    return from_dict(data)


def save(program: Program, path) -> None:
    path = Path(path)
    data = to_dict(program)
    if _suffix(path) == ".json":
        try:
            text = json.dumps(data, indent=2, allow_nan=False) + "\n"
        except (TypeError, ValueError) as e:
            raise IRError(f"{path}: {e}") from e
    else:
        text = _yaml().safe_dump(data, sort_keys=False, default_flow_style=None)
    path.write_text(text, encoding="utf-8")
