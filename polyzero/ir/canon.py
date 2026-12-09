"""Canonical form: one spelling for each program, and its hash."""
import hashlib
import json

from .schema import IRError, Program, to_dict
from .validator import analyse

CANONICAL_VERSION = 1  # bump when the canonical form changes


def canonical(program: Program, cfg=None) -> dict:
    """Defaults filled, numbers rounded, parts sorted by name. Op order is kept."""
    errors, normal = analyse(program, cfg)
    if errors:
        raise IRError("; ".join(errors))
    return to_dict(normal)


def canonical_hash(program: Program, cfg=None) -> str:
    payload = {"canonical_version": CANONICAL_VERSION, "program": canonical(program, cfg)}
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
