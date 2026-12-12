"""YAML configuration with `base:` inheritance and `a.b=value` overrides. Paths are relative to the project root."""

from __future__ import annotations

import copy
from pathlib import Path

import yaml


def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in over.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _load_raw(path: Path) -> dict:
    with open(path) as fh:
        raw = yaml.safe_load(fh) or {}
    base = raw.pop("base", None)
    return _merge(_load_raw((path.parent / base).resolve()), raw) if base else raw


def load_config(path: str | Path, overrides: list[str] | None = None) -> dict:
    """Load a config. `root` is set to the parent of the directory holding the file."""
    path = Path(path).resolve()
    cfg = _load_raw(path)
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"override {item!r} must look like key.subkey=value")
        dotted, value = item.split("=", 1)
        node = cfg
        parts = dotted.split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = yaml.safe_load(value)
    cfg["root"] = str(path.parent.parent)
    return cfg


def resolve(cfg: dict, value: str | Path) -> Path:
    p = Path(value)
    return p if p.is_absolute() else Path(cfg["root"]) / p
