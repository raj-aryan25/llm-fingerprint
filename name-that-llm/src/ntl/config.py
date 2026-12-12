"""YAML configuration with `base:` inheritance and `a.b.c=value` command-line overrides."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml


class Cfg(dict):
    """A dict with attribute access; nested dicts are wrapped on the way out."""

    def __getattr__(self, key: str) -> Any:
        try:
            value = self[key]
        except KeyError:
            raise AttributeError(key) from None
        return value

    def __setattr__(self, key: str, value: Any) -> None:
        self[key] = value

    def get_path(self, dotted: str, default: Any = None) -> Any:
        node: Any = self
        for part in dotted.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node


def _wrap(obj: Any) -> Any:
    if isinstance(obj, dict):
        return Cfg({k: _wrap(v) for k, v in obj.items()})
    if isinstance(obj, list):
        return [_wrap(v) for v in obj]
    return obj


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
    if base:
        raw = _merge(_load_raw((path.parent / base).resolve()), raw)
    return raw


def load_config(path: str | Path, overrides: list[str] | None = None) -> Cfg:
    """Load a config file. `base: other.yaml` is merged underneath it.

    A member set to `null` in the child config is removed, so a small config can inherit
    from the default one and drop the heavy members.
    """
    path = Path(path).resolve()
    raw = _load_raw(path)
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"override {item!r} must look like key.subkey=value")
        dotted, value = item.split("=", 1)
        node = raw
        parts = dotted.split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = yaml.safe_load(value)
    members = raw.get("members") or {}
    raw["members"] = {k: v for k, v in members.items() if v is not None}
    cfg = _wrap(raw)
    cfg["_root"] = str(path.parent.parent)  # project root = parent of configs/
    return cfg


def resolve(cfg: Cfg, value: str | Path) -> Path:
    """Resolve a path from the config relative to the project root."""
    p = Path(value)
    return p if p.is_absolute() else Path(cfg["_root"]) / p
