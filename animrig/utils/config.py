"""YAML configs with inheritance (`_base_: default.yaml`) and CLI overrides (a.b.c=value)."""
from __future__ import annotations

import copy
import os

import yaml


def deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(path: str, overrides: list[str] | None = None) -> dict:
    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    base = cfg.pop("_base_", None)
    if base:
        cfg = deep_merge(load_config(os.path.join(os.path.dirname(path), base)), cfg)
    for o in overrides or []:
        key, val = o.split("=", 1)
        d = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            d = d.setdefault(p, {})
        d[parts[-1]] = yaml.safe_load(val)
    cfg.setdefault("name", os.path.splitext(os.path.basename(path))[0])
    return _expand(cfg)


def _expand(x):
    """Expand ${ENV_VARS} and ~ in string values (paths differ between laptop, server, Colab)."""
    if isinstance(x, dict):
        return {k: _expand(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_expand(v) for v in x]
    if isinstance(x, str):
        return os.path.expanduser(os.path.expandvars(x))
    return x
