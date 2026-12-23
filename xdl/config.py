"""YAML configs with inheritance ('_base_: relative/path.yaml') and CLI overrides.

Override syntax:  train.epochs=2 data.limit=4 model.init=cnn
"""
import copy
from pathlib import Path

import yaml


def _merge(a, b):
    out = copy.deepcopy(a)
    for k, v in b.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def parse_value(text):
    """YAML value; numbers such as 1e-3 (which YAML 1.1 reads as a string) become floats."""
    v = yaml.safe_load(text)
    if isinstance(v, str):
        try:
            return float(v)
        except ValueError:
            pass
    return v


def load_config(path, overrides=()):
    path = Path(path)
    cfg = yaml.safe_load(path.read_text()) or {}
    base = cfg.pop('_base_', None)
    if base:
        cfg = _merge(load_config(path.parent / base), cfg)
    for ov in overrides:
        key, val = ov.split('=', 1)
        node = cfg
        *parents, last = key.split('.')
        for p in parents:
            node = node.setdefault(p, {})
        node[last] = parse_value(val)
    cfg.setdefault('name', path.stem)
    return cfg
