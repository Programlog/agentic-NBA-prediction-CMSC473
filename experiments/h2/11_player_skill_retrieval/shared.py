"""Experiment 10's modules, loaded unchanged under their own names.

Experiment 10's files import each other by plain module names (``features``, ``prompts_matched``),
and experiment 11 has its own ``features.py``. This loader runs 10's files with 10's
``features`` in place, then restores ``sys.modules`` and ``sys.path``, so both experiments' modules
can be used in one process without either seeing the other's.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

H2 = Path(__file__).resolve().parents[1]
TEN = H2 / "10_matched_feature_comparison"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _load_ten():
    saved = {k: sys.modules.get(k) for k in ("features", "prompts_matched")}
    path = list(sys.path)
    try:
        f10 = _load("features10", TEN / "features.py")
        sys.modules["features"] = f10
        p10 = _load("prompts_matched", TEN / "prompts_matched.py")
        r10 = _load("run10", TEN / "run_experiments.py")
        a10 = _load("analyze10", TEN / "analyze.py")
    finally:
        for key, module in saved.items():
            if module is None:
                sys.modules.pop(key, None)
            else:
                sys.modules[key] = module
        sys.path[:] = path + [p for p in sys.path if p not in path and "08_unified" in p]
    return f10, p10, r10, a10


features10, prompts10, run10, analyze10 = _load_ten()
HERE = Path(__file__).resolve().parent


def local(name: str):
    """One of experiment 11's own modules, under a unique name (h2_11_<name>)."""
    key = f"h2_11_{name}"
    if key not in sys.modules:
        _load(key, HERE / f"{name}.py")
    return sys.modules[key]
