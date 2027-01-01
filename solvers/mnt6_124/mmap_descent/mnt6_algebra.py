#!/usr/bin/env python3
"""Thin re-export shim delegating to canonical solvers/mnt6_124/mnt6_algebra.py."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_CANON_PATH = Path(__file__).resolve().parent.parent / "mnt6_algebra.py"
_CANON_MOD_NAME = "_mnt6_algebra_canonical"

_mod = sys.modules.get(_CANON_MOD_NAME)
if _mod is None:
    _spec = importlib.util.spec_from_file_location(_CANON_MOD_NAME, _CANON_PATH)
    if _spec is None or _spec.loader is None:
        raise ImportError(f"Cannot load canonical mnt6_algebra from {_CANON_PATH}")
    _mod = importlib.util.module_from_spec(_spec)
    sys.modules[_CANON_MOD_NAME] = _mod
    _spec.loader.exec_module(_mod)

_SKIP_ATTRS = frozenset({
    "__name__", "__doc__", "__package__", "__loader__",
    "__spec__", "__file__", "__cached__", "__builtins__",
})
for _k, _v in _mod.__dict__.items():
    if _k not in _SKIP_ATTRS:
        globals()[_k] = _v

del _k, _v, _mod, _SKIP_ATTRS

if __name__ == "__main__":
    globals()["selftest"]()
