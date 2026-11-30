"""Dual-mode path resolution supporting both monorepo (`models/jd_unified/src`) and flat Kaggle unpacks."""
from __future__ import annotations

import os
from pathlib import Path


def resolve_model_root(file_path: str | Path) -> Path:
    """Walk upward to locate the model root (works in `models/jd_unified/src`, `src/`, and flat Kaggle workdirs)."""
    p = Path(file_path).resolve()
    for d in (p.parent, *p.parents):
        if (
            ((d / 'config').is_dir() and (d / 'src').is_dir())
            or (d / 'experiments').is_dir()
            or (d / 'checkpoints').is_dir()
            or (d / 'golden_eval').is_dir()
            or (d / 'benchmark_study').is_dir()
        ):
            return d
    return p.parent


def resolve_pipelines_root(start: str | Path) -> Path:
    """Locate sibling `xdata-pipelines` checkout (supports `XDATA_PIPELINES_ROOT` override)."""
    env = os.environ.get('XDATA_PIPELINES_ROOT')
    if env:
        return Path(env).resolve()
    p = Path(start).resolve()
    for d in (p, *p.parents):
        cand = d / 'xdata-pipelines'
        if cand.is_dir():
            return cand
    return p.parent / 'xdata-pipelines'
