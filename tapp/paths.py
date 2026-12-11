"""Project paths (plan §9.1).

``$PROJ`` is the project root on the data disk (environment doc §3.1). The code directory is
``$PROJ/code`` during development and ``$PROJ/runs/<run_id>/code`` for a running job, so the
project root is taken from the environment, never from the location of this file, except as a
last-resort fallback for local development.
"""
from __future__ import annotations

import os
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parent.parent


def proj_root() -> Path:
    for var in ("TAPP_PROJ", "PROJ"):
        v = os.environ.get(var)
        if v:
            return Path(v)
    # fallback: code checked out as $PROJ/code
    return CODE_ROOT.parent


def proj(*parts: str) -> Path:
    return proj_root().joinpath(*parts)


def resolve(p: str | os.PathLike | None) -> Path | None:
    """Resolve a path from a config: absolute paths stay, relative ones are under $PROJ."""
    if p is None:
        return None
    p = Path(p)
    return p if p.is_absolute() else proj_root() / p


def clip_path(cfg_value: str | None = None) -> Path:
    if cfg_value:
        return resolve(cfg_value)
    env = os.environ.get("CLIP_VIT_B16_PATH")
    if env:
        return Path(env)
    return proj("weights", "ViT-B-16.pt")


def data_dir(dataset: str) -> Path:
    from .classnames import data_dirname

    return proj("data", data_dirname(dataset))


def frames_root(dataset: str) -> Path:
    env = os.environ.get(f"TAPP_FRAMES_{dataset.upper()}")
    return Path(env) if env else data_dir(dataset) / "frames"


def annotation_file(dataset: str, split: str) -> Path:
    return data_dir(dataset) / "annotations" / f"{split}.txt"


def run_dir(run_id: str) -> Path:
    return proj("runs", run_id)


def params_dir() -> Path:
    return proj("params")


def episodes_dir() -> Path:
    return proj("episodes")


def inits_dir() -> Path:
    return proj("inits")
