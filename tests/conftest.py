from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

CODE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE))

torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))


def clip_weights() -> Path | None:
    for c in (os.environ.get("CLIP_VIT_B16_PATH"), CODE.parent / "weights" / "ViT-B-16.pt"):
        if c and Path(c).exists():
            return Path(c)
    return None


needs_clip = pytest.mark.skipif(clip_weights() is None, reason="CLIP ViT-B/16 weights not available")


@pytest.fixture
def proj(tmp_path, monkeypatch):
    monkeypatch.setenv("TAPP_PROJ", str(tmp_path))
    return tmp_path


def write_fake_dataset(root: Path, ds: str = "hmdb51", n_per_class: int = 4, n_frames: int = 12, size: int = 40):
    """Tiny jpg frames + annotation files for hmdb51-like label ranges."""
    from PIL import Image

    from tapp.classnames import SPLIT_LABELS, data_dirname

    droot = root / "data" / data_dirname(ds)
    rng = np.random.default_rng(0)
    for split, (lo, hi) in SPLIT_LABELS[ds].items():
        lines = []
        for lab in range(lo, hi + 1):
            for v in range(n_per_class):
                name = f"v_{lab}_{v}"
                d = droot / "frames" / name
                d.mkdir(parents=True, exist_ok=True)
                nf = n_frames + v
                for f in range(1, nf + 1):
                    arr = (rng.random((size, size, 3)) * 255).astype(np.uint8)
                    Image.fromarray(arr).save(d / f"img_{f:05d}.jpg")
                lines.append(f"{name} {nf} {lab}")
        (droot / "annotations").mkdir(parents=True, exist_ok=True)
        (droot / "annotations" / f"{split}.txt").write_text("\n".join(lines) + "\n")
    return droot
