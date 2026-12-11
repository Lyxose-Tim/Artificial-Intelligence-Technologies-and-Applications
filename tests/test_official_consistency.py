"""Module-level consistency with the *unmodified* official code (plan §9.7), same weights / inputs.

Needs the CLIP ViT-B/16 file (skipped otherwise). The official modules read ./config.yaml at import and
call .cuda(); they are imported from third_party/ with the working directory switched there and the
CUDA calls redirected to CPU. Tolerance 1e-3 (FP16 text branch / FP16 cosine).
"""
import importlib
import os
import sys
from pathlib import Path

import pytest
import torch

from conftest import clip_weights, needs_clip

OFF = Path(__file__).resolve().parent.parent / "third_party" / "task_adapter_pp_official"


class _CpuTensor(torch.Tensor):
    def cuda(self, *a, **k):
        return self.as_subclass(torch.Tensor)

    def to(self, *a, **k):
        return self.as_subclass(torch.Tensor)


@pytest.fixture(scope="module")
def official():
    cwd = os.getcwd()
    os.chdir(OFF)
    sys.path.insert(0, str(OFF))
    saved = {k: sys.modules.pop(k) for k in ("utils", "models", "module_adapter", "module_sem_adapter") if k in sys.modules}
    try:
        ma = importlib.import_module("module_adapter")
        msa = importlib.import_module("module_sem_adapter")
        ma.CLIP_VIT_B16_PATH = str(clip_weights())
        msa.CLIP_VIT_B16_PATH = str(clip_weights())
        mo = importlib.import_module("models")
        import clip as clip_pkg

        class _Clip:
            @staticmethod
            def tokenize(t, *a, **k):
                return clip_pkg.tokenize(t, *a, **k).as_subclass(_CpuTensor)

        mo.clip = _Clip
        yield mo, ma, msa
    finally:
        os.chdir(cwd)
        sys.path.remove(str(OFF))
        for k in ("utils", "models", "module_adapter", "module_sem_adapter"):
            sys.modules.pop(k, None)
        sys.modules.update(saved)


@needs_clip
def test_closed_set_forward_matches_official(official):
    mo, _, _ = official
    from tapp.corpus import load_corpus
    from tapp.models import TaskAdapterModel
    from tapp.scoring.semantic import MethodSpec

    torch.manual_seed(0)
    off = mo.TaskAdapter(5, 1, 1, dataset="hmdb51", adapter_depth=2, text_depth=8).eval()
    # make adapters non-zero so the comparison exercises every branch
    with torch.no_grad():
        for n, p in off.named_parameters():
            if p.requires_grad:
                p.add_(0.02 * torch.randn_like(p.float()).to(p.dtype))
    ours = TaskAdapterModel.build(clip_weights(), 2, 8).eval()
    sd = {("feature.module." + k[len("feature."):] if k.startswith("feature.") else k): v for k, v in off.state_dict().items()}
    missing, unexpected = ours.load_state_dict(sd, strict=False)
    assert not unexpected and not missing

    labels = [41, 42, 43, 44, 45]
    keys = [mo.hmdb_c[i] for i in labels]
    g = torch.Generator().manual_seed(1)
    x = torch.randn(5, 2, 8, 3, 224, 224, generator=g)  # [n_way, support + query, T, C, H, W]
    label = torch.tensor(labels)[:, None].repeat(1, 2)
    with torch.no_grad():
        sem_off, vis_off = off(x.reshape(-1, 3, 224, 224), label)   # official returns (sem [class x query], vis)
        support, query = x[:, 0], x[:, 1]
        out = ours(support, query, keys, load_corpus("hmdb51", "T0"),
                   MethodSpec("fixed", score_layout="legacy_transposed"))
    assert torch.allclose(out["vis"], vis_off.float(), atol=1e-3)
    assert torch.allclose(out["sem"], sem_off.float(), atol=1e-3)     # legacy layout = official matrix
    out_fixed = ours(support, query, keys, load_corpus("hmdb51", "T0"), MethodSpec("fixed"))
    assert torch.allclose(out_fixed["sem"], sem_off.float().t(), atol=1e-3)  # corrected direction


@needs_clip
def test_t8_vision_identical_to_official(official):
    _, ma, _ = official
    from tapp.models.vit_adapter import clip_vit_base_patch16_adapter

    torch.manual_seed(0)
    a = ma.clip_vit_base_patch16_adapter(embed_dim=512, adapter_layers=2).eval()
    b = clip_vit_base_patch16_adapter(clip_weights(), adapter_layers=2).eval()
    b.load_state_dict(a.state_dict())
    x = torch.randn(2, 3, 8, 224, 224, generator=torch.Generator().manual_seed(2))
    with torch.no_grad():
        assert torch.equal(a(x), b(x))
