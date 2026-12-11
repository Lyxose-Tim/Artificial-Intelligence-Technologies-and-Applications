"""Unified Task-Adapter++ model (plan §4.1, §4.8).

Differences from the official ``models.py`` (all recorded in the X-table / §4.8):
  * ``forward`` receives the support tensor, the query tensor and the class keys separately (no
    global reshape of L62-68), so any number of queries works (R7-A) and text can come from any
    dataset (R7-B); closed-set outputs equal the official implementation;
  * frame count generic: Eq.13 loops over M = T-1 frame pairs;
  * semantic score through ``tapp.scoring.semantic.semantic_score`` (P-based interface);
    the semantic matrix is [query x class] unless ``score_layout = legacy_transposed`` (B0-T);
  * the visual score keeps the official computation (FP16 cosine of means, X-table D14);
  * the vision encoder stays wrapped as ``feature.module`` (state_dict keys of the official
    single-GPU DataParallel wrapper) but never scatters across GPUs (D5);
  * the CLIP path comes from the configuration / environment.
Eq.13 residual is kept as in the official code (``+ q[frame+1]``, X3).
"""
from __future__ import annotations

from typing import Optional

import clip
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..corpus import Corpus
from ..scoring.semantic import MethodSpec, semantic_score
from .text_adapter import clip_encode_text_adapter, tiny_text
from .vit_adapter import clip_vit_base_patch16_adapter, tiny_vit


class FeatureWrapper(nn.Module):
    """Holds the encoder as ``.module`` so that keys read ``feature.module.*`` (official DP keys)."""

    def __init__(self, module: nn.Module):
        super().__init__()
        self.module = module

    def forward(self, *a, **k):
        return self.module(*a, **k)


class CrossAttention(nn.Module):
    """Official Eq.13 attention (no parameters; LayerNorm only for 'somethingotam', unused here)."""

    def __init__(self, dim=512, heads=1, dim_head=512, dropout=0.1, use_ln: bool = False):
        super().__init__()
        self.heads = heads
        self.scale = dim_head ** -0.5
        self.ln_1 = nn.LayerNorm(dim) if use_ln else nn.Identity()
        self.attend = nn.Softmax(dim=-1)

    def forward(self, q, k, v):
        dots = q @ k.transpose(0, 1) * self.scale
        attn = self.attend(dots)
        out = attn @ v
        return self.ln_1(out)


def official_cosine(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """utils.cosine_similarity of the official code: normalise, then FP16 matmul."""
    x = F.normalize(x, p=2, dim=-1)
    y = F.normalize(y, p=2, dim=-1)
    xh, yh = x.to(torch.float16), y.to(torch.float16)
    if xh.device.type == "cpu":
        # CPU fallback (tests): FP32 product of the FP16-rounded inputs, rounded back to FP16
        return (xh.float() @ yh.float().transpose(-2, -1)).to(torch.float16)
    return xh @ yh.transpose(-2, -1)


class TaskAdapterModel(nn.Module):
    def __init__(self, vit: nn.Module, text: nn.Module, embed_dim: int = 512):
        super().__init__()
        self.feature = FeatureWrapper(vit)
        self.text = text
        self.ca = CrossAttention(dim=embed_dim, dim_head=embed_dim)
        self.embed_dim = embed_dim

    # ---------------------------------------------------------------- construction
    @classmethod
    def build(cls, clip_path, adapter_depth: int, text_depth: int, load_clip: bool = True) -> "TaskAdapterModel":
        vit = clip_vit_base_patch16_adapter(clip_path, adapter_layers=adapter_depth, load_clip=load_clip)
        text = clip_encode_text_adapter(clip_path, adapter_layer=text_depth, load_clip=load_clip)
        return cls(vit, text)

    @classmethod
    def build_tiny(cls, adapter_depth: int = 1, text_depth: int = 1, embed_dim: int = 32) -> "TaskAdapterModel":
        return cls(tiny_vit(adapter_layers=adapter_depth, embed_dim=embed_dim),
                   tiny_text(adapter_layer=text_depth, embed_dim=embed_dim), embed_dim=embed_dim)

    def trainable_names(self) -> list[str]:
        return [n for n, p in self.named_parameters() if p.requires_grad]

    def trainable_state_dict(self) -> dict:
        return {n: p.detach().cpu().clone() for n, p in self.named_parameters() if p.requires_grad}

    def load_trainable(self, sd: dict, strict: bool = True) -> None:
        params = dict(self.named_parameters())
        names = set(self.trainable_names())
        if strict:
            missing = names - set(sd)
            unexpected = set(sd) - names
            if missing or unexpected:
                raise KeyError(f"trainable mismatch: missing={sorted(missing)[:5]} unexpected={sorted(unexpected)[:5]}")
        with torch.no_grad():
            for n, v in sd.items():
                p = params[n]
                if p.shape != v.shape or p.dtype != v.dtype:
                    raise ValueError(f"{n}: {tuple(v.shape)}/{v.dtype} vs {tuple(p.shape)}/{p.dtype}")
                p.copy_(v.to(p.device))

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    # ---------------------------------------------------------------- encoders
    def encode_videos(self, x: torch.Tensor) -> torch.Tensor:
        """x [B, T, C, H, W] -> [B, T, D]"""
        return self.feature(x.permute(0, 2, 1, 3, 4).contiguous())

    def eq13(self, zq: torch.Tensor) -> torch.Tensor:
        """Official Eq.13 on query features zq [Nq, T, D] -> v [Nq, M=T-1, D]."""
        q = zq.permute(1, 0, 2)
        T = q.shape[0]
        out = [self.ca(q[f], q[f + 1], q[f + 1]) + q[f + 1] for f in range(T - 1)]
        return torch.stack(out, dim=0).permute(1, 0, 2)

    def encode_class_text(self, prompts: list[str]) -> torch.Tensor:
        tokens = clip.tokenize(prompts).to(self.device)  # truncate=False: raises if > 77 tokens
        return self.text(tokens)

    def text_features(self, class_keys: list[str], corpus: Corpus, bag: bool = False,
                      cache: Optional[dict] = None):
        """Returns t [n_way, S_max, D] (FP16 as the official text branch) and mask [n_way, S_max].

        Each class is encoded separately (O-MSA mixes only the S sentences of one class, D13).
        ``bag``: every sentence is encoded alone (G0, S = 1 per call).
        ``cache`` (evaluation only): dict keyed by (corpus.cache_id, key, bag).
        """
        feats = []
        for key in class_keys:
            ck = (corpus.cache_id, key, bag)
            if cache is not None and ck in cache:
                feats.append(cache[ck])
                continue
            prompts = corpus.prompts(key)
            if bag:
                f = torch.cat([self.encode_class_text([p]) for p in prompts], 0)
            else:
                f = self.encode_class_text(prompts)
            if cache is not None:
                cache[ck] = f.detach()
            feats.append(f)
        S_max = max(f.shape[0] for f in feats)
        D = feats[0].shape[1]
        t = feats[0].new_zeros(len(feats), S_max, D)
        mask = torch.zeros(len(feats), S_max, dtype=torch.bool, device=t.device)
        for c, f in enumerate(feats):
            t[c, : f.shape[0]] = f
            mask[c, : f.shape[0]] = True
        return t, mask

    # ---------------------------------------------------------------- forward
    def forward(self, support: torch.Tensor, query: torch.Tensor, class_keys: list[str], corpus: Corpus,
                spec: MethodSpec, n_shot: int = 1, text_cache: Optional[dict] = None,
                return_cos: bool = False) -> dict:
        """support [n_way*n_shot, T, C, H, W] (class-major), query [Nq, T, C, H, W]."""
        n_way = len(class_keys)
        z_support = self.encode_videos(support)               # [n_way*n_shot, T, D]
        z_query = self.encode_videos(query)                   # [Nq, T, D]  (Task-MSA among queries)
        T = z_support.shape[1]
        z_proto = z_support.reshape(n_way, n_shot, T, -1).mean(1)
        v = self.eq13(z_query)                                # [Nq, M, D]

        t, mask = self.text_features(class_keys, corpus, bag=(spec.alignment == "bag"), cache=text_cache)
        sem, P, aux = semantic_score(v, t, mask, spec)
        vis = official_cosine(z_query.mean(1), z_proto.mean(1)).float()  # [Nq, n_way]
        logits = vis * sem * 64
        out = {"vis": vis, "sem": sem, "logits": logits, "P": P, "aux": aux, "n_stages": mask.sum(1)}
        if return_cos:
            from ..scoring.semantic import cosine_matrix

            out["cos"] = cosine_matrix(v.detach(), t.detach(), mask)
        return out
