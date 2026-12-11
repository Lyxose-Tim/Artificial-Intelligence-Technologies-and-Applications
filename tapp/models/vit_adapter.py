"""Visual encoder: official ``module_adapter.py`` with the changes of plan §4.7 / §4.8.

Changes relative to the official file (parameter names and initialisation rules unchanged):
  * the hard-coded frame count 8 (L147, L154, L287) is replaced by the actual T of the input;
  * ``temporal_embedding`` keeps its stored shape (1, 8, width); when T differs it is linearly
    interpolated along time (``F.interpolate(mode='linear', align_corners=True)``), which is the
    same tensor as interpolating once at load time (R6.4 is evaluation only);
  * the CLIP path is an argument (env ``CLIP_VIT_B16_PATH``) instead of the author's directory;
  * the unused ``Adapter`` (conv) class is dropped (it was never instantiated);
  * hyper-parameters are arguments so that tests can build a tiny model with the same code.
"""
from __future__ import annotations

from collections import OrderedDict
import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

STORED_FRAMES = 8  # temporal_embedding is stored as (1, 8, width) as in the official code


class LayerNorm(nn.LayerNorm):
    """Subclass torch's LayerNorm to handle fp16."""

    def forward(self, x: torch.Tensor):
        orig_type = x.dtype
        ret = super().forward(x.type(torch.float32))
        return ret.type(orig_type)


class QuickGELU(nn.Module):
    def forward(self, x: torch.Tensor):
        return x * torch.sigmoid(1.702 * x)


class Aim_adapter(nn.Module):
    def __init__(self, D_features, mlp_ratio=0.25, act_layer=nn.GELU, skip_connect=True):
        super().__init__()
        self.skip_connect = skip_connect
        D_hidden_features = int(D_features * mlp_ratio)
        self.act = act_layer()
        self.D_fc1 = nn.Linear(D_features, D_hidden_features)
        self.D_fc2 = nn.Linear(D_hidden_features, D_features)

    def forward(self, x):
        xs = self.D_fc1(x)
        xs = self.act(xs)
        xs = self.D_fc2(xs)
        if self.skip_connect:
            x = x + xs
        else:
            x = xs
        return x


class ResidualAttentionBlock(nn.Module):
    def __init__(self, d_model: int, n_head: int, use_adapter: bool) -> None:
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, n_head)
        self.ln_1 = LayerNorm(d_model)
        self.mlp = nn.Sequential(OrderedDict([
            ("c_fc", nn.Linear(d_model, d_model * 4)),
            ("gelu", QuickGELU()),
            ("c_proj", nn.Linear(d_model * 4, d_model)),
        ]))
        self.ln_2 = LayerNorm(d_model)
        self.use_adapter = use_adapter
        self.t_adapter = Aim_adapter(d_model, skip_connect=False)
        self.task_adapter = Aim_adapter(d_model, skip_connect=False)
        self.s_adapter = Aim_adapter(d_model)
        self.MLP_adapter = Aim_adapter(d_model, skip_connect=False)

    def attention(self, x: torch.Tensor) -> torch.Tensor:
        B, L, C = x.size()
        H = self.attn.num_heads
        qkv = F.linear(x, weight=self.attn.in_proj_weight, bias=self.attn.in_proj_bias)
        qkv = qkv.view(B, L, H * 3, -1).permute(0, 2, 1, 3)
        q, k, v = qkv.split([H, H, H], dim=1)
        scale_factor = 1 / math.sqrt(q.size(-1))
        attn_weight = torch.softmax((q @ k.transpose(-2, -1) * scale_factor), dim=-1)
        out = attn_weight @ v
        out = out.permute(0, 2, 1, 3).flatten(-2)
        out = self.attn.out_proj(out)
        return out

    def forward(self, x: torch.Tensor, num_frames: int) -> torch.Tensor:
        bt, l, d = x.shape  # BT, L, D
        if self.use_adapter:
            xt = rearrange(x, "(b t) l d -> (b l) t d", t=num_frames)
            xt = self.attention(self.ln_1(xt))
            xt = rearrange(xt, "(b l) t d -> (b t) l d", l=l)
            x = x + self.t_adapter(xt)  # temporal adaptation

            x = x + self.s_adapter(self.attention(self.ln_1(x)))  # spatial adaptation

            # Task-MSA: attention across the videos of one call (plan §2.2)
            xb = rearrange(x, "(b t) l d -> (t l) b d", t=num_frames)
            xb = self.attention(self.ln_1(xb))
            xb = rearrange(xb, "(t l) b d -> (b t) l d", l=l)
            x = x + self.task_adapter(xb)  # task adaptation

            xn = self.ln_2(x)
            x = x + self.mlp(xn) + self.MLP_adapter(xn)  # joint adaptation
        else:
            x = x + self.attention(self.ln_1(x))
            xn = self.ln_2(x)
            x = x + self.mlp(xn)
        return x


class Transformer(nn.Module):
    def __init__(self, width: int, layers: int, heads: int, adapter_layers: int):
        super().__init__()
        self.width = width
        self.layers = layers
        self.resblocks = nn.ModuleList([
            ResidualAttentionBlock(d_model=width, n_head=heads, use_adapter=i >= layers - adapter_layers)
            for i in range(layers)
        ])

    def forward(self, x: torch.Tensor, num_frames: int) -> torch.Tensor:
        for block in self.resblocks:
            x = block(x, num_frames)
        return x


class VisionTransformer(nn.Module):
    def __init__(self, input_resolution: int, patch_size: int, width: int, layers: int, heads: int,
                 embed_dim: int, adapter_layers: int):
        super().__init__()
        self.input_resolution = input_resolution
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=width, kernel_size=patch_size,
                               stride=patch_size, bias=False)
        scale = width ** -0.5
        self.class_embedding = nn.Parameter(scale * torch.randn(width))
        self.positional_embedding = nn.Parameter(
            scale * torch.randn((input_resolution // patch_size) ** 2 + 1, width))
        self.temporal_embedding = nn.Parameter(torch.zeros(1, STORED_FRAMES, width))
        self.ln_pre = LayerNorm(width)
        self.transformer = Transformer(width, layers, heads, adapter_layers)
        self.ln_post = LayerNorm(width)
        self.dropout = nn.Dropout(0.5)  # present (unused) in the official module; kept for parity
        self.proj = nn.Parameter(scale * torch.randn(width, embed_dim))

        # official initialisation: D_fc2 of s/t/MLP adapters are zero; task_adapter keeps random
        for key in ("s_adapter", "t_adapter", "MLP_adapter"):
            for n, m in self.transformer.named_modules():
                if key in n:
                    for n2, m2 in m.named_modules():
                        if "D_fc2" in n2 and isinstance(m2, nn.Linear):
                            nn.init.constant_(m2.weight, 0)
                            nn.init.constant_(m2.bias, 0)

        for n, p in self.named_parameters():
            if "adapter" not in n and "temporal_embedding" not in n:
                p.requires_grad_(False)

    def temporal_embedding_for(self, T: int) -> torch.Tensor:
        te = self.temporal_embedding
        if T == te.shape[1]:
            return te
        # (1, T0, D) -> (1, D, T0) -> interpolate -> (1, T, D)
        return F.interpolate(te.transpose(1, 2), size=T, mode="linear", align_corners=True).transpose(1, 2)

    def forward(self, x: torch.Tensor):
        """x: [B, C, T, H, W] -> [B, T, embed_dim]"""
        B, T = x.size(0), x.size(2)
        x = x.permute(0, 2, 1, 3, 4).flatten(0, 1)  # (B T) C H W
        x = self.conv1(x)
        spatial_size = tuple(x.size()[2:])
        x = x.flatten(-2).permute(0, 2, 1)
        x = torch.cat([self.class_embedding.view(1, 1, -1).expand(x.shape[0], -1, -1), x], dim=1)
        x = x + self.positional_embedding.to(x.dtype)
        n = x.shape[1]
        x = rearrange(x, "(b t) n d -> (b n) t d", t=T)
        x = x + self.temporal_embedding_for(T)
        x = rearrange(x, "(b n) t d -> (b t) n d", n=n)
        x = self.ln_pre(x)
        x = x.view(B, T, x.size(1), x.size(2)).flatten(0, 1)  # BT, L, D
        x = self.transformer(x, T)
        x = x.contiguous().view(B, T, spatial_size[0] * spatial_size[1] + 1, x.size(-1))
        x = x[:, :, 0, :]
        x = self.ln_post(x)
        x = x @ self.proj
        return x


def clip_vit_base_patch16_adapter(clip_path: Optional[str], adapter_layers: int, embed_dim: int = 512,
                                  load_clip: bool = True) -> VisionTransformer:
    """Official constructor (ViT-B/16 + adapters) with CLIP weights loaded non-strictly."""
    model = VisionTransformer(input_resolution=224, patch_size=16, width=768, layers=12, heads=12,
                              embed_dim=embed_dim, adapter_layers=adapter_layers)
    if load_clip:
        checkpoint = torch.jit.load(str(clip_path), map_location="cpu")
        model.load_state_dict(checkpoint.visual.state_dict(), strict=False)
    return model


def tiny_vit(adapter_layers: int = 1, embed_dim: int = 32, width: int = 64, layers: int = 2, heads: int = 2,
             input_resolution: int = 32, patch_size: int = 16) -> VisionTransformer:
    """Same architecture with tiny sizes, random weights (tests only)."""
    return VisionTransformer(input_resolution=input_resolution, patch_size=patch_size, width=width,
                             layers=layers, heads=heads, embed_dim=embed_dim, adapter_layers=adapter_layers)
