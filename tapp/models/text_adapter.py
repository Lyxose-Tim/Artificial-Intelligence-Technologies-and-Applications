"""Text encoder: official ``module_sem_adapter.py`` with the CLIP path as an argument.

Changes: no import-time read of ``config.yaml``; CLIP path argument; widths are arguments (defaults
equal the official values) so tests can build a tiny model. Weights stay FP16 as in the official
code (``convert_weights``), plan D14.
"""
from __future__ import annotations

from collections import OrderedDict
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from einops import rearrange


class LayerNorm(nn.LayerNorm):
    """Subclass torch's LayerNorm to handle fp16."""

    def forward(self, x: torch.Tensor):
        orig_type = x.dtype
        ret = super().forward(x.type(torch.float32))
        return ret.type(orig_type)


class QuickGELU(nn.Module):
    def forward(self, x: torch.Tensor):
        return x * torch.sigmoid(1.702 * x)


class adapter(nn.Module):  # noqa: N801  (official name; state_dict keys depend on it)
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
    def __init__(self, d_model: int, n_head: int, use_adapter: bool, attn_mask) -> None:
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, n_head)
        self.ln_1 = LayerNorm(d_model)
        self.mlp = nn.Sequential(OrderedDict([
            ("c_fc", nn.Linear(d_model, d_model * 4)),
            ("gelu", QuickGELU()),
            ("c_proj", nn.Linear(d_model * 4, d_model)),
        ]))
        self.ln_2 = LayerNorm(d_model)
        self.attn_mask = attn_mask
        self.use_adapter = use_adapter
        self.sub3_adapter = adapter(d_model, skip_connect=False)

    def attention(self, x: torch.Tensor, use_mask=True):
        self.attn_mask = self.attn_mask.to(device=x.device, dtype=torch.float16) if self.attn_mask is not None else None
        if use_mask:
            return self.attn(x, x, x, need_weights=False, attn_mask=self.attn_mask)[0]
        return self.attn(x, x, x, need_weights=False, attn_mask=None)[0]

    def forward(self, x: torch.Tensor):
        if self.use_adapter:
            x = x + self.attention(self.ln_1(x))
            # O-MSA: attention across the S sentences of one class at every token position
            x3 = rearrange(x, "l s d -> s l d")
            x3 = self.attention(self.ln_1(x3), use_mask=False)
            x3 = rearrange(x3, "s l d -> l s d")
            x = x + self.sub3_adapter(x3)
            x = x + self.mlp(self.ln_2(x))
        else:
            x = x + self.attention(self.ln_1(x))
            x = x + self.mlp(self.ln_2(x))
        return x


class Transformer(nn.Module):
    def __init__(self, width: int, layers: int, heads: int, depth: int, mask):
        super().__init__()
        self.width = width
        self.layers = layers
        self.resblocks = nn.ModuleList([
            ResidualAttentionBlock(d_model=width, n_head=heads, use_adapter=i >= layers - depth, attn_mask=mask)
            for i in range(layers)
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.resblocks:
            x = block(x)
        return x


class encode_text(nn.Module):  # noqa: N801
    def __init__(self, vocab_size, transformer_width, transformer_layers, transformer_heads, adapter_layer,
                 embed_dim: int = 512, context_length: int = 77):
        super().__init__()
        self.context_length = context_length
        self.transformer = Transformer(width=transformer_width, layers=transformer_layers,
                                       heads=transformer_heads, depth=adapter_layer,
                                       mask=self.build_attention_mask())
        self.ln_final = LayerNorm(transformer_width)
        self.text_projection = nn.Parameter(torch.empty(transformer_width, embed_dim))
        self.token_embedding = nn.Embedding(vocab_size, transformer_width)
        self.positional_embedding = nn.Parameter(torch.empty(context_length, transformer_width))
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))

        for n, m in self.transformer.named_modules():
            if "adapter" in n:
                for n2, m2 in m.named_modules():
                    if "D_fc2" in n2 and isinstance(m2, nn.Linear):
                        nn.init.constant_(m2.weight, 0)
                        nn.init.constant_(m2.bias, 0)
        for n, p in self.named_parameters():
            if "adapter" not in n:
                p.requires_grad_(False)

    def build_attention_mask(self):
        mask = torch.empty(self.context_length, self.context_length)
        mask.fill_(float("-inf"))
        mask.triu_(1)
        return mask

    def forward(self, text: torch.Tensor):
        x = self.token_embedding(text)
        x = x + self.positional_embedding
        x = x.permute(1, 0, 2)  # NLD -> LND
        x = self.transformer(x.to(torch.float16))
        x = x.permute(1, 0, 2)  # LND -> NLD
        x = self.ln_final(x)
        x = x[torch.arange(x.shape[0]), text.argmax(dim=-1)] @ self.text_projection
        return x


def convert_weights(model: nn.Module):
    """Convert applicable model parameters to fp16 (official)."""

    def _convert_weights_to_fp16(l):
        if isinstance(l, (nn.Conv1d, nn.Conv2d, nn.Linear)):
            l.weight.data = l.weight.data.half()
            if l.bias is not None:
                l.bias.data = l.bias.data.half()
        if isinstance(l, nn.MultiheadAttention):
            for attr in [*[f"{s}_proj_weight" for s in ["in", "q", "k", "v"]], "in_proj_bias", "bias_k", "bias_v"]:
                tensor = getattr(l, attr)
                if tensor is not None:
                    tensor.data = tensor.data.half()
        for name in ["text_projection", "proj"]:
            if hasattr(l, name):
                attr = getattr(l, name)
                if attr is not None:
                    attr.data = attr.data.half()

    model.apply(_convert_weights_to_fp16)


def clip_encode_text_adapter(clip_path: Optional[str], adapter_layer: int, load_clip: bool = True) -> encode_text:
    model = encode_text(adapter_layer=adapter_layer, transformer_layers=12, transformer_heads=8,
                        transformer_width=512, vocab_size=49408)
    convert_weights(model)
    if load_clip:
        checkpoint = torch.jit.load(str(clip_path), map_location="cpu")
        new_ck = {k: v for k, v in checkpoint.state_dict().items() if "visual" not in k}
        for k in ("input_resolution", "context_length", "vocab_size"):
            new_ck.pop(k, None)
        model.load_state_dict(new_ck, strict=False)
    return model


def tiny_text(adapter_layer: int = 1, width: int = 32, layers: int = 2, heads: int = 2, embed_dim: int = 32,
              vocab_size: int = 49408) -> encode_text:
    model = encode_text(adapter_layer=adapter_layer, transformer_layers=layers, transformer_heads=heads,
                        transformer_width=width, vocab_size=vocab_size, embed_dim=embed_dim)
    nn.init.normal_(model.token_embedding.weight, std=0.02)
    nn.init.normal_(model.positional_embedding, std=0.01)
    nn.init.normal_(model.text_projection, std=width ** -0.5)
    convert_weights(model)
    return model
