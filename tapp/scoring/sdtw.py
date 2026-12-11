"""Soft-DTW scoring (B3, plan §4.5).

r_ij = D_ij + softmin_gamma(r_{i-1,j}, r_{i,j-1}, r_{i-1,j-1}),  path (1,1) -> (M,S),
softmin_gamma(a) = -gamma log sum exp(-a/gamma).
sem = 1 - [sDTW_gamma(D) - sDTW_gamma(0)] / (M+S-1)   (scoring convention, not the divergence)
Batched log-domain recursion over anti-diagonals in FP64, autograd for the backward pass.
Out-of-grid cells use a large finite value (not inf) so that no NaN appears in the backward pass.
The expected alignment E = d sDTW / d D (heat maps) is computed only at evaluation time.
"""
from __future__ import annotations

import torch

BIG = 1e10


def soft_dtw(D: torch.Tensor, gamma: float) -> torch.Tensor:
    """D: [B, M, S] -> sDTW value [B] (FP64)."""
    D = D.double()
    B, M, S = D.shape
    dev = D.device
    # diagonal d holds cells (i, j=d-i) for i in 0..M (row 0 / col 0 are the boundary)
    idx_i = torch.arange(M + 1, device=dev)
    big = D.new_full((B, M + 1), BIG)
    prev2 = big.clone()
    prev2[:, 0] = 0.0                      # d = 0: cell (0,0) = 0
    prev1 = big.clone()                    # d = 1: cells (0,1), (1,0) are boundary
    Dpad = torch.full((B, M + 1, S + 1), 0.0, dtype=D.dtype, device=dev)
    Dpad[:, 1:, 1:] = D
    for d in range(2, M + S + 1):
        j = d - idx_i
        valid = (idx_i >= 1) & (j >= 1) & (j <= S)
        jc = j.clamp(0, S)
        Dd = Dpad[:, idx_i, jc]                           # [B, M+1]
        up = torch.cat([D.new_full((B, 1), BIG), prev1[:, :-1]], 1)     # (i-1, j)
        left = prev1                                                     # (i, j-1)
        diag = torch.cat([D.new_full((B, 1), BIG), prev2[:, :-1]], 1)   # (i-1, j-1)
        stack = torch.stack([up, left, diag], 0)
        smin = -gamma * torch.logsumexp(-stack / gamma, dim=0)
        cur = torch.where(valid[None, :], Dd + smin, D.new_full((B, M + 1), BIG))
        prev2, prev1 = prev1, cur
    return prev1[:, M]


def sdtw_score(cos: torch.Tensor, gamma: float) -> torch.Tensor:
    """cos: [B, M, S] -> sem [B] (FP64)."""
    D = 1.0 - cos.double()
    zero = torch.zeros_like(D)
    M, S = D.shape[1], D.shape[2]
    return 1.0 - (soft_dtw(D, gamma) - soft_dtw(zero, gamma)) / (M + S - 1)


def expected_alignment(cos: torch.Tensor, gamma: float) -> torch.Tensor:
    """E = d sDTW_gamma(D) / d D, [B, M, S] (evaluation only)."""
    with torch.enable_grad():
        D = (1.0 - cos.detach().double()).requires_grad_(True)
        val = soft_dtw(D, gamma).sum()
        (E,) = torch.autograd.grad(val, D)
    return E
