"""Fixed overlapping windows (plan §4.2).

k_j = floor(1 + j(M-1)/S + 0.5), j = 0..S, computed in exact integer arithmetic
(k_j = (3S + 2j(M-1)) // (2S)); never Python ``round``. Window j (1-based) is the closed
interval [k_{j-1}, k_j]; neighbouring windows share their boundary frame.
P_ij = 1/(S*|W_j|) for i in W_j, else 0, so sum P = 1.
"""
from __future__ import annotations

from functools import lru_cache

import torch


def boundaries(M: int, S: int) -> list[int]:
    if M < 2 or S < 1:
        raise ValueError(f"bad M={M}, S={S}")
    return [(3 * S + 2 * j * (M - 1)) // (2 * S) for j in range(S + 1)]


def fixed_windows(M: int, S: int) -> list[tuple[int, int]]:
    """1-based closed intervals."""
    k = boundaries(M, S)
    return [(k[j - 1], k[j]) for j in range(1, S + 1)]


def windows_to_P(windows: list[list[int]], M: int, S: int, dtype=torch.float32) -> torch.Tensor:
    """windows: per segment j a list of 0-based frame indices. Returns P [M, S]."""
    P = torch.zeros(M, S, dtype=dtype)
    for j, w in enumerate(windows):
        for i in w:
            P[i, j] = 1.0 / (S * len(w))
    return P


@lru_cache(maxsize=None)
def _fixed_P_cpu(M: int, S: int) -> torch.Tensor:
    wins = [list(range(a - 1, b)) for a, b in fixed_windows(M, S)]
    return windows_to_P(wins, M, S, torch.float64)


def fixed_P(M: int, S: int, device=None, dtype=torch.float32) -> torch.Tensor:
    return _fixed_P_cpu(M, S).to(device=device, dtype=dtype)
