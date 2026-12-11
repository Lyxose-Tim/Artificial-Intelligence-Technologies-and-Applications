"""LGA adjacent clustering segmentation (B1, plan §4.3).

Port of the segmentation logic of LGA ``models/base/few_shot.py`` (Visual Feature Cluster,
~L3679): start with one cluster per position; repeatedly merge the adjacent pair whose mean
features have the highest cosine (ties -> smaller index, as ``torch.argmax`` / first maximum);
stop at S contiguous clusters. Each cluster j < S is then extended right by one frame (the first
frame of the next cluster), matching the official shared-boundary windows. P_ij = 1/(S|W_j|).
All decisions are taken under ``torch.no_grad()``; gradients flow only through C.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .windows import windows_to_P


@torch.no_grad()
def cluster_segments(v: torch.Tensor, S: int) -> list[list[list[int]]]:
    """v: [Nq, M, D]. Returns per query a list of S windows (0-based indices, contiguous)."""
    Nq, M, _ = v.shape
    if S > M:
        raise ValueError("S > M")
    v = v.detach().double().cpu()
    out = []
    for q in range(Nq):
        clusters = [[i] for i in range(M)]
        means = [v[q, i].clone() for i in range(M)]
        while len(clusters) > S:
            mstack = torch.stack(means)
            sims = F.cosine_similarity(mstack[:-1], mstack[1:], dim=-1)
            best = float(sims.max())
            idx = int(torch.nonzero(sims == best)[0, 0])  # first maximum -> smaller index
            a, b = clusters[idx], clusters[idx + 1]
            means[idx] = (len(a) * means[idx] + len(b) * means[idx + 1]) / (len(a) + len(b))
            clusters[idx] = a + b
            del clusters[idx + 1], means[idx + 1]
        wins = []
        for j in range(S):
            w = list(clusters[j])
            if j < S - 1:
                w.append(clusters[j + 1][0])
            wins.append(w)
        out.append(wins)
    return out


def lga_P(v: torch.Tensor, S: int) -> tuple[torch.Tensor, list]:
    """Returns P [Nq, M, S] (float32, on v.device) and the windows."""
    Nq, M, _ = v.shape
    wins = cluster_segments(v, S)
    P = torch.stack([windows_to_P(w, M, S) for w in wins]).to(v.device)
    return P, wins
