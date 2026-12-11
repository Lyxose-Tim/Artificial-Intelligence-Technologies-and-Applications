"""Unified semantic scoring interface (plan §4.1).

    C[q,c,i,j] = cos(v_i, t_j)                FP32, [Nq, n_way, M, S_max]; j >= S_c masked
    sem[q,c]   = sum_ij P[q,c,i,j] C[q,c,i,j]  (score_mode = frame_cos, main line)

Fixed windows (B0, B0-T, V0), LGA (B1) and scheme C (B2, A-O, A-M, V1) differ only through P,
with sum_ij P = 1. B0-P changes the scoring (``pooled_cos``), B3 uses its own path score
(Soft-DTW), G0 uses unordered pooling; these three do not use the frame_cos formula.
``score_layout = legacy_transposed`` (B0-T, diag D-A / D-C) reproduces the official
[class x query] matrix multiplied element-wise with the [query x class] visual matrix.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Optional

import torch
import torch.nn.functional as F

from . import lga as lga_mod
from . import ot as ot_mod
from . import sdtw as sdtw_mod
from .windows import fixed_P

ALIGNMENTS = ("fixed", "lga", "ot", "sdtw", "bag")


@dataclass
class MethodSpec:
    alignment: str = "fixed"
    score_mode: str = "frame_cos"        # frame_cos | pooled_cos
    score_layout: str = "fixed"          # fixed | legacy_transposed
    ot: Optional[ot_mod.OTConfig] = None
    sdtw_gamma: Optional[float] = None
    want_alignment: bool = False         # B3: compute E = dsDTW/dD (evaluation heat maps only)

    def __post_init__(self):
        if self.alignment not in ALIGNMENTS:
            raise ValueError(self.alignment)
        if self.score_mode not in ("frame_cos", "pooled_cos"):
            raise ValueError(self.score_mode)
        if self.score_layout not in ("fixed", "legacy_transposed"):
            raise ValueError(self.score_layout)
        if self.score_mode == "pooled_cos" and self.alignment in ("sdtw", "bag"):
            raise ValueError("pooled_cos needs a P-based alignment")
        if self.alignment == "ot" and self.ot is None:
            raise ValueError("ot config missing")
        if self.alignment == "sdtw" and self.sdtw_gamma is None:
            raise ValueError("sdtw gamma missing")


def cosine_matrix(v: torch.Tensor, t: torch.Tensor, stage_mask: torch.Tensor) -> torch.Tensor:
    """v [Nq, M, D], t [n_way, S_max, D], stage_mask [n_way, S_max] -> C [Nq, n_way, M, S_max] FP32."""
    vn = F.normalize(v.float(), p=2, dim=-1)
    tn = F.normalize(t.float(), p=2, dim=-1)
    C = torch.einsum("qid,cjd->qcij", vn, tn)
    return C * stage_mask[None, :, None, :].to(C.dtype)


def _groups(n_stages: list[int]) -> dict[int, list[int]]:
    g: dict[int, list[int]] = {}
    for c, s in enumerate(n_stages):
        g.setdefault(int(s), []).append(c)
    return g


def semantic_score(v: torch.Tensor, t: torch.Tensor, stage_mask: torch.Tensor, spec: MethodSpec):
    """Returns (sem [Nq, n_way] FP32, P [Nq, n_way, M, S_max] FP32 or None, aux dict)."""
    Nq, M, _ = v.shape
    n_way, S_max, _ = t.shape
    n_stages = stage_mask.sum(1).tolist()
    aux: dict = {}
    dev = v.device

    if spec.alignment == "bag":
        m = stage_mask.to(t.dtype)[..., None]
        t_bar = (t * m).sum(1) / m.sum(1)
        v_bar = v.mean(1)
        sem = F.normalize(v_bar.float(), dim=-1) @ F.normalize(t_bar.float(), dim=-1).t()
        return _layout(sem, spec), None, aux

    C = cosine_matrix(v, t, stage_mask)
    groups = _groups(n_stages)

    if spec.alignment == "sdtw":
        sem = C.new_zeros(Nq, n_way)
        E_full = C.new_zeros(Nq, n_way, M, S_max) if spec.want_alignment else None
        for S, cs in groups.items():
            Csub = C[:, cs, :, :S].reshape(Nq * len(cs), M, S)
            s = sdtw_mod.sdtw_score(Csub, spec.sdtw_gamma).float().reshape(Nq, len(cs))
            sem[:, cs] = s
            if E_full is not None:
                E = sdtw_mod.expected_alignment(Csub, spec.sdtw_gamma).float().reshape(Nq, len(cs), M, S)
                E_full[:, cs, :, :S] = E
        return _layout(sem, spec), E_full, aux

    # P-based alignments
    P = C.new_zeros(Nq, n_way, M, S_max)
    if spec.alignment == "fixed":
        for S, cs in groups.items():
            P[:, cs, :, :S] = fixed_P(M, S, device=dev)
    elif spec.alignment == "lga":
        wins_all = {}
        for S, cs in groups.items():
            Pq, wins = lga_mod.lga_P(v, S)
            P[:, cs, :, :S] = Pq[:, None]
            wins_all[S] = wins
        aux["lga_windows"] = wins_all
    elif spec.alignment == "ot":
        infos = []
        for S, cs in groups.items():
            Csub = C[:, cs, :, :S].reshape(Nq * len(cs), M, S)
            Psub, info = ot_mod.solve(Csub, spec.ot)
            P[:, cs, :, :S] = Psub.float().reshape(Nq, len(cs), M, S)
            d = asdict(info)
            d["S"] = S
            d["n_pairs"] = Nq * len(cs)
            infos.append(d)
        aux["ot"] = infos

    col_mass = P.detach().sum(2)  # [Nq, n_way, S_max]
    aux["col_mass_max"] = col_mass.amax(-1)

    if spec.score_mode == "frame_cos":
        sem = (P * C).sum((2, 3))
    else:  # pooled_cos: u_j = sum_i P_ij v_i / sum_i P_ij with raw v; sem = mean_j cos(u_j, t_j)
        w = P.sum(2)  # [Nq, n_way, S_max]
        u = torch.einsum("qcij,qid->qcjd", P, v.float()) / w.clamp_min(1e-12)[..., None]
        cos_u = (F.normalize(u, dim=-1) * F.normalize(t.float(), dim=-1)[None]).sum(-1)
        m = stage_mask.to(cos_u.dtype)[None]
        sem = (cos_u * m).sum(-1) / m.sum(-1)
    return _layout(sem, spec), P, aux


def _layout(sem: torch.Tensor, spec: MethodSpec) -> torch.Tensor:
    if spec.score_layout == "legacy_transposed":
        if sem.shape[0] != sem.shape[1]:
            raise ValueError("legacy_transposed needs Nq == n_way (closed set, n_query = 1)")
        return sem.t()
    return sem
