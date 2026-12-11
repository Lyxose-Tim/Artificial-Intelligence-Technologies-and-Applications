"""Scheme C: semi-relaxed entropic OT with a temporal prior (B2, A-O, A-M, V1; plan §4.4).

For each (q, c):  D = 1 - C,  R_ij = ((i-0.5)/M - (j-0.5)/S)^2,  K = D + lambda R
    min_{P>=0, P1=a} <P,K> + tau KL(P^T 1 || b) + eps sum P(log P - 1),  a = 1/M, b = 1/S.
Log-domain updates (each iteration: g first, then f; f = g = 0 at start):
    g_j <- rho eps (log b_j - LSE_i((f_i - K_ij)/eps))     rho = tau/(tau+eps); A-M: rho = 1
    f_i <- eps (log a_i - LSE_j((g_j - K_ij)/eps))
    P_ij = exp((f_i + g_j - K_ij)/eps)
Stopping (FP64): max|P_t - P_{t-1}| < tol_p and max|P1 - a| < tol_row; A-M also max|P^T1 - b| < tol_col.

Gradient modes (``grad_iters``):
  int K     two-stage: stage 1 under no_grad until the stopping rule (<= max_iter), stage 2 K
            differentiable iterations from the detached (f, g); gradients only through stage 2.
  'full'    full unroll from f = g = 0 with autograd, until the stopping rule (<= max_iter). This is
            also the G0 *test mode* (does not read ot_grad.yaml) and the fallback of §4.4.
Variable S is handled by the caller (grouping by S, see ``semantic.py``): no padded column ever
enters a log, so there is no -inf - (-inf).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Union

import torch


@dataclass
class OTConfig:
    eps: float = 0.05
    lam: float = 0.2
    tau: float = 1.0
    strict_col: bool = False  # A-M
    tol_p: float = 1e-9
    tol_row: float = 1e-9
    tol_col: float = 1e-6
    max_iter: int = 1000
    grad_iters: Union[int, str] = "full"

    @property
    def rho(self) -> float:
        return 1.0 if self.strict_col else self.tau / (self.tau + self.eps)

    @classmethod
    def from_dict(cls, d: dict) -> "OTConfig":
        d = dict(d)
        if "lambda" in d:
            d["lam"] = d.pop("lambda")
        keep = {k: d[k] for k in cls.__dataclass_fields__ if k in d}
        return cls(**keep)


@dataclass
class OTInfo:
    iters: int = 0          # stage-1 (or full) iterations until the stopping rule
    hit_max: bool = False
    max_dP: float = float("nan")
    row_res: float = float("nan")
    col_res: float = float("nan")
    grad_iters: int = 0
    extra: dict = field(default_factory=dict)


@lru_cache(maxsize=None)
def _prior_cpu(M: int, S: int) -> torch.Tensor:
    i = (torch.arange(1, M + 1, dtype=torch.float64) - 0.5) / M
    j = (torch.arange(1, S + 1, dtype=torch.float64) - 0.5) / S
    return (i[:, None] - j[None, :]) ** 2


def temporal_prior(M: int, S: int, device=None) -> torch.Tensor:
    return _prior_cpu(M, S).to(device)


def cost_matrix(cos: torch.Tensor, lam: float) -> torch.Tensor:
    """cos: [B, M, S] -> K (FP64)."""
    cos = cos.double()
    _, M, S = cos.shape
    K = 1.0 - cos
    if lam != 0.0:
        K = K + lam * temporal_prior(M, S, cos.device)
    return K


def _step(f, g, K, eps, rho, loga, logb):
    g = rho * eps * (logb - torch.logsumexp((f[:, :, None] - K) / eps, dim=1))
    f = eps * (loga - torch.logsumexp((g[:, None, :] - K) / eps, dim=2))
    return f, g


def _plan(f, g, K, eps):
    return torch.exp((f[:, :, None] + g[:, None, :] - K) / eps)


def _residuals(P, M, S):
    row = (P.sum(2) - 1.0 / M).abs().amax().item()
    col = (P.sum(1) - 1.0 / S).abs().amax().item()
    return row, col


def _converged(cfg: OTConfig, dP: float, row: float, col: float) -> bool:
    ok = dP < cfg.tol_p and row < cfg.tol_row
    if cfg.strict_col:
        ok = ok and col < cfg.tol_col
    return ok


def solve(cos: torch.Tensor, cfg: OTConfig, return_duals: bool = False):
    """cos: [B, M, S] cosine matrix (any float dtype, may require grad). Returns P (FP64), OTInfo."""
    K = cost_matrix(cos, cfg.lam)
    B, M, S = K.shape
    eps, rho = cfg.eps, cfg.rho
    loga, logb = -math.log(M), -math.log(S)
    info = OTInfo()
    f = K.new_zeros(B, M)
    g = K.new_zeros(B, S)

    if cfg.grad_iters == "full":
        P_prev = _plan(f, g, K, eps).detach()
        P = None
        for t in range(1, cfg.max_iter + 1):
            f, g = _step(f, g, K, eps, rho, loga, logb)
            P = _plan(f, g, K, eps)
            Pd = P.detach()
            dP = (Pd - P_prev).abs().amax().item()
            row, col = _residuals(Pd, M, S)
            P_prev = Pd
            info.iters = t
            if _converged(cfg, dP, row, col):
                break
        else:
            info.hit_max = True
        info.max_dP, info.row_res, info.col_res = dP, row, col
        info.grad_iters = info.iters
    else:
        k_grad = int(cfg.grad_iters)
        Kd = K.detach()
        with torch.no_grad():
            P_prev = _plan(f, g, Kd, eps)
            for t in range(1, cfg.max_iter + 1):
                f, g = _step(f, g, Kd, eps, rho, loga, logb)
                P1 = _plan(f, g, Kd, eps)
                dP = (P1 - P_prev).abs().amax().item()
                row, col = _residuals(P1, M, S)
                P_prev = P1
                info.iters = t
                if _converged(cfg, dP, row, col):
                    break
            else:
                info.hit_max = True
            info.max_dP, info.row_res, info.col_res = dP, row, col
        f, g = f.detach(), g.detach()
        if k_grad > 0:
            for _ in range(k_grad):
                f, g = _step(f, g, K, eps, rho, loga, logb)
            P = _plan(f, g, K, eps)
            info.row_res, info.col_res = _residuals(P.detach(), M, S)
        else:
            P = _plan(f, g, K, eps)
        info.grad_iters = k_grad
    if return_duals:
        return P, info, (f, g)
    return P, info


@torch.no_grad()
def solve_reference(cos: torch.Tensor, cfg: OTConfig, tol_dual: float = 1e-12, max_iter: int = 50000):
    """High-precision reference (numerics step ③/④): stop when max(|df|,|dg|)/eps < tol_dual.

    Returns P (FP64) and a bool tensor [B] ``converged`` (per matrix). Matrices that do not reach
    the tolerance within ``max_iter`` are *reference failures* and must not be used as a reference.
    """
    K = cost_matrix(cos.detach(), cfg.lam)
    B, M, S = K.shape
    eps, rho = cfg.eps, cfg.rho
    loga, logb = -math.log(M), -math.log(S)
    f = K.new_zeros(B, M)
    g = K.new_zeros(B, S)
    done = torch.zeros(B, dtype=torch.bool, device=K.device)
    for _ in range(max_iter):
        f2, g2 = _step(f, g, K, eps, rho, loga, logb)
        d = torch.maximum((f2 - f).abs().amax(1), (g2 - g).abs().amax(1)) / eps
        # freeze converged matrices so they stay exactly at their converged duals
        upd = ~done
        f = torch.where(upd[:, None], f2, f)
        g = torch.where(upd[:, None], g2, g)
        done = done | (d < tol_dual)
        if bool(done.all()):
            break
    return _plan(f, g, K, eps), done
