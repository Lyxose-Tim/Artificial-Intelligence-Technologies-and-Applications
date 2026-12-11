"""Scheme C OT: correctness vs POT, residuals, grouping, gradients (plan §9.7; part of step ①)."""
import math
from dataclasses import replace

import numpy as np
import pytest
import torch

from tapp.numerics import reference_grad, rel_err
from tapp.scoring.ot import OTConfig, cost_matrix, solve, solve_reference, temporal_prior
from tapp.scoring.semantic import MethodSpec, semantic_score

CFGS = {"B2": OTConfig(lam=0.2, tau=1.0), "B2_t0.1": OTConfig(lam=0.05, tau=0.1),
        "A-O": OTConfig(lam=0.0, tau=1.0), "A-M": OTConfig(lam=0.2, tau=1.0, strict_col=True)}


def rand_cos(n, M, S, seed=0):
    return torch.rand(n, M, S, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)


def test_semirelaxed_matches_pot():
    ot = pytest.importorskip("ot")
    C = rand_cos(4, 7, 3)
    for name in ("B2", "B2_t0.1", "A-O"):
        cfg = CFGS[name]
        P, info = solve(C, replace(cfg, grad_iters=0))
        assert not info.hit_max
        for b in range(4):
            K = cost_matrix(C[b:b + 1], cfg.lam)[0].numpy()
            a, bb = np.full(7, 1 / 7), np.full(3, 1 / 3)
            Pp = ot.unbalanced.sinkhorn_unbalanced(a, bb, K, cfg.eps, (np.inf, cfg.tau), method="sinkhorn",
                                                   numItermax=100000, stopThr=1e-14)
            assert np.abs(P[b].numpy() - Pp).max() < 1e-5


def test_balanced_matches_pot_sinkhorn():
    ot = pytest.importorskip("ot")
    C = rand_cos(3, 15, 4, seed=1)
    cfg = CFGS["A-M"]
    P, info = solve(C, replace(cfg, grad_iters=0))
    for b in range(3):
        K = cost_matrix(C[b:b + 1], cfg.lam)[0].numpy()
        Pp = ot.sinkhorn(np.full(15, 1 / 15), np.full(4, 1 / 4), K, cfg.eps, method="sinkhorn_log",
                         numItermax=100000, stopThr=1e-14)
        assert np.abs(P[b].numpy() - Pp).max() < 1e-5
    assert info.row_res < 1e-5 and info.col_res < 1e-5


@pytest.mark.parametrize("name", list(CFGS))
@pytest.mark.parametrize("M", [7, 15])
@pytest.mark.parametrize("S", [2, 3, 4])
def test_stopping_rule_and_residuals(name, M, S):
    cfg = CFGS[name]
    C = rand_cos(5, M, S, seed=M * S)
    P, info = solve(C, replace(cfg, grad_iters=0))
    assert not info.hit_max
    assert info.max_dP < cfg.tol_p and info.row_res < cfg.tol_row
    row = (P.sum(2) - 1 / M).abs().max().item()
    col = (P.sum(1) - 1 / S).abs().max().item()
    assert abs(row - info.row_res) < 1e-15 or row < cfg.tol_row
    if cfg.strict_col:
        assert col < cfg.tol_col
    # converged plan equals the high-precision reference
    Pr, ok = solve_reference(C, cfg)
    assert ok.all() and (P - Pr).abs().max() < 1e-6


def test_lambda_zero_disables_prior():
    C = rand_cos(2, 7, 3)
    assert torch.equal(cost_matrix(C, 0.0), 1 - C)
    assert not torch.equal(cost_matrix(C, 0.2), 1 - C)
    R = temporal_prior(7, 3)
    assert math.isclose(R[0, 0].item(), (0.5 / 7 - 0.5 / 3) ** 2)


@pytest.mark.parametrize("name", ["B2", "A-O", "A-M"])
@pytest.mark.parametrize("M", [7, 15])
@pytest.mark.parametrize("S", [2, 3, 4])
def test_full_unroll_gradient_matches_finite_differences(name, M, S):
    """G0 test mode (full unroll from f = g = 0) vs FP64 finite differences: rel. error <= 1e-4."""
    cfg = replace(CFGS[name], grad_iters="full")
    C = rand_cos(3, M, S, seed=7 + M + S)
    _, _, g_ref, ok = reference_grad(C, CFGS[name])
    assert ok.all()
    Cg = C.clone().requires_grad_(True)
    P, info = solve(Cg, cfg)
    assert not info.hit_max
    (g,) = torch.autograd.grad((P * Cg).sum(), Cg)
    assert rel_err(g, g_ref).max() <= 1e-4


def test_two_stage_code_path():
    """Fixed test parameter K = 10: shapes, gradients flow, no NaN (precision is checked in step ④)."""
    C = rand_cos(4, 7, 3).float().requires_grad_(True)
    P, info = solve(C, replace(CFGS["B2"], grad_iters=10))
    assert P.shape == (4, 7, 3) and P.dtype == torch.float64
    (P * C.double()).sum().backward()
    assert C.grad is not None and torch.isfinite(C.grad).all() and C.grad.abs().sum() > 0
    assert info.grad_iters == 10


def test_grouping_by_S_and_zero_padding():
    torch.manual_seed(0)
    v = torch.randn(3, 7, 16)
    t = torch.randn(3, 4, 16)
    mask = torch.tensor([[1, 1, 0, 0], [1, 1, 1, 0], [1, 1, 1, 1]], dtype=torch.bool)
    spec = MethodSpec("ot", ot=replace(CFGS["B2"], grad_iters=10))
    sem, P, aux = semantic_score(v, t, mask, spec)
    assert torch.isfinite(sem).all() and torch.isfinite(P).all()
    assert {a["S"] for a in aux["ot"]} == {2, 3, 4}
    for c, S in enumerate((2, 3, 4)):
        assert torch.all(P[:, c, :, S:] == 0)
        s1, P1, _ = semantic_score(v, t[c:c + 1, :S], torch.ones(1, S, dtype=torch.bool), spec)
        assert torch.allclose(sem[:, c], s1[:, 0], atol=1e-6)
        assert torch.allclose(P.sum((2, 3))[:, c], torch.ones(3), atol=1e-6)
