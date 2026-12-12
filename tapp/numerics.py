"""OT numerics: finite-difference reference gradients, K_grad selection, acceptance (plan §4.4, §9.5 ③④).

Reference solution: dual change / eps < 1e-12, at most 50,000 iterations; a matrix whose reference
(or any of its 2*M*S perturbed references) does not converge is a *reference failure* and is excluded.
Reference gradient: central finite differences of sem(C) = sum P_ref(C) * C w.r.t. C (FP64), all 2*M*S
perturbations solved in one batch. Relative error: ||g - g_ref||_2 / ||g_ref||_2 per matrix.
"""
from __future__ import annotations

import itertools
import time
from dataclasses import replace

import numpy as np
import torch

from .scoring.ot import OTConfig, solve, solve_reference

FD_STEP = 1e-5
K_CANDIDATES = (10, 30, 50, 100)
SHAPES = tuple((S, M) for S in (2, 3, 4) for M in (7, 15))


class NumericsInputError(ValueError):
    """Real cost matrices are missing or too few for a formal step ③ / ④ run."""


def ref_fail_ok(ok: torch.Tensor) -> bool:
    """§4.4: a cell passes when at most 5% of its references fail (exactly 5% passes).

    Integer comparison (20 * n_fail <= n_total), never a float ratio: 1/20 in FP32 is 0.05000000074.
    """
    n_total = int(ok.numel())
    n_fail = int((~ok).sum().item())
    return n_total > 0 and 20 * n_fail <= n_total


def check_real(real: dict | None, n: int) -> None:
    """Formal mode: every (S, M) group must exist and allow n draws without replacement."""
    if real is None:
        raise NumericsInputError("no real cost matrices")
    bad = [f"S{S}_M{M}: {len(real.get(f'S{S}_M{M}', []))}" for S, M in SHAPES
           if len(real.get(f"S{S}_M{M}", [])) < n]
    if bad:
        raise NumericsInputError(f"real cost-matrix groups missing or with fewer than {n} matrices: {bad}")


def method_grid() -> list[tuple[str, OTConfig]]:
    """All pre-registered candidates of B2, A-O and A-M (§4.4)."""
    g = []
    for lam, tau in itertools.product((0.05, 0.2), (0.1, 1.0)):
        g.append((f"B2_l{lam:g}_t{tau:g}", OTConfig(lam=lam, tau=tau)))
    for tau in (0.1, 1.0):
        g.append((f"A-O_t{tau:g}", OTConfig(lam=0.0, tau=tau)))
    for lam in (0.05, 0.2):
        g.append((f"A-M_l{lam:g}", OTConfig(lam=lam, tau=1.0, strict_col=True)))
    return g


def synthetic(n: int, M: int, S: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.rand(n, M, S, generator=g, dtype=torch.float64)


def reference_grad(C: torch.Tensor, cfg: OTConfig, h: float = FD_STEP):
    """C [B, M, S] FP64 -> (sem_ref [B], P_ref [B,M,S], grad_ref [B,M,S], ok [B])."""
    B, M, S = C.shape
    P0, ok0 = solve_reference(C, cfg)
    sem0 = (P0 * C).sum((1, 2))
    E = torch.eye(M * S, dtype=C.dtype, device=C.device).reshape(M * S, M, S)
    Cp = (C[:, None] + h * E[None]).reshape(B * M * S, M, S)
    Cm = (C[:, None] - h * E[None]).reshape(B * M * S, M, S)
    Pb, okb = solve_reference(torch.cat([Cp, Cm]), cfg)
    sem_b = (Pb * torch.cat([Cp, Cm])).sum((1, 2))
    sp, sm = sem_b[: B * M * S], sem_b[B * M * S:]
    grad = ((sp - sm) / (2 * h)).reshape(B, M, S)
    okp = okb[: B * M * S].reshape(B, M * S).all(1) & okb[B * M * S:].reshape(B, M * S).all(1)
    return sem0, P0, grad, ok0 & okp


def autograd_grad(C: torch.Tensor, cfg: OTConfig):
    Cg = C.clone().requires_grad_(True)
    P, info = solve(Cg, cfg)
    sem = (P * Cg).sum((1, 2))
    (g,) = torch.autograd.grad(sem.sum(), Cg)
    return sem.detach(), P.detach(), g, info


def rel_err(g: torch.Tensor, g_ref: torch.Tensor) -> torch.Tensor:
    return (g - g_ref).flatten(1).norm(dim=1) / g_ref.flatten(1).norm(dim=1).clamp_min(1e-300)


def cell_iter(real: dict | None, n: int = 20, seed: int = 0, strict: bool = True):
    """Yields (source, S, M, C[n,M,S]) for synthetic (a) and real (b) matrices.

    ``strict`` (formal runs): every real group must hold >= n matrices (raises NumericsInputError);
    with ``strict=False`` (tests only) missing groups are skipped and small groups are drawn whole.
    """
    if strict:
        check_real(real, n)
    for S, M in SHAPES:
        yield "synthetic", S, M, synthetic(n, M, S, seed + 100 * S + M)
        if real is not None:
            key = f"S{S}_M{M}"
            if key in real and len(real[key]):
                arr = real[key]
                rng = np.random.default_rng(seed + S * 31 + M)
                idx = rng.choice(len(arr), size=min(n, len(arr)), replace=False)
                yield "real", S, M, torch.from_numpy(np.asarray(arr[idx], dtype=np.float64))


def select_kgrad(real: dict | None, device, n: int = 20, log=print, strict: bool = True) -> dict:
    cells = []
    for name, cfg in method_grid():
        for src, S, M, C in cell_iter(real, n, strict=strict):
            C = C.to(device)
            sem_r, P_r, g_r, ok = reference_grad(C, cfg)
            rec = {"method": name, "source": src, "S": S, "M": M, "n": int(C.shape[0]),
                   "ref_fail": int((~ok).sum()), "ref_fail_frac": int((~ok).sum()) / int(ok.numel()),
                   "reference_ok": ref_fail_ok(ok)}
            for K in K_CANDIDATES:
                _, _, g, _ = autograd_grad(C, replace(cfg, grad_iters=K))
                e = rel_err(g, g_r)[ok]
                rec[f"max_rel_err_K{K}"] = float(e.max()) if e.numel() else float("nan")
            cells.append(rec)
            log(rec)
    ref_ok = all(c["reference_ok"] for c in cells)
    chosen = None
    for K in K_CANDIDATES:
        if all(c[f"max_rel_err_K{K}"] <= 0.01 for c in cells):
            chosen = K
            break
    return {"k_grad": chosen if chosen is not None else "full", "reference_ok": ref_ok,
            "rule": "smallest K in {10,30,50,100} with max relative gradient error <= 1% in every cell "
                    "(successful references only); any cell with > 5% reference failures -> step fails; "
                    "none -> full unroll from f=g=0 (max 1000)", "cells": cells, **coverage(cells, n)}


def coverage(cells: list[dict], n: int) -> dict:
    """Distinct (method, source, S, M) records and matrices checked (8 x 2 x 3 x 2 = 96 x n expected)."""
    combos = {(c["method"], c["source"], c["S"], c["M"]) for c in cells}
    return {"n_cells": len(cells), "n_distinct_cells": len(combos), "n_matrices": int(sum(c["n"] for c in cells)),
            "expected_cells": len(method_grid()) * 2 * len(SHAPES), "n_per_cell": n}


def accept(real: dict | None, k_grad, device, n: int = 20, log=print, strict: bool = True) -> dict:
    cells, ok_all = [], True
    for name, base in method_grid():
        cfg = replace(base, grad_iters=k_grad)
        for src, S, M, C in cell_iter(real, n, seed=7, strict=strict):
            C = C.to(device)
            sem_r, P_r, g_r, ok = reference_grad(C, base)
            sem, P, g, info = autograd_grad(C, cfg)
            Pn = P.detach()
            row = float((Pn.sum(2) - 1.0 / M).abs().max())
            col = float((Pn.sum(1) - 1.0 / S).abs().max())
            okm = ok
            dP = float((Pn - P_r)[okm].abs().max()) if okm.any() else float("nan")
            dsem = float((sem - sem_r)[okm].abs().max()) if okm.any() else float("nan")
            ge = float(rel_err(g, g_r)[okm].max()) if okm.any() else float("nan")
            # stop-iteration distribution (per matrix, stage 1 with the training rule)
            iters = []
            for b in range(C.shape[0]):
                _, inf = solve(C[b: b + 1], replace(cfg, grad_iters=0))
                iters.append(inf.iters)
            # timing of one episode (Nq x n_way = 25 pairs) forward + backward
            Ce = C[torch.arange(25, device=C.device) % C.shape[0]].clone().requires_grad_(True)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.time()
            Pe, _ = solve(Ce, cfg)
            (Pe * Ce).sum().backward()
            if device.type == "cuda":
                torch.cuda.synchronize()
            dt = time.time() - t0
            passed = (dP <= 1e-7 and dsem <= 1e-7 and ge <= 0.01 and row < cfg.tol_row
                      and (not cfg.strict_col or col < cfg.tol_col) and ref_fail_ok(ok)
                      and not info.hit_max)
            rec = {"method": name, "source": src, "S": S, "M": M, "n": int(C.shape[0]), "max_dP": dP, "max_dsem": dsem, "max_grad_rel": ge,
                   "row_res": row, "col_res": col, "ref_fail": int((~ok).sum()), "hit_max": info.hit_max,
                   "iters_min": int(min(iters)), "iters_median": float(np.median(iters)), "iters_max": int(max(iters)),
                   "episode_fwd_bwd_s": dt, "PASS": passed}
            ok_all &= passed
            cells.append(rec)
            log(rec)
    cov = coverage(cells, n)
    if strict and cov["n_distinct_cells"] != cov["expected_cells"]:
        ok_all = False
    return {"k_grad": k_grad, "PASS": ok_all, "cells": cells, **cov,
            "thresholds": {"P": 1e-7, "sem": 1e-7, "grad_rel": 0.01, "row": 1e-9, "col_A-M": 1e-6}}
