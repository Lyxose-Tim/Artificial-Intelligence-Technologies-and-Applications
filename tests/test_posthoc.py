"""tools/posthoc.py: alignment-weight substitution reproduces the model's own scoring."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))


def test_alignment_variants_match_semantic_score():
    from posthoc import alignment_variants
    from tapp.scoring.ot import OTConfig
    from tapp.scoring.semantic import MethodSpec, semantic_score
    from tapp.scoring.windows import fixed_P

    torch.manual_seed(0)
    v, t = torch.randn(5, 7, 16), torch.randn(5, 3, 16)
    mask = torch.ones(5, 3, dtype=torch.bool)
    from tapp.scoring.semantic import cosine_matrix

    C = cosine_matrix(v, t, mask)
    vis = torch.rand(5, 5)
    cfg = OTConfig(lam=0.2, tau=1.0, eps=0.05, grad_iters=50)
    var = alignment_variants(C, vis, mask.sum(1), cfg)
    sem_ref, P_ref, _ = semantic_score(v, t, mask, MethodSpec(alignment="ot", ot=cfg))
    assert torch.allclose(var["own"][1], sem_ref, atol=1e-6) and torch.allclose(var["own"][0], P_ref, atol=1e-6)
    sem_fix, _, _ = semantic_score(v, t, mask, MethodSpec(alignment="fixed"))
    assert torch.allclose(var["fixed"][1], sem_fix, atol=1e-6)
    assert torch.allclose(var["fixed"][0][0, 0], fixed_P(7, 3))
    Q = var["constref"][0]
    assert torch.allclose(Q[0, 0], Q[3, 2]) and abs(float(Q[0, 0].sum()) - 1) < 1e-6
    assert torch.allclose(var["uniform"][0][1, 1], torch.full((7, 3), 1 / 21))
    assert torch.allclose(var["own"][2], vis * var["own"][1] * 64)
    # lambda = 0: the constant-similarity plan is uniform
    Q0 = alignment_variants(C, vis, mask.sum(1), OTConfig(lam=0.0, tau=1.0, eps=0.05))["constref"][0][0, 0]
    assert torch.allclose(Q0, torch.full((7, 3), 1 / 21), atol=1e-6)


def test_val_style_acc_matches_training_log():
    import numpy as np
    import torch

    from posthoc import REPRO_TOL, val_style_acc

    y = np.tile(np.arange(5), (500, 1))
    fused = np.zeros((500, 5, 5))
    fused[:, np.arange(3), np.arange(3)] = 1.0      # 3 of 5 correct in every episode
    fused[:, 3, 0] = fused[:, 4, 0] = 1.0
    logged = 100 * float(np.mean([float(torch.tensor([1., 1., 1., 0., 0.]).mean()) for _ in range(500)]))
    assert logged != 60.0 and abs(val_style_acc(fused, y) - logged) < 1e-9
    assert abs(100 * (fused.argmax(-1) == y).mean() - logged) < REPRO_TOL   # plain mean also within tolerance
    fused[0, 2, 2] = 0.0; fused[0, 2, 1] = 1.0                            # one query wrong: 0.04 pp
    assert abs(val_style_acc(fused, y) - logged) > REPRO_TOL


def test_run_env_records_device():
    import torch

    from posthoc import run_env

    env = run_env(torch, torch.device("cpu"))
    assert env["device"] == "cpu" and "CUDA_VISIBLE_DEVICES" in env and env["torch"] == torch.__version__
