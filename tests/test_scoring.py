"""Fixed windows, pooled_cos, LGA, G0, Soft-DTW, layouts (plan §9.7 unit tests)."""
import numpy as np
import pytest
import torch

from tapp.scoring.lga import cluster_segments, lga_P
from tapp.scoring.sdtw import expected_alignment, sdtw_score, soft_dtw
from tapp.scoring.semantic import MethodSpec, cosine_matrix, semantic_score
from tapp.scoring.windows import fixed_P, fixed_windows

TABLE = {
    (7, 3): [(1, 3), (3, 5), (5, 7)],
    (7, 2): [(1, 4), (4, 7)],
    (7, 4): [(1, 3), (3, 4), (4, 6), (6, 7)],
    (15, 3): [(1, 6), (6, 10), (10, 15)],
    (15, 2): [(1, 8), (8, 15)],
    (15, 4): [(1, 5), (5, 8), (8, 12), (12, 15)],
}


@pytest.mark.parametrize("MS", list(TABLE))
def test_fixed_windows_table(MS):
    M, S = MS
    assert fixed_windows(M, S) == TABLE[MS]
    P = fixed_P(M, S, dtype=torch.float64)
    assert abs(P.sum().item() - 1) < 1e-12


def test_m7_s3_equals_official_nine_terms():
    torch.manual_seed(0)
    v = torch.randn(5, 7, 16)
    t = torch.randn(5, 3, 16)
    mask = torch.ones(5, 3, dtype=torch.bool)
    sem, P, _ = semantic_score(v, t, mask, MethodSpec("fixed"))
    vn = torch.nn.functional.normalize(v, dim=-1)
    tn = torch.nn.functional.normalize(t, dim=-1)
    ref = torch.zeros(5, 5)
    for i in range(3):  # official loop: frames 2i, 2i+1, 2i+2 with stage i
        for k in (2 * i, 2 * i + 1, 2 * i + 2):
            ref += vn[:, k] @ tn[:, i].t()
    assert torch.allclose(sem, ref / 9, atol=1e-6)


def test_pooled_cos_equals_eq14_15():
    torch.manual_seed(1)
    for M, S in [(7, 3), (7, 4), (15, 2)]:
        v = torch.randn(3, M, 8)
        t = torch.randn(4, S, 8)
        mask = torch.ones(4, S, dtype=torch.bool)
        sem, _, _ = semantic_score(v, t, mask, MethodSpec("fixed", score_mode="pooled_cos"))
        ref = torch.zeros(3, 4)
        for j, (a, b) in enumerate(fixed_windows(M, S)):
            u = v[:, a - 1:b].mean(1)  # raw features averaged over the window
            ref += torch.nn.functional.normalize(u, dim=-1) @ torch.nn.functional.normalize(t[:, j], dim=-1).t()
        assert torch.allclose(sem, ref / S, atol=1e-5)


def test_variable_S_padding_does_not_change_scores():
    torch.manual_seed(2)
    v = torch.randn(2, 7, 8)
    t = torch.randn(3, 4, 8)
    mask = torch.tensor([[1, 1, 0, 0], [1, 1, 1, 0], [1, 1, 1, 1]], dtype=torch.bool)
    for spec in (MethodSpec("fixed"), MethodSpec("lga")):
        sem, P, _ = semantic_score(v, t, mask, spec)
        for c, S in enumerate((2, 3, 4)):
            s1, _, _ = semantic_score(v, t[c:c + 1, :S], torch.ones(1, S, dtype=torch.bool), spec)
            assert torch.allclose(sem[:, c], s1[:, 0], atol=1e-6)
            assert torch.all(P[:, c, :, S:] == 0)


def test_legacy_transposed_layout():
    torch.manual_seed(3)
    v = torch.randn(5, 7, 8)
    t = torch.randn(5, 3, 8)
    mask = torch.ones(5, 3, dtype=torch.bool)
    a, _, _ = semantic_score(v, t, mask, MethodSpec("fixed"))
    b, _, _ = semantic_score(v, t, mask, MethodSpec("fixed", score_layout="legacy_transposed"))
    assert torch.equal(b, a.t())
    with pytest.raises(ValueError):
        semantic_score(v[:3], t, mask, MethodSpec("fixed", score_layout="legacy_transposed"))


def test_g0_order_invariant():
    torch.manual_seed(4)
    v = torch.randn(4, 7, 8)
    t = torch.randn(5, 3, 8)
    mask = torch.ones(5, 3, dtype=torch.bool)
    a, _, _ = semantic_score(v, t, mask, MethodSpec("bag"))
    b, _, _ = semantic_score(v, t[:, [2, 0, 1]], mask, MethodSpec("bag"))
    assert torch.allclose(a, b, atol=1e-6)


# ---------------------------------------------------------------- LGA
def test_lga_contiguous_cover_and_overlap():
    torch.manual_seed(5)
    v = torch.randn(6, 7, 16)
    for S in (2, 3, 4):
        wins = cluster_segments(v, S)
        for w in wins:
            assert len(w) == S
            covered = sorted(set(i for seg in w for i in seg))
            assert covered == list(range(7))
            for j, seg in enumerate(w):
                assert seg == list(range(seg[0], seg[-1] + 1))  # contiguous
                if j < S - 1:
                    assert seg[-1] == w[j + 1][0]  # right extension by one frame
        P, _ = lga_P(v, S)
        assert torch.allclose(P.sum((1, 2)), torch.ones(6), atol=1e-6)


def test_lga_tie_takes_smaller_index():
    v = torch.zeros(1, 4, 2)
    v[0, :, 0] = 1.0  # all adjacent cosines equal -> always merge the first pair
    w = cluster_segments(v, 2)[0]
    assert w == [[0, 1, 2, 3], [3]]


# ---------------------------------------------------------------- Soft-DTW
def naive_sdtw(D, gamma):
    M, S = D.shape
    R = np.full((M + 1, S + 1), np.inf)
    R[0, 0] = 0
    for i in range(1, M + 1):
        for j in range(1, S + 1):
            r = np.array([R[i - 1, j], R[i, j - 1], R[i - 1, j - 1]])
            m = r.min()
            sm = m - gamma * np.log(np.exp(-(r - m) / gamma).sum()) if np.isfinite(m) else np.inf
            R[i, j] = D[i - 1, j - 1] + sm
    return R[M, S]


def hard_dtw(D):
    M, S = D.shape
    R = np.full((M + 1, S + 1), np.inf)
    R[0, 0] = 0
    for i in range(1, M + 1):
        for j in range(1, S + 1):
            R[i, j] = D[i - 1, j - 1] + min(R[i - 1, j], R[i, j - 1], R[i - 1, j - 1])
    return R[M, S]


@pytest.mark.parametrize("MS", [(7, 2), (7, 3), (7, 4), (15, 3)])
def test_sdtw_matches_naive(MS):
    rng = np.random.default_rng(0)
    D = rng.random((4, *MS))
    for g in (0.05, 0.2, 1.0):
        out = soft_dtw(torch.from_numpy(D), g).numpy()
        ref = np.array([naive_sdtw(d, g) for d in D])
        assert np.allclose(out, ref, atol=1e-9)


def test_sdtw_gamma_to_zero_is_hard_dtw():
    rng = np.random.default_rng(1)
    D = rng.random((3, 7, 3))
    out = soft_dtw(torch.from_numpy(D), 1e-4).numpy()
    assert np.allclose(out, [hard_dtw(d) for d in D], atol=2e-3)


def test_sdtw_score_convention_and_grad():
    cos = torch.full((1, 7, 3), 0.25, dtype=torch.float64)
    s = sdtw_score(cos, 0.05)
    assert 0.3 < float(s) < 0.5  # plan §6.5: about 0.41 when every cosine is 0.25 (gamma = 0.05)
    c = torch.rand(5, 7, 4, dtype=torch.float64, requires_grad=True)
    sdtw_score(c, 0.2).sum().backward()
    assert torch.isfinite(c.grad).all()
    E = expected_alignment(c, 0.2)
    assert E.shape == c.shape and torch.isfinite(E).all()
