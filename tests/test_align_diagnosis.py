"""tools/align_diagnosis.py: the optimality check detects a wrong plan; planted structures are what they claim."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))

import align_diagnosis as D  # noqa: E402


def cosines(n=12, seed=0):
    rng = np.random.default_rng(seed)
    return 0.25 + 0.03 * rng.standard_normal((n, 5, 5, 7, 3)), np.tile(np.arange(5), (n, 1))


def test_kkt_accepts_the_solution_and_rejects_others():
    C, _ = cosines()
    P = D.solve(C)
    assert D.kkt_residual(C, P) < 1e-6
    assert D.kkt_residual(C, D.solve(C, lam=0.3)) > 1e-3
    assert D.kkt_residual(C, np.full_like(C, 1 / 21)) > 1e-3


def test_ordered_segmentations():
    assert len(D.PATHS) == 15 and np.allclose(D.PATHS.sum(2), 1 / 7)
    stage = D.PATHS.argmax(2)
    assert (np.diff(stage, axis=1) >= 0).all() and (stage[:, 0] == 0).all() and (stage[:, -1] == 2).all()


def test_planted_structure():
    _, y = cosines(40)
    e, i = np.ogrid[:40, :5]
    s = D.planted(y, "order", np.random.default_rng(0))
    assert np.allclose(s.sum(-1), 0) and set(np.unique(s)) == {-0.5, 1.0}
    ordered = np.array([[any((s[a, b, c] > 0).tolist() == (p > 0).tolist() for p in D.PATHS) for c in range(5)]
                        for a in range(40) for b in range(5)]).reshape(40, 5, 5)
    assert ordered[e, i, y].all() and ordered.sum() == 200        # only the true class follows the true order
    a = D.planted(y, "absent", np.random.default_rng(0))
    assert np.count_nonzero(np.abs(a).sum((-2, -1))) == 200


def test_free_reordering_defeats_the_formal_score():
    """With a clear stage structure, uncharged plans let wrong stage orders score almost as high as the true one."""
    C, y = cosines(60)
    X = C + 0.2 * D.planted(y, "order", np.random.default_rng(1))
    r = {k: D.acc(v, y).mean() for k, v in D.scores(X).items()}
    assert r["monotone"] > 95 and r["fixed"] > 80
    assert r["own"] < r["fixed"] - 20 and r["own_charged"] > r["own"]


def test_text_distances():
    e = np.eye(4)
    t = np.stack([np.stack([e[0], e[0], e[0]]), np.stack([e[1], e[2], e[3]])])  # one class without, one with distinct stages
    out = D.text_distances(5 * t)
    assert np.isclose(out["between_stages_of_a_class"], 0.5) and np.isclose(out["between_classes"], 1.0)
