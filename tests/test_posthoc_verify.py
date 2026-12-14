"""tools/posthoc_verify.py helpers: margin and paired bootstrap."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))


def test_margin_true_minus_strongest_wrong():
    from posthoc_verify import margin

    f = np.array([[[0.1, 0.5, 0.3], [0.9, 0.2, 0.4]]])
    y = np.array([[1, 2]])
    assert np.allclose(margin(f, y), [[0.5 - 0.3, 0.4 - 0.9]])


def test_paired_ci_constant_difference_and_zero():
    from posthoc_verify import paired_ci

    idx = np.random.default_rng(0).integers(0, 50, (200, 50))
    assert np.allclose(paired_ci(np.full(50, 0.02), idx), [2.0, 2.0, 2.0])
    m, lo, hi = paired_ci(np.r_[np.full(25, 0.2), np.full(25, -0.2)], idx)
    assert abs(m) < 1e-12 and lo < 0 < hi
