"""tools/ablation_verify.py primitives: TV, entropy, fusion endpoints and the bootstrap."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))


def test_tv_entropy_and_uniform_plan():
    from ablation_verify import entropy, tv

    u = np.full((7, 3), 1 / 21)
    assert abs(entropy(u) - 1.0) < 1e-12
    p = np.zeros((7, 3))
    p[:, 0] = 1 / 7
    assert abs(entropy(p)) < 1e-12 and abs(tv(p, u) - 2 / 3) < 1e-12


def test_fusion_endpoints_follow_single_branch():
    from ablation_verify import fuse

    rng = np.random.default_rng(1)
    vis, sem = rng.random((4, 5, 5)).astype(np.float32), rng.random((4, 5, 5)).astype(np.float32)
    for rule in ("add", "norm"):
        assert np.array_equal(fuse(vis, sem, rule, 0.0).argmax(-1), vis.argmax(-1))
        assert np.array_equal(fuse(vis, sem, rule, 1.0).argmax(-1), sem.argmax(-1))
    assert np.allclose(fuse(vis, sem, "mul", None), vis * sem * 64)


def test_bootstrap_constant_and_mean():
    from ablation_verify import bootstrap

    r = bootstrap({"c": np.full(40, 0.5), "x": np.r_[np.ones(20), -np.ones(20)]})
    assert r["c"] == {"mean": 0.5, "lo": 0.5, "hi": 0.5}
    assert abs(r["x"]["mean"]) < 1e-12 and r["x"]["lo"] < 0 < r["x"]["hi"]


def test_check_paired_rejects_nonfinite_values():
    from ablation_verify import Check

    good = {"a": {"mean": 1.0, "lo": 0.5, "hi": 1.5}}
    bad = {"a": {"mean": float("nan"), "lo": 0.5, "hi": 1.5}}
    c = Check()
    c.paired("nan_recomputed", bad, good)
    c.paired("nan_archived", good, bad)
    c.paired("same", good, good)
    assert c.fails == ["nan_recomputed", "nan_archived"]
    assert c.items["nan_recomputed"]["nonfinite"] == ["a/mean"]


def test_check_paired_requires_identical_key_sets():
    from ablation_verify import Check

    r = {"mean": 0.0, "lo": 0.0, "hi": 0.0}
    c = Check()
    c.paired("extra_key", {"a": r, "b": r}, {"a": r})
    c.paired("missing_key", {"a": r}, {"a": r, "b": r})
    assert c.fails == ["extra_key", "missing_key"]
