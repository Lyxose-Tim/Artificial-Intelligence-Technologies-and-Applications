"""tools/analysis.py helpers: Holm adjustment, paired bootstrap, query-video cluster bootstrap."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))


def test_holm_matches_definition():
    from analysis import holm

    adj = holm([0.01, 0.04, 0.03, 0.005])
    # sorted: 0.005*4=0.02, 0.01*3=0.03, 0.03*2=0.06, 0.04*1=0.04 -> monotone 0.06
    assert np.allclose(adj, [0.03, 0.06, 0.06, 0.02])
    assert holm([0.6, 0.9]) == [1.0, 1.0]


def test_paired_and_cluster_bootstrap():
    from analysis import cluster_ci, paired

    rng = np.random.default_rng(1)
    ca = (rng.random((400, 5)) < 0.6).astype(float)
    cb = ca.copy()
    cb[:, 0] = 0.0  # B misses slot 0 everywhere
    r = paired(ca.mean(1), cb.mean(1))
    assert abs(r["diff"] - 100 * ca[:, 0].mean() / 5) < 1e-9 and r["lo"] < r["diff"] < r["hi"]
    vids = np.arange(400 * 5).reshape(400, 5) % 50          # 50 query videos, each reused 40 times
    c = cluster_ci(ca, cb, vids, n_boot=2000)
    assert c["n_videos"] == 50 and c["lo"] < r["diff"] < c["hi"]
    # a difference identical on all appearances of every video -> cluster CI collapses to that value
    same = np.zeros((400, 5)); same[:, 0] = 1.0
    c0 = cluster_ci(same, np.zeros((400, 5)), np.tile(np.arange(5), (400, 1)), n_boot=500)
    assert c0["lo"] <= 20.0 <= c0["hi"]
