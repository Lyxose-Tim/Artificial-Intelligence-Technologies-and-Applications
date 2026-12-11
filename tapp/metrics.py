"""Metrics (plan §6.5, §8.1): accuracy with episode-level CI, paired bootstrap, AUROC, OSCR, scale stats."""
from __future__ import annotations

import numpy as np


def mean_ci(per_episode: np.ndarray) -> dict:
    """per_episode: accuracy (0..1) per episode -> mean and 95% CI in percent."""
    a = np.asarray(per_episode, dtype=np.float64)
    m = a.mean()
    h = 1.96 * a.std() / np.sqrt(len(a)) if len(a) > 1 else float("nan")
    return {"mean": 100 * m, "ci95": 100 * h, "n": int(len(a))}


def paired_bootstrap(a: np.ndarray, b: np.ndarray, n_boot: int = 10000, seed: int = 0) -> dict:
    """Per-episode accuracy difference a - b on the same manifest; 95% percentile interval (percent)."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    if a.shape != b.shape:
        raise ValueError("paired arrays must align")
    d = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    boots = d[idx].mean(1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"diff": 100 * d.mean(), "lo": 100 * lo, "hi": 100 * hi, "n": int(len(d)), "n_boot": n_boot}


def auroc(unknown_score: np.ndarray, is_unknown: np.ndarray) -> float:
    """AUROC with unknown as the positive class (score = higher means more likely unknown)."""
    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(np.asarray(is_unknown, int), np.asarray(unknown_score, float)))


def oscr(accept_known: np.ndarray, correct_known: np.ndarray, accept_unknown: np.ndarray) -> float:
    """Open-Set Classification Rate: area under CCR(theta) vs FPR(theta); accept = higher is 'known'."""
    sk, ck, su = (np.asarray(x, float) for x in (accept_known, correct_known, accept_unknown))
    thr = np.unique(np.concatenate([sk, su]))[::-1]
    ccr = [0.0] + [float(((sk >= t) & (ck > 0)).mean()) for t in thr]
    fpr = [0.0] + [float((su >= t).mean()) for t in thr]
    ccr.append(float((ck > 0).mean()))
    fpr.append(1.0)
    return float(np.trapz(ccr, fpr))


def threshold_at_tpr(accept_known: np.ndarray, rate: float = 0.95) -> float:
    """Acceptance threshold keeping ``rate`` of known queries (fit on r7a_val only)."""
    s = np.sort(np.asarray(accept_known, float))
    k = int(np.floor((1 - rate) * len(s)))
    return float(s[min(max(k, 0), len(s) - 1)])


def scale_stats(x: np.ndarray) -> dict:
    x = np.asarray(x, np.float64).ravel()
    return {"mean": float(x.mean()), "std": float(x.std()), "min": float(x.min()), "max": float(x.max())}


def softmax(z: np.ndarray, axis: int = -1) -> np.ndarray:
    z = z - z.max(axis=axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)


def normalized_entropy(p: np.ndarray, axis: int = -1) -> np.ndarray:
    k = p.shape[axis]
    return -(p * np.log(np.clip(p, 1e-30, None))).sum(axis) / np.log(k)


def matching_entropy(P: np.ndarray, n_stages: int) -> float:
    """§8.1: W = P/a_i (a_i = 1/M), H = -sum W log W / (M log S)."""
    M = P.shape[0]
    P = P[:, :n_stages]
    W = P * M
    H = -(W * np.log(np.clip(W, 1e-30, None))).sum()
    return float(H / (M * np.log(n_stages)))
