"""Paired estimates. All contrasts are constructed BEFORE resampling episodes."""
import numpy as np

from .common import require

N_BOOT = 10_000
SEED = 0


def paired(columns, repeats=N_BOOT):
    """Per-episode values already in reporting units. Bound memory even at 10k episodes."""
    require(all(np.ndim(v) == 1 for v in columns.values()), "One value per episode required")
    x = np.column_stack(list(columns.values())).astype(np.float64)
    n = len(x)
    require(x.ndim == 2 and n > 0 and np.isfinite(x).all(), "Invalid paired data")
    rng = np.random.default_rng(SEED)
    means = np.empty((repeats, x.shape[1]))
    for start in range(0, repeats, 200):
        size = min(200, repeats - start)
        idx = rng.integers(0, n, (size, n))
        counts = np.stack([np.bincount(row, minlength=n) for row in idx])
        means[start:start + size] = counts @ x / n
    low, high = np.percentile(means, [2.5, 97.5], axis=0)
    return {key: dict(mean=float(m), lo=float(l), hi=float(h))
            for key, m, l, h in zip(columns, x.mean(0), low, high)}


def describe_seeds(reports):
    """Mean of point estimates only. Never pool the episodes of two trained models."""
    require(len(reports) == 2 and reports[0].keys() == reports[1].keys(), "Unmatched seed reports")
    return {k: (reports[0][k]["mean"] + reports[1][k]["mean"]) / 2 for k in reports[0]}


def transitions(pred, ref, y):
    return dict(changed_fraction=float((pred != ref).mean()),
                right_to_wrong=int(((ref == y) & (pred != y)).sum()),
                wrong_to_right=int(((ref != y) & (pred == y)).sum()))


def accuracy(pred, y):
    return 100 * (pred == y).mean(axis=1)


def interaction(b2, ao, am, aom):
    return {"prior_relaxed": b2 - ao, "prior_strict": am - aom,
            "relax_prior": b2 - am, "relax_no_prior": ao - aom,
            "interaction": (b2 - ao) - (am - aom)}


def did(own, ref, own_mul, ref_mul):
    return (own - ref) - (own_mul - ref_mul)
