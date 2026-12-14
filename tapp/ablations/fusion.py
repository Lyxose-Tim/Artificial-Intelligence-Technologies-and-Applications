"""E4. No torch, no encoder, no parameter fitting."""
import numpy as np

from .common import VARIANTS, SWAPS, arrays, load_swap, require, save
from .statistics import accuracy, describe_seeds, did, paired, transitions

BETAS = (0., .10, .25, .50, .75, .90, 1.)
DELTA = 1e-12
RULES = [("mul", None)] + [(r, b) for r in ("add", "norm") for b in BETAS]


def standardize(x):
    x = x.astype(np.float64)
    return (x - x.mean(-1, keepdims=True)) / np.maximum(x.std(-1, keepdims=True), DELTA)


def fuse(vis, sem, rule, beta):
    if rule == "mul":
        return vis * sem * 64
    if rule == "norm":
        return (1 - beta) * standardize(vis) + beta * standardize(sem)
    require(rule == "add", rule)
    return 64 * ((1 - beta) * vis.astype(np.float64) + beta * sem.astype(np.float64))


def scale(x):
    sd = x.astype(np.float64).std(-1)
    return dict(mean_sd=float(sd.mean()), zero=int((sd == 0).sum()),
                near_zero=int(((sd > 0) & (sd < DELTA)).sum()))


def agreement(pred, v, s):
    diff = v != s
    both = int(diff.sum())
    return dict(agree_vis=float((pred == v).mean()), agree_sem=float((pred == s).mean()),
                disagreements=both, **{
                    k: float(mask[diff].mean()) if both else None
                    for k, mask in (("follow_vis", pred == v), ("follow_sem", pred == s),
                                    ("neither", (pred != v) & (pred != s)))})


def analyze(z, repeats=10_000):
    y, vis = z["y"], z["vis"]
    vp = vis.argmax(-1)
    values, rows, raw = {}, {}, dict(episode=z["episode"], y=y, vis=vis)
    mul = {v: z[v + "_fused"].argmax(-1) for v in VARIANTS}
    for rule, beta in RULES:
        tag = "mul" if beta is None else f"{rule}_{beta:.2f}"
        acc = {}
        for v in VARIANTS:
            sem = z[v + "_sem"]
            raw[v + "_sem"] = sem
            f = fuse(vis, sem, rule, beta)
            require(np.isfinite(f).all(), "Nonfinite fusion")
            pred, sp = f.argmax(-1), sem.argmax(-1)
            if rule == "mul":
                require(np.array_equal(f, z[v + "_fused"]), "P1 product mismatch")
            if beta in (0., 1.):
                require(np.array_equal(pred, vp if beta == 0 else sp), "Endpoint mismatch")
            key = tag + "/" + v
            raw[key + "/scores"] = f
            acc[v] = accuracy(pred, y)
            values[key + "/accuracy_pct"] = acc[v]
            values[key + "/vs_mul_pp"] = acc[v] - accuracy(mul[v], y)
            rows[key] = dict(rule=rule, beta=beta, alignment=v,
                             vs_mul=transitions(pred, mul[v], y),
                             vs_own_mul=transitions(pred, mul["own"], y),
                             vis=scale(vis), sem=scale(sem), fused=scale(f),
                             **agreement(pred, vp, sp))
            values[key + "/vs_own_mul_pp"] = acc[v] - accuracy(mul["own"], y)
        for ref in VARIANTS[1:]:
            key = tag + "/own_minus_" + ref
            values[key + "_pp"] = acc["own"] - acc[ref]
            values[key + "_did_pp"] = did(acc["own"], acc[ref],
                                           accuracy(mul["own"], y), accuracy(mul[ref], y))
            rows[tag + "/own"]["vs_" + ref] = transitions(
                raw[tag + "/own/scores"].argmax(-1), raw[tag + "/" + ref + "/scores"].argmax(-1), y)
        values[tag + "/constref_minus_uniform_pp"] = acc["constref"] - acc["uniform"]
    return dict(cells=rows, paired=paired(values, repeats), delta=DELTA, ddof=0), raw, values


def run(source, out):
    seeds = []
    for rid in SWAPS:
        report, raw, values = analyze(load_swap(source, rid))
        save(out / (rid + ".json"), report)
        arrays(out / (rid + ".npz"), **raw, **values)
        if rid.startswith("B2_"):
            seeds.append(report["paired"])
    save(out / "B2_descriptive.json", describe_seeds(seeds))
