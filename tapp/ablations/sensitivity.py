"""E2 uses the same 25-pair solve and FP32 scoring boundary as semantic_score."""
from dataclasses import replace

import numpy as np
import torch

from tapp.scoring.ot import solve
from .common import BRANCHES, arrays, check_order, check_scores, require, save
from .statistics import accuracy, paired, transitions

EPS = (.01, .025, .05, .10)
ALPHA = (0., .5, 1., 2., 4.)
BASE = (.05, 1.)


def tv(p, q):
    return .5 * np.abs(p - q).sum(axis=(-1, -2))


def entropy(p):
    m, s = p.shape[-2:]
    w = p * m
    return -(w * np.log(w, where=w > 0, out=np.zeros_like(w))).sum((-1, -2)) / (m * np.log(s))


@torch.no_grad()
def score(c, vis, cfg, alpha):
    # Scaling precedes the cost construction only. Keep the original tensor for scoring.
    plan, info = solve((alpha * c.double()).flatten(0, 1), cfg)
    p = plan.reshape_as(c)
    sem = (p.float() * c).sum((2, 3))
    return p, sem, vis * sem * 64, info


def evaluate(data, device, cfg, alpha):
    plans, sem, fused, diagnostics = [], [], [], []
    for c, v in zip(data["C"], data["vis"]):
        p, s, f, info = score(torch.as_tensor(c, device=device), torch.as_tensor(v, device=device),
                              cfg, alpha)
        plans.append(p.cpu().numpy())
        sem.append(s.cpu().numpy())
        fused.append(f.cpu().numpy())
        diagnostics.append([info.iters, info.max_dP, info.row_res, info.col_res, info.hit_max])
    return dict(P=np.stack(plans), sem=np.stack(sem), fused=np.stack(fused),
                vis=data["vis"], diagnostics=np.array(diagnostics))


def convergence(result):
    p, d = result["P"], result["diagnostics"]
    bad = {k: int((~np.isfinite(a)).sum()) for k, a in result.items()}
    if any(bad.values()):
        return dict(nonfinite=bad, valid=False, hit_max=int(d[:, 4].sum()))
    total = float(np.max(abs(p.sum((-2, -1)) - 1)))
    row = float(np.max(abs(p.sum(-1) - 1 / p.shape[-2])))
    return dict(nonfinite=bad, min_P=float(p.min()), row_res=row, total_res=total,
                col_deviation=float(d[:, 3].max()), max_step=float(d[:, 1].max()),
                iters=[float(q) for q in np.percentile(d[:, 0], [0, 50, 100])],
                hit_max=int(d[:, 4].sum()), valid=bool(p.min() >= 0 and row < 1e-9
                and total < 1e-9 and d[:, 4].sum() == 0 and d[:, 1].max() < 1e-9))


def reproduce(result, ref, variant):
    y = ref["y"]
    a, b = result["fused"], ref[variant + "_fused"]
    pred, target = a.argmax(-1), b.argmax(-1)
    err = abs(float(accuracy(pred, y).mean() - accuracy(target, y).mean()))
    sem_pred = result["sem"].argmax(-1)
    sem_ref = ref[variant + "_sem"].argmax(-1)
    detail = dict(max_abs_fused=float(np.abs(a - b).max()),
                  max_abs_vis=float(np.abs(result["vis"] - ref["vis"]).max()),
                  vis_changed=int((result["vis"].argmax(-1) != ref["vis"].argmax(-1)).sum()),
                  max_abs_sem=float(np.abs(result["sem"] - ref[variant + "_sem"]).max()),
                  sem_changed=int((sem_pred != sem_ref).sum()),
                  changed=int((pred != target).sum()), queries=y.size, accuracy_error_pp=err,
                  accuracy_ok=err < 1e-5)
    if variant == "own":
        detail["max_abs_plan_fp32"] = float(abs(result["P"].astype(np.float32) - ref["P_own"]).max())
    return detail


def replicated(control):
    return control.get("accuracy_ok", False) and all(
        control[k] == 0 for k in ("changed", "vis_changed", "sem_changed"))


def alignment_stats(p, ref, base, y, per, tag):
    mass = p.sum(-2)
    metrics = {"tv_const": tv(p, ref), "tv_base": tv(p, base), "entropy": entropy(p)}
    idx = (np.arange(len(y))[:, None], np.arange(y.shape[1]), y)
    out = {}
    for scope in ("all_pairs", "true_pairs"):
        w = mass if scope == "all_pairs" else mass[idx]
        out[scope] = dict(n=int(w.size // w.shape[-1]),
                          stage_mean=w.reshape(-1, w.shape[-1]).mean(0).tolist(),
                          stage_quantiles=np.percentile(w.reshape(-1, w.shape[-1]),
                                                        [0, 5, 50, 95, 100], axis=0).tolist())
        for k, values in metrics.items():
            x = values if scope == "all_pairs" else values[idx]
            per[f"{tag}/{scope}/{k}"] = x.reshape(len(y), -1).mean(1)
    return out


def analyze(data, ref, cfg, device, out, repeats=10_000):
    y = data["y"]
    n = len(y)
    check_order(data, n)
    check_order(ref, n)
    check_scores(data["vis"], n)
    require(data["C"].shape == (n, 5, 5, 7, 3) and np.isfinite(data["C"]).all()
            and np.array_equal(data["n_stages"], np.full((n, 5), 3)), "Invalid T0 cache")
    require(cfg.eps == BASE[0] and not cfg.strict_col and cfg.grad_iters == 50, "B2 config")
    controls, cells, per = {}, {}, {}
    # Both replication checks precede the rest of the sweep. Do not threshold raw score drift.
    initial = {}
    for alpha, variant in ((1., "own"), (0., "constref")):
        r = evaluate(data, device, cfg, alpha)
        initial[alpha] = r
        diag = convergence(r)
        controls[variant] = dict(convergence=diag)
        if diag["valid"]:
            controls[variant].update(reproduce(r, ref, variant))
    save(out / "replication.json", controls)
    require(all(replicated(v) for v in controls.values()),
            "Inspect controls before scanning")
    base = initial[1.]
    for eps in EPS:
        params = replace(cfg, eps=eps)
        const_valid = False
        for alpha in ALPHA:
            tag = f"eps{eps:g}_alpha{alpha:g}"
            res = initial[alpha] if eps == BASE[0] and alpha in initial else evaluate(data, device, params, alpha)
            require(np.array_equal(res["vis"], data["vis"]), "Visual scores changed in sweep")
            diag = convergence(res)
            if alpha == 0:
                const = res
                const_valid = diag["valid"]
            rec = cells[tag] = dict(epsilon=eps, alpha=alpha, lam=params.lam, tau=params.tau,
                                    rho=params.rho, convergence=diag)
            arrays(out / (tag + ".npz"), episode=data["episode"], y=y, **res)
            if not diag["valid"] or not const_valid:
                rec["excluded"] = "invalid solve or same-epsilon control"
                continue
            rec["alignment"] = alignment_stats(res["P"], const["P"], base["P"], y, per, tag)
            for branch in BRANCHES:
                f = res[branch]
                key = tag + "/" + branch
                pred = f.argmax(-1)
                acc = accuracy(pred, y)
                per[key + "/accuracy_pct"] = acc
                true = np.take_along_axis(f, y[..., None], -1)[..., 0]
                wrong = np.where(np.arange(5) == y[..., None], -np.inf, f).max(-1)
                per[key + "/margin"] = (true - wrong).mean(1)
                rec[branch] = {}
                for label, comp in (("base", base), ("const", const)):
                    other = comp[branch].argmax(-1)
                    per[key + "/vs_" + label + "_pp"] = acc - accuracy(other, y)
                    rec[branch][label] = transitions(pred, other, y)
            print(tag, diag, flush=True)
    report = dict(controls=controls, cells=cells, paired=paired(per, repeats),
                  diagnostic_columns=["iters", "max_step", "row_res", "col_deviation", "hit_max"],
                  stage_percentiles=[0, 5, 50, 95, 100])
    arrays(out / "episodes.npz", episode=data["episode"], y=y, **per)
    save(out / "summary.json", report)
    require(len(cells) == 20 and all("excluded" not in c for c in cells.values()),
            "Unconverged cells preserved for review")
    return report
