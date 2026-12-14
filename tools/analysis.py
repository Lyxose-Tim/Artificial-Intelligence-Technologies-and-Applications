"""Statistical analysis of the formal runs (plan §6.5, §3.4, §3.5, §7, §8, §13).

    python tools/analysis.py            # -> reports/analysis/stats.json and reports/analysis/analysis.md

Numbers are read only from runs/<run_id>/ files (hard rule 2); nothing here selects a model, parameter,
threshold or budget. Two kinds of analyses are kept apart in the output:

* planned (§6.5): episode-level means with 95% CI; paired per-episode differences on the same manifest
  with a 10,000-replicate bootstrap (seed 0, as tools/summarize.py); seeds reported individually with
  mean and range; R6 / R7 tables.
* added, labelled "exploratory": Holm adjustment over the §3.4 comparison family; a query-video cluster
  bootstrap (episodes reuse the same test videos); the minimum detectable paired difference at the
  achieved number of episodes; noise of the best-checkpoint rule (500 validation episodes); a query-order
  simulation of the legacy transposed layout (B0-T); AUROC bootstrap intervals for R7-A.

The training seed is the replication unit for claims about methods; episode intervals only describe
evaluation sampling of one trained model (pseudoreplication otherwise).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tapp import paths  # noqa: E402
from tapp.fileio import read_json, write_json  # noqa: E402
from tapp.metrics import auroc  # noqa: E402

N_BOOT = 10000
SEED = 0
BRANCHES = ("vis", "sem", "fused")
DATASETS = ("ssv2", "hmdb51")
SEEDS = (916, 2026)
MAIN = ("B0", "B1", "B2", "V0", "V1")

# plan §3.4: (A, B) means A - B; seed 916 unless the pair also exists for seed 2026
FAMILY = {
    "ssv2": [("B0", "B0-T"), ("B0", "B0-P"), ("B1", "B0"), ("B2", "B0"), ("B2", "B1"), ("B2", "A-O"),
             ("B2", "A-M"), ("B2", "B3"), ("V1", "V0"), ("V1", "B2")],
    "hmdb51": [("B1", "B0"), ("B2", "B0"), ("B2", "B1"), ("V1", "V0"), ("V1", "B2")],
}


# ----------------------------------------------------------------------------- loading
def run_exists(rid: str, proto: str = "closed") -> bool:
    return (paths.run_dir(f"eval-{proto}_{rid}") / f"preds_{proto}.npz").exists()


_PREDS: dict = {}


def closed_preds(rid: str) -> dict:
    if rid not in _PREDS:
        with np.load(paths.run_dir(f"eval-closed_{rid}") / "preds_closed.npz") as z:
            _PREDS[rid] = {k: z[k] for k in z.files}
    return _PREDS[rid]


def correct(z, branch: str) -> np.ndarray:
    """[episodes, queries] 0/1 (closed set: every query is known)."""
    return (z[branch].argmax(-1) == z["y"]).astype(np.float64)


_MANIFEST: dict = {}


def query_videos(ds: str) -> np.ndarray:
    """[episodes, queries] video index of each query in the test manifest (query slot = class slot)."""
    if ds not in _MANIFEST:
        m = read_json(paths.episodes_dir() / ds / "test.json")
        _MANIFEST[ds] = np.array([[q[0] for q in e["query"]] for e in m["episodes"]], dtype=np.int64)
    return _MANIFEST[ds]


# ----------------------------------------------------------------------------- statistics
def mean_ci(per_episode: np.ndarray) -> dict:
    x = np.asarray(per_episode, np.float64)
    se = x.std(ddof=1) / np.sqrt(len(x))
    return {"mean": 100 * x.mean(), "ci95": 100 * 1.96 * se, "n": int(len(x))}


def boot_means(d: np.ndarray, n_boot: int = N_BOOT, seed: int = SEED, chunk: int = 500) -> np.ndarray:
    rng = np.random.default_rng(seed)
    out = np.empty(n_boot)
    for s in range(0, n_boot, chunk):
        k = min(chunk, n_boot - s)
        out[s:s + k] = d[rng.integers(0, len(d), size=(k, len(d)))].mean(1)
    return out


def paired(a: np.ndarray, b: np.ndarray) -> dict:
    """a, b: per-episode accuracies (0..1) on the same manifest."""
    d = np.asarray(a, np.float64) - np.asarray(b, np.float64)
    bm = boot_means(d)
    lo, hi = np.percentile(bm, [2.5, 97.5])
    p = min(1.0, 2 * min((bm <= 0).mean(), (bm >= 0).mean()))
    sd = d.std(ddof=1)
    return {"diff": 100 * d.mean(), "lo": 100 * lo, "hi": 100 * hi, "p_boot": max(p, 1 / N_BOOT),
            "n": int(len(d)), "sd_episode_diff": 100 * sd,
            # minimum detectable paired difference, two-sided alpha 0.05, power 0.80 (normal approximation)
            "mde80": 100 * (1.959964 + 0.841621) * sd / np.sqrt(len(d))}


def cluster_ci(ca: np.ndarray, cb: np.ndarray, videos: np.ndarray, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    """Query-video cluster bootstrap of the paired difference (exploratory): resample test videos used as
    queries with replacement, each carrying all of its query appearances."""
    d = (ca - cb).ravel()
    v = videos.ravel()
    uniq, inv = np.unique(v, return_inverse=True)
    s = np.bincount(inv, weights=d, minlength=len(uniq))
    c = np.bincount(inv, minlength=len(uniq)).astype(np.float64)
    rng = np.random.default_rng(seed)
    out = np.empty(n_boot)
    for i in range(0, n_boot, 1000):
        k = min(1000, n_boot - i)
        idx = rng.integers(0, len(uniq), size=(k, len(uniq)))
        out[i:i + k] = s[idx].sum(1) / c[idx].sum(1)
    lo, hi = np.percentile(out, [2.5, 97.5])
    return {"lo": 100 * lo, "hi": 100 * hi, "n_videos": int(len(uniq))}


def holm(ps: list[float]) -> list[float]:
    order = np.argsort(ps)
    m = len(ps)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * ps[i])
        adj[i] = min(1.0, running)
    return adj.tolist()


# ----------------------------------------------------------------------------- sections
def main_table() -> dict:
    out = {}
    for ds in DATASETS:
        for m in MAIN + ("B0-P", "B0-T", "A-O", "A-M", "B3"):
            per = {}
            for s in SEEDS:
                rid = f"{m}_{ds}_s{s}"
                if not run_exists(rid):
                    continue
                z = closed_preds(rid)
                per[s] = {b: mean_ci(correct(z, b).mean(1)) for b in BRANCHES}
            if not per:
                continue
            fused = [per[s]["fused"]["mean"] for s in per]
            out[f"{ds}/{m}"] = {"per_seed": {str(k): v for k, v in per.items()}, "n_seeds": len(per),
                                "fused_mean": float(np.mean(fused)),
                                "fused_range": float(np.ptp(fused)) if len(fused) > 1 else None,
                                "episode_ci95_mean": float(np.mean([per[s]["fused"]["ci95"] for s in per]))}
    return out


def comparisons() -> dict:
    out = {}
    for ds, pairs in FAMILY.items():
        vids = query_videos(ds)
        rows = []
        for a, b in pairs:
            for s in SEEDS:
                ra, rb = f"{a}_{ds}_s{s}", f"{b}_{ds}_s{s}"
                if not (run_exists(ra) and run_exists(rb)):
                    continue
                za, zb = closed_preds(ra), closed_preds(rb)
                row = {"A": a, "B": b, "seed": s}
                for br in ("fused", "sem", "vis"):
                    ca, cb = correct(za, br), correct(zb, br)
                    row[br] = paired(ca.mean(1), cb.mean(1))
                    if br == "fused":
                        row[br]["cluster"] = cluster_ci(ca, cb, vids)
                rows.append(row)
        # Holm over the seed-916 family (one test per planned comparison), fused branch
        idx = [i for i, r in enumerate(rows) if r["seed"] == 916]
        adj = holm([rows[i]["fused"]["p_boot"] for i in idx])
        for i, p in zip(idx, adj):
            rows[i]["fused"]["p_holm"] = p
        out[ds] = rows
    return out


def seed_consistency() -> dict:
    """Same comparison in both seeds (sign agreement); seeds are the replication unit."""
    out = {}
    for ds in DATASETS:
        for a, b in (("B2", "B0"), ("V1", "B2"), ("V1", "B0")):
            diffs = {}
            for s in SEEDS:
                ra, rb = f"{a}_{ds}_s{s}", f"{b}_{ds}_s{s}"
                if run_exists(ra) and run_exists(rb):
                    diffs[str(s)] = paired(correct(closed_preds(ra), "fused").mean(1),
                                           correct(closed_preds(rb), "fused").mean(1))["diff"]
            if len(diffs) == 2:
                v = list(diffs.values())
                out[f"{ds}/{a}-{b}"] = {"per_seed": diffs, "mean": float(np.mean(v)),
                                        "same_sign": bool(np.sign(v[0]) == np.sign(v[1]))}
    return out


def checkpoint_noise() -> dict:
    """Validation history and the checkpoint chosen by the D7 rule (best on 500 validation episodes, ties to
    the later one). Descriptive only: the paired best-vs-last difference is measured by tools/posthoc.py
    ckpt-val, not approximated here."""
    out = {}
    for d in sorted(paths.proj("runs").iterdir()):
        vh = d / "val_history.json"
        if not vh.exists() or d.name.startswith("tune-"):
            continue
        h = read_json(vh)
        best = max(h, key=lambda r: (r["acc_fused"], r["episode"]))
        last = h[-1]
        accs = sorted((r["acc_fused"] for r in h), reverse=True)
        out[d.name] = {"best_episode": best["episode"], "best_val": best["acc_fused"], "last_val": last["acc_fused"],
                       "gap_best_to_runner_up": accs[0] - accs[1] if len(accs) > 1 else None,
                       "history": [(r["episode"], r["acc_fused"]) for r in h]}
    return out


def query_order_simulation() -> dict:
    """Legacy transposed layout (X2) under every query order (exploratory, uses saved scores only).

    Saved for B0-T: vis[q,c] and sem_T = S^T with S[q,c] the fixed-layout semantic score; logits =
    vis * sem * 64 (task_adapter.forward). Task-MSA among queries carries no position over the query
    axis, so permuting the queries permutes the rows of vis and S. With query row r holding the query of
    class pi(r), the legacy layout scores (r, c) with S[pi(c), r]; the label of row r is pi(r). All 5! = 120
    orders are enumerated (the test protocol uses the identity). The same on B0 (fixed layout) must leave the
    accuracy unchanged (control). Row r (true class pi(r)) receives the semantic score S[pi^2(r), r], i.e. the
    diagonal entry only where pi^2(r) = r; orders are grouped by that count (5 for the 26 involutions).
    """
    import itertools

    res = {}
    for rid, legacy in (("B0-T_ssv2_s916", True), ("B0_ssv2_s916", False)):
        if not run_exists(rid):
            continue
        z = closed_preds(rid)
        vis, sem, fused, y = (z[k].astype(np.float64) for k in ("vis", "sem", "fused", "y"))
        assert np.allclose(fused, vis * sem * 64, rtol=1e-3, atol=1e-3), "fused != vis*sem*64"
        S = np.transpose(sem, (0, 2, 1)) if legacy else sem          # fixed-layout S[q, c]
        n = y.shape[1]
        rows, groups, per = [], {}, []
        for perm in itertools.permutations(range(n)):
            pi = np.array(perm)
            vis_p, S_p = vis[:, pi, :], S[:, pi, :]                    # row r holds the query of class pi[r]
            sem_p = np.transpose(S_p, (0, 2, 1)) if legacy else S_p
            acc = 100 * float(((vis_p * sem_p).argmax(-1) == pi[None, :]).mean())
            invol = bool((pi[pi] == np.arange(n)).all())
            # the true class of row r gets S[pi^2(r), r]: a diagonal entry iff pi^2(r) = r (a true query-text
            # match, not necessarily the query at position r)
            key = f"{int((pi[pi] == np.arange(n)).sum())} rows with pi^2(r) = r"
            groups.setdefault(key, []).append(acc)
            rows.append(acc)
            if perm != tuple(range(n)):  # the protocol order is reported separately
                per.append((acc, invol))
        rows = np.array(rows)
        res[rid] = {"layout": "legacy_transposed" if legacy else "fixed", "acc_identity_order": rows[0],
                    "acc_all_orders_mean": float(rows.mean()), "acc_all_orders_min": float(rows.min()),
                    "acc_all_orders_max": float(rows.max()), "n_orders": int(len(rows)),
                    "by_type": {k: {"n": len(v), "mean": float(np.mean(v))} for k, v in sorted(groups.items())},
                    "per_order": per}
    return res


def r6() -> dict:
    out = {}
    for d in sorted(paths.proj("runs").glob("eval-r6_*")):
        mp = d / "metrics_r6.json"
        if not mp.exists():
            continue
        met = read_json(mp)
        clean = np.load(d / "preds_r6_clean.npz")
        cc = correct(clean, "fused").mean(1)
        rows = {"clean": {"acc": met["clean"]["acc_fused"], "latency": met["clean"].get("latency_s_mean")}}
        for cond in met:
            if cond == "clean":
                continue
            z = np.load(d / f"preds_r6_{cond}.npz")
            assert (z["episode"] == clean["episode"]).all()
            frames_changed = None
            if "frames" in z.files and z["frames"].shape == clean["frames"].shape:
                frames_changed = float((z["frames"] != clean["frames"]).any(axis=(1, 2)).mean())
            elif "frames" in z.files:
                frames_changed = 1.0  # different number of frames (T = 16)
            changed = lambda k: float((np.abs(z[k].astype(np.float64) - clean[k]) > 1e-6).any(axis=(1, 2)).mean())
            rows[cond] = {"acc": met[cond]["acc_fused"], "drop": paired(correct(z, "fused").mean(1), cc),
                          "frames_changed_frac": frames_changed,
                          "sem_changed_frac": changed("sem"), "vis_changed_frac": changed("vis"),
                          "text_changed_classes": met[cond].get("text_changed_classes"),
                          "latency": met[cond].get("latency_s_mean")}
        out[d.name[len("eval-r6_"):]] = rows
    return out


def r7a(n_boot: int = 2000, seed: int = SEED) -> dict:
    out = {}
    for d in sorted(paths.proj("runs").glob("eval-r7a_*")):
        mp, pp = d / "metrics_r7a.json", d / "preds_r7a_r7a_test.npz"
        if not (mp.exists() and pp.exists()):
            continue
        met, z = read_json(mp), np.load(pp)
        unk = (z["y"] < 0)
        sig = {"MSP": -z["signal_msp"], "pred_entropy": z["signal_pred_entropy"]}
        if "signal_match_entropy" in z.files:
            sig["match_entropy"] = z["signal_match_entropy"]
        rng = np.random.default_rng(seed)
        E = unk.shape[0]
        idxs = rng.integers(0, E, size=(n_boot, E))
        rows = {}
        boots = {}
        for name, s in sig.items():
            a = auroc(s.ravel(), unk.ravel())
            bs = np.array([auroc(s[i].ravel(), unk[i].ravel()) for i in idxs])
            boots[name] = bs
            rows[name] = {"auroc": a, "lo": float(np.percentile(bs, 2.5)), "hi": float(np.percentile(bs, 97.5)),
                          "oscr": met[name]["oscr"], "operating_point": met["operating_points"][name]}
        if "match_entropy" in boots:
            dd = boots["match_entropy"] - boots["MSP"]
            rows["match_entropy_minus_MSP"] = {"diff": rows["match_entropy"]["auroc"] - rows["MSP"]["auroc"],
                                               "lo": float(np.percentile(dd, 2.5)),
                                               "hi": float(np.percentile(dd, 97.5))}
        rows["known_acc"] = {b: met[f"known_acc_{b}"] for b in BRANCHES}
        out[d.name[len("eval-r7a_"):]] = rows
    return out


def r7b() -> dict:
    out = {}
    for d in sorted(paths.proj("runs").glob("eval-r7b_*")):
        mp = d / "metrics_r7b.json"
        if not mp.exists():
            continue
        met = read_json(mp)
        out[d.name[len("eval-r7b_"):]] = {
            "source": met["source_dataset"], "target": met["target_dataset"],
            **{v: {b: met[v][f"acc_{b}"] for b in BRANCHES} for v in ("r7b", "r7b_nooverlap")}}
    return out


def prior_removal(ms, cfg, Q, U, tv) -> dict:
    """Same B2 representation without the temporal prior (exploratory; from the saved P alone).

    Semi-relaxed optimality: P_ij = exp((f_i + g_j - K_ij) / eps) with g_j = tau (log b_j - log m_j), m the
    column mass, so K_ij = g_j - eps log P_ij up to a row constant (rows are hard constraints: row constants do
    not change the plan). With K = 1 - C + lambda R this gives the similarity part C up to row constants;
    re-solving with lambda must reproduce P (check), re-solving with lambda = 0 gives the plan without prior,
    compared with its own constant-similarity reference (uniform). Contrast: SD of the row-centred similarity
    and of the row-centred lambda R, both in units of eps.
    """
    import torch

    from tapp.scoring import ot as ot_mod

    M, S = ms[0].shape
    R = ot_mod.temporal_prior(M, S).double().numpy()
    tight = dict(eps=cfg.eps, tau=cfg.tau, max_iter=100000, tol_p=1e-14, tol_row=1e-14)

    def solve(cos, lam):
        return ot_mod.solve(torch.tensor(cos)[None], ot_mod.OTConfig(lam=lam, **tight))[0][0].numpy()

    rep_err, d_lam, d_0, contrast = [], [], [], []
    for P in ms:
        g = cfg.tau * (np.log(1.0 / S) - np.log(P.sum(0)))
        cos = 1 - (g[None, :] - cfg.eps * np.log(P)) + cfg.lam * R
        rep_err.append(float(np.abs(solve(cos, cfg.lam) - P).max()))
        d_lam.append(tv(P, Q))
        d_0.append(tv(solve(cos, 0.0), U))
        contrast.append(float((cos - cos.mean(1, keepdims=True)).std() / cfg.eps))
    return {"reproduce_max_abs": max(rep_err), "tv_to_ref_with_prior": float(np.mean(d_lam)),
            "tv_to_ref_without_prior": float(np.mean(d_0)), "increased": int(sum(b > a for a, b in zip(d_lam, d_0))),
            "n": len(ms), "similarity_contrast_over_eps": [float(np.mean(contrast)), min(contrast), max(contrast)],
            "prior_contrast_over_eps": float((cfg.lam * (R - R.mean(1, keepdims=True))).std() / cfg.eps)}


def fig1_shape() -> dict:
    """Descriptive shape of the Fig. 1 P matrices (18 frozen SSv2 test videos, seed 916; exploratory).
    Per stage j: centre of mass over the 7 temporal positions and normalized entropy of P[:, j] / sum_i P[i, j]."""
    p = paths.proj("reports", "analysis", "figures", "fig1", "cloud_alignment.json")
    if not p.exists():
        return {}
    mat = {k: np.asarray(v, np.float64) for k, v in json.loads(p.read_bytes())["mat"].items()}
    pos = np.arange(1, 8, dtype=np.float64)
    import torch

    from tapp.config import load_config
    from tapp.scoring import ot as ot_mod

    scfg = load_config(paths.run_dir("B2_ssv2_s916") / "config.resolved.yaml")
    o = scfg["ot"]
    cfg = ot_mod.OTConfig(lam=float(o["lambda"]), tau=float(o["tau"]), eps=float(o.get("eps", 0.05)))
    Q = ot_mod.solve(torch.full((1, 7, 3), 0.25, dtype=torch.float64), cfg)[0][0].numpy()
    mat["constref_all"] = Q
    U = np.full((7, 3), 1 / 21)
    B0 = next(m for k, m in mat.items() if k.startswith("B0_"))
    tv = lambda a, b: 0.5 * float(np.abs(a - b).sum())  # noqa: E731
    out = {"constref_params": {"lambda": cfg.lam, "tau": cfg.tau, "eps": cfg.eps}}
    for j in ("B0", "B1", "B2", "constref"):
        ms = [m for k, m in mat.items() if k.startswith(j + "_")]
        w = [m / m.sum(0, keepdims=True) for m in ms]
        com = np.array([(x * pos[:, None]).sum(0) for x in w])
        ent = np.array([-(x * np.log(np.clip(x, 1e-12, 1))).sum(0) / np.log(len(pos)) for x in w])
        out[j] = {"n_videos": len(ms), "stage_centre_mean": com.mean(0).tolist(), "stage_centre_sd": com.std(0).tolist(),
                  "monotone_frac": float(np.mean([(np.diff(c) > 0).all() for c in com])),
                  "norm_entropy_mean": ent.mean(0).tolist(), "max_entry": float(max(m.max() for m in ms)),
                  "col_mass_range": [float(min(m.sum(0).min() for m in ms)), float(max(m.sum(0).max() for m in ms))]}
        if j == "B2":
            out["B2_prior_removed"] = prior_removal(ms, cfg, Q, U, tv)
        if j in ("B1", "B2"):
            d = {"constref": [tv(m, Q) for m in ms], "uniform": [tv(m, U) for m in ms], "B0": [tv(m, B0) for m in ms]}
            out[j]["tv_mean"] = {k: float(np.mean(v)) for k, v in d.items()}
            out[j]["tv_order_constref_lt_uniform_lt_B0"] = float(np.mean(
                [a < b < c for a, b, c in zip(d["constref"], d["uniform"], d["B0"])]))
    return out


def latency_ot() -> dict:
    out = {}
    for d in sorted(paths.proj("runs").glob("eval-closed_*")):
        z = np.load(d / "preds_closed.npz")
        it = z["ot_iters"]
        out[d.name[len("eval-closed_"):]] = {
            "latency_s_mean": float(z["latency"].mean()),
            "ot_iters_mean": float(it.mean()) if it.size else None,
            "ot_hit_max_frac": float(z["ot_hit_max"].mean()) if z["ot_hit_max"].size else None}
    return out


# ----------------------------------------------------------------------------- report
def f(x, nd=2):
    return "—" if x is None else f"{x:.{nd}f}"


def pfmt(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def write_md(st: dict, path: Path) -> None:
    L = ["# Statistical analysis (generated by tools/analysis.py from runs/; no planned values)", "",
         "Replication unit for method claims: the training seed (n = 1 or 2 per cell). Episode intervals "
         "describe evaluation sampling of one trained model only. Bootstrap: 10,000 replicates, seed 0, "
         "percentile 95% intervals.", ""]
    L += ["## A. Main results by seed (closed set, 10,000 test episodes)", "",
          "| dataset | method | seed | vis | sem | fused (95% CI) |", "|---|---|---|---|---|---|"]
    for k, v in st["main"].items():
        ds, m = k.split("/")
        for s, r in v["per_seed"].items():
            L.append(f"| {ds} | {m} | {s} | {f(r['vis']['mean'])} | {f(r['sem']['mean'])} | "
                     f"{f(r['fused']['mean'])} ± {f(r['fused']['ci95'])} |")
        if v["n_seeds"] > 1:
            L.append(f"| {ds} | {m} | mean (range) | | | {f(v['fused_mean'])} ({f(v['fused_range'])}) |")
    L += ["", "## B. Planned paired comparisons (§3.4), fused accuracy, A − B in percentage points", "",
          "Episode CI: planned (§6.5). Video-cluster CI, Holm-adjusted p and MDE80: exploratory additions.", "",
          "| dataset | A − B | seed | diff | 95% CI (episodes) | 95% CI (query videos) | p_boot | p_Holm | "
          "MDE80 | sem diff [95% CI] |", "|---|---|---|---|---|---|---|---|---|---|"]
    for ds, rows in st["comparisons"].items():
        for r in rows:
            fu, se = r["fused"], r["sem"]
            L.append(f"| {ds} | {r['A']} − {r['B']} | {r['seed']} | {f(fu['diff'])} | [{f(fu['lo'])}, {f(fu['hi'])}] | "
                     f"[{f(fu['cluster']['lo'])}, {f(fu['cluster']['hi'])}] | {pfmt(fu['p_boot'])} | "
                     f"{pfmt(fu['p_holm']) if 'p_holm' in fu else '—'} | {f(fu['mde80'])} | "
                     f"{f(se['diff'])} [{f(se['lo'])}, {f(se['hi'])}] |")
    L += ["", "## C. Seed consistency (same comparison in both seeds)", "",
          "| comparison | seed 916 | seed 2026 | mean | same sign |", "|---|---|---|---|---|"]
    for k, v in st["seed_consistency"].items():
        L.append(f"| {k} | {f(v['per_seed'].get('916'))} | {f(v['per_seed'].get('2026'))} | {f(v['mean'])} | "
                 f"{'yes' if v['same_sign'] else 'no'} |")
    L += ["", "## D. Validation history and the D7 checkpoint (descriptive; paired best vs last: posthoc ckpt-val)", "",
          "| run | best (episode) | best val | last val | gap to runner-up | history |", "|---|---|---|---|---|---|"]
    for k, v in st["checkpoint_noise"].items():
        hist = ", ".join(f"{e // 1000}k {a:.1f}" for e, a in v["history"])
        L.append(f"| {k} | {v['best_episode']} | {f(v['best_val'], 1)} | {f(v['last_val'], 1)} | "
                 f"{f(v['gap_best_to_runner_up'], 2)} | {hist} |")
    L += ["", "## E. Legacy transposed layout under every query order (exploratory, saved scores only)", "",
          "| checkpoint | layout | test acc, query order = class order | all 120 orders: mean [min, max] | by order type |",
          "|---|---|---|---|---|"]
    for k, v in st["query_order"].items():
        bt = "; ".join(f"{t} (n={g['n']}): {g['mean']:.2f}" for t, g in v["by_type"].items())
        L.append(f"| {k} | {v['layout']} | {f(v['acc_identity_order'])} | {f(v['acc_all_orders_mean'])} "
                 f"[{f(v['acc_all_orders_min'])}, {f(v['acc_all_orders_max'])}] | {bt} |")
    L += ["", "## F. R6 (300 episodes each; drop = perturbed − clean, paired)", "",
          "| model | condition | fused acc | drop [95% CI] | input changed (episodes) | latency s/ep |",
          "|---|---|---|---|---|---|"]
    for k, rows in st["r6"].items():
        L.append(f"| {k} | clean | {f(rows['clean']['acc']['mean'])} | — | — | {f(rows['clean']['latency'], 4)} |")
        for c, r in rows.items():
            if c == "clean":
                continue
            ch = r["frames_changed_frac"]
            if c.startswith("r6.3"):
                txt = (f"text {'of ' + str(r['text_changed_classes']) + ' classes' if r['text_changed_classes'] else 'paraphrased corpus'}; sem {100 * r['sem_changed_frac']:.0f}%, "
                       f"vis {100 * r['vis_changed_frac']:.0f}% of episodes")
            else:
                txt = f"frames {100 * ch:.0f}%, vis {100 * r['vis_changed_frac']:.0f}% of episodes" if ch is not None else "—"
            L.append(f"| {k} | {c} | {f(r['acc']['mean'])} | {f(r['drop']['diff'])} [{f(r['drop']['lo'])}, "
                     f"{f(r['drop']['hi'])}] | {txt} | {f(r['latency'], 4)} |")
    L += ["", "## G. R7-A open set (r7a_test, 1,000 episodes; AUROC unknown = positive)", "",
          "| model | signal | AUROC [95% CI] | OSCR | known accept / unknown reject at val threshold | known acc fused |",
          "|---|---|---|---|---|---|"]
    for k, rows in st["r7a"].items():
        for s in ("MSP", "match_entropy", "pred_entropy"):
            if s not in rows:
                continue
            r = rows[s]
            op = r["operating_point"]
            L.append(f"| {k} | {s}{' (suppl.)' if s == 'pred_entropy' else ''} | {r['auroc']:.3f} [{r['lo']:.3f}, {r['hi']:.3f}] | "
                     f"{r['oscr']:.3f} | {op['known_accept']:.3f} / {op['unknown_reject']:.3f} | "
                     f"{f(rows['known_acc']['fused']['mean'])} |")
        if "match_entropy_minus_MSP" in rows:
            r = rows["match_entropy_minus_MSP"]
            L.append(f"| {k} | match entropy − MSP | {r['diff']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}] | | | |")
    L += ["", "## H. R7-B cross-dataset (1,000 episodes per version; directions not compared)", "",
          "| source run | source → target | all target test classes | non-overlap pool |", "|---|---|---|---|"]
    for k, r in st["r7b"].items():
        L.append(f"| {k} | {r['source']} → {r['target']} | {f(r['r7b']['fused']['mean'])} ± {f(r['r7b']['fused']['ci95'])} | "
                 f"{f(r['r7b_nooverlap']['fused']['mean'])} ± {f(r['r7b_nooverlap']['fused']['ci95'])} |")
    if st.get("fig1_shape"):
        L += ["", "## I. Fig. 1 alignment shape (18 frozen SSv2 test videos, seed 916; descriptive)", "",
              "| method | stage centres (position 1–7), mean ± sd over videos | normalized entropy per stage | "
              "monotone | max entry | column mass range |", "|---|---|---|---|---|---|"]
        for j, v in st["fig1_shape"].items():
            if j in ("constref_params", "B2_prior_removed"):
                continue
            cen = ", ".join(f"{m:.2f} ± {s:.2f}" for m, s in zip(v["stage_centre_mean"], v["stage_centre_sd"]))
            L.append(f"| {j} | {cen} | {', '.join(f'{e:.2f}' for e in v['norm_entropy_mean'])} | "
                     f"{v['monotone_frac']:.0%} | {v['max_entry']:.3f} | [{v['col_mass_range'][0]:.3f}, "
                     f"{v['col_mass_range'][1]:.3f}] |")
        L += ["", f"constref = OT plan for a constant C with the B2 (SSv2) parameters {st['fig1_shape']['constref_params']} "
              "(prior, entropy and marginals only; identical for every video). Mean total-variation distance "
              "0.5·Σ|P − Q| over the 18 videos:", "", "| method | to constref | to uniform | to B0 | "
              "videos with constref < uniform < B0 |", "|---|---|---|---|---|"]
        for j in ("B1", "B2"):
            v = st["fig1_shape"][j]
            L.append(f"| {j} | {v['tv_mean']['constref']:.4f} | {v['tv_mean']['uniform']:.4f} | "
                     f"{v['tv_mean']['B0']:.4f} | {v['tv_order_constref_lt_uniform_lt_B0']:.0%} |")
        pr = st["fig1_shape"].get("B2_prior_removed")
        if pr:
            sc = pr["similarity_contrast_over_eps"]
            L += ["", f"Same B2 representation without the temporal prior (similarity part recovered from P by the "
                  f"semi-relaxed optimality conditions; re-solving with lambda reproduces P to {pr['reproduce_max_abs']:.1e}): "
                  f"TV to the respective constant-similarity reference {pr['tv_to_ref_with_prior']:.4f} (lambda as trained) "
                  f"-> {pr['tv_to_ref_without_prior']:.4f} (lambda = 0), larger in {pr['increased']}/{pr['n']} videos. "
                  f"Row-centred similarity contrast {sc[0]:.3f} eps (range {sc[1]:.3f}-{sc[2]:.3f}) vs temporal-prior "
                  f"contrast {pr['prior_contrast_over_eps']:.3f} eps."]
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def main():
    out_dir = paths.proj("reports", "analysis")
    out_dir.mkdir(parents=True, exist_ok=True)
    st = {"main": main_table(), "comparisons": comparisons(), "seed_consistency": seed_consistency(),
          "checkpoint_noise": checkpoint_noise(), "query_order": query_order_simulation(), "r6": r6(),
          "r7a": r7a(), "r7b": r7b(), "latency_ot": latency_ot(), "fig1_shape": fig1_shape(),
          "settings": {"n_boot": N_BOOT, "seed": SEED, "numpy": np.__version__}}
    write_json(out_dir / "stats.json", st)
    write_md(st, out_dir / "analysis.md")
    print(f"-> {out_dir / 'analysis.md'}")


if __name__ == "__main__":
    main()
