"""Independent, read-only re-computation of the E1-E4 supplementary ablations from the full archives.

    python -I tools/ablation_verify.py --e124 <dual_f462_01_full dir> --e3 <e3_ccb081a4c473_dual01_full dir> \
        --p1 <ph8921 results dir> --out <dir>

NumPy only; imports nothing from tapp, so it runs at any commit and never touches the execution commits'
verify scripts. Every per-episode (or per-class) column is rebuilt from the raw score / plan / embedding
arrays, resampled with its own bootstrap (default_rng(0), 10,000 replicates, chunks of 200, percentile 95%)
and compared with the archived summaries. Writes <out>/verification.json and the tables used by the report
(<out>/tables/*.csv). Exits 1 on any mismatch beyond 1e-9.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

N_BOOT, SEED, CHUNK, TOL = 10_000, 0, 200, 1e-9
METHODS = ("B2", "A-O", "A-M", "A-OM")
VARIANTS = ("own", "constref", "fixed", "uniform")
EPS, ALPHA = (0.01, 0.025, 0.05, 0.1), (0.0, 0.5, 1.0, 2.0, 4.0)
BETAS = (0.0, 0.10, 0.25, 0.50, 0.75, 0.90, 1.0)
TEXTS = ("T0", "Ta", "Td")
PAIRS = (("Ta", "T0"), ("Td", "Ta"), ("Td", "T0"))
SWAPS = ("B2_ssv2_s916", "B2_ssv2_s2026", "A-O_ssv2_s916")


# ---------------------------------------------------------------- primitives
def load(p: Path) -> dict:
    with np.load(p, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def acc(pred, y):
    return 100.0 * (pred == y).mean(axis=1)


def margin(f, y):
    true = np.take_along_axis(f, y[..., None], -1)[..., 0]
    wrong = np.where(np.arange(f.shape[-1]) == y[..., None], -np.inf, f).max(-1)
    return (true - wrong).mean(1)


def tv(p, q):
    return 0.5 * np.abs(p - q).sum(axis=(-1, -2))


def entropy(p):
    m, s = p.shape[-2:]
    w = p * m
    return -(w * np.log(w, where=w > 0, out=np.zeros_like(w))).sum((-1, -2)) / (m * np.log(s))


def flips(pred, ref, y):
    return dict(changed_fraction=float((pred != ref).mean()),
                right_to_wrong=int(((ref == y) & (pred != y)).sum()),
                wrong_to_right=int(((ref != y) & (pred == y)).sum()))


def bootstrap(cols: dict) -> dict:
    keys = list(cols)
    x = np.column_stack([np.asarray(cols[k], np.float64) for k in keys])
    n = len(x)
    rng = np.random.default_rng(SEED)
    means = np.empty((N_BOOT, x.shape[1]))
    for s in range(0, N_BOOT, CHUNK):
        idx = rng.integers(0, n, (min(CHUNK, N_BOOT - s), n))
        w = np.zeros((len(idx), n))
        rows = np.repeat(np.arange(len(idx)), n)
        np.add.at(w, (rows, idx.ravel()), 1.0)
        means[s:s + len(idx)] = w @ x / n
    lo, hi = np.percentile(means, [2.5, 97.5], axis=0)
    return {k: dict(mean=float(m), lo=float(a), hi=float(b)) for k, m, a, b in zip(keys, x.mean(0), lo, hi)}


class Check:
    def __init__(self):
        self.items, self.fails = {}, []

    def paired(self, name, mine: dict, stored: dict):
        """Strict: identical key sets, every field present and finite on both sides, |diff| <= TOL."""
        miss = sorted(set(stored) - set(mine))
        extra = sorted(set(mine) - set(stored))
        worst, nonfinite = 0.0, []
        for k in sorted(set(stored) & set(mine)):
            for f in ("mean", "lo", "hi"):
                a, b = mine[k].get(f), stored[k].get(f)
                if not (isinstance(a, (int, float)) and isinstance(b, (int, float))
                        and np.isfinite(a) and np.isfinite(b)):
                    nonfinite.append(f"{k}/{f}")
                    continue
                worst = max(worst, abs(a - b))
        ok = not miss and not extra and not nonfinite and worst <= TOL
        self.items[name] = dict(n=len(stored), recomputed=len(set(stored) & set(mine)), missing=miss[:5],
                                not_in_archive=extra[:5], nonfinite=nonfinite[:5], max_abs_diff=worst, ok=ok)
        if not ok:
            self.fails.append(name)

    def equal(self, name, ok, **info):
        self.items[name] = dict(ok=bool(ok), **info)
        if not ok:
            self.fails.append(name)


def sha(p: Path):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def check_manifest(root: Path, chk: Check, name: str):
    lines = (root / "SHA256SUMS.txt").read_text().splitlines()
    bad = [ln[66:] for ln in lines if ln.strip() and sha(root / ln[66:].lstrip("*")) != ln[:64]]
    chk.equal(name + "/manifest", not bad, entries=len(lines), mismatched=bad[:5])


def write_csv(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def fmt(d):
    return dict(mean=round(d["mean"], 6), lo=round(d["lo"], 6), hi=round(d["hi"], 6))


# ---------------------------------------------------------------- E1
def e1(root: Path, p1: Path, chk: Check, tables: dict):
    out = {}
    for seed in (916, 2026):
        d = root / f"E1/val_s{seed}"
        summ = json.loads((d / "summary.json").read_text())
        for pol in ("last", "best"):
            cols, z = {}, {}
            for m in METHODS:
                z[m] = load(d / f"{m}_ssv2_s{seed}_{pol}.npz")
                assert np.array_equal(z[m]["episode"], np.arange(500))
                for b in ("vis", "sem", "fused"):
                    cols[f"{b}/{m}_pct"] = acc(z[m][b].argmax(-1), z[m]["y"])
            for b in ("vis", "sem", "fused"):
                g = {m: cols[f"{b}/{m}_pct"] for m in METHODS}
                cols[f"{b}/prior_relaxed_pp"] = g["B2"] - g["A-O"]
                cols[f"{b}/prior_strict_pp"] = g["A-M"] - g["A-OM"]
                cols[f"{b}/relax_prior_pp"] = g["B2"] - g["A-M"]
                cols[f"{b}/relax_no_prior_pp"] = g["A-O"] - g["A-OM"]
                cols[f"{b}/interaction_pp"] = (g["B2"] - g["A-O"]) - (g["A-M"] - g["A-OM"])
            mine = bootstrap(cols)
            chk.paired(f"E1/s{seed}/{pol}", mine, summ["paired"][pol])
            out[f"s{seed}/{pol}"] = mine
            for m in METHODS:
                tables.setdefault("E1_accuracy", []).append(dict(
                    seed=seed, checkpoint=pol, method=m, step=summ["inputs"][f"{m}_ssv2_s{seed}_{pol}"]["episode"],
                    **{b: round(mine[f"{b}/{m}_pct"]["mean"], 2) for b in ("vis", "sem", "fused")}))
            for eff in ("prior_relaxed", "prior_strict", "relax_prior", "relax_no_prior", "interaction"):
                tables.setdefault("E1_effects", []).append(dict(
                    seed=seed, checkpoint=pol, effect=eff,
                    **{f"{b}_{f}": round(mine[f"{b}/{eff}_pp"][f], 2) for b in ("vis", "sem", "fused")
                       for f in ("mean", "lo", "hi")}))
        # P1 reproduction: inputs drawn from the ph8921 records must equal them bit for bit
        for key, rec in summ["inputs"].items():
            origin = rec["origin"]
            if not origin.startswith("posthoc/"):
                continue
            src = load(p1 / origin)
            mine = load(d / (key + ".npz"))
            pre = "own_" if "swap" in origin else ""
            same = all(np.array_equal(mine[b], src[pre + b] if pre + b in src else src[b])
                       for b in ("vis", "sem", "fused") if (pre + b in src or b in src))
            chk.equal(f"E1/P1_reproduction/{key}", same, origin=origin)
    return out


# ---------------------------------------------------------------- E2
def e2(root: Path, p1: Path, chk: Check, tables: dict):
    for seed in (916, 2026):
        d = root / f"E2/s{seed}"
        summ = json.loads((d / "summary.json").read_text())
        cells = {(e, a): load(d / f"eps{e:g}_alpha{a:g}.npz") for e in EPS for a in ALPHA}
        base = cells[(0.05, 1.0)]
        swap = load(p1 / f"posthoc/swap/B2_ssv2_s{seed}_swap_val.npz")
        chk.equal(f"E2/s{seed}/own_reproduces_P1", np.array_equal(base["fused"], swap["own_fused"])
                  and np.array_equal(base["sem"], swap["own_sem"]))
        chk.equal(f"E2/s{seed}/constref_reproduces_P1",
                  np.array_equal(cells[(0.05, 0.0)]["fused"], swap["constref_fused"]))
        y = base["y"]
        idx = (np.arange(len(y))[:, None], np.arange(5), y)
        cols, conv = {}, {}
        for (e, a), z in cells.items():
            tag = f"eps{e:g}_alpha{a:g}"
            const = cells[(e, 0.0)]
            assert np.array_equal(z["vis"], base["vis"])
            met = dict(tv_const=tv(z["P"], const["P"]), tv_base=tv(z["P"], base["P"]), entropy=entropy(z["P"]))
            for scope in ("all_pairs", "true_pairs"):
                for k, v in met.items():
                    x = v if scope == "all_pairs" else v[idx]
                    cols[f"{tag}/{scope}/{k}"] = x.reshape(len(y), -1).mean(1)
            for b in ("vis", "sem", "fused"):
                pred = z[b].argmax(-1)
                cols[f"{tag}/{b}/accuracy_pct"] = acc(pred, y)
                cols[f"{tag}/{b}/margin"] = margin(z[b], y)
                cols[f"{tag}/{b}/vs_base_pp"] = acc(pred, y) - acc(base[b].argmax(-1), y)
                cols[f"{tag}/{b}/vs_const_pp"] = acc(pred, y) - acc(const[b].argmax(-1), y)
            dg = z["diagnostics"]  # iters, max_step, row_res, col_deviation, hit_max
            conv[tag] = dict(max_iters=int(dg[..., 0].max()), hits=int(dg[..., 4].sum()),
                             finite=bool(np.isfinite(z["P"]).all() and np.isfinite(z["fused"]).all()))
            stored = summ["cells"][tag]["convergence"]
            chk.equal(f"E2/s{seed}/{tag}/convergence", stored["valid"] and conv[tag]["hits"] == 0
                      and conv[tag]["finite"] and int(max(stored["iters"])) == conv[tag]["max_iters"],
                      **conv[tag])
        mine = bootstrap(cols)
        chk.paired(f"E2/s{seed}", mine, summ["paired"])
        for (e, a) in cells:
            tag = f"eps{e:g}_alpha{a:g}"
            row = dict(seed=seed, eps=e, alpha=a)
            for b in ("vis", "sem", "fused"):
                row[f"{b}_pct"] = round(mine[f"{tag}/{b}/accuracy_pct"]["mean"], 2)
            for b in ("sem", "fused"):
                for ref in ("base", "const"):
                    r = mine[f"{tag}/{b}/vs_{ref}_pp"]
                    row.update({f"{b}_vs_{ref}": round(r["mean"], 2), f"{b}_vs_{ref}_lo": round(r["lo"], 2),
                                f"{b}_vs_{ref}_hi": round(r["hi"], 2)})
                row[f"{b}_margin"] = round(mine[f"{tag}/{b}/margin"]["mean"], 6)
            for scope in ("all_pairs", "true_pairs"):
                for k in ("tv_const", "tv_base", "entropy"):
                    row[f"{scope}_{k}"] = round(mine[f"{tag}/{scope}/{k}"]["mean"], 6)
            pf = cells[(e, a)]["fused"].argmax(-1)
            row["fused_changed_vs_base"] = int((pf != base["fused"].argmax(-1)).sum())
            row["max_iters"], row["hit_max"] = conv[tag]["max_iters"], conv[tag]["hits"]
            tables.setdefault("E2_cells", []).append(row)


# ---------------------------------------------------------------- E4
def standardize(x):
    x = x.astype(np.float64)
    return (x - x.mean(-1, keepdims=True)) / np.maximum(x.std(-1, keepdims=True), 1e-12)


def fuse(vis, sem, rule, beta):
    if rule == "mul":
        return vis * sem * 64
    if rule == "norm":
        return (1 - beta) * standardize(vis) + beta * standardize(sem)
    return 64 * ((1 - beta) * vis.astype(np.float64) + beta * sem.astype(np.float64))


def e4(root: Path, p1: Path, chk: Check, tables: dict):
    rules = [("mul", None)] + [(r, b) for r in ("add", "norm") for b in BETAS]
    for rid in SWAPS:
        z = load(p1 / f"posthoc/swap/{rid}_swap_val.npz")
        stored = json.loads((root / f"E4/{rid}.json").read_text())
        y, vis = z["y"], z["vis"]
        mul = {v: z[v + "_fused"].argmax(-1) for v in VARIANTS}
        cols = {}
        endpoint_ok = True
        for rule, beta in rules:
            tag = "mul" if beta is None else f"{rule}_{beta:.2f}"
            a, pred = {}, {}
            for v in VARIANTS:
                f = fuse(vis, z[v + "_sem"], rule, beta)
                pred[v] = f.argmax(-1)
                if rule == "mul":
                    endpoint_ok &= np.array_equal(f, z[v + "_fused"])
                if beta == 0.0:
                    endpoint_ok &= np.array_equal(pred[v], vis.argmax(-1))
                if beta == 1.0:
                    endpoint_ok &= np.array_equal(pred[v], z[v + "_sem"].argmax(-1))
                a[v] = acc(pred[v], y)
                cols[f"{tag}/{v}/accuracy_pct"] = a[v]
                cols[f"{tag}/{v}/vs_mul_pp"] = a[v] - acc(mul[v], y)
                cols[f"{tag}/{v}/vs_own_mul_pp"] = a[v] - acc(mul["own"], y)
            for ref in VARIANTS[1:]:
                cols[f"{tag}/own_minus_{ref}_pp"] = a["own"] - a[ref]
                cols[f"{tag}/own_minus_{ref}_did_pp"] = (a["own"] - a[ref]) - (acc(mul["own"], y) - acc(mul[ref], y))
            cols[f"{tag}/constref_minus_uniform_pp"] = a["constref"] - a["uniform"]
            agree = float((pred["own"] == pred["constref"]).mean())
            vp, sp = vis.argmax(-1), z["own_sem"].argmax(-1)
            dis = vp != sp
            tables.setdefault("E4_rules", []).append(dict(
                run=rid, rule=tag, own_pct=round(a["own"].mean(), 2), constref_pct=round(a["constref"].mean(), 2),
                fixed_pct=round(a["fixed"].mean(), 2), uniform_pct=round(a["uniform"].mean(), 2),
                own_vs_constref_agreement=round(agree, 4), branch_disagreements=int(dis.sum()),
                own_follow_vis=round(float((pred["own"] == vp)[dis].mean()), 4),
                own_follow_sem=round(float((pred["own"] == sp)[dis].mean()), 4)))
        chk.equal(f"E4/{rid}/product_and_endpoints", endpoint_ok)
        mine = bootstrap(cols)
        chk.paired(f"E4/{rid}", mine, stored["paired"])
        for rule, beta in rules:
            tag = "mul" if beta is None else f"{rule}_{beta:.2f}"
            row = tables["E4_rules"][[r["rule"] for r in tables["E4_rules"] if r["run"] == rid].index(tag)
                                     + [r["run"] for r in tables["E4_rules"]].index(rid)]
            for ref in VARIANTS[1:]:
                for kind in ("", "_did"):
                    r = mine[f"{tag}/own_minus_{ref}{kind}_pp"]
                    row[f"own-{ref}{kind}"] = f"{r['mean']:+.2f} [{r['lo']:+.2f}, {r['hi']:+.2f}]"
            row["own_vs_mul"] = round(mine[f"{tag}/own/vs_mul_pp"]["mean"], 2)
        dids = [mine[k] for k in mine if k.endswith("_did_pp") and "/own_minus_" in k and not k.startswith("mul/")]
        chk.equal(f"E4/{rid}/did_count", len(dids) == 14 * 3, n=len(dids))
    return None


# ---------------------------------------------------------------- E3
def distance(c):
    a = c.astype(np.float64)

    def rms(axis):
        return np.sqrt(np.square(a - a.mean(axis, keepdims=True)).mean((-2, -1)))
    return dict(D_C=rms(-1), time_rms=rms(-2))


def e3_cell(z):
    y, p, n = z["y"], z["P"], len(z["y"])
    correct = np.arange(5) == y[..., None]
    mass = p.sum(-2)
    met = dict(**distance(z["C"]), tv=tv(p, z["constref_P"]), entropy=entropy(p))
    cols = {}
    for name, mask in (("all", np.ones_like(correct)), ("true", correct), ("wrong", ~correct)):
        x = mass[mask].reshape(n, -1, 3)
        for i in range(3):
            cols[f"{name}/mass{i}"] = x[:, :, i].mean(1)
        for k, v in met.items():
            cols[f"{name}/{k}"] = v[mask].reshape(n, -1).mean(1)
    pred = {}
    for k in ["vis"] + [v + "_" + b for v in VARIANTS for b in ("sem", "fused")]:
        pred[k] = z[k].argmax(-1)
        cols[k + "_pct"] = acc(pred[k], y)
        cols[k + "_margin"] = margin(z[k], y)
    for b in ("sem", "fused"):
        cols[f"G_{b}_pp"] = cols[f"own_{b}_pct"] - cols[f"constref_{b}_pct"]
    hits = int(z["ot"][:, -1].sum())
    return cols, pred, hits


def e3_layout(seed):
    lay = {("best", "T0", t): f"frozen_eval/s{seed}/best_{t}.npz" for t in TEXTS}
    for tr in TEXTS:
        for inf in TEXTS:
            lay[("last", tr, inf)] = f"cross_eval/{tr}_s{seed}/last_{inf}.npz"
        if tr != "T0":
            lay[("best", tr, tr)] = f"cross_eval/{tr}_s{seed}/best_{tr}.npz"
    return lay


def e3(root: Path, p1: Path, chk: Check, tables: dict):
    for seed in (916, 2026):
        summ = json.loads((root / f"statistics/s{seed}/summary.json").read_text())
        vals, preds, cols, y0 = {}, {}, {}, None
        for key, rel in e3_layout(seed).items():
            z = load(root / rel)
            assert np.array_equal(z["episode"], np.arange(500))
            y0 = z["y"] if y0 is None else y0
            assert np.array_equal(z["y"], y0)
            c, p, hits = e3_cell(z)
            vals[key], preds[key] = c, p
            cols.update({"/".join(key) + "/" + k: v for k, v in c.items()})
            chk.equal(f"E3/s{seed}/{'/'.join(key)}/no_hit_max", hits == 0)
            if key in (("best", "T0", "T0"), ("last", "T0", "T0")):
                src = load(p1 / (f"posthoc/swap/B2_ssv2_s{seed}_swap_val.npz" if key[0] == "best" or seed == 2026
                                 else f"posthoc/ckpt-val/B2_ssv2_s{seed}_last_val.npz"))
                same = (np.array_equal(z["own_fused"], src["own_fused"]) if "own_fused" in src
                        else np.array_equal(z["own_fused"], src["fused"]))
                chk.equal(f"E3/s{seed}/{'/'.join(key)}/reproduces_P1", same)
            tables.setdefault("E3_cells", []).append(dict(
                seed=seed, checkpoint=key[0], train=key[1], infer=key[2],
                **{k: round(float(c[k].mean()), 4 if k.endswith("_pct") or k.startswith("G_") else 6)
                   for k in ("vis_pct", "own_sem_pct", "own_fused_pct", "constref_sem_pct", "constref_fused_pct",
                             "fixed_sem_pct", "fixed_fused_pct", "uniform_sem_pct", "uniform_fused_pct",
                             "G_sem_pp", "G_fused_pp", "all/D_C", "true/D_C", "wrong/D_C", "all/time_rms",
                             "all/tv", "all/entropy", "all/mass0", "all/mass1", "all/mass2")}))
        y = y0
        eff, changes = {}, {}

        def diff(tag, lhs, rhs):
            for m, col in vals[lhs].items():
                if m.endswith("_margin") or "/mass" in m:
                    continue
                lab = m[:-4] + "_pp" if m.endswith("_pct") else m
                eff[f"{tag}/{lab}"] = col - vals[rhs][m]
            changes[tag] = {k: flips(p, preds[rhs][k], y) for k, p in preds[lhs].items()}

        for pol in ("last", "best"):
            for a, b in PAIRS:
                tag = f"{pol}/diagonal/{a}-{b}"
                lhs, rhs = (pol, a, a), (pol, b, b)
                if pol == "best" and lhs not in vals:
                    lhs = ("best", "T0", a) if a == "T0" else lhs
                diff(tag, lhs, rhs)
                for k, pr in preds[lhs].items():
                    ref = preds[rhs][k]
                    eff[f"{tag}/{k}/changed_fraction"] = (pr != ref).mean(1)
                    eff[f"{tag}/{k}/right_to_wrong_n"] = len(y) * ((ref == y) & (pr != y)).sum(1)
                    eff[f"{tag}/{k}/wrong_to_right_n"] = len(y) * ((ref != y) & (pr == y)).sum(1)
        for pol, tr in [("best", "T0")] + [("last", t) for t in TEXTS]:
            tag = f"{pol}/train_{tr}"
            for a, b in PAIRS:
                diff(f"{tag}/infer_{a}-{b}", (pol, tr, a), (pol, tr, b))
            for b in ("sem", "fused"):
                eff[f"{tag}/I_text_{b}_pp"] = vals[pol, tr, "Td"][f"G_{b}_pp"] - vals[pol, tr, "Ta"][f"G_{b}_pp"]
        for inf in TEXTS:
            for a, b in PAIRS:
                diff(f"last/infer_{inf}/train_{a}-{b}", ("last", a, inf), ("last", b, inf))
        for b in ("sem", "fused"):
            for v in VARIANTS:
                k = f"{v}_{b}_pct"
                eff[f"last/I_adapt_{v}_{b}_pp"] = ((vals["last", "Td", "Td"][k] - vals["last", "Td", "Ta"][k])
                                                   - (vals["last", "Ta", "Td"][k] - vals["last", "Ta", "Ta"][k]))
        cols.update(eff)
        mine = bootstrap(cols)
        chk.paired(f"E3/s{seed}", mine, summ["paired"])
        bad = [t for t, d in changes.items() if d != summ["changes"].get(t)]
        chk.equal(f"E3/s{seed}/transitions", not bad, n=len(changes), mismatched=bad[:5])
        for k, r in mine.items():
            if "/" in k and ("I_adapt" in k or "I_text" in k or "/diagonal/" in k or "/infer_Td-Ta/" in k):
                if k.endswith(("_pp", "/D_C", "/tv", "/time_rms", "/entropy")) and "margin" not in k:
                    tables.setdefault("E3_contrasts", []).append(dict(seed=seed, key=k, **fmt(r)))


def e3_text(root: Path, chk: Check, tables: dict):
    stored = json.loads((root / "text_metrics/text.json").read_text())["results"]

    def unit(x):
        return x / np.linalg.norm(x, axis=-1, keepdims=True)

    for enc in ("CLIP", "B2_ssv2_s916", "B2_ssv2_s2026"):
        emb = load(root / f"text_metrics/{enc}.npz")
        for split, sl in (("train", slice(0, 64)), ("val", slice(64, 76))):
            assert stored[enc][split]["n"] == sl.stop - sl.start
            cols = {}
            for t in TEXTS:
                f = unit(emb[t][sl].astype(np.float64))
                cos = np.clip(f @ f.swapaxes(-1, -2), -1, 1)[:, [0, 0, 1], [1, 2, 2]]
                c = unit(f.mean(1))
                dist = np.clip(1 - c @ c.T, 0, 2)
                np.fill_diagonal(dist, 0)
                for k, v in dict(D_text=1 - cos.mean(1), adjacent=1 - cos[:, [0, 2]].mean(1), minimum=1 - cos.max(1),
                                 cos12=cos[:, 0], cos13=cos[:, 1], cos23=cos[:, 2],
                                 between_centres=dist.sum(1) / (len(f) - 1)).items():
                    cols[f"{t}/{k}"] = v
            for r, l in PAIRS:
                for k in [k for k in list(cols) if k.startswith(l + "/")]:
                    m = k.split("/")[1]
                    cols[f"{r}-{l}/{m}"] = cols[f"{r}/{m}"] - cols[k]
            mine = bootstrap(cols)
            chk.paired(f"E3/text/{enc}/{split}", mine, stored[enc][split]["paired"])
            for m in ("D_text", "adjacent", "minimum", "cos12", "cos13", "cos23", "between_centres"):
                d = mine[f"Td-Ta/{m}"]
                tables.setdefault("E3_text", []).append(dict(
                    encoder=enc, split=split, metric=m, **{t: round(mine[f"{t}/{m}"]["mean"], 6) for t in TEXTS},
                    Td_minus_Ta=round(d["mean"], 6), lo=round(d["lo"], 6), hi=round(d["hi"], 6),
                    classes_increased=int((cols[f"Td-Ta/{m}"] > 0).sum()), classes=len(cols[f"Td-Ta/{m}"])))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--e124", type=Path, required=True)
    ap.add_argument("--e3", type=Path, required=True)
    ap.add_argument("--p1", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    chk, tables = Check(), {}
    check_manifest(a.e124, chk, "dual_f462_01")
    check_manifest(a.e3, chk, "e3_ccb081a4c473_dual01")
    e1(a.e124, a.p1, chk, tables)
    e2(a.e124, a.p1, chk, tables)
    e4(a.e124, a.p1, chk, tables)
    e3(a.e3, a.p1, chk, tables)
    e3_text(a.e3, chk, tables)
    for name, rows in tables.items():
        write_csv(a.out / "tables" / f"{name}.csv", rows)
    n_stats = sum(v.get("recomputed", 0) for v in chk.items.values())
    (a.out / "verification.json").write_text(json.dumps(dict(
        bootstrap=dict(n=N_BOOT, seed=SEED, chunk=CHUNK, ci="percentile 2.5/97.5"), tolerance=TOL,
        statistics_recomputed=n_stats, checks=chk.items, fails=chk.fails), indent=1) + "\n", encoding="utf-8", newline="\n")
    print(("FAIL " + str(chk.fails)) if chk.fails else "PASS", n_stats, "paired statistics;", len(chk.items), "checks")
    return 1 if chk.fails else 0


if __name__ == "__main__":
    sys.exit(main())
