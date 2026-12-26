"""Why does elastic alignment not raise accuracy? CPU only, on saved validation cosines (exploratory).

    python tools/align_diagnosis.py --out <json> NAME=FILE.npz [NAME=FILE.npz ...]

Each file needs C [N,5,5,7,3], P, vis and y (E2 cache ``features.npz`` or E3 ``cross_eval/*.npz``). Three questions:
  1. optimal   Is the saved plan the optimum of the stated objective? Checked by its stationarity (KKT) condition,
               which does not use the Sinkhorn updates: for every row, K_ij + tau log(col_j / b_j) + eps log P_ij must
               not depend on j.
  2. planted   Does each scoring rule use a stage structure that is really there? A structure of strength delta and
               random stage boundaries is added to the real cosines. Wrong candidates get the same structure either in a
               wrong stage order ("order") or not at all ("absent").
  3. signal    How much stage information do the real cosines hold, and do other scoring rules find more of it?

    python tools/align_diagnosis.py --out <json> --text

measures instead how far apart the stage prompts are in frozen CLIP, with and without the class-name prefix.
"""
from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tapp.crossquery import paired  # noqa: E402
from tapp.fileio import write_json  # noqa: E402
from tapp.scoring import ot  # noqa: E402
from tapp.scoring.windows import fixed_P  # noqa: E402

M, S = 7, 3
B2 = dict(eps=0.05, lam=0.2, tau=1.0)
WINDOWS = fixed_P(M, S, dtype=torch.float64).numpy()
PRIOR = ot.temporal_prior(M, S).numpy()
PERMS = list(itertools.permutations(range(S)))          # PERMS[0] is the true stage order
DELTAS = (0.0, 0.005, 0.02, 0.05, 0.1)


def _paths() -> np.ndarray:
    """All ordered hard segmentations of M positions into S non-empty stages, each position weighing 1/M."""
    out = []
    for cut in itertools.combinations(range(1, M), S - 1):
        P = np.zeros((M, S))
        P[np.arange(M), np.searchsorted(cut, np.arange(M), side="right")] = 1.0 / M
        out.append(P)
    return np.stack(out)


PATHS = _paths()


def solve(C: np.ndarray, **kw) -> np.ndarray:
    cfg = ot.OTConfig(**{**B2, **kw}, grad_iters=0)
    P, info = ot.solve(torch.as_tensor(C.reshape(-1, M, S), dtype=torch.float64), cfg)
    if info.hit_max:
        raise RuntimeError("OT iteration cap reached")
    return P.numpy().reshape(C.shape)


def kkt_residual(C: np.ndarray, P: np.ndarray) -> float:
    G = 1 - C + B2["lam"] * PRIOR + B2["tau"] * np.log(P.sum(-2, keepdims=True) * S) + B2["eps"] * np.log(P)
    return float(np.abs(G - G.mean(-1, keepdims=True)).max())


def scores(C: np.ndarray, P: np.ndarray | None = None) -> dict:
    """Semantic score of every (query, candidate) under each rule."""
    P = solve(C) if P is None else P
    P1 = solve(C, lam=1.0)
    s = lambda p: (p * C).sum((-2, -1))                                                    # noqa: E731
    order = lambda p: (p * PRIOR).sum((-2, -1))                                            # noqa: E731
    return {"fixed": s(WINDOWS), "own": s(P),                   # formal rules: B0 windows, B2
            "own_charged": s(P) - B2["lam"] * order(P),         # B2 plan, order violation charged in the score
            "lam1_charged": s(P1) - order(P1),                  # stronger prior, charged
            "monotone": np.einsum("kij,...ij->...k", PATHS, C).max(-1)}     # best ordered segmentation


def planted(y: np.ndarray, kind: str, rng: np.random.Generator) -> np.ndarray:
    """Stage structure [N, Q, K, M, S] with zero mean over stages at every position."""
    n, q = y.shape
    k = 5
    which = rng.integers(0, len(PATHS), (n, q, k))
    order = rng.integers(1, len(PERMS), (n, q, k))              # never the true order
    e, i = np.ogrid[:n, :q]
    order[e, i, y] = 0
    hot = PATHS[which] > 0
    out = np.take_along_axis(hot, np.asarray(PERMS)[order][..., None, :], -1) * 1.5 - 0.5
    if kind == "absent":
        keep = np.zeros((n, q, k, 1, 1))
        keep[e, i, y] = 1
        out = out * keep
    return out


def acc(score: np.ndarray, y: np.ndarray) -> np.ndarray:
    return 100.0 * (score.argmax(-1) == y).mean(1)


def diagnose(C: np.ndarray, P: np.ndarray, vis: np.ndarray, y: np.ndarray, with_planted: bool = True) -> dict:
    C, P, vis = (np.asarray(a, dtype=np.float64) for a in (C, P, vis))
    e, i = np.ogrid[:y.shape[0], :y.shape[1]]
    solved = solve(C)
    out = {"optimal": {"kkt_residual": kkt_residual(C, solved), "max_abs_saved_minus_solved": float(np.abs(P - solved).max())}}

    mu = C.mean((-2, -1), keepdims=True)
    row, col = C.mean(-1, keepdims=True) - mu, C.mean(-2, keepdims=True) - mu
    rms = lambda a: float(np.sqrt((a ** 2).mean()))                                        # noqa: E731
    ref = solve(np.full((1, M, S), 0.25))[0]
    gain = ((P - ref) * C).sum((-2, -1))
    true = np.zeros(gain.shape, bool)
    true[e, i, y] = True
    # The fixed windows give every stage the same mass, so only position-by-stage agreement can change this ranking
    first = np.stack([(WINDOWS * C[..., list(p)]).sum((-2, -1)) for p in PERMS], -1).argmax(-1) == 0
    t_rate = 100.0 * first[e, i, y].mean(1)
    w_rate = 100.0 * (first.sum(-1) - first[e, i, y]).mean(1) / (C.shape[2] - 1)
    r = scores(C, P)
    base = {b: acc(r["fixed"] * w, y) for b, w in (("sem", 1.0), ("fused", vis))}
    out["signal"] = {
        "rms": {"position": rms(row), "stage": rms(col), "position_x_stage": rms(C - mu - row - col),
                "between_candidates": rms(r["own"] - r["own"].mean(-1, keepdims=True))},
        "content_gain": {"true_class": float(gain[true].mean()), "wrong_classes": float(gain[~true].mean())},
        "true_order_ranked_first_pct": {"chance": 100 / len(PERMS), "true_class": float(t_rate.mean()),
                                        "wrong_classes": float(w_rate.mean()), "difference": paired(t_rate - w_rate)},
        "minus_fixed_pp": {k: {b: paired(acc(v * w, y) - base[b]) for b, w in (("sem", 1.0), ("fused", vis))}
                           for k, v in r.items() if k != "fixed"}}
    if with_planted:
        out["planted_sem_accuracy"] = {}
        for kind in ("order", "absent"):
            st = planted(y, kind, np.random.default_rng(0))
            out["planted_sem_accuracy"][kind] = {
                str(d): {k: float(acc(v, y).mean()) for k, v in scores(C + d * st).items()} for d in DELTAS}
    return out


def text_distances(t) -> dict:
    """t [classes, stages, dim]: mean cosine distance between stages of one class and between classes (same stage or not)."""
    t = np.asarray(t, dtype=np.float64)
    t = t / np.linalg.norm(t, axis=-1, keepdims=True)
    G, same = np.einsum("aid,bjd->abij", t, t), np.eye(len(t), dtype=bool)
    within, between = 1 - G[same][:, ~np.eye(t.shape[1], dtype=bool)].mean(), 1 - G[~same].mean()
    return {"between_stages_of_a_class": float(within), "between_classes": float(between), "ratio": float(within / between)}


def stage_text() -> dict:
    import os

    import clip
    import yaml

    from tapp.classnames import SPLIT_LABELS, smsm_c
    root = Path(__file__).resolve().parent.parent
    d = yaml.safe_load((root / "corpus/classes_somethingcmn.yml").read_text(encoding="utf-8"))
    lo, hi = SPLIT_LABELS["ssv2"]["val"]
    keys = [smsm_c[i] for i in range(lo, hi + 1)]
    model = clip.load(os.environ["CLIP_VIT_B16_PATH"], device="cpu")[0].float()
    out = {}
    for name, prompt in (("with_class_prefix", "A video of action about {k}: {s}"), ("sub_action_only", "{s}")):
        with torch.no_grad():
            t = model.encode_text(clip.tokenize([prompt.format(k=k, s=s) for k in keys for s in d[k]["sub_act_en_li"]]))
        out[name] = text_distances(t.reshape(len(keys), 3, -1).numpy())
    return {"classes": len(keys), "split": "val", **out}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="*", metavar="NAME=FILE")
    ap.add_argument("--text", action="store_true", help="stage-prompt distances only")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.text == bool(a.files):
        ap.error("give either NAME=FILE arguments or --text")
    if a.text:
        res = stage_text()
        print(res)
        write_json(a.out, res)
        return
    res = {}
    for n, item in enumerate(a.files):
        name, f = item.split("=", 1)
        with np.load(f) as z:
            res[name] = diagnose(z["C"], z["P"], z["vis"], z["y"], with_planted=n < 2)
        s = res[name]["signal"]
        print(name, "KKT", f"{res[name]['optimal']['kkt_residual']:.1e}", "| true order first",
              {k: (round(v, 1) if isinstance(v, float) else {m: round(x, 2) for m, x in v.items()})
               for k, v in s["true_order_ranked_first_pct"].items()})
        for k, v in s["minus_fixed_pp"].items():
            print(f"   {k:13s}", {b: f"{x['mean']:+.2f} [{x['lo']:+.2f}, {x['hi']:+.2f}]" for b, x in v.items()})
        for kind, t in res[name].get("planted_sem_accuracy", {}).items():
            for d, v in t.items():
                print(f"   planted {kind:6s} {d:>5s}", {k: round(x, 1) for k, x in v.items()})
    write_json(a.out, res)


if __name__ == "__main__":
    main()
