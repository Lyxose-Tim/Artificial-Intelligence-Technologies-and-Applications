"""Local, independent check of the P0 / P1 server results (ph8921 package); CPU only, reads, never writes inputs.

    python -I tools/posthoc_verify.py --results <unpacked results zip> --archive <local tapp_20261214> \
        --d7 <D7_archive.json> --out <dir>

--results  the unpacked `ph8921_<id>_results.zip` (SHA256SUMS.txt, params/, posthoc/, reports/, logs/)
--archive  the verified local copy of the formal results (runs/*/val_history.json, params/numerics_report.json,
           params/ot_grad.yaml, runs/B2_*_s916/best_trainable.pt)
Writes <out>/verification.json. Exits 1 if any check fails.

Checks: internal SHA256SUMS; K unchanged; checkpoints used for P0 export equal the archive; P0 report covers 96
distinct cells x 20 matrices, all PASS, synthetic cells identical to the pre-training report except timing;
every ckpt-val record recomputed from its per-episode scores equals the server summary and the archived
val_history; best / last episodes equal D7; swap metrics recomputed from scores; B2_ssv2_s916 swap `own` equals
ckpt-val `best` bit for bit. Analysis (exploratory, episode sampling only, paired bootstrap 10k, seed 0):
best - last per run; variant - own per swap run for fused accuracy, margin and semantic-only accuracy, and
the difference in differences (own - variant on semantic-only accuracy) - (own - variant on fused accuracy).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from posthoc import REPRO_TOL, VARIANTS, val_style_acc  # noqa: E402

N_BOOT, SEED = 10_000, 0


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def margin(f: np.ndarray, y: np.ndarray) -> np.ndarray:
    """True-class score minus the strongest wrong class (same definition as tools/posthoc.py swap)."""
    true = np.take_along_axis(f, y[..., None], -1)[..., 0]
    wrong = np.where(np.arange(f.shape[-1]) == y[..., None], -np.inf, f).max(-1)
    return true - wrong


def paired_ci(d: np.ndarray, idx: np.ndarray, scale: float = 100.0) -> list:
    """Mean of per-episode differences and its percentile bootstrap 95% CI (episodes resampled with idx)."""
    bs = d[idx].mean(1) * scale
    return [float(d.mean() * scale), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--archive", type=Path, required=True)
    ap.add_argument("--d7", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    R, A = a.results, a.archive
    fails: list[str] = []

    def check(ok, msg):
        if not ok:
            fails.append(msg)
        return ok

    out: dict = {"inputs": {"results": str(R), "archive": str(A)}}
    lines = (R / "SHA256SUMS.txt").read_text().splitlines()
    bad = [ln[66:] for ln in lines if sha(R / ln[66:]) != ln[:64]]
    check(not bad, f"SHA256SUMS mismatch: {bad}")
    out["internal_files"] = len(lines)

    logs = next((R / "logs").iterdir())
    prep = json.loads((logs / "prepared.json").read_text())
    check(sha(A / "params/ot_grad.yaml") == prep["k_sha"], "K changed")
    for ds in ("ssv2", "hmdb51"):
        check(sha(A / f"runs/B2_{ds}_s916/best_trainable.pt") == prep["checkpoint_sha"][ds], f"{ds} checkpoint")
    rc = {p.stem: int(p.read_text()) for p in logs.glob("*.rc")}
    check(all(v == 0 for v in rc.values()), f"non-zero rc {rc}")
    out["rc"] = rc

    # P0
    new = json.loads((R / "params/numerics_report_trained.json").read_text())
    old = json.loads((A / "params/numerics_report.json").read_text())
    key = lambda c: (c["method"], c["source"], c["S"], c["M"])  # noqa: E731
    N, O = {key(c): c for c in new["cells"]}, {key(c): c for c in old["cells"]}
    check(len(N) == 96 == new["n_distinct_cells"] and new["n_matrices"] == 1920, "P0 coverage")
    check(all(c["n"] == 20 for c in new["cells"]) and all(c["PASS"] for c in new["cells"]) and new["PASS"], "P0 PASS")
    check(new["k_grad"] == 50 and new["thresholds"] == old["thresholds"], "P0 settings")
    check(set(N) == set(O), "P0 cell set differs from pre-training report")
    syn_diff = [k for k in N if k[1] == "synthetic"
                and {f: v for f, v in N[k].items() if f != "episode_fwd_bwd_s"}
                != {f: v for f, v in O[k].items() if f != "episode_fwd_bwd_s"}]
    check(not syn_diff, f"synthetic cells changed: {syn_diff}")
    real = [c for c in new["cells"] if c["source"] == "real"]
    th = new["thresholds"]
    out["P0"] = {
        "PASS": new["PASS"], "cells": len(N), "matrices": new["n_matrices"], "k_grad": new["k_grad"],
        "synthetic_identical_to_pretraining": not syn_diff,
        "real_checkpoints": {ds: json.loads(new["real_sources"][ds]["meta"])["checkpoint"] for ds in ("ssv2", "hmdb51")},
        "real_worst_over_threshold": {
            "P": max(c["max_dP"] for c in real) / th["P"], "sem": max(c["max_dsem"] for c in real) / th["sem"],
            "grad_rel": max(c["max_grad_rel"] for c in real) / th["grad_rel"],
            "row": max(c["row_res"] for c in real) / th["row"]},
        "real_iters_max": max(c["iters_max"] for c in real),
        "pretraining_real_iters_max": max(c["iters_max"] for c in old["cells"] if c["source"] == "real"),
        "ref_fail": sum(c["ref_fail"] for c in new["cells"]), "hit_max": sum(c["hit_max"] for c in new["cells"]),
    }

    idx = np.random.default_rng(SEED).integers(0, 500, (N_BOOT, 500))
    d7 = json.loads(a.d7.read_text())

    # P1 ckpt-val
    cv = json.loads((R / "posthoc/ckpt-val/summary.json").read_text())
    rows = {}
    for rid in sorted(k for k in cv if not k.startswith("_")):
        hp = A / f"runs/{rid}/val_history.json"
        check(sha(hp) == d7[rid]["val_history_sha256"], f"{rid} history")
        h = json.loads(hp.read_bytes())
        best_ep = max(h, key=lambda r: (r["acc_fused"], r["episode"]))["episode"]
        check(cv[rid]["best_episode"] == best_ep == d7[rid]["best"], f"{rid} best episode")
        check(cv[rid]["last_episode"] == h[-1]["episode"] == d7[rid]["last"], f"{rid} last episode")
        z = {k: np.load(R / f"posthoc/ckpt-val/{rid}_{k}_val.npz", allow_pickle=False) for k in ("best", "last")}
        dev = 0.0
        for k, arr in z.items():
            check((arr["episode"] == np.arange(500)).all(), f"{rid} {k} episodes")
            acc = val_style_acc(arr["fused"], arr["y"])
            check(acc == cv[rid][k]["acc_fused"], f"{rid} {k} summary")
            hist = next(r["acc_fused"] for r in h if r["episode"] == cv[rid][f"{k}_episode"])
            dev = max(dev, abs(hist - acc))
            check(abs(hist - acc) < REPRO_TOL, f"{rid} {k} history")
        check((z["best"]["y"] == z["last"]["y"]).all(), f"{rid} labels")
        cb = z["best"]["fused"].argmax(-1) == z["best"]["y"]
        cl = z["last"]["fused"].argmax(-1) == z["last"]["y"]
        rows[rid] = {"best_episode": best_ep, "acc_best": float(cb.mean() * 100), "acc_last": float(cl.mean() * 100),
                     "best_minus_last": paired_ci(cb.mean(1) - cl.mean(1), idx),
                     "best_right_last_wrong": int((cb & ~cl).sum()), "best_wrong_last_right": int((~cb & cl).sum()),
                     "max_abs_dev_from_history_pp": dev}
    diffs = np.array([r["best_minus_last"][0] for r in rows.values()])
    out["P1_ckpt_val"] = {"runs": rows, "n_runs": len(rows), "median_diff": float(np.median(diffs)),
                          "min_diff": float(diffs.min()), "max_diff": float(diffs.max()),
                          "ci_excludes_zero": sum(r["best_minus_last"][1] > 0 for r in rows.values())}
    check(len(rows) == 12, "ckpt-val run count")

    # P1 swap
    sw = json.loads((R / "posthoc/swap/summary.json").read_text())
    swap = {}
    for rid in sorted(k for k in sw if not k.startswith("_")):
        z = np.load(R / f"posthoc/swap/{rid}_swap_val.npz", allow_pickle=False)
        y = z["y"]
        h = json.loads((A / f"runs/{rid}/val_history.json").read_text())
        hist = max(h, key=lambda r: (r["acc_fused"], r["episode"]))["acc_fused"]
        check(abs(val_style_acc(z["own_fused"], y) - hist) < REPRO_TOL, f"{rid} own vs history")
        P = z["P_own"]
        check(np.isfinite(P).all() and np.allclose(P.sum(-1), 1 / P.shape[-2], atol=1e-6), f"{rid} P rows")
        co, mo = z["own_fused"].argmax(-1) == y, margin(z["own_fused"], y)
        cs = z["own_sem"].argmax(-1) == y
        rec = {"note": "P rows checked for P_own only (the other variants are built by definition); "
                       "A-O constref == uniform is checked on the fused scores"}
        for v in VARIANTS:
            f = z[f"{v}_fused"]
            p, s = f.argmax(-1), sw[rid][v]
            c, m, c_sem = p == y, margin(f, y), z[f"{v}_sem"].argmax(-1) == y
            check(abs(100 * c.mean() - s["acc_fused"]) < 1e-9 and abs(m.mean() - s["margin_mean"]) < 1e-6
                  and int((~co & c).sum()) == s["wrong_to_right"] and int((co & ~c).sum()) == s["right_to_wrong"]
                  and abs(100 * c_sem.mean() - s["acc_sem"]) < 1e-9, f"{rid} {v} summary")
            rec[v] = {"acc_fused": float(100 * c.mean()), "acc_sem": float(100 * c_sem.mean()),
                      "fused_minus_own": paired_ci(c.mean(1) - co.mean(1), idx),
                      "sem_minus_own": paired_ci(c_sem.mean(1) - cs.mean(1), idx),
                      "margin_mean": float(m.mean()), "margin_minus_own": paired_ci((m - mo).mean(1), idx, 1.0),
                      # own's semantic-only gain over v minus its fused gain over v (difference in differences)
                      "own_sem_gain_minus_fused_gain": paired_ci(
                          (cs.mean(1) - c_sem.mean(1)) - (co.mean(1) - c.mean(1)), idx),
                      "top1_changed": int((p != z["own_fused"].argmax(-1)).sum()),
                      "top1_changed_pct": float(100 * (p != z["own_fused"].argmax(-1)).mean()),
                      "wrong_to_right": int((~co & c).sum()), "right_to_wrong": int((co & ~c).sum())}
        if rid.startswith("A-O"):
            rec["constref_equals_uniform_bitwise"] = bool(np.array_equal(z["constref_fused"], z["uniform_fused"]))
            check(rec["constref_equals_uniform_bitwise"], "A-O constref != uniform")
        swap[rid] = rec
    out["P1_swap"] = swap

    c = np.load(R / "posthoc/ckpt-val/B2_ssv2_s916_best_val.npz", allow_pickle=False)
    s = np.load(R / "posthoc/swap/B2_ssv2_s916_swap_val.npz", allow_pickle=False)
    cross = {"episodes_equal": bool((c["episode"] == s["episode"]).all()), "labels_equal": bool((c["y"] == s["y"]).all()),
             "vis_bitwise": bool(np.array_equal(c["vis"], s["vis"])),
             "sem_bitwise": bool(np.array_equal(c["sem"], s["own_sem"])),
             "fused_bitwise": bool(np.array_equal(c["fused"], s["own_fused"])),
             "max_abs_fused": float(np.abs(c["fused"] - s["own_fused"]).max()),
             "top1_disagreements": int((c["fused"].argmax(-1) != s["own_fused"].argmax(-1)).sum()),
             "queries": int(c["y"].size)}
    check(cross["episodes_equal"] and cross["labels_equal"] and cross["top1_disagreements"] == 0, "cross-check")
    out["cross_check_B2_ssv2_s916"] = cross
    out["fails"] = fails

    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "verification.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    print("FAIL" if fails else "PASS", fails or "", "->", a.out / "verification.json")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
