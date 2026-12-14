"""Post-hoc analyses after the formal runs (exploratory; never selects a model, parameter, threshold or budget).

    python tools/posthoc.py ckpt-val  [--runs ID ...] [--gpu 0]     # best vs last checkpoint, 500 val episodes
    python tools/posthoc.py swap      [--runs ID ...] [--gpu 1]     # alignment-weight substitution, 500 val episodes
    python tools/posthoc.py ckpt-test [--runs ID ...] [--gpu 0]     # OPTIONAL, user decision: last checkpoint, test

Outputs only under $PROJ/posthoc/<task>/ (per-episode predictions + summary.json); runs/, queue/ and params/
are read, never written.

ckpt-val  Default runs: every train run whose best checkpoint (val_history) is not the last one; only best and
          last checkpoints were saved. Both checkpoints are re-evaluated on the same 500 validation episodes
          (episodes/<ds>/val.json, the episodes used for selection); the recomputed accuracies must equal
          val_history (reproducibility check). The paired per-episode difference is analysed locally.
swap      Default runs: B2_ssv2_s916, B2_ssv2_s2026, A-O_ssv2_s916 (best checkpoints); default split: the 500
          validation episodes (--split test only on the user's decision). With the trained model, its features
          and the real cosine matrices C unchanged, sem = sum_ij P_ij C_ij is recomputed with P replaced by
          (own) the method's own OT plan, (constref) the OT plan of a constant C under the same lambda / tau / eps
          (C is constant only while solving for that plan; it is then applied to the real C), (fixed) the B0
          windows, (uniform) 1 / (M S); fused = vis * sem * 64 as in the model. Reported per variant: fused
          accuracy, mean margin (true-class fused score minus the strongest wrong class) and its change against
          own, top-1 changes, wrong->right and right->wrong counts. A lower sem alone is not evidence: own maximises
          <P, C> minus the same prior / entropy terms, so its sem is never below constref's for any pair. Check:
          own must reproduce val_history (val) or preds_closed.npz (test).
ckpt-test Pre-registered sensitivity rule (plan §6.5 main table unchanged): the same default runs as ckpt-val,
          last checkpoint, the full 10,000-episode test manifest; every result is reported, nothing is
          re-selected. Runs whose best checkpoint is the last one reuse their existing predictions.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

DEFAULT_SWAP = ["B2_ssv2_s916", "B2_ssv2_s2026", "A-O_ssv2_s916"]
VARIANTS = ("own", "constref", "fixed", "uniform")


REPRO_TOL = 1e-5  # percentage points; one query of 500 x 5 is 0.04


def val_style_acc(fused: np.ndarray, y: np.ndarray) -> float:
    """Accuracy exactly as tapp.engine.validate logs it: per-episode FP32 mean, then the mean of those values."""
    per = (fused.argmax(-1) == y).astype(np.float32).mean(1)
    return 100 * float(np.mean([float(v) for v in per]))


def run_env(torch, dev) -> dict:
    """Where the job actually ran (checked after the fact: CUDA_VISIBLE_DEVICES may pre-empt --gpu)."""
    import platform
    import socket

    env = {"host": socket.gethostname(), "python": sys.executable, "platform": platform.platform(),
           "torch": torch.__version__, "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
           "PROJ": os.environ.get("PROJ") or os.environ.get("TAPP_PROJ"), "device": str(dev)}
    if dev.type == "cuda":
        i = torch.cuda.current_device()
        p = torch.cuda.get_device_properties(i)
        env.update(cuda_index=i, gpu_name=p.name, gpu_uuid=str(getattr(p, "uuid", "")),
                   visible_gpus=torch.cuda.device_count())
    try:
        import resource

        env["nofile_soft_hard"] = list(resource.getrlimit(resource.RLIMIT_NOFILE))
    except ImportError:
        pass
    return env


def best_last_differ(paths, read_json) -> list[str]:
    out = []
    for d in sorted(paths.proj("runs").iterdir()):
        vh = d / "val_history.json"
        if d.name.startswith(("tune-", "eval-")) or not vh.exists():
            continue
        h = read_json(vh)
        best = max(h, key=lambda r: (r["acc_fused"], r["episode"]))
        if best["episode"] != h[-1]["episode"]:
            out.append(d.name)
    return out


def alignment_variants(C, vis, n_stages, ot_cfg):
    """C [Nq, n_way, M, S_max] (masked cosines), vis [Nq, n_way], n_stages [n_way] -> {variant: (P, sem, fused)}.
    'own' solves OT on C exactly as tapp.scoring.semantic does; the others replace P only."""
    import torch

    from tapp.scoring import ot as ot_mod
    from tapp.scoring.windows import fixed_P

    Nq, n_way, M, S_max = C.shape
    out = {}
    for name in VARIANTS:
        P = C.new_zeros(Nq, n_way, M, S_max)
        for S in sorted(set(int(s) for s in n_stages.tolist())):
            cs = [c for c in range(n_way) if int(n_stages[c]) == S]
            if name == "own":
                Psub, _ = ot_mod.solve(C[:, cs, :, :S].reshape(Nq * len(cs), M, S), ot_cfg)
                P[:, cs, :, :S] = Psub.float().reshape(Nq, len(cs), M, S)
            elif name == "constref":
                Q, _ = ot_mod.solve(torch.full((1, M, S), 0.25, dtype=torch.float64, device=C.device), ot_cfg)
                P[:, cs, :, :S] = Q.float()[0]
            elif name == "fixed":
                P[:, cs, :, :S] = fixed_P(M, S, device=C.device)
            else:
                P[:, cs, :, :S] = 1.0 / (M * S)
        sem = (P * C).sum((2, 3))
        out[name] = (P, sem, vis * sem * 64)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=["ckpt-val", "swap", "ckpt-test"])
    ap.add_argument("--runs", nargs="*", default=None)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--split", choices=["val", "test"], default="val", help="swap only")
    args = ap.parse_args()
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(args.gpu))
    import torch

    from tapp import paths
    from tapp.config import check_manifest_access, method_spec
    from tapp.corpus import load_corpus
    from tapp.data.episodes import load_manifest
    from tapp.data.loader import EpisodeDataset, make_loader
    from tapp.engine import episode_forward, setup_determinism
    from tapp.evaluation import load_trained, run_manifest
    from tapp.fileio import read_json, write_json

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = paths.proj("posthoc", args.task)
    out_dir.mkdir(parents=True, exist_ok=True)

    def dataset(ds_name, split):
        m = load_manifest(paths.episodes_dir() / ds_name / f"{split}.json")
        check_manifest_access("eval", m["name"])
        return EpisodeDataset(m, paths.frames_root(ds_name), paths.resolve(m["annotation"])), m

    summary = {}
    if args.task in ("ckpt-val", "ckpt-test"):
        runs = args.runs or best_last_differ(paths, read_json)
        split = "val" if args.task == "ckpt-val" else "test"
        for rid in runs:
            h = read_json(paths.run_dir(rid) / "val_history.json")
            best = max(h, key=lambda r: (r["acc_fused"], r["episode"]))
            ckpts = ("best", "last") if split == "val" else ("last",)
            summary[rid] = {"best_episode": best["episode"], "last_episode": h[-1]["episode"]}
            for ck in ckpts:
                model, scfg = load_trained(rid, dev, ck)
                setup_determinism(scfg.get("seed", 916))  # same settings as evaluate.py / train.py
                ds, m = dataset(scfg["dataset"], split)
                res = run_manifest(model, ds, load_corpus(scfg["dataset"], scfg["corpus"]), method_spec(scfg), dev,
                                   {}, args.num_workers, 2)
                np.savez_compressed(out_dir / f"{rid}_{ck}_{split}.npz",
                                    **{k: res[k] for k in ("vis", "sem", "fused", "y", "episode")})
                acc = val_style_acc(res["fused"], res["y"])
                rec = {"acc_fused": acc, "n_episodes": int(len(res["y"])), "manifest": m["name"]}
                if split == "val":
                    ep = best["episode"] if ck == "best" else h[-1]["episode"]
                    rec["val_history_acc"] = next(r["acc_fused"] for r in h if r["episode"] == ep)
                    rec["reproduces_val_history"] = abs(rec["val_history_acc"] - acc) < REPRO_TOL
                summary[rid][ck] = rec
                print(rid, ck, rec, flush=True)
                del model
                torch.cuda.empty_cache()
    else:
        runs = args.runs or DEFAULT_SWAP
        for rid in runs:
            model, scfg = load_trained(rid, dev, "best")
            setup_determinism(scfg.get("seed", 916))  # same settings as evaluate.py / train.py
            spec = method_spec(scfg)
            if spec.alignment != "ot":
                sys.exit(f"{rid}: swap needs an OT method")
            corpus = load_corpus(scfg["dataset"], scfg["corpus"])
            ds, m = dataset(scfg["dataset"], args.split)
            keep = {f"{v}_{k}": [] for v in VARIANTS for k in ("sem", "fused")}
            keep.update(vis=[], y=[], episode=[], P_own=[])
            cache = {}
            with torch.no_grad():
                for batch in make_loader(ds, args.num_workers, 2, pin_memory=dev.type == "cuda"):
                    o = episode_forward(model, batch, corpus, spec, dev, text_cache=cache, return_cos=True)
                    var = alignment_variants(o["cos"].float(), o["vis"].float(), o["n_stages"], spec.ot)
                    for v, (P, sem, fused) in var.items():
                        keep[f"{v}_sem"].append(sem.cpu().numpy())
                        keep[f"{v}_fused"].append(fused.cpu().numpy())
                    keep["P_own"].append(var["own"][0].cpu().numpy().astype(np.float32))
                    keep["vis"].append(o["vis"].cpu().numpy())
                    keep["y"].append(batch["y"].numpy())
                    keep["episode"].append(batch["episode"])
            arr = {k: np.stack(v) if k != "episode" else np.asarray(v) for k, v in keep.items()}
            np.savez_compressed(out_dir / f"{rid}_swap_{args.split}.npz", **arr)
            y = arr["y"]
            own_pred = arr["own_fused"].argmax(-1)
            own_acc = val_style_acc(arr["own_fused"], y)
            rec = {"split": args.split, "manifest": m["name"], "n_episodes": int(len(y))}
            if args.split == "test":
                ref = np.load(paths.run_dir(f"eval-closed_{rid}") / "preds_closed.npz")
                rec["reproduce_max_abs_fused"] = float(np.abs(arr["own_fused"] - ref["fused"]).max())
                rec["reproduce_top1_agree"] = float((own_pred == ref["fused"].argmax(-1)).mean())
            else:
                h = read_json(paths.run_dir(rid) / "val_history.json")
                best = max(h, key=lambda r: (r["acc_fused"], r["episode"]))
                rec["val_history_acc"] = best["acc_fused"]
                rec["reproduces_val_history"] = abs(best["acc_fused"] - own_acc) < REPRO_TOL

            def margin(f):
                true = np.take_along_axis(f, y[..., None], -1)[..., 0]
                wrong = np.where(np.arange(f.shape[-1]) == y[..., None], -np.inf, f).max(-1)
                return true - wrong

            m_own = margin(arr["own_fused"])
            for v in VARIANTS:
                pred = arr[f"{v}_fused"].argmax(-1)
                mv = margin(arr[f"{v}_fused"])
                rec[v] = {"acc_fused": float(100 * (pred == y).mean()),
                          "margin_mean": float(mv.mean()), "margin_change_vs_own": float((mv - m_own).mean()),
                          "acc_sem": float(100 * (arr[f"{v}_sem"].argmax(-1) == y).mean()),
                          "top1_changed_vs_own": float((pred != own_pred).mean()),
                          "wrong_to_right": int(((own_pred != y) & (pred == y)).sum()),
                          "right_to_wrong": int(((own_pred == y) & (pred != y)).sum())}
            summary[rid] = rec
            print(rid, rec, flush=True)
            del model
            torch.cuda.empty_cache()
    summary["_env"] = run_env(torch, dev)
    write_json(out_dir / "summary.json", summary)
    print("->", out_dir / "summary.json")
    bad = [f"{rid}/{k}" for rid, rec in summary.items() if not rid.startswith("_")
           for k, v in ({"run": rec, **{c: rec.get(c) for c in ("best", "last")}}).items()
           if isinstance(v, dict) and v.get("reproduces_val_history") is False]
    if bad:
        print("REPRODUCTION FAILED:", bad)
        sys.exit(2)


if __name__ == "__main__":
    main()
