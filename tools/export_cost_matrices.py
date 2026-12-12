"""Step ② (plan §9.5): export real cosine matrices from the *untrained* model (no optimizer is built).

    python tools/export_cost_matrices.py --dataset ssv2 --gpu 0
    python tools/export_cost_matrices.py --dataset hmdb51 --gpu 1
    # after B2 (seed 916) has finished: re-check with trained matrices (§4.4, reported only)
    python tools/export_cost_matrices.py --dataset ssv2 --checkpoint runs/B2_ssv2_s916/best_trainable.pt --tag trained

Loads inits/<ds>_s916.pt, forwards ``val`` episodes, and stores C[q,c,:, :S] for S in {2,3,4} and
M in {7, 15} (T = 8 / 16) in $PROJ/params/cost_matrices_<ds>[_<tag>].npz (keys S<S>_M<M>).
S = 3 uses T0. S = 2 / 4 use Tv when corpus_v/QC_PASS exists, otherwise temporary texts that are used
only for this numerical check (marked in the file's metadata).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


def temp_corpus(t0, S):
    from tapp.corpus import Corpus

    st = {}
    for k, lst in t0.stages.items():
        if S == 2:
            st[k] = [lst[0], lst[-1]]
        elif S == 4:
            st[k] = [lst[0], lst[1], lst[2], f"The action {k} is completed."]
        else:
            st[k] = list(lst)
    return Corpus(name=f"tmpS{S}", dataset=t0.dataset, stages=st, perturbation="temporary-numerics")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--per-group", type=int, default=200)
    ap.add_argument("--episodes", type=int, default=60)
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(args.gpu))
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    import numpy as np
    import torch

    from tapp import paths
    from tapp.classnames import canonical_dataset
    from tapp.config import base_config
    from tapp.corpus import load_corpus
    from tapp.data.episodes import load_manifest
    from tapp.data.loader import EpisodeDataset, FrameProtocol
    from tapp.engine import build_model, setup_determinism
    from tapp.scoring.semantic import MethodSpec

    ds = canonical_dataset(args.dataset)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    setup_determinism(916)
    cfg = base_config("export", "eval", ds, "B0", 916)
    model = build_model(cfg, dev)
    if args.checkpoint:
        model.load_trainable(torch.load(paths.resolve(args.checkpoint), map_location="cpu"))
    model.eval()
    t0 = load_corpus(ds, "T0")
    tv_frozen = paths.proj("corpus_v", "QC_PASS").exists()
    corpora = {3: t0}
    meta = {"dataset": ds, "init": cfg["init"], "checkpoint": args.checkpoint, "texts": {"3": "T0"}}
    tv = load_corpus(ds, "Tv") if tv_frozen else None
    for S in (2, 4):
        corpora[S] = temp_corpus(t0, S)
        meta["texts"][str(S)] = "temporary"
    m = load_manifest(paths.resolve(cfg["episodes"]["val"]))
    spec = MethodSpec("fixed")
    out, counts = {}, {}
    with torch.no_grad():
        for T in (8, 16):
            M_ = T - 1
            dset = EpisodeDataset(m, paths.frames_root(ds), paths.resolve(m["annotation"]),
                                  protocol=FrameProtocol("base", T=T), count=args.episodes)
            buckets = {2: [], 3: [], 4: []}
            buckets_tv = {2: [], 3: [], 4: []}
            for e in range(len(dset)):
                b = dset[e]
                todo = [(S, c) for S, c in corpora.items()]
                if tv is not None:
                    todo.append(("tv", tv))
                for S, corp in todo:
                    o = model(b["support"].to(dev), b["query"].to(dev), b["class_keys"], corp, spec, return_cos=True)
                    cos, ns = o["cos"].cpu().double().numpy(), o["n_stages"].cpu().numpy()
                    for c in range(cos.shape[1]):
                        s = int(ns[c])
                        if S == "tv" or s == S:
                            dst = buckets_tv if S == "tv" else buckets
                            for q in range(cos.shape[0]):
                                dst[s].append(cos[q, c, :, :s])
                if all(len(v) >= args.per_group for v in buckets.values()):
                    break
            for S in buckets:
                # real Tv matrices first (S = 2 / 4), temporary ones only to complete the group
                lst = (buckets_tv[S] + buckets[S]) if S != 3 else buckets[S]
                out[f"S{S}_M{M_}"] = np.stack(lst[: args.per_group])
                n_tv = min(len(buckets_tv[S]), args.per_group) if S != 3 else 0
                n_kept = len(out[f"S{S}_M{M_}"])
                counts[f"S{S}_M{M_}"] = {"T0": n_kept if S == 3 else 0, "Tv": n_tv,
                                         "temporary": n_kept - n_tv if S != 3 else 0}
    if tv is not None:
        meta["texts"].update({"2": "Tv first, temporary to complete", "4": "Tv first, temporary to complete"})
    meta["counts"] = counts  # how many matrices per group came from T0 / Tv / temporary numerics-only texts
    name = f"cost_matrices_{ds}" + (f"_{args.tag}" if args.tag else "")
    p = paths.params_dir() / f"{name}.npz"
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(p, meta=json.dumps(meta), **out)
    print(p, {k: v.shape for k, v in out.items()}, counts)


if __name__ == "__main__":
    main()
