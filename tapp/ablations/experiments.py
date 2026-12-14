"""Compute stages. No training/evaluation task goes through the original worker."""
from __future__ import annotations

import numpy as np
import torch

from tapp import paths
from tapp.config import check_manifest_access, method_spec
from tapp.corpus import load_corpus
from tapp.data.loader import EpisodeDataset, make_loader
from tapp.engine import episode_forward, setup_determinism
from tapp.evaluation import load_trained, run_manifest
from tapp.fileio import read_json, read_yaml, sha256_file

from .common import (BRANCHES, METHODS, NEW, POST, SWAPS, arrays, check_order, check_scores,
                     checked, load_arrays, load_swap, require, save)
from .design import designs, frame_digest, history, manifest, model_inputs
from .statistics import accuracy, interaction, paired


def train(root, batch, rid, out):
    import train as entry
    from .numerical import gate

    gate(read_json(batch / "numerics/acceptance.json"))
    model_inputs(root)
    cfg = read_yaml(batch / "configs" / (rid + ".yaml"))
    require(cfg == next(c for k, c, _ in designs(root) if k == rid), "Config drift")
    checked(root, cfg["init"])
    manifest(root, f"train_s{cfg['seed']}")
    manifest(root, "val")
    resolved = out / "config.resolved.yaml"
    resolved.write_bytes((batch / "configs" / (rid + ".yaml")).read_bytes())
    rc = entry.main(["--config", str(resolved), "--run-dir", str(out), "--device", "cuda"])
    if rc:
        raise SystemExit(rc)
    result = read_json(out / "train_result.json")
    require(result["state"] == "complete" and result["episodes_done"] == 10000
            and not result["resumed"], "Incomplete training")
    history(out)
    for ck in ("last", "best"):
        require((out / f"{ck}_trainable.pt").stat().st_size > 0, ck)
    require(not (out / "FLAGS").exists(), "Review training FLAGS")


def dataset(root, m):
    check_manifest_access("eval", m["name"])
    return EpisodeDataset(m, paths.frames_root("ssv2"), root / m["annotation"])


def checkpoint(folder, ck, device):
    # The existing loader also accepts absolute run directories via pathlib.joinpath.
    model, cfg = load_trained(str(folder.resolve()), device, ck)
    setup_determinism(cfg["seed"])
    return model, cfg


def inputs(root, rid, ck):
    for f in ("config.resolved.yaml", "val_history.json", ck + "_trainable.pt"):
        checked(root, f"runs/{rid}/{f}")


def cache_signature(root, rid, m):
    model_inputs(root)
    inputs(root, rid, "best")
    names = [f"runs/{rid}/{f}" for f in ("config.resolved.yaml", "best_trainable.pt", "val_history.json")]
    names += ["episodes/ssv2/val.json", m["annotation"], "weights/ViT-B-16.pt"]
    return dict(run=rid, checkpoint="best", data_sha256={n: sha256_file(root / n) for n in names},
                corpus_sha256=load_corpus("ssv2", "T0").sha256, frames_sha256=frame_digest(root, m))


def check_validation(z, ref):
    check_order(z)
    for k in BRANCHES:
        check_scores(z[k], 500)
        acc = accuracy(z[k].argmax(-1), z["y"]).mean()
        require(abs(acc - ref["acc_" + k]) < 1e-5, (k, acc, ref["acc_" + k]))


@torch.no_grad()
def encode(model, cfg, loader, corpus, device):
    store = {k: [] for k in ("C", "vis", "sem", "fused", "P", "n_stages", "episode", "y", "frames")}
    spec = method_spec(cfg)
    cache = {}
    for b in loader:
        result = episode_forward(model, b, corpus, spec, device, text_cache=cache, return_cos=True)
        require(not any(info["hit_max"] for info in result["aux"]["ot"]), "Baseline hit_max")
        for name in ("C", "vis", "sem", "fused", "P", "n_stages"):
            key = {"C": "cos", "fused": "logits"}.get(name, name)
            store[name].append(result[key].cpu().numpy())
        for name in ("episode", "y", "frames"):
            store[name].append(np.asarray(b[name]))
    return {k: np.stack(v) for k, v in store.items()}


def export_cache(root, source, rid, out, device):
    from .sensitivity import replicated, reproduce
    m = manifest(root, "val")
    signature = cache_signature(root, rid, m)
    ref = load_swap(source, rid)
    folder = root / "runs" / rid
    model, cfg = checkpoint(folder, "best", device)
    loader = make_loader(dataset(root, m), cfg["num_workers"], cfg["prefetch_factor"])
    z = encode(model, cfg, loader, load_corpus("ssv2", "T0"), device)
    require(z["C"].shape == (500, 5, 5, 7, 3) and np.isfinite(z["C"]).all()
            and (z["n_stages"] == 3).all(), "Cache layout")
    check_order(z)
    require(np.array_equal(z["frames"], [ep["frames"] for ep in m["episodes"]]), "Frame order")
    control = reproduce(z, ref, "own")
    save(out / "replication.json", control)
    check_validation(z, history(folder)["best"])
    require(replicated(control), "Review baseline replication")
    path = out / "features.npz"
    arrays(path, **z)
    save(out / "meta.json", dict(signature=signature, config=cfg, sha256=sha256_file(path)))


def read_cache(folder, signature):
    meta = read_json(folder / "meta.json")
    path = folder / "features.npz"
    require(meta["signature"] == signature and meta["sha256"] == sha256_file(path), "Stale feature cache")
    return load_arrays(path)


def sweep(root, source, rid, cache, out, device):
    from .sensitivity import analyze
    m = manifest(root, "val")
    data = read_cache(cache, cache_signature(root, rid, m))
    cfg = read_yaml(root / "runs" / rid / "config.resolved.yaml")
    analyze(data, load_swap(source, rid), method_spec(cfg).ot, device, out)


def same_weights(folder):
    a, b = (torch.load(folder / f"{ck}_trainable.pt", map_location="cpu") for ck in ("best", "last"))
    return a.keys() == b.keys() and all(a[k].dtype == b[k].dtype and torch.equal(a[k], b[k]) for k in a)


def prior_scores(source, rid, ck):
    name = f"posthoc/ckpt-val/{rid}_{ck}_val.npz"
    if name in POST and (source / name).is_file():
        return load_arrays(checked(source, name, POST)), name
    if rid in SWAPS and ck == "best" and (source / f"posthoc/swap/{rid}_swap_val.npz").is_file():
        z = load_swap(source, rid)
        return dict(episode=z["episode"], y=z["y"], vis=z["vis"],
                    sem=z["own_sem"], fused=z["own_fused"]), f"posthoc/swap/{rid}_swap_val.npz"
    return None, None


def factorial(scores, repeats=10_000):
    """One seed, one checkpoint policy, one common episode order."""
    per = {}
    n = len(scores["B2"]["episode"])
    require(set(scores) == set(METHODS), "Incomplete 2x2")
    for method in METHODS:
        z = scores[method]
        check_order(z, n)
        for branch in BRANCHES:
            check_scores(z[branch], n)
            per[f"{branch}/{method}_pct"] = accuracy(z[branch].argmax(-1), z["y"])
    for branch in BRANCHES:
        contrasts = interaction(*(per[f"{branch}/{k}_pct"] for k in METHODS))
        per.update({f"{branch}/{key}_pp": x for key, x in contrasts.items()})
    return paired(per, repeats), per


def e1(root, batch, source, seed, split, out, device):
    model_inputs(root)
    m = manifest(root, split)
    ds = None
    policies = {"last": {}, "best": {}}
    provenance = {}
    for method in METHODS:
        rid = f"{method}_ssv2_s{seed}"
        folder = (batch if rid in NEW else root) / "runs" / rid
        if rid not in NEW:
            for ck in policies:
                inputs(root, rid, ck)
        hist = history(folder)
        coincident = hist["best"]["episode"] == hist["last"]["episode"]
        if coincident:
            require(same_weights(folder), f"{rid} same episode but different parameters")
        for ck in ("best", "last"):
            z, origin = None, None
            if split == "val" and rid not in NEW:
                z, origin = prior_scores(source, rid, ck)
            if z is None and ck == "last" and coincident:
                z, origin = policies["best"][method], "identical best tensors"
            if z is None:
                if ds is None:
                    ds = dataset(root, m)
                model, cfg = checkpoint(folder, ck, device)
                z = run_manifest(model, ds, load_corpus("ssv2", "T0"), method_spec(cfg), device, {},
                                 cfg["num_workers"], cfg["prefetch_factor"])
                require(not z["ot_hit_max"].any(), "Review evaluation hit_max")
                del model
                origin = "fresh inference"
            if split == "val":
                check_validation(z, hist[ck])
            check_order(z, len(m["episodes"]))
            key = rid + "_" + ck
            policies[ck][method] = z
            arrays(out / (key + ".npz"), **{k: z[k] for k in (*BRANCHES, "y", "episode")})
            provenance[key] = dict(origin=origin, episode=hist[ck]["episode"],
                                   checkpoint_sha256=sha256_file(folder / f"{ck}_trainable.pt"),
                                   config_sha256=sha256_file(folder / "config.resolved.yaml"),
                                   source_sha256=POST.get(origin))
    report = dict(seed=seed, split=split, manifest_sha256=sha256_file(root / f"episodes/ssv2/{split}.json"),
                  annotation_sha256=m["annotation_sha256"], primary="last",
                  selection="D7 best selected using the same validation set. Subject to selection bias.",
                  inputs=provenance, paired={})
    for policy, scores in policies.items():
        estimates, per = factorial(scores)
        report["paired"][policy] = estimates
        arrays(out / (policy + "_episodes.npz"), episode=scores["B2"]["episode"], **per)
    save(out / "summary.json", report)
