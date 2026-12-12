"""Evaluation protocols (plan §3.5, §6.5, §7, §8): closed, diag4, r6, r7a, r7b.

Every protocol writes ``preds_{protocol}.npz`` (per-episode logits of the three branches, labels,
P summary) and ``metrics_{protocol}.json`` into the eval run directory. Text features are cached per
(checkpoint, corpus version, stage order) inside one process (§6.5).
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from . import metrics as M
from . import paths
from .classnames import canonical_dataset
from .config import check_manifest_access, method_spec
from .corpus import Corpus, load_corpus, perturb
from .data.episodes import load_manifest
from .data.loader import EpisodeDataset, FrameProtocol, make_loader
from .engine import episode_forward, ot_diag
from .fileio import read_json, read_yaml, write_json
from .models import TaskAdapterModel

R6_SPEED = [0.5, 0.75, 4 / 3, 2.0]
R6_TRUNC = ["first75", "first50", "last75", "last50"]


def load_trained(source_run: str, device, checkpoint: str = "best") -> tuple[TaskAdapterModel, dict]:
    rd = paths.run_dir(source_run)
    scfg = read_yaml(rd / "config.resolved.yaml")
    model = TaskAdapterModel.build(paths.clip_path(scfg.get("clip_path")), scfg["adapter_depth"], scfg["text_depth"])
    sd = torch.load(rd / f"{checkpoint}_trainable.pt", map_location="cpu")
    model.load_trainable(sd, strict=True)
    model.eval()
    return model.to(device), scfg


@torch.no_grad()
def run_manifest(model, ds: EpisodeDataset, corpus: Corpus, spec, device, cache: dict, num_workers=8,
                 prefetch_factor=2, keep_P: bool = False, n_shot: int = 1) -> dict:
    loader = make_loader(ds, num_workers, prefetch_factor, pin_memory=device.type == "cuda")
    out_l = {"vis": [], "sem": [], "fused": [], "y": [], "episode": [], "col_mass_max": [], "P": [],
             "n_stages": [], "frames": []}
    iters, hits, lat = [], [], []
    for batch in loader:
        t0 = time.time()
        o = episode_forward(model, batch, corpus, spec, device, text_cache=cache, n_shot=n_shot)
        if device.type == "cuda":
            torch.cuda.synchronize()
        lat.append(time.time() - t0)
        out_l["vis"].append(o["vis"].cpu().numpy())
        out_l["sem"].append(o["sem"].cpu().numpy())
        out_l["fused"].append(o["logits"].cpu().numpy())
        out_l["y"].append(batch["y"].numpy())
        out_l["episode"].append(batch["episode"])
        out_l["n_stages"].append(o["n_stages"].cpu().numpy())
        out_l["frames"].append(np.asarray(batch["frames"], dtype=np.int32))
        if "col_mass_max" in o["aux"]:
            out_l["col_mass_max"].append(o["aux"]["col_mass_max"].cpu().numpy())
        if keep_P and o["P"] is not None:
            out_l["P"].append(o["P"].cpu().numpy().astype(np.float32))
        d = ot_diag(o["aux"])
        if "ot_iters_max" in d:
            iters.append(d["ot_iters_max"])
            hits.append(d["ot_hit_max"])
    if out_l["P"]:
        out_l["P"] = pad_last(out_l["P"])
    res = {k: np.stack(v) for k, v in out_l.items() if v and k not in ("episode",)}
    res["episode"] = np.asarray(out_l["episode"])
    res["latency"] = np.asarray(lat)
    res["ot_iters"] = np.asarray(iters)
    res["ot_hit_max"] = np.asarray(hits)
    return res


def pad_last(arrs: list[np.ndarray]) -> list[np.ndarray]:
    """Zero-pad the stage axis (last) of per-episode P to a common width before stacking.

    V1 episodes differ in S_max (max stages of the 5 sampled classes: 2, 3 or 4). Padding happens after
    solving and scoring, so the padded columns never reach the solver, the score or the entropy
    normalisation; consumers slice with ``n_stages`` of the class.
    """
    w = max(a.shape[-1] for a in arrs)
    return [a if a.shape[-1] == w else np.concatenate(
        [a, np.zeros(a.shape[:-1] + (w - a.shape[-1],), a.dtype)], -1) for a in arrs]


def closed_metrics(res: dict) -> dict:
    y = res["y"]
    out = {}
    for b in ("vis", "sem", "fused"):
        correct = (res[b].argmax(-1) == y).mean(1)  # per-episode accuracy
        out[f"acc_{b}"] = M.mean_ci(correct)
        out[f"scale_{b}"] = M.scale_stats(res[b])
    if res["ot_iters"].size:
        out["ot_iters_mean"] = float(res["ot_iters"].mean())
        out["ot_iters_max"] = int(res["ot_iters"].max())
        out["ot_hit_max_frac"] = float(res["ot_hit_max"].mean())
    if "col_mass_max" in res:
        out["col_mass_gt095_episode_frac"] = float((res["col_mass_max"] > 0.95).reshape(len(y), -1).any(1).mean())
    out["latency_s_mean"] = float(res["latency"].mean())
    return out


def save_preds(run_dir: Path, name: str, res: dict) -> None:
    keep = {k: v for k, v in res.items() if isinstance(v, np.ndarray)}
    np.savez_compressed(run_dir / f"preds_{name}.npz", **keep)


def _dataset(cfg, manifest_key_or_path: str, protocol: Optional[FrameProtocol] = None, label_dataset=None):
    p = cfg["episodes"].get(manifest_key_or_path, manifest_key_or_path)
    m = load_manifest(paths.resolve(p))
    check_manifest_access("eval", m["name"])
    ds = label_dataset or m["dataset"]
    return EpisodeDataset(m, paths.frames_root(ds), paths.resolve(m["annotation"]), train_aug=False,
                          protocol=protocol, count=cfg.get("max_episodes"), label_dataset=ds)


def alt_corpus_name(corpus_name: str) -> str:
    return {"T0": "T0alt", "Tv": "Tvalt"}[corpus_name]


# ------------------------------------------------------------------ protocols
def eval_closed(cfg, run_dir, device):
    model, scfg = load_trained(cfg["source_run"], device, cfg.get("checkpoint", "best"))
    spec = method_spec(scfg)
    corpus = load_corpus(scfg["dataset"], scfg["corpus"])
    res = run_manifest(model, _dataset(cfg, "test"), corpus, spec, device, {}, cfg["num_workers"],
                       cfg["prefetch_factor"])
    save_preds(run_dir, "closed", res)
    met = closed_metrics(res)
    met.update({"source_run": cfg["source_run"], "manifest": cfg["episodes"]["test"], "corpus": corpus.cache_id})
    write_json(run_dir / "metrics_closed.json", met)
    return met


def eval_diag4(cfg, run_dir, device):
    """§3.5: checkpoints of B0 and B0-T (seed 916), same 500 val episodes, four scoring groups."""
    groups = {"D-A": ("legacy_transposed", "frame_cos"), "D-B": ("fixed", "frame_cos"),
              "D-C": ("legacy_transposed", "pooled_cos"), "D-D": ("fixed", "pooled_cos")}
    out = {}
    for src in cfg["source_runs"]:
        model, scfg = load_trained(src, device, cfg.get("checkpoint", "best"))
        corpus = load_corpus(scfg["dataset"], scfg["corpus"])
        cache: dict = {}
        for g, (layout, mode) in groups.items():
            spec = method_spec(scfg, score_mode=mode, score_layout=layout)
            res = run_manifest(model, _dataset(cfg, "val"), corpus, spec, device, cache, cfg["num_workers"],
                               cfg["prefetch_factor"])
            save_preds(run_dir, f"diag4_{src}_{g}", res)
            out[f"{src}/{g}"] = closed_metrics(res)
        del model
    out["note"] = ("Checkpoints were trained under one scoring; D-C/D-D are train/test mismatched and cannot "
                   "decide which scoring is better (§3.5).")
    write_json(run_dir / "metrics_diag4.json", out)
    return out


def r6_conditions(corpus_name: str) -> list[dict]:
    conds = [{"name": "clean"}]
    conds += [{"name": f"r6.1_p{p:.4g}", "frame": FrameProtocol("speed", p=p)} for p in R6_SPEED]
    conds += [{"name": f"r6.2_{m}", "frame": FrameProtocol("trunc", mode=m)} for m in R6_TRUNC]
    conds += [{"name": "r6.3a_reverse", "text": "reverse"}, {"name": "r6.3b_permute", "text": "permute"},
              {"name": "r6.3c_paraphrase", "corpus": alt_corpus_name(corpus_name)}]
    conds += [{"name": "r6.4_T16", "frame": FrameProtocol("base", T=16)}]
    return conds


def eval_r6(cfg, run_dir, device):
    model, scfg = load_trained(cfg["source_run"], device, cfg.get("checkpoint", "best"))
    spec = method_spec(scfg)
    base = load_corpus(scfg["dataset"], scfg["corpus"])
    only = set(cfg.get("conditions") or [])
    out = {}
    cache: dict = {}
    clean_frames = None
    for c in r6_conditions(scfg["corpus"]):
        if only and c["name"] not in only and c["name"] != "clean":
            continue
        corpus = base
        if "text" in c:
            corpus = perturb(base, c["text"], seed=cfg.get("perturb_seed", 916))
        if "corpus" in c:
            corpus = load_corpus(scfg["dataset"], c["corpus"])
        ds = _dataset(cfg, "r6", protocol=c.get("frame"))
        res = run_manifest(model, ds, corpus, spec, device, cache, cfg["num_workers"], cfg["prefetch_factor"])
        save_preds(run_dir, f"r6_{c['name']}", res)
        met = closed_metrics(res)
        if c["name"] == "clean":
            clean_frames = res["frames"]
        elif "frame" in c and clean_frames is not None and res["frames"].shape == clean_frames.shape:
            met["frames_changed_frac"] = float((res["frames"] != clean_frames).any(-1).mean())
        if "text" in c:
            met["text_changed_classes"] = sum(1 for k in base.stages if base.stages[k] != corpus.stages[k])
            if corpus.meta.get("permute_equals_reverse"):
                met["permute_equals_reverse_classes"] = len(corpus.meta["permute_equals_reverse"])
        out[c["name"]] = met
    write_json(run_dir / "metrics_r6.json", out)
    return out


def _open_scores(res: dict, match_entropy: bool) -> dict:
    """Per query: MSP, predictive entropy, and (V1 only, §8.1) matching entropy of the predicted class."""
    prob = M.softmax(res["fused"].astype(np.float64), -1)          # [N, Nq, n_way]
    pred = prob.argmax(-1)
    sc = {"msp": prob.max(-1), "pred_entropy": M.normalized_entropy(prob, -1), "pred": pred}
    if match_entropy:
        if "P" not in res or not len(res["P"]):
            raise ValueError("matching entropy requested but P was not kept")
        N, Nq = pred.shape
        H = np.zeros((N, Nq))
        for e in range(N):
            for q in range(Nq):
                c = pred[e, q]
                H[e, q] = M.matching_entropy(res["P"][e, q, c], int(res["n_stages"][e, c]))
        sc["match_entropy"] = H
    return sc


# unknown score per signal (higher = more likely unknown); the accept score is its negative (§8.1)
R7A_SIGNALS = {"MSP": lambda sc: -sc["msp"], "pred_entropy": lambda sc: sc["pred_entropy"],
               "match_entropy": lambda sc: sc["match_entropy"]}


def eval_r7a(cfg, run_dir, device):
    model, scfg = load_trained(cfg["source_run"], device, cfg.get("checkpoint", "best"))
    if scfg["score_layout"] == "legacy_transposed":
        raise ValueError("B0-T does not take part in R7 (§4.1)")
    spec = method_spec(scfg)
    corpus = load_corpus(scfg["dataset"], scfg["corpus"])
    # §8.1 defines matching entropy for V1 only: its OT rows carry mass 1/M, so W = M*P is a conditional
    # distribution. B0's shared window boundaries give uneven row mass (e.g. 7/9, 14/9 at M=7, S=3).
    use_me = scfg.get("method") == "V1"
    cache: dict = {}
    allres = {}
    for split in ("r7a_val", "r7a_test"):
        res = run_manifest(model, _dataset(cfg, split), corpus, spec, device, cache, cfg["num_workers"],
                           cfg["prefetch_factor"], keep_P=use_me)
        sc = _open_scores(res, use_me)
        keep = dict(res)
        keep.update({f"signal_{k}": v for k, v in sc.items() if k != "pred"})
        save_preds(run_dir, f"r7a_{split}", keep)
        allres[split] = (res, sc)
    names = [n for n in R7A_SIGNALS if n != "match_entropy" or use_me]
    # thresholds (95% known acceptance) fitted on r7a_val only, one per signal, on its accept score
    vres, vsc = allres["r7a_val"]
    vknown = vres["y"] >= 0
    thr = {n: M.threshold_at_tpr(-R7A_SIGNALS[n](vsc)[vknown], 0.95) for n in names}
    tres, tsc = allres["r7a_test"]
    y = tres["y"]
    known, unk = y >= 0, y < 0
    correct = tsc["pred"] == np.where(known, y, -99)
    out = {"threshold_from": "r7a_val", "thresholds": thr, "signals": names,
           "note": "accept score = MSP, -pred_entropy, -match_entropy; AUROC with unknown as positive"}
    ops = {}
    for name in names:
        unknown_score = R7A_SIGNALS[name](tsc)
        out[name] = {"auroc": M.auroc(unknown_score.ravel(), unk.ravel()),
                     "oscr": M.oscr(-unknown_score[known], correct[known], -unknown_score[unk])}
        acc = -unknown_score >= thr[name]
        ops[name] = {"known_accept": float(acc[known].mean()), "unknown_reject": float((~acc[unk]).mean()),
                     "ccr": float((acc & correct)[known].mean())}
    out["operating_point_msp"] = ops["MSP"]
    out["operating_points"] = ops
    for b in ("vis", "sem", "fused"):
        p = tres[b].argmax(-1)
        out[f"known_acc_{b}"] = M.mean_ci(np.array([(p[e][known[e]] == y[e][known[e]]).mean()
                                                    for e in range(len(y))]))
    write_json(run_dir / "metrics_r7a.json", out)
    return out


def eval_r7b(cfg, run_dir, device):
    model, scfg = load_trained(cfg["source_run"], device, cfg.get("checkpoint", "best"))
    spec = method_spec(scfg)
    tgt = canonical_dataset(cfg["target_dataset"])
    corpus = load_corpus(tgt, scfg["corpus"])  # target-class text of the same kind (T0 / Tv)
    out = {"source_dataset": scfg["dataset"], "target_dataset": tgt, "structure": [scfg["adapter_depth"], scfg["text_depth"]]}
    cache: dict = {}
    for key in ("r7b", "r7b_nooverlap"):
        res = run_manifest(model, _dataset(cfg, key, label_dataset=tgt), corpus, spec, device, cache,
                           cfg["num_workers"], cfg["prefetch_factor"])
        save_preds(run_dir, key, res)
        out[key] = closed_metrics(res)
        out[key]["manifest"] = cfg["episodes"][key]
    write_json(run_dir / "metrics_r7b.json", out)
    return out


PROTOCOLS = {"closed": eval_closed, "diag4": eval_diag4, "r6": eval_r6, "r7a": eval_r7a, "r7b": eval_r7b}


def run_eval(cfg: dict, run_dir: Path, device) -> dict:
    t0 = time.time()
    met = PROTOCOLS[cfg["protocol"]](cfg, Path(run_dir), device)
    p = Path(run_dir) / "timing.json"
    old = read_json(p) if p.exists() else {}
    old["eval_seconds"] = old.get("eval_seconds", 0.0) + time.time() - t0
    if torch.cuda.is_available():
        old["peak_memory_gb"] = torch.cuda.max_memory_allocated() / 2**30
    write_json(p, old)
    return met
