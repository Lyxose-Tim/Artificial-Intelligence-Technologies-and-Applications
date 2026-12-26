"""Cross-query dependence (exploratory, CROSSQUERY_PLAN.md). The formal model, trainer and registry are not modified.

In a closed-set episode the five queries (exactly one per class) are encoded together and interact through two
channels: Task-MSA inside the ViT adapters, and the Eq.13 attention, whose keys and values are the next frame of *all*
queries. This module evaluates the same target query while only its companions, or the channels, change.

Conditions (target query, its support set and its text never change):
  base       the original joint forward                                     (ViT joint, Eq.13 joint)
  eq13_sep   ViT joint, Eq.13 on the target alone
  vit_sep    every query encoded alone by the ViT, Eq.13 joint
  single     both separate: the target is the only query in the forward
  resample   companions = other videos, still one from each of the other four classes (identity control)
  iid        companion classes drawn independently and uniformly from the five episode classes
  same       all companions from the target's class
  outside    companions from classes of the split that are not in the episode
"""
from __future__ import annotations

import numpy as np
import torch

from .data.episodes import class_index, make_manifest, read_annotation
from .data.sampling import episode_rng, test_frame_ids
from .models.task_adapter import TaskAdapterModel, official_cosine
from .scoring.semantic import semantic_score

SETS = ("resample", "iid", "same", "outside")               # companions replaced
CHANNELS = ("base", "eq13_sep", "vit_sep", "single")        # companions kept, channels cut
CONDITIONS = CHANNELS + SETS
BRANCHES = ("vis", "sem", "fused")
STREAM_COMPANIONS = 101                                     # not used by any formal manifest
PLAN_SEED = 20261226

# name -> (condition, reference); the first two are primary (CROSSQUERY_PLAN.md)
CONTRASTS = {
    "composition": ("iid", "resample"),
    "independence": ("single", "base"),
    "same_class": ("same", "resample"),
    "outside_classes": ("outside", "resample"),
    "companion_identity": ("resample", "base"),
    "eq13_channel": ("eq13_sep", "base"),
    "vit_channel": ("vit_sep", "base"),
}
PRIMARY = ("composition", "independence")


# ---------------------------------------------------------------- plan
def companions_for(ep: dict, k: int, by: dict, rng: np.random.Generator) -> dict:
    """Four companion videos per replaced set for target query k. Never a support video or an original query."""
    classes = ep["classes"]
    used = {v for s in ep["support"] for v in s} | {v for q in ep["query"] for v in q}
    others = [c for j, c in enumerate(classes) if j != k]
    rest = [c for c in sorted(by) if c not in classes]
    labels = {
        "resample": others,
        "iid": [classes[int(j)] for j in rng.integers(0, len(classes), len(others))],
        "same": [classes[k]] * len(others),
        "outside": [rest[int(j)] for j in rng.integers(0, len(rest), len(others))],
    }
    out = {}
    for name in SETS:
        taken = set(used)
        vids = []
        for c in labels[name]:
            pool = [v for v in by[c] if v not in taken]
            v = int(pool[int(rng.integers(len(pool)))])
            taken.add(v)
            vids.append(v)
        out[name] = {"classes": [int(c) for c in labels[name]], "videos": vids}
    return out


def make_plan(dataset: str, split: str, annotation, annotation_rel: str, n_episodes: int, seed: int = PLAN_SEED,
              n_way: int = 5) -> dict:
    """A closed-set manifest with new episodes plus the companions of every target query."""
    if split == "test":
        raise ValueError("this exploratory experiment never reads the test split")
    m = make_manifest(f"{split}_crossquery", dataset, split, annotation, n_episodes, seed, n_way=n_way,
                      annotation_rel=annotation_rel)
    rows = read_annotation(annotation)
    by = class_index(rows)
    for ep in m["episodes"]:
        rng = episode_rng(seed, ep["i"], STREAM_COMPANIONS)
        ep["companions"] = [companions_for(ep, k, by, rng) for k in range(n_way)]
    return m


def plan_videos(plan: dict) -> list[int]:
    vids = set()
    for ep in plan["episodes"]:
        vids |= {v for s in ep["support"] for v in s} | {v for q in ep["query"] for v in q}
        vids |= {v for comp in ep.get("companions", []) for s in comp.values() for v in s["videos"]}
    return sorted(vids)


class VideoStore:
    """Test-rule frames of each video, decoded once, by the formal loader's own ``_load`` (same pixels)."""

    def __init__(self, dataset):
        self.ds, self.cache = dataset, {}

    def preload(self, vids, workers: int = 8) -> None:
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(workers) as ex:
            for v, x in zip(vids, ex.map(self._read, vids)):
                self.cache[v] = x

    def _read(self, v: int) -> torch.Tensor:
        rel, n, _ = self.ds.rows[v]
        return self.ds._load(rel, test_frame_ids(n, self.ds.T), None)

    def __call__(self, vids, device) -> torch.Tensor:
        for v in vids:
            if v not in self.cache:
                self.cache[v] = self._read(v)
        return torch.stack([self.cache[v] for v in vids]).to(device)


# ---------------------------------------------------------------- forward pieces
def encode_separately(model: TaskAdapterModel, x: torch.Tensor) -> torch.Tensor:
    """Each video in its own call: Task-MSA then attends to that video only."""
    return torch.cat([model.encode_videos(x[i:i + 1]) for i in range(x.shape[0])], 0)


def eq13_separately(model: TaskAdapterModel, z: torch.Tensor) -> torch.Tensor:
    return torch.cat([model.eq13(z[i:i + 1]) for i in range(z.shape[0])], 0)


def score_features(model, z_support, z_query, v, class_keys, corpus, spec, n_shot=1, text_cache=None) -> dict:
    """The part of ``TaskAdapterModel.forward`` after the encoders (tests require equality with forward)."""
    n_way = len(class_keys)
    z_proto = z_support.reshape(n_way, n_shot, z_support.shape[1], -1).mean(1)
    t, mask = model.text_features(class_keys, corpus, bag=(spec.alignment == "bag"), cache=text_cache)
    sem, P, aux = semantic_score(v, t, mask, spec)
    vis = official_cosine(z_query.mean(1), z_proto.mean(1)).float()
    return {"vis": vis, "sem": sem, "logits": vis * sem * 64, "P": P, "aux": aux, "n_stages": mask.sum(1)}


class IndependentQueryModel(TaskAdapterModel):
    """Same parameters and support path; no query sees another query, in training or in evaluation."""

    def forward(self, support, query, class_keys, corpus, spec, n_shot=1, text_cache=None, return_cos=False):
        if return_cos:
            raise NotImplementedError("return_cos")
        z = encode_separately(self, query)
        return score_features(self, self.encode_videos(support), z, eq13_separately(self, z), class_keys, corpus, spec,
                              n_shot, text_cache)


@torch.no_grad()
def evaluate_episode(model, ep: dict, class_keys, videos, corpus, spec, device, text_cache=None,
                     conditions=CONDITIONS) -> dict:
    """-> {condition: {branch: [n_way targets, n_way candidates]}}; target k belongs to class k."""
    if spec.score_layout != "fixed":
        raise ValueError("the transposed layout is undefined when the queries are not one per class")
    n = len(ep["classes"])
    zs = model.encode_videos(videos([s for c in ep["support"] for s in c], device))
    xq = videos([q for c in ep["query"] for q in c], device)

    def run(z, v):
        o = score_features(model, zs, z, v, class_keys, corpus, spec, 1, text_cache)
        return {"vis": o["vis"], "sem": o["sem"], "fused": o["logits"]}

    out = {}
    if {"base", "eq13_sep"} & set(conditions):
        z = model.encode_videos(xq)
        if "base" in conditions:
            out["base"] = run(z, model.eq13(z))
        if "eq13_sep" in conditions:
            out["eq13_sep"] = run(z, eq13_separately(model, z))
    if {"vit_sep", "single"} & set(conditions):
        z = encode_separately(model, xq)
        if "vit_sep" in conditions:
            out["vit_sep"] = run(z, model.eq13(z))
        if "single" in conditions:
            out["single"] = run(z, eq13_separately(model, z))
    for name in SETS:
        if name not in conditions:
            continue
        rows = []
        for k in range(n):
            x = torch.cat([xq[k:k + 1], videos(ep["companions"][k][name]["videos"], device)])
            z = model.encode_videos(x)
            rows.append(run(z[:1], model.eq13(z)[:1]))
        out[name] = {b: torch.cat([r[b] for r in rows]) for b in BRANCHES}
    return {c: {b: a.float().cpu().numpy() for b, a in o.items()} for c, o in out.items()}


# ---------------------------------------------------------------- statistics
def paired(d: np.ndarray, n_boot: int = 10000, seed: int = 0) -> dict:
    """Mean of one value per episode with a 95% percentile interval over resampled episodes."""
    rng = np.random.default_rng(seed)
    means = np.concatenate([d[rng.integers(0, len(d), (min(200, n_boot - s), len(d)))].mean(1)
                            for s in range(0, n_boot, 200)])
    return {"mean": float(d.mean()), "lo": float(np.percentile(means, 2.5)), "hi": float(np.percentile(means, 97.5))}


def verdict(per_seed: list[dict], margin: float) -> str:
    """Pre-registered reading of one primary contrast over the training seeds."""
    if len(per_seed) < 2:
        return "undecided"
    if all(r["hi"] < 0 and r["mean"] <= -margin for r in per_seed):
        return "dependent"
    if all(-margin < r["lo"] and r["hi"] < margin for r in per_seed):
        return "negligible"
    return "undecided"


def summarize(arr: dict) -> dict:
    """arr: '<condition>_<branch>' -> [N, 5, 5]; target k has class k."""
    conds = [c for c in CONDITIONS if f"{c}_fused" in arr]
    y = np.arange(arr[f"{conds[0]}_fused"].shape[1])[None]
    pred = {(c, b): arr[f"{c}_{b}"].argmax(-1) for c in conds for b in BRANCHES}
    acc = {k: 100.0 * (p == y).mean(1) for k, p in pred.items()}
    out = {"n_episodes": int(len(acc[conds[0], "fused"])),
           "accuracy": {c: {b: float(acc[c, b].mean()) for b in BRANCHES} for c in conds}, "contrasts": {}}
    for name, (a, r) in CONTRASTS.items():
        if a in conds and r in conds:
            out["contrasts"][name] = {
                "minus": [a, r], "primary": name in PRIMARY,
                **{b: paired(acc[a, b] - acc[r, b]) for b in BRANCHES},
                "fused_prediction_changed": float((pred[a, "fused"] != pred[r, "fused"]).mean()),
                "right_to_wrong": int(((pred[r, "fused"] == y) & (pred[a, "fused"] != y)).sum()),
                "wrong_to_right": int(((pred[r, "fused"] != y) & (pred[a, "fused"] == y)).sum())}
    return out
