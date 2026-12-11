"""Episode manifests (plan §5.4).

A manifest is a JSON file::

  {"name", "dataset", "split", "kind", "annotation", "annotation_sha256", "seed",
   "n_way", "n_shot", "n_query", "T", "n_episodes", "class_pool", "created_by",
   "episodes": [{"i", "classes": [label ids], "support": [[video idx] per class],
                 "query": [[video idx] per class], "unknown": [video idx], "unknown_classes": [...],
                 "frames": [[T ids] per video in order support, query, unknown]}]}

Video indices refer to lines of the split annotation file (``<frames dir> <num_frames> <label>``).
Composition and training frame offsets come from ``episode_rng(seed, i, stream)`` only, so episode i
does not depend on the number of episodes, the method, the process or the number of workers.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import numpy as np

from ..fileio import sha256_file
from .sampling import STREAM_EPISODE, STREAM_FRAMES, episode_rng, test_frame_ids, train_frame_ids


def read_annotation(path) -> list[tuple[str, int, int]]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.rsplit(" ", 2)
            if len(parts) != 3:
                raise ValueError(f"{path}: bad line {line!r}")
            rows.append((parts[0], int(parts[1]), int(parts[2])))
    return rows


def class_index(rows) -> dict[int, list[int]]:
    by = {}
    for i, (_, _, lab) in enumerate(rows):
        by.setdefault(lab, []).append(i)
    return by


def make_manifest(name: str, dataset: str, split: str, annotation: Path, n_episodes: int, seed: int,
                  kind: str = "closed", n_way: int = 5, n_shot: int = 1, n_query: int = 1, T: int = 8,
                  class_pool: Optional[list[int]] = None, n_unknown: int = 5,
                  annotation_rel: Optional[str] = None) -> dict:
    """kind: 'train' (random offsets), 'closed' (eval; also r6 / r7b), 'r7a' (open set)."""
    rows = read_annotation(annotation)
    by = class_index(rows)
    classes_all = sorted(by)
    pool = sorted(class_pool) if class_pool is not None else classes_all
    if any(c not in by for c in pool):
        raise ValueError("class_pool contains classes absent from the annotation")
    need = n_shot + n_query
    for c in pool:
        if len(by[c]) < need:
            raise ValueError(f"class {c} has {len(by[c])} videos < {need}")
    if len(pool) < n_way + (1 if kind == "r7a" else 0):
        raise ValueError(f"pool of {len(pool)} classes too small")

    eps = []
    for i in range(n_episodes):
        rng = episode_rng(seed, i, STREAM_EPISODE)
        cls = [int(pool[j]) for j in rng.permutation(len(pool))[:n_way]]
        sup, qry = [], []
        for c in cls:
            vids = [int(by[c][j]) for j in rng.choice(len(by[c]), size=need, replace=False)]
            sup.append(vids[:n_shot])
            qry.append(vids[n_shot:])
        ep = {"i": i, "classes": cls, "support": sup, "query": qry}
        if kind == "r7a":
            rest = [c for c in pool if c not in cls]
            n_cls = min(n_unknown, len(rest))
            ucls = [int(rest[j]) for j in rng.permutation(len(rest))[:n_cls]]
            unk, uc = [], []
            for k in range(n_unknown):
                c = ucls[k % n_cls]
                choices = [v for v in by[c] if v not in unk]
                unk.append(int(choices[int(rng.integers(len(choices)))]))
                uc.append(c)
            ep["unknown"] = unk
            ep["unknown_classes"] = uc
        vids = [v for s in sup for v in s] + [v for q in qry for v in q] + ep.get("unknown", [])
        if kind == "train":
            frng = episode_rng(seed, i, STREAM_FRAMES)
            ep["frames"] = [train_frame_ids(rows[v][1], T, frng) for v in vids]
        else:
            ep["frames"] = [test_frame_ids(rows[v][1], T) for v in vids]
        eps.append(ep)

    return {
        "name": name, "dataset": dataset, "split": split, "kind": kind,
        "annotation": annotation_rel or str(annotation), "annotation_sha256": sha256_file(annotation),
        "seed": seed, "n_way": n_way, "n_shot": n_shot, "n_query": n_query, "T": T,
        "n_episodes": n_episodes, "class_pool": pool, "episodes": eps,
    }


def save_manifest(m: dict, path: Path) -> str:
    """Writes the manifest and ``<path>.sha256``; returns the hash."""
    from ..fileio import atomic_write_text, sha256_bytes

    blob = json.dumps(m, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    h = sha256_bytes(blob)
    path.parent.mkdir(parents=True, exist_ok=True)
    from ..fileio import atomic_write_bytes

    atomic_write_bytes(path, blob)
    atomic_write_text(Path(str(path) + ".sha256"), f"{h}  {path.name}\n")
    return h


def load_manifest(path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def manifest_video_order(ep: dict) -> list[int]:
    return [v for s in ep["support"] for v in s] + [v for q in ep["query"] for v in q] + ep.get("unknown", [])
