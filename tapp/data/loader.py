"""Episode dataset / loader driven by a manifest (plan §4.8, §5.4).

Frames and crops are fully determined by the manifest and (seed, episode_idx): results do not
depend on the method, the process or ``num_workers``.

Protocols (``FrameProtocol``) apply to *queries* only, except ``T`` (R6.4 changes support and query):
  base                      manifest frame ids (T must equal manifest T) or the test rule for other T
  speed  p                  R6.1
  trunc  mode               R6.2 (first75, first50, last75, last50)
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image

from ..classnames import class_key
from .episodes import manifest_video_order, read_annotation
from .sampling import STREAM_CROPS, crop_offsets, episode_rng, speed_frame_ids, test_frame_ids, trunc_frame_ids

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
IMAGE_TMPL = "img_{:05d}.jpg"


@dataclass
class FrameProtocol:
    kind: str = "base"          # base | speed | trunc
    p: float = 1.0
    mode: str = ""
    T: Optional[int] = None     # None: manifest T

    def name(self) -> str:
        if self.kind == "base":
            return "clean" if self.T in (None, 8) else f"T{self.T}"
        if self.kind == "speed":
            return f"speed_p{self.p:g}"
        return f"trunc_{self.mode}"


def query_frames(num_frames: int, T: int, proto: FrameProtocol) -> list[int]:
    if proto.kind == "speed":
        return speed_frame_ids(num_frames, T, proto.p)
    if proto.kind == "trunc":
        return trunc_frame_ids(num_frames, T, proto.mode)
    return test_frame_ids(num_frames, T)


class EpisodeDataset(torch.utils.data.Dataset):
    def __init__(self, manifest: dict, frames_root: os.PathLike, annotation: Optional[os.PathLike] = None,
                 train_aug: bool = False, protocol: Optional[FrameProtocol] = None, image_size: int = 224,
                 start: int = 0, count: Optional[int] = None, label_dataset: Optional[str] = None):
        self.m = manifest
        self.frames_root = Path(frames_root)
        ann = annotation if annotation is not None else manifest["annotation"]
        self.rows = read_annotation(ann)
        self.train_aug = train_aug
        self.proto = protocol or FrameProtocol()
        self.T = self.proto.T or manifest["T"]
        self.image_size = image_size
        self.resized = int(image_size * 1.15)  # official Resize([1.15 s, 1.15 s])
        self.n_shot = manifest["n_shot"]
        self.dataset = label_dataset or manifest["dataset"]
        eps = manifest["episodes"]
        end = len(eps) if count is None else start + count
        if end > len(eps):
            raise ValueError(f"manifest {manifest['name']} has {len(eps)} episodes < {end}")
        self.eps = eps[start:end]

    def __len__(self):
        return len(self.eps)

    def _load(self, rel: str, ids: list[int], crops: Optional[list]) -> torch.Tensor:
        imgs = []
        for k, fid in enumerate(ids):
            img = Image.open(self.frames_root / rel / IMAGE_TMPL.format(fid)).convert("RGB")
            img = TF.resize(img, [self.resized, self.resized])
            if crops is not None:
                top, left = crops[k]
                img = TF.crop(img, top, left, self.image_size, self.image_size)
            else:
                img = TF.center_crop(img, [self.image_size, self.image_size])
            t = TF.normalize(TF.to_tensor(img), CLIP_MEAN, CLIP_STD)
            imgs.append(t)
        return torch.stack(imgs, 0)

    def frame_plan(self, ep: dict) -> list[list[int]]:
        vids = manifest_video_order(ep)
        n_sup = sum(len(s) for s in ep["support"])
        plan = []
        for slot, v in enumerate(vids):
            nf = self.rows[v][1]
            if self.T == self.m["T"] and self.proto.kind == "base":
                ids = ep["frames"][slot]
            elif slot < n_sup:
                ids = test_frame_ids(nf, self.T)          # support stays clean
            else:
                ids = query_frames(nf, self.T, self.proto)
            plan.append(list(ids))
        return plan

    def __getitem__(self, k: int) -> dict:
        ep = self.eps[k]
        vids = manifest_video_order(ep)
        plan = self.frame_plan(ep)
        crng = episode_rng(self.m["seed"], ep["i"], STREAM_CROPS) if self.train_aug else None
        clips = []
        for slot, v in enumerate(vids):
            crops = crop_offsets(crng, self.T, self.resized, self.image_size) if crng is not None else None
            clips.append(self._load(self.rows[v][0], plan[slot], crops))
        n_sup = sum(len(s) for s in ep["support"])
        x = torch.stack(clips, 0)
        n_way = len(ep["classes"])
        y = [c for c in range(n_way) for _ in ep["query"][c]] + [-1] * len(ep.get("unknown", []))
        return {
            "support": x[:n_sup], "query": x[n_sup:], "y": torch.tensor(y, dtype=torch.long),
            "classes": list(ep["classes"]), "class_keys": [class_key(self.dataset, c) for c in ep["classes"]],
            "episode": int(ep["i"]), "frames": plan, "unknown_classes": ep.get("unknown_classes", []),
        }


def make_loader(ds: EpisodeDataset, num_workers: int = 8, prefetch_factor: int = 2, pin_memory: bool = True):
    kw = dict(batch_size=None, shuffle=False, num_workers=num_workers, pin_memory=pin_memory)
    if num_workers > 0:
        kw["prefetch_factor"] = prefetch_factor
    return torch.utils.data.DataLoader(ds, **kw)
