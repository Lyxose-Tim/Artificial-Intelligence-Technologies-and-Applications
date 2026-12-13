"""Training / validation loop with complete resume state (plan §6.4, §9.6, §9.5).

* SGD without momentum, constant learning rate (official X6) -> continuing from ``resume_state.pt``
  is equivalent to one continuous run.
* Validation every ``val_every`` episodes on the fixed 500-episode ``val`` manifest; best model by the
  fused accuracy, ties -> the later checkpoint (D7).
* ``train_log.jsonl`` every ``log_every`` episodes: loss, three accuracies, OT/DTW diagnostics, time.
* Failure kinds raised to ``train.py``: NumericError (NaN/Inf loss or non-finite OT/DTW output).
"""
from __future__ import annotations

import math
import random
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn

from . import paths
from .config import check_manifest_access, method_spec
from .corpus import Corpus, load_corpus
from .data.episodes import load_manifest
from .data.loader import EpisodeDataset, make_loader
from .fileio import append_jsonl, read_json, write_json
from .models import TaskAdapterModel
from .runio import add_flag


class NumericError(RuntimeError):
    pass


def setup_determinism(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_init_file(model: TaskAdapterModel, init_path: Path) -> dict:
    payload = torch.load(init_path, map_location="cpu")
    model.load_trainable(payload["trainable"], strict=True)
    return payload.get("meta", {})


def build_model(cfg: dict, device: torch.device, load_init: bool = True) -> TaskAdapterModel:
    model = TaskAdapterModel.build(paths.clip_path(cfg.get("clip_path")), cfg["adapter_depth"], cfg["text_depth"])
    if load_init:
        load_init_file(model, paths.resolve(cfg["init"]))
    return model.to(device)


def open_manifest(cfg: dict, which: str) -> dict:
    m = load_manifest(paths.resolve(cfg["episodes"][which]))
    check_manifest_access(cfg["run_kind"], m["name"])
    return m


def episode_forward(model: TaskAdapterModel, batch: dict, corpus: Corpus, spec, device, text_cache=None,
                    n_shot: int = 1, return_cos: bool = False) -> dict:
    support = batch["support"].to(device, non_blocking=True)
    query = batch["query"].to(device, non_blocking=True)
    return model(support, query, batch["class_keys"], corpus, spec, n_shot=n_shot, text_cache=text_cache,
                 return_cos=return_cos)


def branch_correct(out: dict, y: torch.Tensor) -> dict:
    """Top-1 correctness of the three branches for known queries (y >= 0)."""
    known = y >= 0
    res = {}
    for k, key in (("vis", "vis"), ("sem", "sem"), ("fused", "logits")):
        pred = out[key].detach().argmax(1).cpu()
        res[k] = (pred[known] == y[known]).float()
    return res


def ot_diag(aux: dict) -> dict:
    d = {}
    if "ot" in aux:
        infos = aux["ot"]
        d["ot_iters_max"] = max(i["iters"] for i in infos)
        d["ot_iters_mean"] = float(np.mean([i["iters"] for i in infos]))
        d["ot_hit_max"] = any(i["hit_max"] for i in infos)
        d["ot_row_res"] = max(i["row_res"] for i in infos)
        d["ot_col_res"] = max(i["col_res"] for i in infos)
        d["ot_max_dP"] = max(i["max_dP"] for i in infos)
    if "col_mass_max" in aux:
        cm = aux["col_mass_max"]
        d["col_mass_max"] = float(cm.max())
        d["col_mass_gt095"] = bool((cm > 0.95).any())
    return d


@torch.no_grad()
def validate(model, loader, corpus, spec, device, n_shot=1) -> dict:
    model.eval()
    acc = {"vis": [], "sem": [], "fused": []}
    collapse = []
    cache: dict = {}
    for batch in loader:
        out = episode_forward(model, batch, corpus, spec, device, text_cache=cache, n_shot=n_shot)
        for k, v in branch_correct(out, batch["y"]).items():
            acc[k].append(float(v.mean()))
        collapse.append(bool(ot_diag(out["aux"]).get("col_mass_gt095", False)))
    model.train()
    return {"acc_vis": 100 * float(np.mean(acc["vis"])), "acc_sem": 100 * float(np.mean(acc["sem"])),
            "acc_fused": 100 * float(np.mean(acc["fused"])), "n_episodes": len(acc["fused"]),
            "col_mass_gt095_frac": float(np.mean(collapse)) if collapse else 0.0}


def _rng_state() -> dict:
    st = {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        st["cuda"] = torch.cuda.get_rng_state_all()
    return st


def _set_rng_state(st: dict) -> None:
    random.setstate(st["python"])
    np.random.set_state(st["numpy"])
    torch.set_rng_state(st["torch"])
    if "cuda" in st and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(st["cuda"])


class Trainer:
    """Runs ``tune`` / ``train`` jobs. ``model``/``train_ds``/``val_ds``/``corpus`` may be injected (tests)."""

    def __init__(self, cfg: dict, run_dir: Path, device: torch.device, model: Optional[TaskAdapterModel] = None,
                 train_ds=None, val_ds=None, corpus: Optional[Corpus] = None):
        self.cfg = cfg
        self.run_dir = Path(run_dir)
        self.device = device
        self.spec = method_spec(cfg)
        self.n_shot = cfg["n_shot"]
        self.target = int(cfg["train_episodes"])
        self.corpus = corpus or load_corpus(cfg["dataset"], cfg["corpus"])
        self.model = model if model is not None else build_model(cfg, device)
        if train_ds is None:
            m = open_manifest(cfg, "train")
            train_ds = EpisodeDataset(m, paths.frames_root(cfg["dataset"]), paths.resolve(m["annotation"]),
                                      train_aug=True, count=self.target)
        if val_ds is None:
            m = open_manifest(cfg, "val")
            val_ds = EpisodeDataset(m, paths.frames_root(cfg["dataset"]), paths.resolve(m["annotation"]),
                                    train_aug=False, count=cfg.get("val_episodes", 500))
        self.train_ds, self.val_ds = train_ds, val_ds
        params = [p for p in self.model.parameters() if p.requires_grad]
        self.opt = torch.optim.SGD(params, lr=cfg["lr"])  # no momentum, constant lr (X6)
        self.loss_fn = nn.CrossEntropyLoss()
        self.state = {"episodes_done": 0, "val_history": [], "best": None, "train_seconds": 0.0,
                      "n_batches": 0, "n_hit_max": 0}

    # ------------------------------------------------------------- persistence
    def save_trainable(self, name: str) -> None:
        torch.save(self.model.trainable_state_dict(), self.run_dir / name)

    def save_resume(self) -> None:
        st = {"trainable": self.model.trainable_state_dict(), "optimizer": self.opt.state_dict(),
              "rng": _rng_state(), **self.state}
        tmp = self.run_dir / "resume_state.pt.tmp"
        torch.save(st, tmp)
        tmp.replace(self.run_dir / "resume_state.pt")

    def try_resume(self) -> bool:
        p = self.run_dir / "resume_state.pt"
        if not p.exists():
            return False
        st = torch.load(p, map_location="cpu")
        self.model.load_trainable(st["trainable"])
        self.opt.load_state_dict(st["optimizer"])
        _set_rng_state(st["rng"])
        for k in self.state:
            if k in st:
                self.state[k] = st[k]
        return True

    def _write_timing(self, eta=None):
        peak = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0
        p = self.run_dir / "timing.json"
        old = read_json(p) if p.exists() else {}
        hist = self.state["val_history"]
        old.update({"train_seconds": self.state["train_seconds"], "episodes_done": self.state["episodes_done"],
                    # last episode whose validation is finished and included in train_seconds
                    "val_episode": hist[-1]["episode"] if hist else 0,
                    "peak_memory_gb": max(peak, old.get("peak_memory_gb", 0.0)), "eta_seconds": eta})
        write_json(p, old)

    # ------------------------------------------------------------- main loop
    def train(self) -> dict:
        self.run_dir.mkdir(parents=True, exist_ok=True)
        resumed = self.try_resume()
        start = self.state["episodes_done"]
        if start >= self.target:
            return {"state": "complete", "episodes_done": start, "resumed": resumed}
        cfg = self.cfg
        # data for episodes [start, target): a fresh dataset view keeps (seed, episode_idx) determinism
        ds = self.train_ds
        if start > 0:
            ds = _Offset(ds, start)
        loader = make_loader(ds, cfg["num_workers"], cfg["prefetch_factor"], pin_memory=self.device.type == "cuda")
        val_loader = make_loader(self.val_ds, cfg["num_workers"], cfg["prefetch_factor"],
                                 pin_memory=self.device.type == "cuda")
        self.model.train()
        win = _Window()
        t_last = time.time()
        spe = 0.0
        log_every, val_every = cfg.get("log_every", 50), cfg["val_every"]
        resume_every = cfg.get("resume_every", 500)
        t_data0 = time.time()
        for batch in loader:
            t_data = time.time() - t_data0
            k = self.state["episodes_done"]
            out = episode_forward(self.model, batch, self.corpus, self.spec, self.device, n_shot=self.n_shot)
            y = batch["y"].to(self.device)
            loss = self.loss_fn(out["logits"], y)
            if not torch.isfinite(loss):
                raise NumericError(f"non-finite loss at episode {k}: {loss.item()}")
            if out["P"] is not None and not torch.isfinite(out["P"]).all():
                raise NumericError(f"non-finite P at episode {k}")
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            self.opt.step()
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            diag = ot_diag(out["aux"])
            self.state["n_batches"] += 1
            self.state["n_hit_max"] += int(diag.get("ot_hit_max", False))
            win.add(loss.item(), branch_correct(out, batch["y"]), diag, t_data)
            self.state["episodes_done"] = k + 1
            now = time.time()
            self.state["train_seconds"] += now - t_last
            t_last = now
            done = self.state["episodes_done"]
            if done % log_every == 0 or done == self.target:
                rec = win.flush()
                rec.update({"episode": done, "time": now, "sec_per_episode": rec["sec_window"] / max(1, rec["n"]),
                            "hit_max_frac_cum": self.state["n_hit_max"] / self.state["n_batches"]})
                append_jsonl(self.run_dir / "train_log.jsonl", rec)
                spe = rec["sec_window"] / max(1, rec["n"])
                self._write_timing(eta=spe * (self.target - done))
            if done % val_every == 0 or done == self.target:
                self._validate_and_save(val_loader, done)
                # timing.json at this episode was written before the validation: record it as finished, so a
                # budget decision reading the file in between knows the validation is still pending
                now = time.time()
                self.state["train_seconds"] += now - t_last
                t_last = now
                self._write_timing(eta=spe * (self.target - done))
            elif done % resume_every == 0:
                self.save_trainable("last_trainable.pt")
                self.save_resume()
            t_data0 = time.time()
            if done >= self.target:
                break
        # the validation / saving after the last episode is not covered by any later episode's delta
        self.state["train_seconds"] += time.time() - t_last
        self._final_flags()
        self.save_trainable("last_trainable.pt")
        self.save_resume()
        self._write_timing(eta=0.0)
        return {"state": "complete", "episodes_done": self.state["episodes_done"], "resumed": resumed}

    def _validate_and_save(self, val_loader, done: int) -> None:
        r = validate(self.model, val_loader, self.corpus, self.spec, self.device, self.n_shot)
        r["episode"] = done
        self.state["val_history"].append(r)
        write_json(self.run_dir / "val_history.json", self.state["val_history"])
        best = self.state["best"]
        if best is None or r["acc_fused"] >= best["acc_fused"]:  # ties -> later checkpoint (D7)
            self.state["best"] = {"episode": done, "acc_fused": r["acc_fused"]}
            self.save_trainable("best_trainable.pt")
        if r["acc_fused"] < 25.0:
            add_flag(self.run_dir, "NEEDS_REVIEW", f"val acc {r['acc_fused']:.2f}% < 25% at {done}")
        if r["col_mass_gt095_frac"] > 0.5:
            add_flag(self.run_dir, "NEEDS_REVIEW",
                     f"column mass > 0.95 in {100 * r['col_mass_gt095_frac']:.1f}% of val episodes at {done}")
        self.save_trainable("last_trainable.pt")
        self.save_resume()

    def _final_flags(self) -> None:
        n = self.state["n_batches"]
        if n and self.state["n_hit_max"] / n > 0.01:
            add_flag(self.run_dir, "HIT_MAX_ITER",
                     f"{self.state['n_hit_max']}/{n} batches reached the OT iteration cap")


class _Offset(torch.utils.data.Dataset):
    def __init__(self, ds, start):
        self.ds, self.start = ds, start

    def __len__(self):
        return len(self.ds) - self.start

    def __getitem__(self, k):
        return self.ds[k + self.start]


class _Window:
    def __init__(self):
        self.reset()

    def reset(self):
        self.loss, self.acc, self.diags, self.t_data = [], {"vis": [], "sem": [], "fused": []}, [], 0.0
        self.t0 = time.time()

    def add(self, loss, acc, diag, t_data):
        self.loss.append(loss)
        for k, v in acc.items():
            self.acc[k].append(float(v.mean()))
        self.diags.append(diag)
        self.t_data += t_data

    def flush(self) -> dict:
        rec = {"n": len(self.loss), "loss": float(np.mean(self.loss)),
               "acc_vis": 100 * float(np.mean(self.acc["vis"])), "acc_sem": 100 * float(np.mean(self.acc["sem"])),
               "acc_fused": 100 * float(np.mean(self.acc["fused"])), "sec_window": time.time() - self.t0,
               "sec_data": self.t_data}
        if self.diags and "ot_iters_max" in self.diags[0]:
            rec["ot_iters_mean"] = float(np.mean([d["ot_iters_mean"] for d in self.diags]))
            rec["ot_iters_max"] = int(max(d["ot_iters_max"] for d in self.diags))
            rec["ot_hit_max_batches"] = int(sum(d["ot_hit_max"] for d in self.diags))
            rec["ot_row_res_max"] = float(max(d["ot_row_res"] for d in self.diags))
            rec["ot_col_res_max"] = float(max(d["ot_col_res"] for d in self.diags))
        if self.diags and "col_mass_max" in self.diags[0]:
            rec["col_mass_max_mean"] = float(np.mean([d["col_mass_max"] for d in self.diags]))
            rec["col_mass_gt095_frac"] = float(np.mean([d["col_mass_gt095"] for d in self.diags]))
        self.reset()
        return rec
