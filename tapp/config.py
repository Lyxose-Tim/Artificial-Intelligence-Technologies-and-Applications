"""Run configuration (plan §9.2) and its resolution by the worker (§9.4).

Every field is written explicitly in ``configs/runs/<run_id>.yaml``. Placeholders resolved when a
worker claims a job (written to ``runs/<run_id>/config.resolved.yaml``):
  train_episodes: from_budget_lock            -> params/budget_lock.yaml (SSv2)
  ot.lambda / ot.tau: from_params             -> params/{ds}_C.yaml (selected)
  ot.grad_iters: from_ot_grad                 -> params/ot_grad.yaml (k_grad)
  sdtw.gamma: from_params                     -> params/ssv2_B3.yaml (selected)
"""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Optional

from . import paths
from .classnames import canonical_dataset
from .fileio import read_yaml, sha256_file
from .scoring.ot import OTConfig
from .scoring.semantic import MethodSpec

DATASET_DEFAULTS = {
    "ssv2": {"adapter_depth": 6, "text_depth": 2},
    "hmdb51": {"adapter_depth": 2, "text_depth": 8},
}

# method -> fields that differ (§3.2)
METHODS: dict[str, dict] = {
    "B0":  {"alignment": "fixed", "score_mode": "frame_cos", "score_layout": "fixed", "corpus": "T0"},
    "B0-P": {"alignment": "fixed", "score_mode": "pooled_cos", "score_layout": "fixed", "corpus": "T0"},
    "B0-T": {"alignment": "fixed", "score_mode": "frame_cos", "score_layout": "legacy_transposed", "corpus": "T0"},
    "B1":  {"alignment": "lga", "score_mode": "frame_cos", "score_layout": "fixed", "corpus": "T0"},
    "B2":  {"alignment": "ot", "score_mode": "frame_cos", "score_layout": "fixed", "corpus": "T0"},
    "A-O": {"alignment": "ot", "score_mode": "frame_cos", "score_layout": "fixed", "corpus": "T0"},
    "A-M": {"alignment": "ot", "score_mode": "frame_cos", "score_layout": "fixed", "corpus": "T0"},
    "B3":  {"alignment": "sdtw", "score_mode": "frame_cos", "score_layout": "fixed", "corpus": "T0"},
    "V0":  {"alignment": "fixed", "score_mode": "frame_cos", "score_layout": "fixed", "corpus": "Tv"},
    "V1":  {"alignment": "ot", "score_mode": "frame_cos", "score_layout": "fixed", "corpus": "Tv"},
    "G0":  {"alignment": "bag", "score_mode": "frame_cos", "score_layout": "fixed", "corpus": "T0"},
}

OT_DEFAULTS = {"eps": 0.05, "lambda": "from_params", "tau": "from_params", "strict_col": False,
               "tol_p": 1e-9, "tol_row": 1e-9, "tol_col": 1e-6, "max_iter": 1000, "grad_iters": "from_ot_grad"}

C_GRID = [(0.05, 0.1), (0.05, 1.0), (0.2, 0.1), (0.2, 1.0)]  # (lambda, tau), §6.3
B3_GRID = [0.05, 0.2]

# manifests a run kind may open (§6.1); matched on the manifest "name" field
ALLOWED_MANIFESTS = {
    "tune": ("train_s", "val"),
    "train": ("train_s", "val"),
    "eval": ("val", "test", "r6", "r7a_val", "r7a_test", "r7b_"),
}


class ManifestAccessError(PermissionError):
    pass


def check_manifest_access(run_kind: str, manifest_name: str) -> None:
    """Code-level isolation: e.g. a ``tune`` run opening ``test`` or any R6/R7 manifest raises."""
    for a in ALLOWED_MANIFESTS[run_kind]:
        if manifest_name == a or (a.endswith("_") or a == "train_s") and manifest_name.startswith(a):
            return
    raise ManifestAccessError(f"run_kind={run_kind} may not load manifest {manifest_name!r}")


def episodes_path(ds: str, name: str) -> str:
    return f"episodes/{canonical_dataset(ds)}/{name}.json"


def base_config(run_id: str, run_kind: str, dataset: str, method: str, seed: int = 916) -> dict:
    ds = canonical_dataset(dataset)
    m = METHODS[method]
    cfg: dict[str, Any] = {
        "run_id": run_id,
        "run_kind": run_kind,
        "dataset": ds,
        "method": method,
        "alignment": m["alignment"],
        "score_mode": m["score_mode"],
        "score_layout": m["score_layout"],
        "corpus": m["corpus"],
        "T": 8,
        "n_way": 5,
        "n_shot": 1,
        "n_query": 1,
        "train_episodes": 10000,
        "train_episodes_max": None,
        "checkpoint_gate": None,
        "val_every": 2000,
        "log_every": 50,
        "resume_every": 500,
        "episodes": {"train": episodes_path(ds, f"train_s{seed}"), "val": episodes_path(ds, "val"), "test": None},
        "init": f"inits/{ds}_s{seed}.pt",
        "seed": seed,
        "lr": 0.001,
        "optimizer": "SGD",
        "ot": None,
        "sdtw": None,
        "lga": None,
        "num_workers": 8,
        "prefetch_factor": 2,
        "clip_path": None,
        "adapter_depth": DATASET_DEFAULTS[ds]["adapter_depth"],
        "text_depth": DATASET_DEFAULTS[ds]["text_depth"],
        "save": {"trainable_only": True},
        "requires": [],
        "priority": 4,
        "gpu_mem_gb": 24,
    }
    if m["alignment"] == "ot":
        ot = dict(OT_DEFAULTS)
        if method == "A-O":
            ot["lambda"] = 0.0
        if method == "A-M":
            ot["strict_col"] = True
        cfg["ot"] = ot
    if m["alignment"] == "sdtw":
        cfg["sdtw"] = {"gamma": "from_params"}
    if m["alignment"] == "lga":
        cfg["lga"] = {"overlap": 1}
    return cfg


# ------------------------------------------------------------------ resolution
class Unresolved(RuntimeError):
    pass


def _params_file(name: str) -> Path:
    return paths.params_dir() / name


def resolve_config(cfg: dict) -> dict:
    """Fill every placeholder from params/; raises ``Unresolved`` if a source is missing."""
    r = copy.deepcopy(cfg)
    ds = r["dataset"]
    if r.get("train_episodes") == "from_budget_lock":
        p = _params_file("budget_lock.yaml")
        if not p.exists():
            raise Unresolved("params/budget_lock.yaml missing")
        lock = read_yaml(p)
        r["train_episodes"] = int(lock["ssv2_train_episodes"])
        r["budget_lock_sha256"] = sha256_file(p)
    ot = r.get("ot")
    if ot:
        if ot.get("lambda") == "from_params" or ot.get("tau") == "from_params":
            p = _params_file(f"{ds}_C.yaml")
            if not p.exists():
                raise Unresolved(f"params/{ds}_C.yaml missing")
            sel = read_yaml(p)["selected"]
            if ot.get("lambda") == "from_params":
                ot["lambda"] = float(sel["lambda"])
            if ot.get("tau") == "from_params":
                ot["tau"] = float(sel["tau"])
        if ot.get("grad_iters") == "from_ot_grad":
            p = _params_file("ot_grad.yaml")
            if not p.exists():
                raise Unresolved("params/ot_grad.yaml missing")
            k = read_yaml(p)["k_grad"]
            ot["grad_iters"] = k if k == "full" else int(k)
    sd = r.get("sdtw")
    if sd and sd.get("gamma") == "from_params":
        p = _params_file(f"{ds}_B3.yaml")
        if not p.exists():
            raise Unresolved(f"params/{ds}_B3.yaml missing")
        sd["gamma"] = float(read_yaml(p)["selected"]["gamma"])
    _assert_resolved(r)
    return r


def _assert_resolved(obj, path="cfg"):
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == "requires":
                continue
            _assert_resolved(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _assert_resolved(v, f"{path}[{i}]")
    elif isinstance(obj, str) and obj.startswith("from_"):
        raise Unresolved(f"{path} = {obj}")


def method_spec(cfg: dict, want_alignment: bool = False, score_mode: Optional[str] = None,
                score_layout: Optional[str] = None, ot_override: Optional[dict] = None) -> MethodSpec:
    ot = None
    if cfg.get("alignment") == "ot":
        d = dict(cfg["ot"])
        if ot_override:
            d.update(ot_override)
        ot = OTConfig.from_dict(d)
    gamma = cfg["sdtw"]["gamma"] if cfg.get("alignment") == "sdtw" else None
    return MethodSpec(alignment=cfg["alignment"], score_mode=score_mode or cfg["score_mode"],
                      score_layout=score_layout or cfg["score_layout"], ot=ot, sdtw_gamma=gamma,
                      want_alignment=want_alignment)


def load_config(path) -> dict:
    return read_yaml(path)
