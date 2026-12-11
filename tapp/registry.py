"""Experiment matrix, dependencies and priorities (plan §3.2-3.3, §9.4, §11).

``build_jobs(tiers)`` returns full run configurations (each with ``requires``, ``priority``, ``tier``
and ``incompressible``). ``queue/submit.py`` writes them to ``configs/runs/<run_id>.yaml`` and
registers them in ``queue/queue.jsonl``.

Tiers: ``standard`` (seed 916 required runs, seed 2026 pairs, tuning, evals),
``priority_ext`` (SSv2 seed 3407 B0/V1, G0), ``other_ext`` (remaining extensions of §3.3).
"""
from __future__ import annotations

import copy

from .config import B3_GRID, C_GRID, base_config, episodes_path

DATASETS = ("ssv2", "hmdb51")

REQ_SEED916 = {
    "ssv2": ["B0", "B0-P", "B0-T", "B1", "B2", "A-O", "A-M", "B3", "V0", "V1"],
    "hmdb51": ["B0", "B1", "B2", "V0", "V1"],
}
SEED2026 = {"ssv2": ["B0", "B2", "V1"], "hmdb51": ["B0", "V1"]}
PRIORITY_EXT = [("ssv2", "B0", 3407), ("ssv2", "V1", 3407), ("ssv2", "G0", 916)]
OTHER_EXT = [("ssv2", "B0-P", 2026)] + [("hmdb51", m, 916) for m in ("B0-P", "B0-T", "A-O", "A-M", "B3")]

R6_MODELS = [("ssv2", "B0"), ("ssv2", "V1"), ("ssv2", "B2"), ("hmdb51", "B0"), ("hmdb51", "V1")]
R6_OPTIONAL = [("ssv2", "B1"), ("ssv2", "B3"), ("ssv2", "A-O")]
R7A_MODELS = [("ssv2", "B0"), ("ssv2", "V1"), ("hmdb51", "B0"), ("hmdb51", "V1")]
R7B_SOURCES = [("ssv2", "B0"), ("ssv2", "V1"), ("ssv2", "B2"), ("hmdb51", "B0"), ("hmdb51", "V1")]

GATED_RUN = "B0_ssv2_s916"


def run_id(method: str, ds: str, seed: int) -> str:
    return f"{method}_{ds}_s{seed}"


def _base_requires(ds: str, seed: int) -> list[str]:
    return [f"inits/{ds}_s{seed}.pt", episodes_path(ds, f"train_s{seed}"), episodes_path(ds, "val")]


def formal_requires(method: str, ds: str, seed: int) -> list[str]:
    req = _base_requires(ds, seed)
    ssv2 = ds == "ssv2"
    if ssv2 and not (method == "B0" and seed == 916):
        req.append("params/budget_lock.yaml")
    if method in ("B2", "A-O", "A-M", "V1"):
        req += [f"params/{ds}_C.yaml", "params/ot_grad.yaml"]
    if method == "B3":
        req.append(f"params/{ds}_B3.yaml")
    if method in ("V0", "V1"):
        req.append("corpus_v/QC_PASS")
    return req


def formal_priority(method: str, ds: str, seed: int, first_batch: str) -> int:
    if seed == 916 and method == "B0":
        if ds == "ssv2" or first_batch == "A":
            return 0
        return 4
    if seed == 2026:
        return 5
    if ds == "ssv2" and method == "B0-P":
        return 2
    return 4


def formal_config(method: str, ds: str, seed: int, tier: str, first_batch: str = "A") -> dict:
    rid = run_id(method, ds, seed)
    cfg = base_config(rid, "train", ds, method, seed)
    if ds == "ssv2":
        if rid == GATED_RUN:
            cfg["train_episodes"] = "gated"
            cfg["train_episodes_max"] = 20000
            cfg["checkpoint_gate"] = 10000
        else:
            cfg["train_episodes"] = "from_budget_lock"
            cfg["train_episodes_max"] = 20000
    cfg["requires"] = formal_requires(method, ds, seed)
    cfg["priority"] = 8 if tier != "standard" else formal_priority(method, ds, seed, first_batch)
    if tier == "priority_ext":
        cfg["priority"] = 8
    cfg["tier"] = tier
    cfg["incompressible"] = _incompressible_train(method, ds, seed)
    return cfg


def _incompressible_train(method: str, ds: str, seed: int) -> bool:
    if seed == 916 and method in ("B0", "B1", "B2", "V0", "V1"):
        return True
    if ds == "ssv2" and seed == 916 and method in ("A-O", "A-M", "B3", "B0-T"):
        return True
    if ds == "ssv2" and seed == 2026 and method in ("B0", "B2", "V1"):
        return True
    return False


def tune_configs(ds: str) -> list[dict]:
    out = []
    for lam, tau in C_GRID:
        rid = f"tune-C_{ds}_l{lam:g}_t{tau:g}"
        cfg = base_config(rid, "tune", ds, "B2", 916)
        cfg["ot"]["lambda"], cfg["ot"]["tau"] = lam, tau
        cfg.update(train_episodes=4000, val_every=2000, priority=1 if ds == "ssv2" else 3, tier="standard",
                   incompressible=True, tune_group=f"{ds}_C",
                   requires=_base_requires(ds, 916) + ["params/ot_grad.yaml"])
        out.append(cfg)
    if ds == "ssv2":
        for g in B3_GRID:
            rid = f"tune-B3_{ds}_g{g:g}"
            cfg = base_config(rid, "tune", ds, "B3", 916)
            cfg["sdtw"]["gamma"] = g
            cfg.update(train_episodes=4000, val_every=2000, priority=1, tier="standard", incompressible=True,
                       tune_group=f"{ds}_B3", requires=_base_requires(ds, 916))
            out.append(cfg)
    return out


def eval_config(protocol: str, source: str, ds: str, priority: int, tier: str, incompressible: bool,
                extra_requires=(), **kw) -> dict:
    rid = f"eval-{protocol}_{source}"
    cfg = {
        "run_id": rid, "run_kind": "eval", "protocol": protocol, "source_run": source, "dataset": ds,
        "checkpoint": "best", "seed": 916, "num_workers": 8, "prefetch_factor": 2,
        "episodes": {}, "requires": [f"run:{source}:DONE", *extra_requires], "priority": priority,
        "gpu_mem_gb": 16, "tier": tier, "incompressible": incompressible,
    }
    cfg.update(kw)
    return cfg


def _formal_set(tiers) -> list[tuple[str, str, int, str]]:
    s = []
    if "standard" in tiers:
        s += [(ds, m, 916, "standard") for ds in DATASETS for m in REQ_SEED916[ds]]
        s += [(ds, m, 2026, "standard") for ds in DATASETS for m in SEED2026[ds]]
    if "priority_ext" in tiers:
        s += [(ds, m, sd, "priority_ext") for ds, m, sd in PRIORITY_EXT]
    if "other_ext" in tiers:
        s += [(ds, m, sd, "other_ext") for ds, m, sd in OTHER_EXT]
    return s


def build_jobs(tiers=("standard",), first_batch: str = "A") -> list[dict]:
    jobs: list[dict] = []
    formal = _formal_set(tiers)
    for ds, m, sd, tier in formal:
        jobs.append(formal_config(m, ds, sd, tier, first_batch))
    if "standard" in tiers:
        for ds in DATASETS:
            jobs += tune_configs(ds)
        if first_batch == "B":  # SSv2 C tuning in the first batch instead of HMDB B0
            for j in jobs:
                if j["run_id"].startswith("tune-C_ssv2"):
                    j["priority"] = 0
    # closed-set tests for every formal run
    for ds, m, sd, tier in formal:
        src = run_id(m, ds, sd)
        jobs.append(eval_config("closed", src, ds, 6 if tier == "standard" else 8, tier,
                                tier == "standard", episodes={"test": episodes_path(ds, "test")},
                                extra_requires=[episodes_path(ds, "test")]))
    if "standard" in tiers:
        jobs.append(eval_config("diag4", "B0_ssv2_s916", "ssv2", 6, "standard", True,
                                extra_requires=["run:B0-T_ssv2_s916:DONE"],
                                source_runs=["B0_ssv2_s916", "B0-T_ssv2_s916"],
                                episodes={"val": episodes_path("ssv2", "val")}))
        for ds, m in R6_MODELS:
            src = run_id(m, ds, 916)
            alt = "corpus_alt/" + ("Tv" if m.startswith("V") else "T0") + f"_{ds}.yml"
            jobs.append(eval_config("r6", src, ds, 7, "standard", True, extra_requires=[alt, episodes_path(ds, "r6")],
                                    episodes={"r6": episodes_path(ds, "r6")}))
        for ds, m in R7A_MODELS:
            src = run_id(m, ds, 916)
            alt = "corpus_alt/" + ("Tv" if m.startswith("V") else "T0") + f"_{ds}.yml"
            jobs.append(eval_config("r7a", src, ds, 7, "standard", True,
                                    extra_requires=[alt, episodes_path(ds, "r7a_val"), episodes_path(ds, "r7a_test")],
                                    episodes={"r7a_val": episodes_path(ds, "r7a_val"),
                                              "r7a_test": episodes_path(ds, "r7a_test")}))
        for ds, m in R7B_SOURCES:
            src = run_id(m, ds, 916)
            tgt = "hmdb51" if ds == "ssv2" else "ssv2"
            name = f"r7b_{ds}_to_{tgt}"
            eps = {"r7b": episodes_path(tgt, name), "r7b_nooverlap": episodes_path(tgt, name + "_nooverlap")}
            jobs.append(eval_config("r7b", src, ds, 7, "standard", True,
                                    extra_requires=["params/overlap.yaml", *eps.values()],
                                    target_dataset=tgt, episodes=eps))
    if "other_ext" in tiers:
        for ds, m in R6_OPTIONAL:
            src = run_id(m, ds, 916)
            jobs.append(eval_config("r6", src, ds, 8, "other_ext", False,
                                    extra_requires=[f"corpus_alt/T0_{ds}.yml", episodes_path(ds, "r6")],
                                    episodes={"r6": episodes_path(ds, "r6")}))
    ids = [j["run_id"] for j in jobs]
    assert len(ids) == len(set(ids)), "duplicate run ids"
    return [copy.deepcopy(j) for j in jobs]
