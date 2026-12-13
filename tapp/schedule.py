"""List-scheduling simulation on two GPUs (plan §11.2).

Same rule as the worker: whenever a GPU is free it takes the runnable job with the smallest
(priority, submission order). Durations come from ``params/calib.json`` (measured s/episode).
Files produced during the run are modelled as events:
  params/budget_lock.yaml  when the gated SSv2 B0 (seed 916) reaches its 10k checkpoint
  params/{ds}_C.yaml       when all four C tuning runs of the dataset are finished
  params/ssv2_B3.yaml      when both B3 tuning runs are finished
All other file requirements (ot_grad.yaml, QC_PASS, overlap.yaml, manifests, corpus_alt) are
assumed to exist at H0 (they are G1 prerequisites).
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Optional

from .registry import GATED_RUN

VAL_EPISODES = 500
EVAL_COUNTS = {"closed": 10000, "r7a": 2000, "r7b": 2000}
R6_CONDITIONS = 13          # incl. clean; R6.4 measured with T=16
R6_EPISODES = 300
DIAG4_EPISODES = 4 * 2 * 500


def _family(alignment: str) -> str:
    return "C" if alignment in ("ot", "sdtw") else "B0"


def train_rate(calib: dict, ds: str, method: str) -> float:
    t = calib["train"][ds]
    alias = {"B0-P": "B0", "B0-T": "B0", "V0": "B0", "G0": "B0", "B1": "B0", "B2": "C", "A-O": "C",
             "A-M": "A-M", "V1": "V1", "B3": "B3", "B0": "B0"}
    return float(t.get(method, t[alias[method]]))


def eval_rate(calib: dict, ds: str, fam: str, kind: str = "T8") -> float:
    return float(calib["eval"][ds][f"{fam}_{kind}"])


@dataclass
class SimJob:
    id: str
    priority: int
    order: int
    seconds: float
    deps_runs: list = field(default_factory=list)       # run ids that must be DONE
    deps_events: list = field(default_factory=list)     # produced files
    produces: list = field(default_factory=list)        # events emitted at the end
    kind: str = "train"
    incompressible: bool = False
    start: Optional[float] = None
    end: Optional[float] = None
    gpu: Optional[int] = None


EVENT_FILES = {"params/budget_lock.yaml", "params/ssv2_C.yaml", "params/hmdb51_C.yaml", "params/ssv2_B3.yaml"}


def n_validations(start: int, n: int, val_every: int) -> int:
    """Validations while training episodes (start, start + n]: one at every multiple of ``val_every``
    plus one at the target if it is not a multiple (same rule as Trainer.train)."""
    if n <= 0:
        return 0
    end = start + n
    return end // val_every - start // val_every + int(end % val_every != 0)


def job_seconds(cfg: dict, calib: dict, E_ssv2: int) -> float:
    ds = cfg["dataset"]
    if cfg["run_kind"] in ("train", "tune"):
        E = cfg["train_episodes"]
        if E in ("from_budget_lock", "gated"):
            E = E_ssv2
        E = int(E)
        fam = _family(cfg["alignment"])
        n_val = n_validations(int(cfg.get("partial_from") or 0), E, cfg["val_every"]) + int(cfg.get("pending_val", 0))
        return E * train_rate(calib, ds, cfg["method"]) + n_val * VAL_EPISODES * eval_rate(calib, ds, fam)
    proto = cfg["protocol"]
    src_method = cfg["source_run"].split("_")[0]
    from .config import METHODS

    fam = _family(METHODS[src_method]["alignment"])
    if proto == "closed":
        return int(cfg.get("max_episodes") or EVAL_COUNTS["closed"]) * eval_rate(calib, ds, fam)
    if proto == "diag4":
        return DIAG4_EPISODES * eval_rate(calib, ds, "B0")
    if proto == "r6":
        n = int(cfg.get("max_episodes") or R6_EPISODES)
        conds = cfg.get("conditions")
        n_c = (len(conds) + 1) if conds else R6_CONDITIONS          # + clean
        t16 = (not conds) or ("r6.4_T16" in conds)
        return n * ((n_c - int(t16)) * eval_rate(calib, ds, fam) + int(t16) * eval_rate(calib, ds, fam, "T16"))
    if proto == "r7a":
        return EVAL_COUNTS["r7a"] * eval_rate(calib, ds, fam, "r7a")
    if proto == "r7b":
        tgt = cfg["target_dataset"]
        return EVAL_COUNTS["r7b"] * eval_rate(calib, tgt, fam)
    raise ValueError(proto)


def build_sim_jobs(cfgs: list[dict], calib: dict, E_ssv2: int, gate: int = 10000) -> list[SimJob]:
    jobs = []
    for n, c in enumerate(cfgs):
        runs = [r[4:-5] if r.startswith("run:") else r[:-5] for r in c["requires"] if r.endswith(":DONE")]
        events = [r for r in c["requires"] if r in EVENT_FILES]
        sj = SimJob(id=c["run_id"], priority=c["priority"], order=n, seconds=0.0, deps_runs=runs,
                    deps_events=events, kind=c["run_kind"], incompressible=bool(c.get("incompressible")))
        if c["run_id"] == GATED_RUN and c.get("train_episodes") == "gated":
            c1 = dict(c, train_episodes=gate)
            sj.seconds = job_seconds(c1, calib, E_ssv2)
            sj.produces = ["params/budget_lock.yaml"]
            if E_ssv2 > gate:
                sj.id = GATED_RUN + "#gate"
                cont = SimJob(id=GATED_RUN, priority=0, order=n, kind="train", incompressible=True,
                              seconds=job_seconds(dict(c, train_episodes=E_ssv2 - gate, partial_from=gate),
                                                  calib, E_ssv2),
                              deps_runs=[GATED_RUN + "#gate"], deps_events=["params/budget_lock.yaml"])
                jobs += [sj, cont]
                continue
        else:
            sj.seconds = job_seconds(c, calib, E_ssv2)
        jobs.append(sj)
    # events from tuning groups
    groups: dict[str, list[str]] = {}
    for c in cfgs:
        if c.get("tune_group"):
            groups.setdefault(c["tune_group"], []).append(c["run_id"])
    for g, ids in groups.items():
        ds, kind = g.split("_")
        jobs.append(SimJob(id=f"@{g}", priority=-1, order=-1, seconds=0.0, deps_runs=ids, kind="event",
                           produces=[f"params/{ds}_{kind}.yaml"]))
    return jobs


def simulate(jobs: list[SimJob], n_gpus: int = 2, t0: float = 0.0, busy_until: Optional[list] = None) -> list[SimJob]:
    jobs = copy.deepcopy(jobs)
    by_id = {j.id: j for j in jobs}
    free = list(busy_until) if busy_until else [t0] * n_gpus
    done_at: dict[str, float] = {}
    event_at: dict[str, float] = {}

    def ready_time(j: SimJob) -> Optional[float]:
        ts = [t0]
        for r in j.deps_runs:
            if r not in by_id:  # already DONE before the simulation (or not scheduled)
                continue
            if r not in done_at:
                return None
            ts.append(done_at[r])
        for e in j.deps_events:
            if e in event_at:
                ts.append(event_at[e])
            elif any(e in x.produces for x in jobs):
                return None
        return max(ts)

    pending = [j for j in jobs]
    while pending:
        # zero-length event jobs fire immediately
        progressed = True
        while progressed:
            progressed = False
            for j in list(pending):
                if j.kind == "event":
                    rt = ready_time(j)
                    if rt is not None:
                        j.start = j.end = rt
                        done_at[j.id] = rt
                        for p in j.produces:
                            event_at[p] = rt
                        pending.remove(j)
                        progressed = True
        if not pending:
            break
        g = min(range(len(free)), key=lambda i: free[i])
        t = free[g]
        cands = [(j, ready_time(j)) for j in pending]
        runnable = [j for j, rt in cands if rt is not None and rt <= t]
        if not runnable:
            future = [rt for _, rt in cands if rt is not None]
            if not future:
                raise RuntimeError(f"deadlock: {[j.id for j in pending][:5]}")
            free[g] = min(rt for rt in future if rt > t) if any(rt > t for rt in future) else t
            continue
        j = min(runnable, key=lambda x: (x.priority, x.order))
        j.start, j.end, j.gpu = t, t + j.seconds, g
        free[g] = j.end
        done_at[j.id] = j.end
        for p in j.produces:
            event_at[p] = j.end
        pending.remove(j)
    return jobs


def verdict(jobs: list[SimJob], freeze: float, h0: float, spent_gpu_seconds: float = 0.0, n_gpus: int = 2) -> dict:
    real = [j for j in jobs if j.kind != "event"]
    inc_train = [j for j in real if j.incompressible and j.kind in ("train", "tune")]
    inc_eval = [j for j in real if j.incompressible and j.kind == "eval"]
    end_train = max((j.end for j in inc_train), default=h0)
    end_eval = max((j.end for j in inc_eval), default=h0)
    need = spent_gpu_seconds + sum(j.seconds for j in real)
    avail = n_gpus * (freeze - h0)
    c1 = end_train <= freeze
    c2 = end_eval <= freeze + 4 * 3600
    c3 = need <= 0.8 * avail
    late = [j.id for j in real if j.incompressible and j.kind in ("train", "tune") and j.end > freeze]
    # information only (§11.2 condition 1 covers incompressible jobs): every train / tune job
    late_all = [j.id for j in real if j.kind in ("train", "tune") and j.end > freeze]
    end_train_all = max((j.end for j in real if j.kind in ("train", "tune")), default=h0)
    return {"ok": c1 and c2 and c3, "c1_train_before_freeze": c1, "c2_eval_within_4h": c2,
            "c3_gpu_hours": c3, "incompressible_train_end_h": (end_train - h0) / 3600,
            "incompressible_eval_end_h": (end_eval - h0) / 3600, "freeze_h": (freeze - h0) / 3600,
            "gpu_hours_needed": need / 3600, "gpu_hours_available": avail / 3600,
            "late_train_jobs": late, "all_train_end_h": (end_train_all - h0) / 3600,
            "late_train_jobs_all": late_all, "makespan_h": (max((j.end for j in real), default=h0) - h0) / 3600}
