"""Parameter locking after short tuning runs (plan §6.3).

Rule (pre-registered): highest fused validation accuracy at 4k episodes; exact ties -> smaller
lambda, then smaller tau (B3: smaller gamma). Written only when every candidate is DONE or FAILED;
the file lists all candidates including failed ones.
"""
from __future__ import annotations

from typing import Optional

from . import paths
from .config import B3_GRID, C_GRID
from .fileio import read_json, write_yaml
from .runio import read_status


def _val_at(run_id: str, episode: int) -> Optional[float]:
    p = paths.run_dir(run_id) / "val_history.json"
    if not p.exists():
        return None
    for r in read_json(p):
        if r["episode"] == episode:
            return r["acc_fused"]
    return None


def select(ds: str, group: str, write: bool = True) -> Optional[dict]:
    if group == "C":
        cands = [{"run_id": f"tune-C_{ds}_l{l:g}_t{t:g}", "lambda": l, "tau": t} for l, t in C_GRID]
        key = lambda c: (-c["val_acc_4k"], c["lambda"], c["tau"])  # noqa: E731
    elif group == "B3":
        cands = [{"run_id": f"tune-B3_{ds}_g{g:g}", "gamma": g} for g in B3_GRID]
        key = lambda c: (-c["val_acc_4k"], c["gamma"])  # noqa: E731
    else:
        raise ValueError(group)
    for c in cands:
        c["status"] = read_status(paths.run_dir(c["run_id"])) or "QUEUED"
        c["val_acc_4k"] = _val_at(c["run_id"], 4000) if c["status"] == "DONE" else None
    if any(c["status"] not in ("DONE", "FAILED") for c in cands):
        return None
    ok = [c for c in cands if c["val_acc_4k"] is not None]
    if not ok:
        raise RuntimeError(f"all {group} candidates for {ds} failed")
    best = sorted(ok, key=key)[0]
    sel = {k: best[k] for k in ("lambda", "tau", "gamma") if k in best}
    out = {"dataset": ds, "group": group, "selected": sel, "selected_run": best["run_id"],
           "rule": "max fused val acc at 4k; ties -> smaller lambda, then smaller tau (B3: smaller gamma)",
           "candidates": cands}
    if write:
        write_yaml(paths.params_dir() / f"{ds}_{group}.yaml", out)
    return out
