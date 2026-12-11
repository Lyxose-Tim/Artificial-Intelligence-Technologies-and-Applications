"""File-locked job queue (plan §9.4).

``$PROJ/queue/queue.jsonl``: append-only; each line ``{id, run_kind, config, priority, requires,
gpu_mem_gb, ...}``. The latest line for an id wins (continuations re-register the same id with
priority 0). Job state lives in ``runs/<id>/STATUS``; a job without STATUS is QUEUED.
Requirements: a path relative to $PROJ that must exist, or ``run:<run_id>:DONE`` / ``<run_id>:DONE``.
``AWAIT_BUDGET`` never satisfies ``:DONE``.
"""
from __future__ import annotations

import os
import socket
import time
from pathlib import Path
from typing import Optional

from filelock import FileLock

from . import paths
from .fileio import append_jsonl, read_json, read_jsonl, write_json
from .runio import read_status, write_status


def queue_file() -> Path:
    return paths.proj("queue", "queue.jsonl")


def lock() -> FileLock:
    p = paths.proj("queue", "queue.lock")
    p.parent.mkdir(parents=True, exist_ok=True)
    return FileLock(str(p), timeout=600)


def load_jobs() -> dict[str, dict]:
    jobs: dict[str, dict] = {}
    for n, rec in enumerate(read_jsonl(queue_file())):
        if rec.get("cancel"):
            jobs.pop(rec["id"], None)
            continue
        rec["_order"] = jobs.get(rec["id"], {}).get("_order", n)
        jobs[rec["id"]] = rec
    return jobs


def job_status(job_id: str) -> str:
    return read_status(paths.run_dir(job_id)) or "QUEUED"


def parse_requirement(req: str) -> tuple[str, str]:
    if req.endswith(":DONE"):
        rid = req[: -len(":DONE")]
        if rid.startswith("run:"):
            rid = rid[4:]
        return "run", rid
    return "file", req


def requirement_met(req: str) -> bool:
    kind, val = parse_requirement(req)
    if kind == "run":
        return job_status(val) == "DONE"
    return paths.resolve(val).exists()


def unmet(job: dict) -> list[str]:
    return [r for r in job.get("requires", []) if not requirement_met(r)]


def submit(entries: list[dict]) -> None:
    with lock():
        for e in entries:
            append_jsonl(queue_file(), {k: v for k, v in e.items() if not k.startswith("_")})


def claim(gpu: int, worker_id: str) -> Optional[dict]:
    """Atomically pick the runnable QUEUED job with the smallest (priority, order); mark RUNNING."""
    with lock():
        jobs = load_jobs()
        cands = [j for j in jobs.values() if job_status(j["id"]) == "QUEUED"]
        cands.sort(key=lambda j: (j.get("priority", 9), j["_order"]))
        for j in cands:
            if unmet(j):
                continue
            rd = paths.run_dir(j["id"])
            rd.mkdir(parents=True, exist_ok=True)
            info = _worker_info(rd)
            info.update({"gpu": gpu, "worker": worker_id, "host": socket.gethostname(),
                         "claimed": time.time(), "pid": None})
            write_json(rd / "worker.json", info)
            write_status(rd, "RUNNING")
            return j
    return None


def _worker_info(rd: Path) -> dict:
    p = rd / "worker.json"
    return read_json(p) if p.exists() else {"attempts": 0, "auto_resumes": 0}


def requeue(job: dict, priority: Optional[int] = None, **extra) -> None:
    """Re-register the same id (e.g. continuation after the budget lock) and set STATUS=QUEUED."""
    with lock():
        e = {k: v for k, v in job.items() if not k.startswith("_")}
        if priority is not None:
            e["priority"] = priority
        e.update(extra)
        append_jsonl(queue_file(), e)
        write_status(paths.run_dir(job["id"]), "QUEUED")


def pid_alive(pid: Optional[int]) -> bool:
    if not pid:
        return False
    try:
        import psutil

        return psutil.pid_exists(int(pid))
    except ImportError:  # pragma: no cover
        try:
            os.kill(int(pid), 0)
            return True
        except OSError:
            return False
