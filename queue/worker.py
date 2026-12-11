"""Queue worker: one per GPU (plan §9.4, §9.5, §9.9).

    tmux new -s w0 'python queue/worker.py --gpu 0'
    tmux new -s w1 'python queue/worker.py --gpu 1'

For each claimed job the worker
  1. exports the dev repo ($PROJ/code, HEAD + uncommitted diff) to runs/<id>/code (first launch only;
     resumes and continuations keep the snapshot), writes code_hash.txt / git_diff.patch;
  2. resolves the configuration (budget lock, locked params, K_grad) -> config.resolved.yaml;
  3. writes env.txt and episodes_sha256.txt;
  4. runs train.py / evaluate.py from runs/<id>/code with CUDA_VISIBLE_DEVICES=<gpu>;
  5. maps the exit to STATUS (§9.5): 0 -> DONE (or AWAIT_BUDGET -> budget decision -> DONE or a
     priority-0 continuation), 3 OOM / 4 numeric / 5 data loading -> FAILED, anything else is an
     interruption -> one automatic resume from resume_state.pt, then FAILED.
After a tuning job the worker tries to lock the parameters (tapp.selection; no-op until all done).
"""
from __future__ import annotations

import argparse
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE_ROOT))

from tapp import jobqueue as Q  # noqa: E402
from tapp import paths  # noqa: E402
from tapp.config import Unresolved, load_config, resolve_config  # noqa: E402
from tapp.fileio import read_json, read_yaml, sha256_file, write_json, write_yaml  # noqa: E402
from tapp.runio import read_failure, read_status, snapshot_code, write_env, write_status  # noqa: E402

FAIL_CODES = {3: "oom", 4: "numeric", 5: "dataloader"}
MAX_AUTO_RESUMES = 1


def log(msg: str) -> None:
    print(time.strftime("[%Y-%m-%d %H:%M:%S] ") + msg, flush=True)


def resolve_for_run(cfg: dict) -> dict:
    """Resolve placeholders; the gated SSv2 B0 run trains to its gate while no budget lock exists."""
    cfg = dict(cfg)
    if cfg.get("train_episodes") == "gated":
        lock = paths.params_dir() / "budget_lock.yaml"
        if lock.exists():
            cfg["train_episodes"] = int(read_yaml(lock)["ssv2_train_episodes"])
            cfg["await_budget"] = False
        else:
            cfg["train_episodes"] = int(cfg["checkpoint_gate"])
            cfg["await_budget"] = True
    return resolve_config(cfg)


def write_episode_hashes(rd: Path, cfg: dict) -> None:
    lines = []
    for k, p in (cfg.get("episodes") or {}).items():
        if p:
            f = paths.resolve(p)
            lines.append(f"{sha256_file(f) if f.exists() else 'MISSING'}  {k}  {p}")
    (rd / "episodes_sha256.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def launch(job: dict, gpu: int) -> int:
    rd = paths.run_dir(job["id"])
    info = read_json(rd / "worker.json")
    if not (rd / "code").exists():
        snap = snapshot_code(paths.proj("code"), rd)
        log(f"{job['id']}: snapshot {snap}")
    cfg = load_config(paths.resolve(job["config"]))
    resolved = resolve_for_run(cfg)
    write_yaml(rd / "config.resolved.yaml", resolved)
    write_env(rd, {"gpu": gpu})
    write_episode_hashes(rd, resolved)
    script = "evaluate.py" if resolved["run_kind"] == "eval" else "train.py"
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONPATH=str(rd / "code"), PYTHONUNBUFFERED="1")
    (rd / "failure.json").unlink(missing_ok=True)
    with open(rd / "stdout.log", "a", encoding="utf-8") as out:
        out.write(f"\n===== launch {time.strftime('%Y-%m-%d %H:%M:%S')} gpu {gpu} =====\n")
        out.flush()
        p = subprocess.Popen([sys.executable, script, "--config", str(rd / "config.resolved.yaml"),
                              "--run-dir", str(rd)], cwd=rd / "code", env=env, stdout=out, stderr=subprocess.STDOUT)
        info.update(pid=p.pid, attempts=info.get("attempts", 0) + 1, started=time.time())
        write_json(rd / "worker.json", info)
        return p.wait()


def budget_decision(rd: Path) -> None:
    """Mechanical rule of §6.2 (tools/budget.py --decide) run from the job's own snapshot."""
    r = subprocess.run([sys.executable, "tools/budget.py", "--decide"], cwd=rd / "code",
                       env=dict(os.environ, PYTHONPATH=str(rd / "code")), capture_output=True, text=True)
    (rd / "budget_decide.log").write_text(r.stdout + r.stderr, encoding="utf-8")
    if r.returncode != 0:
        raise RuntimeError(f"budget decision failed: {r.stderr[-2000:]}")


def finish(job: dict, code: int, gpu: int) -> None:
    rd = paths.run_dir(job["id"])
    info = read_json(rd / "worker.json")
    if code == 0:
        res = read_json(rd / "train_result.json")
        if res.get("state") == "await_budget":
            write_status(rd, "AWAIT_BUDGET")
            log(f"{job['id']}: AWAIT_BUDGET -> running budget decision")
            budget_decision(rd)
            lock = read_yaml(paths.params_dir() / "budget_lock.yaml")
            if int(lock["ssv2_train_episodes"]) > int(res["episodes_done"]):
                log(f"{job['id']}: budget locked at {lock['ssv2_train_episodes']} -> continuation (priority 0)")
                Q.requeue(job, priority=0, continuation=True)
            else:
                write_status(rd, "DONE")
            return
        write_status(rd, "DONE")
        log(f"{job['id']}: DONE")
        cfg = read_yaml(rd / "config.resolved.yaml")
        if cfg.get("tune_group"):
            from tapp.selection import select

            ds, grp = cfg["tune_group"].split("_")
            out = select(ds, grp)
            if out:
                log(f"params/{ds}_{grp}.yaml written: {out['selected']}")
        return
    fail = read_failure(rd)
    kind = FAIL_CODES.get(code) or (fail or {}).get("kind")
    if code in FAIL_CODES:
        write_status(rd, "FAILED")
        log(f"{job['id']}: FAILED ({kind}); report to user, no automatic retry")
        if job.get("tune_group") or "tune-" in job["id"]:
            _try_select(job)
        return
    # interruption (crash, kill, reboot, other exception)
    if info.get("auto_resumes", 0) < MAX_AUTO_RESUMES:
        info["auto_resumes"] = info.get("auto_resumes", 0) + 1
        write_json(rd / "worker.json", info)
        log(f"{job['id']}: interrupted (exit {code}); automatic resume {info['auto_resumes']}/{MAX_AUTO_RESUMES}")
        finish(job, launch(job, gpu), gpu)
    else:
        write_status(rd, "FAILED")
        log(f"{job['id']}: FAILED after automatic resume (exit {code})")


def _try_select(job):
    try:
        from tapp.selection import select

        cfg = load_config(paths.resolve(job["config"]))
        ds, grp = cfg["tune_group"].split("_")
        select(ds, grp)
    except Exception as e:  # pragma: no cover
        log(f"selection skipped: {e}")


def recover_stale(gpu: int) -> None:
    """Jobs RUNNING on this host/GPU whose process is gone (machine restart) -> resume once."""
    for jid, job in Q.load_jobs().items():
        rd = paths.run_dir(jid)
        if read_status(rd) != "RUNNING" or not (rd / "worker.json").exists():
            continue
        info = read_json(rd / "worker.json")
        if info.get("host") == socket.gethostname() and info.get("gpu") == gpu and not Q.pid_alive(info.get("pid")):
            log(f"{jid}: stale RUNNING (pid {info.get('pid')} gone) -> treated as interruption")
            finish(job, -1, gpu)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, required=True)
    ap.add_argument("--once", action="store_true", help="exit when nothing is runnable")
    ap.add_argument("--poll", type=int, default=60)
    args = ap.parse_args()
    wid = f"{socket.gethostname()}:gpu{args.gpu}:{os.getpid()}"
    log(f"worker {wid} PROJ={paths.proj_root()}")
    recover_stale(args.gpu)
    while True:
        job = Q.claim(args.gpu, wid)
        if job is None:
            if args.once:
                return
            time.sleep(args.poll)
            continue
        log(f"claimed {job['id']} (priority {job.get('priority')})")
        try:
            code = launch(job, args.gpu)
            finish(job, code, args.gpu)
        except Unresolved as e:
            log(f"{job['id']}: unresolved config ({e}); back to QUEUED")
            write_status(paths.run_dir(job["id"]), "QUEUED")
            time.sleep(args.poll)
        except Exception as e:  # noqa: BLE001
            write_status(paths.run_dir(job["id"]), "FAILED")
            log(f"{job['id']}: worker error {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
