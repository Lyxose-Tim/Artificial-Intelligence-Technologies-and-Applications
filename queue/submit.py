"""Register jobs (plan §9.4, §9.9 step 3).

    python queue/submit.py --tiers standard                 # 20 formal runs + tuning + evals
    python queue/submit.py --tiers standard priority_ext   # + seed 3407 / G0
    python queue/submit.py --tiers standard --first-batch B   # must match params/schedule_meta.yaml
    python queue/submit.py --only B0_ssv2_s916 --dry-run
    python queue/submit.py --cancel <id> [...]

Writes $PROJ/configs/runs/<run_id>.yaml and appends to $PROJ/queue/queue.jsonl. Jobs only become
runnable when their ``requires`` are met; SSv2 budgets are resolved by the worker when it claims a job.
Already-registered ids are skipped unless --force.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tapp import jobqueue as Q  # noqa: E402
from tapp import paths  # noqa: E402
from tapp.fileio import read_yaml, write_yaml  # noqa: E402
from tapp.registry import build_jobs  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiers", nargs="+", default=["standard"], choices=["standard", "priority_ext", "other_ext"])
    ap.add_argument("--first-batch", default=None, choices=["A", "B"],
                    help="default: first_batch of params/schedule_meta.yaml (written by budget.py --simulate)")
    ap.add_argument("--only", nargs="*", default=None, help="run ids to submit")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--cancel", nargs="*", default=None)
    args = ap.parse_args()

    if args.cancel:
        Q.submit([{"id": i, "cancel": True} for i in args.cancel])
        print(f"cancelled {len(args.cancel)} job(s)")
        return

    meta_p = paths.params_dir() / "schedule_meta.yaml"
    recorded = read_yaml(meta_p).get("first_batch") if meta_p.exists() else None
    if args.first_batch and recorded and args.first_batch != recorded:
        sys.exit(f"--first-batch {args.first_batch} differs from the simulated schedule ({recorded}, {meta_p})")
    first_batch = args.first_batch or recorded or "A"
    print(f"first batch: {first_batch}" + ("" if recorded else " (no schedule_meta.yaml: run budget.py --simulate)"))
    jobs = build_jobs(tuple(args.tiers), first_batch)
    if args.only:
        jobs = [j for j in jobs if j["run_id"] in set(args.only)]
    existing = Q.load_jobs()
    entries = []
    for cfg in jobs:
        rid = cfg["run_id"]
        if rid in existing and not args.force:
            continue
        cpath = Path("configs") / "runs" / f"{rid}.yaml"
        entries.append({"id": rid, "run_kind": cfg["run_kind"], "config": cpath.as_posix(),
                        "priority": cfg["priority"], "requires": cfg["requires"],
                        "gpu_mem_gb": cfg.get("gpu_mem_gb", 24), "tier": cfg.get("tier"),
                        "tune_group": cfg.get("tune_group")})
        if not args.dry_run:
            write_yaml(paths.proj(str(cpath)), cfg)
    for e in entries:
        print(f"{e['priority']}  {e['id']:<40} requires={e['requires']}")
    if not args.dry_run:
        Q.submit(entries)
    print(f"{'would submit' if args.dry_run else 'submitted'} {len(entries)} job(s)")


if __name__ == "__main__":
    main()
