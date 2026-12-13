"""Register jobs (plan §9.4, §9.9 step 3).

    python queue/submit.py --tiers standard                 # 20 formal runs + tuning + evals
    python queue/submit.py --tiers standard priority_ext   # + seed 3407 / G0
    python queue/submit.py --tiers standard --first-batch B   # must match params/schedule_meta.yaml
    python queue/submit.py --only B0_ssv2_s916 --dry-run
    python queue/submit.py --cancel <id> [...]

Writes $PROJ/configs/runs/<run_id>.yaml and appends to $PROJ/queue/queue.jsonl. Jobs only become
runnable when their ``requires`` are met; SSv2 budgets are resolved by the worker when it claims a job.
Already-registered ids are skipped unless --force.

Release check before formal jobs are registered (not for --cancel): params/schedule_meta.yaml,
reports/budget_first_batch.json and reports/budget_simulate.json must come from the same H0 / submit
(rerun both budget.py commands with the actual G1 confirmation time), E = 10k must be feasible and the
freeze time must lie ahead. G1 outputs must agree (same K_grad in ot_grad.yaml / numerics reports /
calib.json, acceptance PASS on every cell) and, while the queue is empty, no budget lock or tuning result
may be left from an earlier attempt; these two checks cannot be overridden. ``--override-schedule "<reason>"`` (user decision, e.g. after --reduce) records
the reason in reports/submit_override.json and skips the check.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tapp import jobqueue as Q  # noqa: E402
from tapp import paths  # noqa: E402
from tapp.fileio import read_json, read_yaml, write_json, write_yaml  # noqa: E402
from tapp.registry import build_jobs  # noqa: E402


def schedule_problems(now=None) -> list[str]:
    import datetime as dt

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
    from budget import FREEZE_HOURS, ts

    meta_p = paths.params_dir() / "schedule_meta.yaml"
    fb_p, sim_p = paths.proj("reports", "budget_first_batch.json"), paths.proj("reports", "budget_simulate.json")
    missing = [str(p) for p in (meta_p, fb_p, sim_p) if not p.exists()]
    if missing:
        return [f"missing {missing}: run budget.py --compare-first-batch and --simulate"]
    meta, fb, sim = read_yaml(meta_p), read_json(fb_p), read_json(sim_p)
    probs = []
    key = (meta.get("h0"), meta.get("submit"))
    if (fb.get("h0"), fb.get("submit")) != key or (sim.get("h0"), sim.get("submit")) != key:
        probs.append(f"first-batch comparison {fb.get('h0')} / simulation {sim.get('h0')} / schedule_meta {key[0]} "
                     "do not share one H0 and deadline: rerun both budget.py commands with the actual H0")
    if fb.get("choice") != meta.get("first_batch") or sim.get("first_batch") != meta.get("first_batch"):
        probs.append("first batch differs between comparison, simulation and schedule_meta.yaml")
    if not sim.get("E10000", {}).get("ok"):
        probs.append("E = 10k schedule infeasible (reports/budget_simulate.json); reductions need the user's decision")
    now = now if now is not None else dt.datetime.now(dt.timezone.utc).timestamp()
    if now >= ts(meta["submit"]) - FREEZE_HOURS * 3600:
        probs.append("the freeze time (submit - 12 h) has passed")
    if now < ts(meta["h0"]) - 6 * 3600:
        probs.append(f"H0 {meta['h0']} lies more than 6 h ahead: is it the actual G1 confirmation time?")
    return probs


STATE_FILES = ("params/budget_lock.yaml", "params/ssv2_C.yaml", "params/hmdb51_C.yaml", "params/ssv2_B3.yaml")


def g1_problems() -> list[str]:
    """G1 step 3-5 outputs that every formal run depends on (not overridable)."""
    probs = []
    files = {"ot_grad": paths.params_dir() / "ot_grad.yaml", "kgrad": paths.proj("reports", "numerics_kgrad.json"),
             "accept": paths.params_dir() / "numerics_report.json", "calib": paths.params_dir() / "calib.json"}
    missing = [str(p) for p in files.values() if not p.exists()]
    if missing:
        return [f"missing G1 outputs {missing}"]
    kg, acc = read_json(files["kgrad"]), read_json(files["accept"])
    ks = {"ot_grad.yaml": read_yaml(files["ot_grad"]).get("k_grad"), "numerics_kgrad.json": kg.get("k_grad"),
          "numerics_report.json": acc.get("k_grad"), "calib.json": read_json(files["calib"]).get("k_grad")}
    if len({str(v) for v in ks.values()}) != 1:
        probs.append(f"K_grad differs between files: {ks}")
    if not kg.get("reference_ok"):
        probs.append("numerics_kgrad.json: reference_ok is not true")
    if acc.get("PASS") is not True:
        probs.append("numerics_report.json: numerics acceptance did not PASS")
    for name, r in (("numerics_kgrad.json", kg), ("numerics_report.json", acc)):
        exp = r.get("expected_cells")
        if not exp or r.get("n_distinct_cells") != exp or r.get("n_matrices") != exp * r.get("n_per_cell", 0):
            probs.append(f"{name}: covers {r.get('n_distinct_cells')}/{exp} cells, {r.get('n_matrices')} matrices")
    return probs


def fresh_state_problems() -> list[str]:
    """Before the first formal submission: no budget lock or tuning results from an earlier attempt."""
    if Q.load_jobs():
        return []
    stale = [f for f in STATE_FILES if paths.proj(f).exists()]
    return [f"empty queue but {stale} exist (left from an earlier attempt?): move them away first"] if stale else []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiers", nargs="+", default=["standard"], choices=["standard", "priority_ext", "other_ext"])
    ap.add_argument("--first-batch", default=None, choices=["A", "B"],
                    help="default: first_batch of params/schedule_meta.yaml (written by budget.py --simulate)")
    ap.add_argument("--only", nargs="*", default=None, help="run ids to submit")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--cancel", nargs="*", default=None)
    ap.add_argument("--override-schedule", default=None, metavar="REASON",
                    help="skip the release check (user decision); the reason is recorded")
    args = ap.parse_args()

    if args.cancel:
        Q.submit([{"id": i, "cancel": True} for i in args.cancel])
        print(f"cancelled {len(args.cancel)} job(s)")
        return

    hard = g1_problems() + fresh_state_problems()
    if hard:
        sys.exit("not released (G1 outputs / state):\n  - " + "\n  - ".join(hard))
    probs = schedule_problems()
    if probs and not args.override_schedule:
        sys.exit("not released:\n  - " + "\n  - ".join(probs))
    if probs:
        print("release check overridden:", args.override_schedule)
        if not args.dry_run:
            write_json(paths.proj("reports", "submit_override.json"), {"reason": args.override_schedule,
                                                                      "problems": probs})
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
