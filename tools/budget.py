"""Schedule simulation, first-batch comparison, reductions and the SSv2 budget decision (plan §6.2, §11).

G1 (step ⑥), in this order; times must carry a UTC offset (e.g. 2026-12-20T23:59+08:00):
    python tools/budget.py --compare-first-batch --h0 <H0> --submit <SUBMIT>   # -> budget_first_batch.json
    python tools/budget.py --simulate --h0 <H0> --submit <SUBMIT>              # uses the recorded choice
    python tools/budget.py --reduce --h0 ... --submit ...      # §11.3 steps until feasible (user decision)
SSv2 B0 (seed 916) at 10k (run by the worker on AWAIT_BUDGET, or by hand):
    python tools/budget.py --decide

H0 = the moment G1 passes (plan §11). For the G1 report use the expected confirmation time; when the user
confirms G1, rerun --compare-first-batch and --simulate with the actual H0 before submitting the queue.
--simulate stores h0 / submit / first_batch in params/schedule_meta.yaml; --decide and queue/submit.py
reuse them. Outputs: reports/schedule_*.csv, reports/budget_*.json. Freeze = submit - 12 h (§9.9 step 7).
--simulate exit code: 0 if E = 10k is feasible (20k is decided at 10k by --decide, §6.2), 3 otherwise.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tapp import paths  # noqa: E402
from tapp.fileio import read_json, read_yaml, write_json, write_yaml  # noqa: E402
from tapp.registry import GATED_RUN, build_jobs  # noqa: E402
from tapp.runio import read_status  # noqa: E402
from tapp.schedule import build_sim_jobs, simulate, verdict  # noqa: E402

FREEZE_HOURS = 12


class TimeError(ValueError):
    pass


def parse_time(s: str) -> dt.datetime:
    """ISO time with an explicit UTC offset ('Z' accepted); a naive time would silently use the server's zone."""
    d = dt.datetime.fromisoformat(s.strip().replace("Z", "+00:00"))
    if d.tzinfo is None or d.utcoffset() is None:
        raise TimeError(f"{s!r} has no UTC offset; write e.g. {s}+08:00")
    return d


def ts(s: str) -> float:
    return parse_time(s).timestamp()


def iso(t: float, tz=None) -> str:
    d = dt.datetime.fromtimestamp(t, tz or dt.timezone.utc)
    return d.isoformat(timespec="minutes")


def recorded_first_batch() -> str | None:
    p = paths.proj("reports", "budget_first_batch.json")
    return read_json(p)["choice"] if p.exists() else None


def resolve_first_batch(requested: str | None) -> str:
    """The first batch chosen by --compare-first-batch; an explicit different value is refused."""
    rec = recorded_first_batch()
    if requested and rec and requested != rec:
        raise SystemExit(f"--first-batch {requested} contradicts the recorded comparison choice {rec} "
                         "(reports/budget_first_batch.json); rerun --compare-first-batch or drop the flag")
    return requested or rec or "A"


def load_calib() -> dict:
    return read_json(paths.params_dir() / "calib.json")


def tiers_from(args) -> tuple:
    return tuple(args.tiers)


def write_table(jobs, name: str) -> Path:
    out = paths.proj("reports", f"schedule_{name}.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["job", "gpu", "priority", "start", "end", "hours", "incompressible"])
        for j in sorted([j for j in jobs if j.kind != "event"], key=lambda j: j.start):
            w.writerow([j.id, j.gpu, j.priority, iso(j.start), iso(j.end), f"{j.seconds / 3600:.2f}", j.incompressible])
    return out


def run_sim(cfgs, calib, E, h0, freeze, name, spent=0.0, busy=None, t0=None):
    jobs = simulate(build_sim_jobs(cfgs, calib, E), t0=t0 if t0 is not None else h0, busy_until=busy)
    v = verdict(jobs, freeze, h0, spent)
    v["E_ssv2"] = E
    v["table"] = str(write_table(jobs, name))
    return jobs, v


# §11.3 reduction steps (applied cumulatively, re-simulated after each)
def reduce_step(step: int, cfgs: list[dict]) -> list[dict]:
    if step == 1:  # drop every extension
        return [c for c in cfgs if c.get("tier") == "standard"]
    if step == 2:
        for c in cfgs:
            if c.get("protocol") == "r6":
                c["max_episodes"] = 200
                c["conditions"] = ["r6.1_p0.5", "r6.1_p2", "r6.2_first50", "r6.2_last50", "r6.3a_reverse",
                                   "r6.3b_permute", "r6.3c_paraphrase", "r6.4_T16"]
        return cfgs
    if step == 3:
        for c in cfgs:
            if c.get("protocol") == "closed":
                c["max_episodes"] = 5000
        return cfgs
    if step == 4:
        return cfgs  # SSv2 budget 10k: handled by the caller (E = 10000)
    if step == 5:
        return [c for c in cfgs if not (c["run_id"] in ("B0_hmdb51_s2026", "V1_hmdb51_s2026")
                                        or c.get("source_run") in ("B0_hmdb51_s2026", "V1_hmdb51_s2026"))]
    if step == 6:
        for c in cfgs:
            if c.get("protocol") == "r6":
                from tapp.evaluation import r6_conditions

                names = c.get("conditions") or [x["name"] for x in r6_conditions("T0") if x["name"] != "clean"]
                c["conditions"] = [x for x in names if x != "r6.4_T16"]
        return cfgs
    if step == 7:
        return [c for c in cfgs if not (c["run_id"] == "B0-P_ssv2_s916" or c.get("source_run") == "B0-P_ssv2_s916")]
    return cfgs


def cmd_simulate(args):
    calib = load_calib()
    h0, submit = ts(args.h0), ts(args.submit)
    freeze = submit - FREEZE_HOURS * 3600
    fb = resolve_first_batch(args.first_batch)
    if recorded_first_batch() is None:
        print("WARNING: no reports/budget_first_batch.json; run --compare-first-batch first (using A)")
    write_yaml(paths.params_dir() / "schedule_meta.yaml", {"h0": args.h0, "submit": args.submit,
                                                         "freeze_hours": FREEZE_HOURS, "tiers": list(args.tiers),
                                                         "first_batch": fb})
    out = {"h0": args.h0, "submit": args.submit, "freeze": iso(freeze, parse_time(args.submit).tzinfo),
           "first_batch": fb}
    for E in ([args.E] if args.E else [10000, 20000]):
        cfgs = build_jobs(tiers_from(args), fb)
        _, v = run_sim(cfgs, calib, E, h0, freeze, f"E{E}_{fb}")
        out[f"E{E}"] = v
        print(f"E={E}: ok={v['ok']}  {v}")
    write_json(paths.proj("reports", "budget_simulate.json"), out)
    ok10 = out.get("E10000", {}).get("ok")
    ok20 = out.get("E20000", {}).get("ok")
    print(f"verdict: first batch {fb}; E=10k feasible={ok10}; E=20k feasible={ok20}. "
          + ("G1 schedule OK (20k is decided at 10k by --decide)." if ok10
             else "E=10k infeasible: report to the user; reductions (--reduce) need the user's decision."))
    if ok10 is False:
        sys.exit(3)


def cmd_compare(args):
    calib = load_calib()
    h0, freeze = ts(args.h0), ts(args.submit) - FREEZE_HOURS * 3600
    res = {}
    for fb in ("A", "B"):
        cfgs = build_jobs(tiers_from(args), fb)
        jobs, v = run_sim(cfgs, calib, args.E or 10000, h0, freeze, f"first_{fb}")
        inc_end = max(j.end for j in jobs if j.kind != "event" and j.incompressible)
        res[fb] = {"incompressible_all_done_h": (inc_end - h0) / 3600, **v}
    diff_min = (res["A"]["incompressible_all_done_h"] - res["B"]["incompressible_all_done_h"]) * 60
    choice = "B" if diff_min >= 30 else "A"  # A unless B finishes >= 30 min earlier (§11.2)
    res["choice"] = choice
    res["h0"], res["submit"] = args.h0, args.submit
    res["rule"] = "earlier completion of all incompressible jobs; < 30 min difference -> A"
    write_json(paths.proj("reports", "budget_first_batch.json"), res)
    print(f"first batch: {choice}  (A - B = {diff_min:.1f} min)")


def cmd_reduce(args):
    calib = load_calib()
    h0, freeze = ts(args.h0), ts(args.submit) - FREEZE_HOURS * 3600
    cfgs = build_jobs(("standard", "priority_ext", "other_ext"), resolve_first_batch(args.first_batch))
    E = args.E or 20000
    log = []
    for step in range(0, 8):
        if step:
            cfgs = reduce_step(step, cfgs)
            if step == 4:
                E = 10000
        _, v = run_sim(cfgs, calib, E, h0, freeze, f"reduce{step}")
        log.append({"step": step, **v})
        print(f"step {step}: ok={v['ok']} train_end={v['incompressible_train_end_h']:.1f}h "
              f"eval_end={v['incompressible_eval_end_h']:.1f}h freeze={v['freeze_h']:.1f}h")
        if v["ok"]:
            break
    else:
        print("still infeasible after step 7: report missing items explicitly (§11.3 step 8)")
    write_json(paths.proj("reports", "budget_reduce.json"), log)


def _timing(run_id: str) -> dict:
    p = paths.run_dir(run_id) / "timing.json"
    return read_json(p) if p.exists() else {}


def remaining_work(cfgs_all: list[dict], status_of, timing_of) -> tuple[float, list[dict]]:
    """(GPU seconds already spent, configs of the work still to do) for the 10k budget decision.

    Every second already spent is counted once (``spent``). A train / tune run that is not DONE but has
    trained ``episodes_done`` episodes keeps only its remaining episodes in the simulation (no double
    counting, plan §6.2 / §11.2); a RUNNING one is scheduled first, as it already holds a GPU. The gated
    SSv2 B0 keeps only its 10k -> 20k continuation. Eval jobs record time only when they finish.
    """
    spent, remaining = 0.0, []
    for c in cfgs_all:
        rid = c["run_id"]
        t = timing_of(rid)
        spent += float(t.get("train_seconds", 0.0)) + float(t.get("eval_seconds", 0.0))
        st = status_of(paths.run_dir(rid))
        if st == "DONE":
            continue
        if rid == GATED_RUN:
            # only the extension 10k -> 20k remains (or nothing for E = 10k)
            c = dict(c, train_episodes=10000, partial_from=10000, priority=0, requires=[])
        elif c["run_kind"] in ("train", "tune") and int(t.get("episodes_done", 0)) > 0:
            target = c["train_episodes"]
            if isinstance(target, int) or str(target).isdigit():
                done = int(t["episodes_done"])
                left = max(int(target) - done, 0)
                # timing.json is written before the validation at a validation point; until the engine records
                # it (val_episode), that validation is still to be done and not in train_seconds
                pending = int((done % c["val_every"] == 0 or done == int(target))
                              and int(t.get("val_episode", -1)) < done)
                if left == 0 and not pending:
                    continue
                c = dict(c, train_episodes=left, partial_from=done, pending_val=pending)
                if st == "RUNNING":
                    c["priority"] = -1
        remaining.append(dict(c))
    remaining_ids = {c["run_id"] for c in remaining}

    def keep(r: str) -> bool:
        if r == "params/budget_lock.yaml":
            return False  # simulated scenario: the lock exists from now on
        if r.endswith(":DONE"):
            rid = r[4:-5] if r.startswith("run:") else r[:-5]
            return rid in remaining_ids
        return True

    for c in remaining:
        c["requires"] = [r for r in c["requires"] if keep(r)]
    return spent, remaining


def _val_acc(hist, ep):
    for r in hist:
        if r["episode"] == ep:
            return r["acc_fused"]
    raise KeyError(f"no validation at {ep}")


def cmd_decide(args):
    """§6.2: extend SSv2 to 20k only if all three conditions hold; otherwise lock 10k."""
    lock_path = paths.params_dir() / "budget_lock.yaml"
    if lock_path.exists() and not args.force:
        print(f"already locked: {read_yaml(lock_path)}")
        return
    rd = paths.run_dir(GATED_RUN)
    hist = read_json(rd / "val_history.json")
    a6, a8, a10 = (_val_acc(hist, e) for e in (6000, 8000, 10000))
    c1 = a8 >= a6
    c2 = (a10 - a8) >= 0.5 and (a10 - a6) >= 1.0
    meta = read_yaml(paths.params_dir() / "schedule_meta.yaml")
    h0, submit = ts(meta["h0"]), ts(meta["submit"])
    freeze = submit - FREEZE_HOURS * 3600
    now = dt.datetime.now(dt.timezone.utc).timestamp() if not args.now else ts(args.now)
    calib = load_calib()
    cfgs_all = build_jobs(tuple(meta.get("tiers", ["standard"])), meta.get("first_batch", "A"))
    spent, remaining = remaining_work(cfgs_all, read_status, lambda rid: _timing(rid))
    jobs20 = simulate(build_sim_jobs(remaining, calib, 20000), t0=now)
    v20 = verdict(jobs20, freeze, h0, spent)
    c3 = v20["ok"]
    extend = c1 and c2 and c3
    out = {"ssv2_train_episodes": 20000 if extend else 10000,
           "rule": "extend iff acc8k>=acc6k AND acc10k-acc8k>=0.5 AND acc10k-acc6k>=1.0 AND schedule(20k) feasible",
           "val_acc_fused": {"6000": a6, "8000": a8, "10000": a10},
           "conditions": {"c1": c1, "c2": c2, "c3_schedule_20k": c3}, "schedule_20k": v20,
           "spent_gpu_hours": spent / 3600, "decided_at": iso(now, parse_time(meta["submit"]).tzinfo),
           "note": "engineering rule on whether more training is worth it; not a convergence claim (§6.2)"}
    write_yaml(lock_path, out)
    print(f"budget locked: {out['ssv2_train_episodes']}  {out['conditions']}")


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--simulate", action="store_true")
    g.add_argument("--compare-first-batch", action="store_true")
    g.add_argument("--reduce", action="store_true")
    g.add_argument("--decide", action="store_true")
    ap.add_argument("--h0")
    ap.add_argument("--submit")
    ap.add_argument("--now", default=None)
    ap.add_argument("--E", type=int, default=None)
    ap.add_argument("--first-batch", default=None, choices=["A", "B"],
                    help="default: the choice recorded by --compare-first-batch (A if none)")
    ap.add_argument("--tiers", nargs="+", default=["standard"])
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if args.decide:
        return cmd_decide(args)
    if not (args.h0 and args.submit):
        ap.error("--h0 and --submit are required")
    try:
        parse_time(args.h0), parse_time(args.submit)
    except (TimeError, ValueError) as e:
        ap.error(str(e))
    if args.simulate:
        cmd_simulate(args)
    elif args.compare_first_batch:
        cmd_compare(args)
    else:
        cmd_reduce(args)


if __name__ == "__main__":
    main()
