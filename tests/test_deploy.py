"""Server preflight (tools/server_preflight.py): corpus integrity against QC_PASS and the repo snapshot."""
import shutil
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE / "tools"))


def _statuses(rep, name):
    return [i["status"] for i in rep.items if i["check"] == name]


def test_preflight_corpus_states(proj):
    import server_preflight as sp

    snap = sp.SNAPSHOT
    for d in ("corpus_v", "corpus_alt"):
        shutil.copytree(snap / d, proj / d)
    rep = sp.Report()
    sp.check_corpus(rep)  # raw/ missing but intact in the snapshot -> FAIL with the copy command
    item = [i for i in rep.items if i["check"] == "corpus files vs QC_PASS"][0]
    assert item["status"] == "FAIL" and "cp -n" in item["fix"]
    shutil.copytree(snap / "raw", proj / "raw")
    rep = sp.Report()
    sp.check_corpus(rep)
    assert _statuses(rep, "corpus files vs QC_PASS") == ["PASS"] and _statuses(rep, "QC_PASS = repo snapshot") == ["PASS"]
    with open(proj / "corpus_alt" / "Tv_ssv2.yml", "ab") as f:
        f.write(b"# edited\n")
    rep = sp.Report()
    sp.check_corpus(rep)
    item = [i for i in rep.items if i["check"] == "corpus files vs QC_PASS"][0]
    assert item["status"] == "FAIL" and "Tv_ssv2.yml" in item["detail"]


def test_raw_video_dir_defaults():
    import argparse

    from prepare_data import raw_video_dir

    a = argparse.Namespace(videos=None)
    assert raw_video_dir(a, Path("/d"), "hmdb51") == Path("/d/raw/videos")
    assert raw_video_dir(a, Path("/d"), "ssv2") == Path("/d/raw/ssv2_cmn_10k")
    assert raw_video_dir(argparse.Namespace(videos="/v"), Path("/d"), "ssv2") == Path("/v")


def test_audit_classification_uses_decoded_frames():
    from prepare_data import classify

    assert classify(405, 405, 405) == []                       # packet count (406) no longer matters
    assert classify(317, 0, 317) == ["listed_zero"]            # official list says 0 (bracket names)
    assert classify(412, 412, 414) == ["ffprobe_frames_mismatch"]
    assert classify(0, 10, 10) == ["no_frames"]
    assert classify(48, None, None) == []                      # SSv2: no listed count; no ffprobe


def test_decisions_must_cover_every_anomaly():
    from make_episodes import decision_problems

    audit = {"dataset": "hmdb51", "anomalies": [{"video": "a"}, {"video": "b"}]}
    good = {"dataset": "hmdb51", "decided_by": "Y", "videos": {"a": {"decision": "keep"}, "b": {"decision": "keep"}}}
    assert decision_problems(audit, good) == []
    assert any("without a decision" in p for p in decision_problems(audit, dict(good, videos={"a": {"decision": "keep"}})))
    assert any("decided_by" in p for p in decision_problems(audit, dict(good, decided_by="<name>")))
    assert any("only 'keep'" in p for p in decision_problems(
        audit, dict(good, videos={"a": {"decision": "keep"}, "b": {"decision": "exclude"}})))
    assert any("dataset" in p for p in decision_problems(audit, dict(good, dataset="ssv2")))


# ------------------------------------------------------------------ G1 fixes (2026-12-12 review)
def test_export_waits_for_reachable_tv_groups():
    from export_cost_matrices import export_done, tv_reachable

    tv = {"a": [1, 2], "b": [1, 2, 3], "c": [1, 2, 3, 4]}
    assert tv_reachable(tv, ["a", "b"]) == {2, 3}
    full = {2: [0] * 5, 3: [0] * 5, 4: [0] * 5}
    # temporary / T0 pools full but real Tv S=2 only 1 of 5: keep going (old rule stopped here)
    assert not export_done(full, {2: [0], 3: [], 4: []}, {2, 3}, 5)
    assert export_done(full, {2: [0] * 5, 3: [], 4: []}, {2, 3}, 5)  # S=4 unreachable in val: not awaited
    assert not export_done({2: [0] * 5, 3: [0] * 4, 4: [0] * 5}, {2: [0] * 5, 3: [], 4: []}, {2}, 5)


def test_signed_tv_has_no_four_stage_class_outside_test():
    from tapp.classnames import CLASSNAMES, SPLIT_LABELS
    from tapp.corpus import parse_corpus_dict
    from tapp.fileio import read_yaml

    snap = CODE / "corpus_snapshot" / "2026-12-12_signed" / "corpus_v"
    for ds in ("hmdb51", "ssv2"):
        tv = parse_corpus_dict(read_yaml(snap / f"classes_{ds}.yml"))
        for split in ("train", "val"):
            lo, hi = SPLIT_LABELS[ds][split]
            assert all(len(tv[CLASSNAMES[ds][i]]) != 4 for i in range(lo, hi + 1)), (ds, split)


def _fake_calib(proj):
    import json

    calib = {"train": {ds: {"B0": 0.5, "C": 0.6, "A-M": 0.6, "V1": 0.65, "B3": 0.55} for ds in ("ssv2", "hmdb51")},
             "eval": {ds: {f"{f}_{k}": 0.15 for f in ("B0", "C") for k in ("T8", "T16", "r7a")}
                      for ds in ("ssv2", "hmdb51")}}
    (proj / "params").mkdir(exist_ok=True)
    (proj / "params" / "calib.json").write_text(json.dumps(dict(calib, k_grad=50)), encoding="utf-8")


def _fake_g1(proj, k_grad=50, PASS=True, cells=96):
    import json

    _fake_calib(proj)
    (proj / "reports").mkdir(exist_ok=True)
    (proj / "params" / "ot_grad.yaml").write_text(f"k_grad: {k_grad}\n", encoding="utf-8")
    cov = {"n_distinct_cells": cells, "expected_cells": 96, "n_per_cell": 20, "n_matrices": cells * 20}
    (proj / "reports" / "numerics_kgrad.json").write_text(json.dumps({"k_grad": 50, "reference_ok": True, **cov}))
    (proj / "params" / "numerics_report.json").write_text(json.dumps({"k_grad": 50, "PASS": PASS, **cov}))


def test_submit_g1_and_fresh_state_checks(proj):
    sys.path.insert(0, str(CODE / "queue"))
    import submit

    assert submit.g1_problems() and "missing" in submit.g1_problems()[0]
    _fake_g1(proj)
    assert submit.g1_problems() == []
    _fake_g1(proj, k_grad=30)
    assert any("K_grad differs" in p for p in submit.g1_problems())
    _fake_g1(proj, PASS=False, cells=95)
    probs = submit.g1_problems()
    assert any("did not PASS" in p for p in probs) and any("95/96" in p for p in probs)
    assert submit.fresh_state_problems() == []
    (proj / "params" / "ssv2_C.yaml").write_text("x: 1\n")
    assert "ssv2_C.yaml" in submit.fresh_state_problems()[0]


def test_budget_times_need_utc_offset():
    import pytest

    from budget import TimeError, parse_time, ts

    with pytest.raises(TimeError):
        parse_time("2026-12-20T23:59")
    assert ts("2026-12-20T15:59Z") == ts("2026-12-20T23:59+08:00")


def test_budget_first_batch_flows_from_comparison_to_simulation_and_submit(proj, monkeypatch):
    import subprocess

    import yaml

    _fake_g1(proj)
    env = dict(__import__("os").environ, TAPP_PROJ=str(proj), PYTHONUTF8="1")
    py = sys.executable
    import datetime as dt

    now = dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).replace(second=0, microsecond=0)
    h0, sub = now.isoformat(), (now + dt.timedelta(days=40)).isoformat()
    t = ["--h0", h0, "--submit", sub]
    r = subprocess.run([py, "tools/budget.py", "--simulate", "--h0", h0[:16], "--submit", t[3]],
                       cwd=CODE, env=env, capture_output=True, text=True)
    assert r.returncode != 0 and "UTC offset" in r.stderr
    r = subprocess.run([py, "tools/budget.py", "--compare-first-batch", *t], cwd=CODE, env=env,
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    choice = __import__("json").loads((proj / "reports" / "budget_first_batch.json").read_text())["choice"]
    other = "B" if choice == "A" else "A"
    r = subprocess.run([py, "tools/budget.py", "--simulate", *t, "--first-batch", other], cwd=CODE, env=env,
                       capture_output=True, text=True)
    assert r.returncode != 0 and "contradicts" in (r.stderr + r.stdout)
    r = subprocess.run([py, "tools/budget.py", "--simulate", *t], cwd=CODE, env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    assert yaml.safe_load((proj / "params" / "schedule_meta.yaml").read_text())["first_batch"] == choice
    assert f"first batch {choice}" in r.stdout and "E=10k feasible=True" in r.stdout
    r = subprocess.run([py, "queue/submit.py", "--dry-run", "--first-batch", other], cwd=CODE, env=env,
                       capture_output=True, text=True)
    assert r.returncode != 0 and "differs" in (r.stderr + r.stdout)
    r = subprocess.run([py, "queue/submit.py", "--dry-run"], cwd=CODE, env=env, capture_output=True, text=True)
    assert r.returncode == 0 and f"first batch: {choice}" in r.stdout, r.stdout + r.stderr
    from tapp.registry import build_jobs

    assert f"would submit {len(build_jobs(('standard',), choice))} job(s)" in r.stdout
    # infeasible 10k (deadline too close) -> exit code 3, and submit refuses (also: stale comparison H0)
    short = (now + dt.timedelta(hours=20)).isoformat()
    r = subprocess.run([py, "tools/budget.py", "--simulate", "--h0", h0, "--submit", short], cwd=CODE, env=env,
                       capture_output=True, text=True)
    assert r.returncode == 3 and "E=10k infeasible" in r.stdout
    r = subprocess.run([py, "queue/submit.py", "--dry-run"], cwd=CODE, env=env, capture_output=True, text=True)
    out = r.stdout + r.stderr
    assert r.returncode != 0 and "not released" in out and "infeasible" in out and "do not share one H0" in out
    r = subprocess.run([py, "queue/submit.py", "--dry-run", "--override-schedule", "user approved reduction"],
                       cwd=CODE, env=env, capture_output=True, text=True)
    assert r.returncode == 0 and "overridden" in r.stdout


def test_n_validations_matches_trainer_rule():
    from tapp.schedule import n_validations

    assert n_validations(0, 10000, 2000) == 5
    assert n_validations(9000, 1000, 2000) == 1      # the validation at 10000
    assert n_validations(8000, 2000, 2000) == 1
    assert n_validations(10000, 10000, 2000) == 5    # gated continuation 10k -> 20k
    assert n_validations(0, 5000, 2000) == 3         # 2000, 4000 and the target 5000
    assert n_validations(4500, 500, 2000) == 1       # only the target 5000
    assert n_validations(10000, 0, 2000) == 0
    for start, n, v in ((0, 23, 10), (7, 13, 10), (20, 10, 10), (3, 1, 5)):
        end = start + n
        assert n_validations(start, n, v) == sum(1 for k in range(start + 1, end + 1) if k % v == 0 or k == end)


def test_decide_counts_partial_runs_once():
    from budget import remaining_work
    from tapp.registry import GATED_RUN, build_jobs
    from tapp.schedule import build_sim_jobs, job_seconds

    calib = {"train": {ds: {"B0": 0.5, "C": 0.6, "A-M": 0.6, "V1": 0.65, "B3": 0.55} for ds in ("ssv2", "hmdb51")},
             "eval": {ds: {f"{f}_{k}": 0.15 for f in ("B0", "C") for k in ("T8", "T16", "r7a")}
                      for ds in ("ssv2", "hmdb51")}}
    cfgs = build_jobs(("standard",), "A")
    part = "B0_hmdb51_s916"
    target = next(c for c in cfgs if c["run_id"] == part)["train_episodes"]
    timing = {GATED_RUN: {"train_seconds": 5000.0, "episodes_done": 10000},
              part: {"train_seconds": 4000.0, "episodes_done": 9000}}
    status = {GATED_RUN: "AWAIT_BUDGET", part: "RUNNING"}
    spent, rem = remaining_work(cfgs, lambda rd: status.get(rd.name), lambda rid: timing.get(rid, {}))
    assert spent == 9000.0
    r = {c["run_id"]: c for c in rem}
    assert r[part]["train_episodes"] == int(target) - 9000 and r[part]["priority"] == -1
    assert r[GATED_RUN]["train_episodes"] == 10000
    full = job_seconds(dict(r[part], train_episodes=int(target)), calib, 20000)
    left = next(j for j in build_sim_jobs(rem, calib, 20000) if j.id == part).seconds
    assert left < 0.2 * full  # only the remaining 1/10 (+ its validations) is scheduled again
    # 9000 -> 10000 still contains the validation at 10000 (500 episodes)
    assert abs(left - (1000 * 0.5 + 500 * 0.15)) < 1e-9
    gated = next(j for j in build_sim_jobs(rem, calib, 20000) if j.id == GATED_RUN)
    assert abs(gated.seconds - (10000 * 0.5 + 5 * 500 * 0.15)) < 1e-9
    # the other GPU's run is inside a validation: timing.json already says 10000 / 8000 episodes, the
    # validation at that point is not finished (val_episode) -> it must still be scheduled
    for done, val_ep, expect in ((10000, 8000, 500 * 0.15), (10000, 10000, None),
                                 (8000, 6000, 2000 * 0.5 + 2 * 500 * 0.15), (8000, 8000, 2000 * 0.5 + 500 * 0.15)):
        timing[part] = {"train_seconds": 4000.0, "episodes_done": done, "val_episode": val_ep}
        _, rem = remaining_work(cfgs, lambda rd: status.get(rd.name), lambda rid: timing.get(rid, {}))
        jobs = {j.id: j for j in build_sim_jobs(rem, calib, 20000)}
        if expect is None:
            assert part not in jobs
        else:
            assert abs(jobs[part].seconds - expect) < 1e-9 and jobs[part].priority == -1
    status[part] = "DONE"
    _, rem = remaining_work(cfgs, lambda rd: status.get(rd.name), lambda rid: timing.get(rid, {}))
    assert part not in {c["run_id"] for c in rem}
