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
    (proj / "params" / "calib.json").write_text(json.dumps(calib), encoding="utf-8")


def test_budget_times_need_utc_offset():
    import pytest

    from budget import TimeError, parse_time, ts

    with pytest.raises(TimeError):
        parse_time("2026-12-20T23:59")
    assert ts("2026-12-20T15:59Z") == ts("2026-12-20T23:59+08:00")


def test_budget_first_batch_flows_from_comparison_to_simulation_and_submit(proj, monkeypatch):
    import subprocess

    import yaml

    _fake_calib(proj)
    env = dict(__import__("os").environ, TAPP_PROJ=str(proj), PYTHONUTF8="1")
    py = sys.executable
    t = ["--h0", "2026-12-13T08:00+08:00", "--submit", "2027-01-30T23:59+08:00"]
    r = subprocess.run([py, "tools/budget.py", "--simulate", "--h0", "2026-12-13T08:00", "--submit", t[3]],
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
    # infeasible 10k (freeze before H0 + work) -> exit code 3
    r = subprocess.run([py, "tools/budget.py", "--simulate", "--h0", "2026-12-13T08:00+08:00",
                        "--submit", "2026-12-14T08:00+08:00"], cwd=CODE, env=env, capture_output=True, text=True)
    assert r.returncode == 3 and "E=10k infeasible" in r.stdout
