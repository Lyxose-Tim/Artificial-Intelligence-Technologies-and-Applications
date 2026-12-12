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
