"""Class names, corpus QC, inits, queue, registry, schedule, metrics (plan §9.7)."""
import ast
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from conftest import clip_weights, needs_clip

CODE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE / "tools"))


def test_classnames_identical_to_official():
    from tapp.classnames import hmdb_c, smsm_c

    src = (CODE / "third_party/task_adapter_pp_official/utils.py").read_text(encoding="utf-8")
    vals = {n.targets[0].id: ast.literal_eval(n.value) for n in ast.parse(src).body
            if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", None) in ("hmdb_c", "smsm_c")}
    assert vals["hmdb_c"] == hmdb_c and vals["smsm_c"] == smsm_c


def test_cmn_order_matches_smsm_c():
    from tapp.classnames import SPLIT_LABELS, smsm_c

    cmn = CODE.parent / "repos" / "CMN" / "smsm-100"
    if not cmn.exists():
        pytest.skip("CMN repo not available")
    for split, (lo, hi) in SPLIT_LABELS["ssv2"].items():
        names = []
        for line in (cmn / f"{split}.list").read_text().splitlines():
            c = line.rsplit("/", 1)[0].lower()
            if c not in names:
                names.append(c)
        assert [smsm_c.index(n) for n in names] == list(range(lo, hi + 1))


def test_t0_corpus_keys_complete():
    from tapp.corpus import load_corpus

    for ds in ("hmdb51", "ssv2"):
        c = load_corpus(ds, "T0")
        assert all(len(v) == 3 for v in c.stages.values())


def test_perturbations():
    from tapp.corpus import Corpus, perturb

    c = Corpus("Tv", "hmdb51", {"a": ["1", "2"], "b": ["1", "2", "3"], "c": ["1", "2", "3", "4"]})
    r = perturb(c, "reverse")
    assert r.stages["b"] == ["3", "2", "1"]
    p = perturb(c, "permute", seed=916)
    assert p.stages["a"] == ["2", "1"] and p.meta["permute_equals_reverse"] == ["a"]
    assert sorted(p.stages["c"]) == ["1", "2", "3", "4"] and p.stages["c"] != c.stages["c"]
    assert perturb(c, "permute", seed=916).stages == p.stages
    assert p.cache_id != c.cache_id


def test_corpus_hard_checks_and_review():
    from check_corpus import hard_checks, review
    from tapp.classnames import hmdb_c
    from tapp.corpus import load_corpus

    t0 = load_corpus("hmdb51", "T0").stages
    good = {k: list(v) for k, v in t0.items()}
    assert hard_checks("hmdb51", good, False, None, CODE) == []
    bad = dict(good)
    bad["brush hair"] = ["word " * 80, "b"]
    bad.pop("catch")
    bad["not a class"] = ["x", "y"]
    errs = " ".join(hard_checks("hmdb51", bad, False, None, CODE))
    assert "too long" in errs and "missing keys" in errs and "unknown keys" in errs
    five = dict(good)
    five["clap"] = ["a b c d e"] * 5
    assert any("n_stages" in e for e in hard_checks("hmdb51", five, False, None, CODE))
    changed = dict(good)
    changed["pour"] = ["Holding a cup without spilling.", "Pouring water to the left.", "Done."]
    items = " ".join(review("hmdb51", {"pour": changed["pour"]}, t0))
    assert "negation word 'without' added" in items and "direction word 'left' added" in items
    assert hmdb_c


def test_registry_counts_and_dependencies():
    from tapp.registry import build_jobs

    jobs = {j["run_id"]: j for j in build_jobs(("standard",))}
    formal = [j for j in jobs.values() if j["run_kind"] == "train"]
    assert len(formal) == 20
    assert len([j for j in jobs.values() if j["run_kind"] == "tune"]) == 10
    b0 = jobs["B0_ssv2_s916"]
    assert b0["train_episodes"] == "gated" and "params/budget_lock.yaml" not in b0["requires"]
    assert "params/budget_lock.yaml" in jobs["B0_ssv2_s2026"]["requires"]
    v1 = jobs["V1_ssv2_s916"]["requires"]
    assert {"params/ssv2_C.yaml", "params/ot_grad.yaml", "corpus_v/QC_PASS", "params/budget_lock.yaml"} <= set(v1)
    assert not any(r.startswith("run:B2") for r in v1)  # V1 does not wait for B2
    assert "params/budget_lock.yaml" not in jobs["B1_hmdb51_s916"]["requires"]
    assert jobs["B0_ssv2_s916"]["priority"] == 0 and jobs["B0_hmdb51_s916"]["priority"] == 0
    assert jobs["eval-closed_B0_ssv2_s916"]["requires"][0] == "run:B0_ssv2_s916:DONE"
    assert jobs["tune-C_ssv2_l0.2_t1"]["ot"]["lambda"] == 0.2
    assert jobs["A-M_ssv2_s916"]["ot"]["strict_col"] is True and jobs["A-O_ssv2_s916"]["ot"]["lambda"] == 0.0


def test_queue_claim_order_and_requirements(proj):
    from tapp import jobqueue as Q
    from tapp.runio import write_status

    Q.submit([{"id": "a", "priority": 5, "requires": [], "config": "x"},
              {"id": "b", "priority": 1, "requires": ["params/x.yaml"], "config": "x"},
              {"id": "c", "priority": 3, "requires": ["run:a:DONE"], "config": "x"},
              {"id": "d", "priority": 4, "requires": [], "config": "x"}])
    assert Q.claim(0, "w")["id"] == "d"           # b blocked by a file, c by a run
    (proj / "params").mkdir()
    (proj / "params/x.yaml").write_text("k: 1")
    assert Q.claim(0, "w")["id"] == "b"
    assert Q.claim(1, "w")["id"] == "a"
    assert Q.claim(1, "w") is None
    write_status(proj / "runs/a", "AWAIT_BUDGET")
    assert Q.claim(1, "w") is None                 # AWAIT_BUDGET does not satisfy :DONE
    write_status(proj / "runs/a", "DONE")
    assert Q.claim(1, "w")["id"] == "c"


def test_config_resolution(proj):
    from tapp.config import Unresolved, resolve_config
    from tapp.fileio import write_yaml
    from tapp.registry import build_jobs

    jobs = {j["run_id"]: j for j in build_jobs(("standard",))}
    cfg = jobs["V1_ssv2_s916"]
    with pytest.raises(Unresolved):
        resolve_config(cfg)
    write_yaml(proj / "params/budget_lock.yaml", {"ssv2_train_episodes": 20000})
    write_yaml(proj / "params/ssv2_C.yaml", {"selected": {"lambda": 0.05, "tau": 1.0}})
    write_yaml(proj / "params/ot_grad.yaml", {"k_grad": 30})
    r = resolve_config(cfg)
    assert r["train_episodes"] == 20000 and r["ot"]["lambda"] == 0.05 and r["ot"]["grad_iters"] == 30
    ao = resolve_config(jobs["A-O_ssv2_s916"])
    assert ao["ot"]["lambda"] == 0.0 and ao["ot"]["tau"] == 1.0


def test_schedule_simulation_and_verdict():
    from tapp.registry import build_jobs
    from tapp.schedule import build_sim_jobs, simulate, verdict

    calib = {"train": {ds: {"B0": 0.5, "C": 0.6, "A-M": 0.6, "V1": 0.65, "B3": 0.55} for ds in ("ssv2", "hmdb51")},
             "eval": {ds: {f"{f}_{k}": 0.15 for f in ("B0", "C") for k in ("T8", "T16", "r7a")} for ds in ("ssv2", "hmdb51")}}
    cfgs = build_jobs(("standard",))
    for E in (10000, 20000):
        jobs = simulate(build_sim_jobs(cfgs, calib, E))
        real = {j.id: j for j in jobs if j.kind != "event"}
        b0 = real["B0_ssv2_s916"]
        # every SSv2 formal job other than B0 seed 916 starts after the budget lock
        lock_t = real.get("B0_ssv2_s916#gate", b0).end
        for j in real.values():
            if j.id.endswith("_ssv2_s916") and j.kind == "train" and not j.id.startswith("B0_"):
                assert j.start >= lock_t - 1e-6
            if j.id.startswith("eval-closed_"):
                src = j.id[len("eval-closed_"):]
                assert j.start >= real[src].end - 1e-6
        assert len({j.gpu for j in real.values()}) == 2
        v = verdict(jobs, freeze=1e9, h0=0.0)
        assert v["ok"]


def test_metrics():
    from tapp.metrics import auroc, matching_entropy, oscr, paired_bootstrap, threshold_at_tpr

    assert auroc(np.array([0.9, 0.8, 0.1, 0.2]), np.array([1, 1, 0, 0])) == 1.0
    assert abs(oscr(np.array([0.9, 0.8]), np.array([1, 1]), np.array([0.1, 0.2])) - 1.0) < 1e-9
    r = paired_bootstrap(np.ones(100), np.zeros(100), n_boot=200)
    assert r["diff"] == 100.0 and r["lo"] == 100.0
    assert threshold_at_tpr(np.linspace(0, 1, 101), 0.95) == pytest.approx(0.05)
    P = np.full((7, 3), 1 / 21)
    assert matching_entropy(P, 3) == pytest.approx(1.0)
    P2 = np.zeros((7, 3))
    P2[:, 0] = 1 / 7
    assert matching_entropy(P2, 3) == pytest.approx(0.0, abs=1e-9)


@needs_clip
def test_init_files_rules(proj, monkeypatch):
    monkeypatch.setenv("CLIP_VIT_B16_PATH", str(clip_weights()))
    from make_inits import construct, zero_rule

    a = construct(916, "hmdb51", clip_weights()).trainable_state_dict()
    b = construct(916, "hmdb51", clip_weights()).trainable_state_dict()
    c = construct(2026, "hmdb51", clip_weights()).trainable_state_dict()
    assert all(torch.equal(a[k], b[k]) for k in a)          # same seed -> same tensors
    for k in a:
        if zero_rule(k):
            assert a[k].abs().max() == 0 and torch.equal(a[k], c[k])
        elif "D_fc1.weight" in k or ("task_adapter.D_fc2.weight" in k):
            assert not torch.equal(a[k], c[k])               # random parts differ across seeds
    assert any("task_adapter.D_fc2.weight" in k and a[k].abs().max() > 0 for k in a)


def test_all_methods_share_one_init_file_per_dataset_seed():
    from tapp.registry import build_jobs

    jobs = [j for j in build_jobs(("standard", "priority_ext", "other_ext")) if j["run_kind"] in ("train", "tune")]
    by = {}
    for j in jobs:
        by.setdefault((j["dataset"], j["seed"]), set()).add(j["init"])
    assert all(len(v) == 1 for v in by.values())
    assert by[("ssv2", 916)] == {"inits/ssv2_s916.pt"}
