"""CPU-only tests with generated inputs. No archived videos or held-out examples required."""
import os
import sys
from dataclasses import replace

import numpy as np
import pytest
import torch

from tapp import numerics
from tapp.ablations import design, experiments, fusion, numerical, runner, sensitivity as e2
from tapp.ablations.common import METHODS, VARIANTS, arrays, save
from tapp.ablations.statistics import did, interaction, paired
from tapp.config import base_config, method_spec
from tapp.registry import build_jobs
from tapp.scoring.ot import OTConfig, solve
from tools.posthoc import alignment_variants


def test_design_and_original_matrix():
    jobs = build_jobs()
    base = base_config("A-M_ssv2_s916", "train", "ssv2", "A-M")
    base["ot"].update({"lambda": .2, "tau": 1., "grad_iters": 50})
    aom = design.derive(base, "A-OM")
    assert method_spec(aom).ot == numerical.AOM
    assert numerical.AOM.rho == 1 and base["ot"]["lambda"] == .2
    assert aom["train_episodes_max"] == aom["train_episodes"] == 10000
    assert aom["init"] == base["init"] and aom["episodes"] == base["episodes"]
    for method in METHODS:
        cfg = base_config("b", "train", "ssv2", "B2", 2026)
        cfg["ot"].update({"lambda": .2, "tau": 1., "grad_iters": 50})
        if method != "B2":
            ot = method_spec(design.derive(cfg, method)).ot
            assert ot.strict_col == (method in ("A-M", "A-OM"))
            assert ot.lam == (.2 if method == "A-M" else 0)
    assert len(jobs) == 65 and jobs == build_jobs() and len(numerics.method_grid()) == 8
    assert not any(row.get("method") == "A-OM" for row in jobs)
    for m in ("B2", "A-O", "A-M"):
        old = base_config("x", "train", "ssv2", m)["ot"]
        assert old["lambda"] == (0 if m == "A-O" else "from_params")
        assert old["strict_col"] == (m == "A-M") and old["grad_iters"] == "from_ot_grad"


def test_aom_gradient_and_gate():
    c = numerics.synthetic(3, 7, 3, 310) * .2
    p, _ = solve(c, numerical.AOM)
    assert (p.sum(2) - 1 / 7).abs().max() < 1e-9
    assert (p.sum(1) - 1 / 3).abs().max() < 1e-6
    rec = dict(n=3, **numerical.cell(c))
    assert numerical.passes(rec)
    for change in (dict(hit_max=True), dict(max_grad_rel=.011), dict(ref_fail=1),
                   dict(max_dP=float("nan")), dict(col_res=1e-6), dict(finite=False)):
        assert not numerical.passes({**rec, **change})
    with pytest.raises(ValueError):
        numerical.gate({"PASS": False, "cells": []})


def variants():
    rng = torch.Generator().manual_seed(8)
    c = torch.rand(5, 5, 7, 3, generator=rng) * .15
    vis = torch.rand(5, 5, generator=rng)
    cfg = OTConfig(grad_iters=50)
    ref = alignment_variants(c, vis, torch.tensor([3] * 5), cfg)
    return c, vis, cfg, ref


def test_scale_affects_cost_only():
    c, v, cfg, ref = variants()
    for alpha, variant in ((1., "own"), (0., "constref")):
        p, sem, f, _ = e2.score(c, v, cfg, alpha)
        for got, want in zip((p.float(), sem, f), ref[variant]):
            torch.testing.assert_close(got, want, atol=1e-7, rtol=0)
        assert sem.abs().sum() > 0
    low = replace(cfg, eps=.01)
    p, sem, _, info = e2.score(c, v, low, 4.)
    assert not info.hit_max and torch.isfinite(p).all()
    assert torch.equal(sem, (p.float() * c).sum((-1, -2)))
    assert cfg.eps == .05 and low.rho == 1 / 1.01 and p.dtype == torch.float64


def test_alignment_metrics():
    a = np.eye(3) / 3
    b = np.roll(a, 1, axis=0)
    assert e2.tv(a, b) == pytest.approx(1)
    assert e2.tv(a, a) == e2.entropy(a) == 0
    assert e2.entropy(np.full((7, 3), 1 / 21)) == pytest.approx(1)


def test_tiny_model_cache_and_all_cells(tmp_path):
    from tapp.models import TaskAdapterModel
    from tapp.corpus import Corpus
    from tapp.engine import setup_determinism
    setup_determinism(916)
    keys = list("abcde")
    corpus = Corpus("T0", "ssv2", {k: [k + str(i) for i in range(3)] for k in keys})
    b = dict(support=torch.randn(5, 8, 3, 32, 32), query=torch.randn(5, 8, 3, 32, 32),
             class_keys=keys, episode=0, y=torch.arange(5), frames=[[1] * 8] * 10)
    cfg = base_config("b", "train", "ssv2", "B2")
    cfg["ot"].update({"lambda": .2, "tau": 1., "grad_iters": 50})
    model = TaskAdapterModel.build_tiny().eval()
    z = experiments.encode(model, cfg, [b], corpus, torch.device("cpu"))
    assert z["C"].shape == (1, 5, 5, 7, 3)
    ot = method_spec(cfg).ot
    v = alignment_variants(*(torch.from_numpy(z[k][0]) for k in ("C", "vis", "n_stages")), ot)
    ref = dict(y=z["y"], episode=z["episode"], vis=z["vis"], P_own=z["P"])
    for name, (_, s, f) in v.items():
        ref[name + "_sem"] = s.numpy()[None]
        ref[name + "_fused"] = f.numpy()[None]
    result = e2.analyze(z, ref, ot, "cpu", tmp_path, repeats=10)
    assert len(result["cells"]) == 20
    assert all(r["alignment"]["true_pairs"]["n"] == 5 for r in result["cells"].values())
    assert result["controls"]["own"]["max_abs_fused"] == 0
    assert e2.replicated(dict(result["controls"]["own"], max_abs_fused=1e-7))
    assert not e2.replicated(dict(result["controls"]["own"], vis_changed=1))
    assert not e2.replicated({"convergence": {"valid": False}})
    assert all(r["alignment"]["all_pairs"]["n"] == 25 for r in result["cells"].values())


def test_fusion_and_scale():
    _, vis, _, ref = variants()
    z = dict(y=np.arange(5)[None], episode=np.array([0]), vis=vis.numpy()[None])
    for name, (_, s, f) in ref.items():
        z[name + "_sem"] = s.numpy()[None]
        z[name + "_fused"] = f.numpy()[None]
    report, raw, per = fusion.analyze(z, repeats=20)
    assert len(report["cells"]) == 60
    for variant in VARIANTS:
        assert np.array_equal(raw["mul/" + variant + "/scores"], z[variant + "_fused"])
        for rule in ("add", "norm"):
            for b, key in ((0, "vis"), (1, variant + "_sem")):
                f = raw[f"{rule}_{b:.2f}/{variant}/scores"]
                assert np.array_equal(f.argmax(-1), z[key].argmax(-1))
    assert per["mul/own_minus_constref_did_pp"][0] == 0
    x = np.array([[0., 0., 0.], [0., 1e-14, 2e-14], [1., 2., 3.]])
    assert fusion.scale(x)["zero"] == fusion.scale(x)["near_zero"] == 1
    np.testing.assert_allclose(fusion.standardize(x), [[0]*3, [-.01, 0, .01],
                               [-np.sqrt(1.5), 0, np.sqrt(1.5)]], atol=1e-12)
    z["uniform_fused"] = z["uniform_fused"] + 1
    with pytest.raises(ValueError):
        fusion.analyze(z, repeats=5)


def test_direct_contrasts_and_paired_indices():
    a, b, c, d = np.array([[60, 50], [40, 40], [55, 40], [45, 50]])
    effect = interaction(a, b, c, d)["interaction"]
    assert effect.tolist() == [10, 20] and np.array_equal(effect, did(a, b, c, d))
    data = dict(x=effect, y=-effect)
    r = paired(data)
    assert paired(data) == r
    idx = np.random.default_rng(0).integers(0, 2, (10000, 2))
    assert np.percentile(effect[idx].mean(1), [2.5, 97.5]).tolist() == [r["x"]["lo"], r["x"]["hi"]]
    assert r["x"]["lo"] == -r["y"]["hi"]
    scores = {}
    for i, method in enumerate(METHODS):
        f = np.tile(np.eye(5), (2, 1, 1))
        if i == 3:
            f[:, 1, :] = 0
        scores[method] = dict(vis=f, sem=f, fused=f, episode=np.arange(2), y=np.tile(np.arange(5), (2, 1)))
    stats, _ = experiments.factorial(scores, 50)
    assert stats["fused/interaction_pp"]["mean"] == -20
    scores["B2"]["episode"] = np.array([1, 0])
    with pytest.raises(ValueError):
        experiments.factorial(scores)


def test_cache_integrity(tmp_path):
    from tapp.fileio import sha256_file
    f = tmp_path / "features.npz"
    arrays(f, C=np.zeros(1))
    save(tmp_path / "meta.json", dict(sha256=sha256_file(f), signature={"checkpoint": "a"}))
    assert "C" in experiments.read_cache(tmp_path, {"checkpoint": "a"})
    with pytest.raises(ValueError):
        experiments.read_cache(tmp_path, {"checkpoint": "b"})
    with pytest.raises(FileExistsError):
        arrays(f, C=np.ones(1))
    f.write_bytes(b"corrupted")
    with pytest.raises(ValueError):
        experiments.read_cache(tmp_path, {"checkpoint": "a"})


def test_isolation_and_dry_run(proj, monkeypatch):
    monkeypatch.delenv("PROJ", raising=False)
    args = ["train", "--batch", "abc", "--run", "A-OM_ssv2_s916", "--gpu", "0"]
    assert runner.main(args) == 0
    assert runner.main(args + ["--dry-run"]) == 0
    assert not (proj / "ablations").exists()
    key, deps = runner.plan(runner.parse(args))
    assert key == "runs/A-OM_ssv2_s916" and "numerics" in deps
    assert runner.plan(runner.parse(["e1", "--batch", "x", "--gpu", "0"]))[0] == "E1/val_s916"
    for s in ("../runs", "/tmp", "..", "queue/x"):
        with pytest.raises(ValueError):
            runner.main(["e4", "--batch", s])
    with pytest.raises(ValueError):
        runner.main(["e4", "--batch", "abc", "--closed-test"])
    monkeypatch.setenv("PROJ", str(proj / "other"))
    with pytest.raises(ValueError):
        runner.main(args)
    monkeypatch.delenv("PROJ")
    monkeypatch.setenv("PROJ", "..")
    with pytest.raises(ValueError):
        runner.main(args)
    monkeypatch.delenv("PROJ")
    monkeypatch.setattr(runner, "revision", lambda: "test")
    old = proj / "ablations/abc/E4"
    old.mkdir(parents=True)
    (old / "keep").write_text("preserved")
    with pytest.raises(ValueError):
        runner.main(["e4", "--batch", "abc", "--execute"])
    assert (old / "keep").read_text() == "preserved"
    with pytest.raises(FileNotFoundError):
        runner.main(args + ["--execute"])


def test_exit_code_and_log(tmp_path):
    cmd = [sys.executable, "-c", "print('failed');raise SystemExit(4)"]
    assert runner.supervise(cmd, tmp_path, os.environ.copy()) == 4
    assert (tmp_path / "exit.rc").read_text().strip() == "4"
    assert "failed" in (tmp_path / "stdout.log").read_text()


def test_tiny_training_checkpoint_and_d7(proj):
    """Trainer integration, only two synthetic episodes. No real dataset."""
    from tapp.corpus import Corpus
    from tapp.engine import Trainer, setup_determinism
    from tapp.models import TaskAdapterModel

    setup_determinism(916)
    keys = list("abcde")
    corpus = Corpus("T0", "ssv2", {k: [k + str(i) for i in range(3)] for k in keys})
    b = dict(support=torch.randn(5, 8, 3, 32, 32), query=torch.randn(5, 8, 3, 32, 32),
             class_keys=keys, episode=0, y=torch.arange(5), frames=[[1] * 8] * 10)
    original = base_config("A-M_ssv2_s916", "train", "ssv2", "A-M")
    original["ot"].update({"lambda": .2, "tau": 1., "grad_iters": 50})
    cfg = design.derive(original, "A-OM")
    cfg.update(num_workers=0, train_episodes=2, val_every=1)
    out = proj / "ablations/example/runs" / cfg["run_id"]
    trainer = Trainer(cfg, out, torch.device("cpu"), model=TaskAdapterModel.build_tiny(),
                      train_ds=[b, b], val_ds=[b], corpus=corpus)
    assert trainer.train()["episodes_done"] == 2
    h = trainer.state["val_history"]
    assert trainer.state["best"]["episode"] == max(h, key=lambda v: (v["acc_fused"], v["episode"]))["episode"]
    assert all((out / (ck + "_trainable.pt")).is_file() for ck in ("best", "last"))
    assert not (proj / "runs").exists() and not (proj / "queue").exists()


def test_uuid_allocation(monkeypatch):
    ids = ["GPU-00000001-1111-2222-3333-123456789012", "GPU-00000002-1111-2222-3333-123456789012"]
    monkeypatch.setattr(runner.subprocess, "check_output",
                        lambda *a, **kw: f"0, {ids[0]}\n1, {ids[1]}\n")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    assert runner.cards() == {"0": ids[0], "1": ids[1]}
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    with pytest.raises(ValueError):
        runner.cards()


def test_receipt_rejects_mutation(tmp_path):
    batch = tmp_path / "ablations/abc"
    folder, log, receipt = runner.job_paths(batch, "numerics")
    for d in (folder, log, receipt.parent):
        d.mkdir(parents=True)
    (log / "exit.rc").write_text("0")
    save(log / "input_hashes.json", {"dependencies": {}})
    save(folder / "report.json", {"PASS": True})
    save(receipt, dict(key="numerics", commit="abc", rc=0,
                       outputs=runner.hashes(folder), logs=runner.hashes(log)))
    assert runner.verify(batch, "numerics", "abc")["rc"] == 0
    with pytest.raises(ValueError):
        runner.verify(batch, "numerics", "other")
    (folder / "report.json").write_text("{}")
    with pytest.raises(ValueError):
        runner.verify(batch, "numerics", "abc")
