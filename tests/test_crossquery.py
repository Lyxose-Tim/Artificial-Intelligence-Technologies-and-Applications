"""Cross-query experiment: conditions, sampling rules, independence of the stage-2 model, command line."""
import ast
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))

from conftest import write_fake_dataset  # noqa: E402
from test_model import KEYS, inputs, make, tiny_corpus  # noqa: E402
from tapp import crossquery as X  # noqa: E402
from tapp.scoring.ot import OTConfig  # noqa: E402
from tapp.scoring.semantic import MethodSpec  # noqa: E402

SPECS = [MethodSpec("fixed"), MethodSpec("ot", ot=OTConfig(lam=0.2, tau=1.0, grad_iters=10))]
CPU = torch.device("cpu")


def independent():
    m = make()
    m.__class__ = X.IndependentQueryModel
    return m


def videos(n=60):
    x = torch.randn(n, 8, 3, 32, 32, generator=torch.Generator().manual_seed(5))
    return lambda ids, device: x[list(ids)].to(device)


def episode():
    comp = {s: {"classes": [0] * 4, "videos": [10 + 4 * i + j for j in range(4)]} for i, s in enumerate(X.SETS)}
    return {"i": 0, "classes": list(range(5)), "support": [[c] for c in range(5)], "query": [[5 + c] for c in range(5)],
            "companions": [comp] * 5}


@pytest.mark.parametrize("spec", SPECS)
def test_conditions_equal_the_formal_forward(spec):
    m, c, v, ep = make(), tiny_corpus(), videos(), episode()
    r = X.evaluate_episode(m, ep, KEYS, v, c, spec, CPU)
    assert set(r) == set(X.CONDITIONS)
    s, q = v(range(5), CPU), v(range(5, 10), CPU)

    def formal(queries, row):
        with torch.no_grad():
            return m(s, queries, KEYS, c, spec)["logits"][row].numpy()

    assert np.array_equal(r["base"]["fused"], formal(q, slice(None)))
    for k in range(5):
        assert np.allclose(r["single"]["fused"][k], formal(q[k:k + 1], 0), atol=1e-5)
        for name in X.SETS:
            x = torch.cat([q[k:k + 1], v(ep["companions"][k][name]["videos"], CPU)])
            assert np.allclose(r[name]["fused"][k], formal(x, 0), atol=1e-5)
    # both channels change the scores in this model, and Eq.13 cannot touch the visual branch
    for name in ("eq13_sep", "vit_sep", "single"):
        assert np.abs(r[name]["sem"] - r["base"]["sem"]).max() > 1e-6
    assert np.array_equal(r["eq13_sep"]["vis"], r["base"]["vis"])


def test_copies_of_the_target_equal_the_target_alone():
    m, (s, q) = make(), inputs()
    with torch.no_grad():
        one = m(s, q[:1], KEYS, tiny_corpus(), SPECS[0])["logits"][0]
        five = m(s, q[:1].repeat(5, 1, 1, 1, 1), KEYS, tiny_corpus(), SPECS[0])["logits"][0]
    assert torch.allclose(one, five, atol=1e-4)


def test_independent_model_ignores_companions_and_keeps_gradients():
    m, joint, (s, q) = independent(), make(), inputs()
    c = tiny_corpus()
    other = torch.cat([q[:1], inputs(seed=9)[1][1:]])
    with torch.no_grad():
        a, b = m(s, q, KEYS, c, SPECS[0])["logits"], m(s, other, KEYS, c, SPECS[0])["logits"]
        ja, jb = joint(s, q, KEYS, c, SPECS[0])["logits"], joint(s, other, KEYS, c, SPECS[0])["logits"]
    assert torch.equal(a[0], b[0]) and not torch.equal(ja[0], jb[0])
    grads = []
    for net in (m, joint):
        torch.nn.functional.cross_entropy(net(s, q, KEYS, c, SPECS[0])["logits"], torch.arange(5)).backward()
        grads.append({n: p.grad for n, p in net.named_parameters() if p.requires_grad and p.grad is not None})
    # the same parameters are trained (layers without adapters have none), Task-MSA adapters included
    assert set(grads[0]) == set(grads[1]) and any("task_adapter" in n for n in grads[0])
    assert all(torch.isfinite(g).all() for g in grads[0].values())


def test_transposed_layout_is_refused():
    with pytest.raises(ValueError):
        X.evaluate_episode(make(), episode(), KEYS, videos(), tiny_corpus(),
                           MethodSpec("fixed", score_layout="legacy_transposed"), CPU)


def small_annotation(root, n_cls=9, per=8):
    p = root / "val.txt"
    p.write_text("".join(f"v{c}_{i} {20 + i} {64 + c}\n" for c in range(n_cls) for i in range(per)))
    return p


def test_plan_sampling_rules(tmp_path):
    ann = small_annotation(tmp_path)
    plan = X.make_plan("ssv2", "val", ann, "val.txt", 30)
    assert plan == X.make_plan("ssv2", "val", ann, "val.txt", 30)
    assert plan["episodes"][:10] == X.make_plan("ssv2", "val", ann, "val.txt", 10)["episodes"]
    label = {v: 64 + v // 8 for v in range(72)}
    iid_repeats = 0
    for ep in plan["episodes"]:
        original = {v for g in ep["support"] + ep["query"] for v in g}
        for k, comp in enumerate(ep["companions"]):
            for s in X.SETS:
                vids, cls = comp[s]["videos"], comp[s]["classes"]
                assert len(set(vids)) == 4 and not original & set(vids) and [label[v] for v in vids] == cls
            assert comp["resample"]["classes"] == [c for j, c in enumerate(ep["classes"]) if j != k]
            assert set(comp["same"]["classes"]) == {ep["classes"][k]}
            assert not set(comp["outside"]["classes"]) & set(ep["classes"])
            assert set(comp["iid"]["classes"]) <= set(ep["classes"])
            iid_repeats += len(set(comp["iid"]["classes"] + [ep["classes"][k]])) < 5
    assert iid_repeats > 100                                  # P(all five distinct) = 4!/5^4 = 3.8%
    with pytest.raises(ValueError):
        X.make_plan("ssv2", "test", ann, "val.txt", 2)


def test_statistics_and_verdict():
    r = X.paired(np.full(50, -2.0))
    assert r == {"mean": -2.0, "lo": -2.0, "hi": -2.0}
    ci = lambda m, lo, hi: {"mean": m, "lo": lo, "hi": hi}  # noqa: E731
    assert X.verdict([ci(-2, -3, -1), ci(-1.6, -2.5, -0.5)], 1.5) == "dependent"
    assert X.verdict([ci(-2, -3, -1), ci(-1.0, -2.0, -0.2)], 1.5) == "undecided"
    assert X.verdict([ci(0.1, -0.8, 0.9), ci(-0.3, -1.2, 0.6)], 1.5) == "negligible"
    assert X.verdict([ci(-2, -3, -1)], 1.5) == "undecided"
    arr = {f"{c}_{b}": np.tile(np.eye(5), (6, 1, 1)) for c in ("base", "single") for b in X.BRANCHES}
    arr["single_fused"][:, 0] = np.eye(5)[1]                  # one of five targets becomes wrong
    s = X.summarize(arr)["contrasts"]
    assert list(s) == ["independence"] and abs(s["independence"]["fused"]["mean"] + 20) < 1e-9
    assert (s["independence"]["right_to_wrong"], s["independence"]["wrong_to_right"]) == (6, 0)


def test_trainer_accepts_the_independent_model(proj):
    from test_engine import setup
    from tapp.corpus import load_corpus
    from tapp.engine import Trainer

    cfg, tr, va = setup(proj)
    m = independent()
    before = m.trainable_state_dict()
    r = Trainer(dict(cfg, train_episodes=4, val_every=2), proj / "runs/iq", CPU, model=m, train_ds=tr, val_ds=va,
                corpus=load_corpus("hmdb51", "T0")).train()
    assert r["episodes_done"] == 4 and any(not torch.equal(before[k], v) for k, v in m.trainable_state_dict().items())


def test_command_line_end_to_end(proj, monkeypatch, capsys):
    import crossquery as cli
    from tapp.data.loader import EpisodeDataset
    from tapp.fileio import read_json, write_json, write_yaml

    monkeypatch.setitem(__import__("tapp.classnames", fromlist=["x"]).SPLIT_LABELS, "ssv2", {"val": (64, 71)})
    write_fake_dataset(proj, "ssv2", n_per_class=6, n_frames=8)
    monkeypatch.setattr(cli, "dataset", lambda m: EpisodeDataset(
        m, proj / "data/ssv2_small/frames", proj / m["annotation"], image_size=32))

    def tiny(cls, *a, **k):
        torch.manual_seed(0)                                  # the frozen weights must be the same in every call
        return cls.build_tiny()

    monkeypatch.setattr(cli.TaskAdapterModel, "build", classmethod(tiny))
    cli.main(["plan", "--episodes", "3"])
    with pytest.raises(SystemExit):
        cli.main(["plan", "--episodes", "3"])                 # never overwritten
    from tapp.data.episodes import make_manifest, save_manifest

    save_manifest(make_manifest("val", "ssv2", "val", proj / "data/ssv2_small/annotations/val.txt", 2, 1,
                                annotation_rel="data/ssv2_small/annotations/val.txt"), proj / "episodes/ssv2/val.json")
    base = dict(dataset="ssv2", method="B0", alignment="fixed", score_mode="frame_cos", score_layout="fixed", corpus="T0",
                adapter_depth=1, text_depth=1, clip_path=None, ot=None, sdtw=None, episodes={"val": "episodes/ssv2/val.json"})
    for rid, root, seed, extra in (("B0_ssv2_s916", "runs", 916, {}), ("B0_ssv2_s2026", "runs", 2026, {}),
                                   ("B0-IQ_ssv2_s916", "crossquery/runs", 916, {"query_encoding": "independent"})):
        d = proj / root / rid
        d.mkdir(parents=True)
        write_yaml(d / "config.resolved.yaml", {**base, "run_id": rid, "seed": seed, **extra})
        torch.save(make(seed).trainable_state_dict(), d / "last_trainable.pt")
        write_json(d / "val_history.json", [{"episode": 1, "acc_fused": -1.0}])
        with pytest.raises(SystemExit):                       # wrong logged accuracy: stops, writes nothing
            cli.main(["eval", "--run", rid, "--num-workers", "0", "--device", "cpu"])
        assert not (proj / "crossquery/eval" / rid).exists()
        got = [ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("reproduction")][-1]
        write_json(d / "val_history.json", [{"episode": 1, "acc_fused": ast.literal_eval(got.split(" ", 1)[1])["recomputed"]}])
        cli.main(["eval", "--run", rid, "--num-workers", "0", "--device", "cpu"])
    cli.main(["analyze"])
    s = read_json(proj / "crossquery/summary.json")
    assert set(s["runs"]["B0_ssv2_s916"]["contrasts"]) == set(X.CONTRASTS)
    assert set(s["runs"]["B0-IQ_ssv2_s916"]["accuracy"]) == {"single"}
    assert set(s["decision"]["B0"]) == set(X.PRIMARY) and set(s["stage2"]) == {"916"}
