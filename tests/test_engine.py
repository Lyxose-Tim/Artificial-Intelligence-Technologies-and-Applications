"""Resume / extension equivalence and run outputs with a tiny model on fake data (plan §9.7)."""
import torch

from conftest import write_fake_dataset
from tapp.config import base_config
from tapp.corpus import load_corpus
from tapp.data.episodes import make_manifest
from tapp.data.loader import EpisodeDataset
from tapp.engine import Trainer, setup_determinism
from tapp.fileio import read_json, read_jsonl
from tapp.models import TaskAdapterModel


def setup(proj, method="B0", ot=None):
    write_fake_dataset(proj)
    ann = proj / "data/hmdb51/annotations"
    mt = make_manifest("train_s916", "hmdb51", "train", ann / "train.txt", 30, 916, kind="train")
    mv = make_manifest("val", "hmdb51", "val", ann / "val.txt", 3, 11)
    kw = dict(frames_root=proj / "data/hmdb51/frames", image_size=32)
    tr = EpisodeDataset(mt, annotation=ann / "train.txt", train_aug=True, **kw)
    va = EpisodeDataset(mv, annotation=ann / "val.txt", **kw)
    cfg = base_config("t", "train", "hmdb51", method, 916)
    if ot:
        cfg["ot"].update(ot)
    cfg.update(num_workers=0, val_every=10, log_every=5, resume_every=5, lr=0.01)
    return cfg, tr, va


def model(seed=0):
    torch.manual_seed(seed)
    return TaskAdapterModel.build_tiny()


def test_resume_equals_continuous(proj):
    cfg, tr, va = setup(proj)
    corpus = load_corpus("hmdb51", "T0")
    setup_determinism(916)
    m1 = model()
    init = m1.trainable_state_dict()
    t1 = Trainer(dict(cfg, train_episodes=20), proj / "runs/a", torch.device("cpu"), model=m1, train_ds=tr, val_ds=va, corpus=corpus)
    t1.train()
    m2 = model()
    m2.load_trainable(init)
    t2 = Trainer(dict(cfg, train_episodes=10), proj / "runs/b", torch.device("cpu"), model=m2, train_ds=tr, val_ds=va, corpus=corpus)
    t2.train()
    m3 = model()  # fresh instance with wrong trainable values: everything must come from resume_state
    m3.load_trainable({k: torch.zeros_like(v) for k, v in init.items()})
    t3 = Trainer(dict(cfg, train_episodes=20), proj / "runs/b", torch.device("cpu"), model=m3, train_ds=tr, val_ds=va, corpus=corpus)
    r = t3.train()
    assert r["resumed"] and r["episodes_done"] == 20
    a, b = m1.trainable_state_dict(), m3.trainable_state_dict()
    diff = max((a[k].float() - b[k].float()).abs().max().item() for k in a)
    assert diff < 1e-5
    va1 = read_json(proj / "runs/a/val_history.json")
    vb = read_json(proj / "runs/b/val_history.json")
    assert [v["episode"] for v in va1] == [v["episode"] for v in vb] == [10, 20]


def test_train_seconds_include_final_validation(proj, monkeypatch):
    import tapp.engine as engine

    cfg, tr, va = setup(proj)
    offset = [0.0]
    real_time, real_validate = engine.time.time, engine.validate

    class Clock:  # wall clock that jumps 100 s during each validation
        @staticmethod
        def time():
            return real_time() + offset[0]

    seen = []

    def slow_validate(*a, **k):
        tm = read_json(proj / "runs/clock/timing.json")  # written before the validation starts
        seen.append((tm["episodes_done"], tm["val_episode"]))
        r = real_validate(*a, **k)
        offset[0] += 100.0
        return r

    monkeypatch.setattr(engine, "time", Clock)
    monkeypatch.setattr(engine, "validate", slow_validate)
    t = Trainer(dict(cfg, train_episodes=15), proj / "runs/clock", torch.device("cpu"), model=model(), train_ds=tr,
                val_ds=va, corpus=load_corpus("hmdb51", "T0"))
    t.train()  # validations at 10 and at the target 15
    assert t.state["train_seconds"] >= 200.0
    tm = read_json(proj / "runs/clock/timing.json")
    assert tm["train_seconds"] >= 200.0 and tm["val_episode"] == 15
    assert seen == [(10, 0), (15, 10)]  # pending validation visible to a budget decision reading in between


def test_outputs_and_logs(proj):
    cfg, tr, va = setup(proj, "B2", {"lambda": 0.2, "tau": 1.0, "grad_iters": 10})
    t = Trainer(dict(cfg, train_episodes=10), proj / "runs/c", torch.device("cpu"), model=model(), train_ds=tr,
                val_ds=va, corpus=load_corpus("hmdb51", "T0"))
    t.train()
    rd = proj / "runs/c"
    for f in ("best_trainable.pt", "last_trainable.pt", "resume_state.pt", "train_log.jsonl", "val_history.json", "timing.json"):
        assert (rd / f).exists(), f
    log = read_jsonl(rd / "train_log.jsonl")
    assert all(k in log[0] for k in ("loss", "acc_vis", "acc_sem", "acc_fused", "ot_iters_mean", "ot_row_res_max",
                                     "col_mass_max_mean", "sec_per_episode"))
    sd = torch.load(rd / "best_trainable.pt")
    assert set(sd) == set(t.model.trainable_names())  # trainable parameters only
