"""Frame sampling, manifests, loaders, run-kind isolation (plan §9.7)."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from conftest import write_fake_dataset
from tapp.config import ManifestAccessError, check_manifest_access
from tapp.data.episodes import load_manifest, make_manifest, manifest_video_order, save_manifest
from tapp.data.loader import EpisodeDataset, FrameProtocol, make_loader
from tapp.data.sampling import speed_frame_ids, trunc_frame_ids
from tapp.data.sampling import test_frame_ids as center_frame_ids

OFFICIAL = Path(__file__).resolve().parent.parent / "third_party" / "task_adapter_pp_official"


def official_test_ids(num_frames, T):
    tick = num_frames / float(T)
    return list(np.array([int(tick / 2.0 + tick * x) for x in range(T)]) + 1)


@pytest.mark.parametrize("T", [8, 16])
def test_speed_p1_equals_official(T):
    for n in range(1, 1500):
        assert speed_frame_ids(n, T, 1.0) == official_test_ids(n, T) == center_frame_ids(n, T)


def test_speed_changes_frames_and_bounds():
    ids = speed_frame_ids(100, 8, 2.0)
    assert ids != center_frame_ids(100, 8)
    for p in (0.5, 0.75, 4 / 3, 2.0):
        for n in (1, 5, 37, 300):
            f = speed_frame_ids(n, 8, p)
            assert all(1 <= x <= n for x in f)
            assert f == sorted(f)
            assert f[0] == min(max(math.floor((0.5 / 8) ** p * n) + 1, 1), n)


def test_truncation_intervals():
    n = 101
    for mode, (lo, hi) in {"first75": (1, 75), "first50": (1, 50), "last75": (27, 101), "last50": (52, 101)}.items():
        ids = trunc_frame_ids(n, 8, mode)
        assert lo <= min(ids) and max(ids) <= hi, (mode, ids)


def _manifest(proj, kind="train", n=6, seed=916, split="train"):
    ann = proj / "data" / "hmdb51" / "annotations" / f"{split}.txt"
    return make_manifest(f"{'train_s' + str(seed) if kind == 'train' else kind}", "hmdb51", split, ann, n, seed,
                         kind=kind, annotation_rel=f"data/hmdb51/annotations/{split}.txt")


def test_manifest_determinism_and_prefix_stability(proj):
    write_fake_dataset(proj)
    a = _manifest(proj, n=6)
    b = _manifest(proj, n=3)
    assert a["episodes"][:3] == b["episodes"]  # episode i does not depend on the number of episodes
    p = proj / "episodes" / "hmdb51" / "train_s916.json"
    h = save_manifest(a, p)
    assert (p.parent / "train_s916.json.sha256").read_text().startswith(h)
    assert load_manifest(p) == a


def test_r7a_unknowns_outside_support(proj):
    write_fake_dataset(proj)
    m = make_manifest("r7a_val", "hmdb51", "val", proj / "data/hmdb51/annotations/val.txt", 20, 14, kind="r7a")
    from tapp.data.episodes import read_annotation

    rows = read_annotation(proj / "data/hmdb51/annotations/val.txt")
    for ep in m["episodes"]:
        assert len(ep["unknown"]) == 5
        assert not set(ep["unknown_classes"]) & set(ep["classes"])
        assert all(rows[v][2] not in ep["classes"] for v in ep["unknown"])
        assert len(set(ep["unknown_classes"])) <= 5


def test_loader_same_frames_and_crops_for_any_workers_and_methods(proj):
    write_fake_dataset(proj)
    m = _manifest(proj, n=3)
    kw = dict(frames_root=proj / "data/hmdb51/frames", annotation=proj / "data/hmdb51/annotations/train.txt",
              train_aug=True, image_size=32)
    d1 = EpisodeDataset(m, **kw)
    d2 = EpisodeDataset(m, **kw)
    out0 = [b for b in make_loader(d1, num_workers=0, pin_memory=False)]
    out2 = [b for b in make_loader(d2, num_workers=2, pin_memory=False)]
    for a, b in zip(out0, out2):
        assert torch.equal(a["support"], b["support"]) and torch.equal(a["query"], b["query"])
        assert a["frames"] == b["frames"]
    # the manifest frame ids are used for T = 8
    assert out0[0]["frames"] == m["episodes"][0]["frames"]


def test_loader_r6_protocols_change_queries_only(proj):
    write_fake_dataset(proj, n_frames=40)
    m = make_manifest("r6", "hmdb51", "test", proj / "data/hmdb51/annotations/test.txt", 2, 13, kind="closed")
    kw = dict(frames_root=proj / "data/hmdb51/frames", annotation=proj / "data/hmdb51/annotations/test.txt", image_size=32)
    clean = EpisodeDataset(m, **kw)[0]
    sp = EpisodeDataset(m, protocol=FrameProtocol("speed", p=2.0), **kw)[0]
    t16 = EpisodeDataset(m, protocol=FrameProtocol("base", T=16), **kw)[0]
    assert sp["frames"][:5] == clean["frames"][:5]           # support untouched
    assert sp["frames"][5:] != clean["frames"][5:]           # queries changed
    assert t16["support"].shape[1] == 16 and t16["query"].shape[1] == 16


def test_run_kind_isolation():
    check_manifest_access("tune", "train_s916")
    check_manifest_access("tune", "val")
    for bad in ("test", "r6", "r7a_val", "r7a_test", "r7b_ssv2_to_hmdb51"):
        with pytest.raises(ManifestAccessError):
            check_manifest_access("tune", bad)
        with pytest.raises(ManifestAccessError):
            check_manifest_access("train", bad)
    check_manifest_access("eval", "test")
    check_manifest_access("eval", "r7b_ssv2_to_hmdb51_nooverlap")


def test_r7a_loader_unknown_labels_and_text(proj):
    write_fake_dataset(proj)
    m = make_manifest("r7a_val", "hmdb51", "val", proj / "data/hmdb51/annotations/val.txt", 2, 14, kind="r7a")
    b = EpisodeDataset(m, proj / "data/hmdb51/frames", proj / "data/hmdb51/annotations/val.txt", image_size=32)[0]
    assert b["query"].shape[0] == 10 and b["support"].shape[0] == 5
    assert b["y"].tolist() == [0, 1, 2, 3, 4, -1, -1, -1, -1, -1]
    from tapp.classnames import class_key

    # text / prototypes come only from the 5 known classes
    assert b["class_keys"] == [class_key("hmdb51", c) for c in m["episodes"][0]["classes"]]
    assert not set(b["unknown_classes"]) & set(b["classes"])
