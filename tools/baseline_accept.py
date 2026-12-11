"""Baseline acceptance on real data and weights (plan §9.7, part of step ①).

    python tools/baseline_accept.py --dataset ssv2 [--gpu 0]

Checks: split / label / corpus-key consistency; CLIP loading (missing keys = adapters and
temporal_embedding only; frozen tensors equal the CLIP file); 10 training steps change trainable and
not frozen parameters; output shapes; query permutation (B0 invariant, B0-T not); small-sample
overfitting on an independent instance (8 fixed episodes x 100 steps); three branch accuracies logged.
Report: $PROJ/reports/baseline_accept_<ds>.json.
"""
from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--overfit-steps", type=int, default=100)
    args = ap.parse_args()
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(args.gpu))
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    import numpy as np
    import torch

    from tapp import paths
    from tapp.classnames import CLASSNAMES, SPLIT_LABELS, canonical_dataset
    from tapp.config import base_config, method_spec
    from tapp.corpus import load_corpus
    from tapp.data.episodes import load_manifest, read_annotation
    from tapp.data.loader import EpisodeDataset
    from tapp.engine import Trainer, build_model, episode_forward, setup_determinism
    from tapp.fileio import read_jsonl, write_json
    from tapp.models.text_adapter import clip_encode_text_adapter, encode_text
    from tapp.models.vit_adapter import VisionTransformer

    ds = canonical_dataset(args.dataset)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rep: dict = {"dataset": ds}

    # 1. split / labels / corpus keys
    corpus = load_corpus(ds, "T0")
    errs = []
    for split, (lo, hi) in SPLIT_LABELS[ds].items():
        rows = read_annotation(paths.annotation_file(ds, split))
        labs = sorted({r[2] for r in rows})
        if labs != list(range(lo, hi + 1)):
            errs.append(f"{split}: labels {labs[:3]}..{labs[-3:]} != {lo}..{hi}")
        for name, _, lab in rows:
            key = CLASSNAMES[ds][lab]
            if key not in corpus.stages:
                errs.append(f"{split}: corpus has no key {key!r}")
            if ds == "hmdb51" and f"_{key.replace(' ', '_')}_" not in f"_{name}_":
                errs.append(f"{split}: {name} does not contain class {key!r}")
    if ds == "ssv2":  # CMN class name of every video <-> smsm_c[label]
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from prepare_data import default_cmn_dir

        cmn = {}
        for split in ("train", "val", "test"):
            for line in (default_cmn_dir() / f"{split}.list").read_text(encoding="utf-8").splitlines():
                if line.strip():
                    cls, vid = line.strip().rsplit("/", 1)
                    cmn[vid] = cls.lower()
        for split in ("train", "val", "test"):
            for name, _, lab in read_annotation(paths.annotation_file(ds, split)):
                if cmn.get(name) != CLASSNAMES[ds][lab]:
                    errs.append(f"{split}: {name} CMN class {cmn.get(name)!r} != {CLASSNAMES[ds][lab]!r}")
    rep["labels"] = {"errors": errs[:50], "PASS": not errs}

    # 2. CLIP loading
    clip_path = paths.clip_path()
    ck = torch.jit.load(str(clip_path), map_location="cpu")
    vit = VisionTransformer(224, 16, 768, 12, 12, 512, 6 if ds == "ssv2" else 2)
    r = vit.load_state_dict(ck.visual.state_dict(), strict=False)
    bad_missing = [k for k in r.missing_keys if "adapter" not in k and "temporal_embedding" not in k]
    vis_equal = all(torch.equal(vit.state_dict()[k], v.float()) for k, v in ck.visual.state_dict().items())
    txt = clip_encode_text_adapter(clip_path, 2 if ds == "ssv2" else 8)
    tsd = {k: v for k, v in ck.state_dict().items() if "visual" not in k
           and k not in ("input_resolution", "context_length", "vocab_size")}
    own = txt.state_dict()
    txt_missing = [k for k in own if k not in tsd and "adapter" not in k]
    txt_unexpected = [k for k in tsd if k not in own]
    txt_equal = all(torch.equal(own[k], v.to(own[k].dtype)) for k, v in tsd.items() if k in own)
    rep["clip_loading"] = {"vision_unexpected": list(r.unexpected_keys), "vision_bad_missing": bad_missing,
                           "vision_frozen_equal": vis_equal, "text_bad_missing": txt_missing,
                           "text_unexpected": txt_unexpected, "text_frozen_equal": txt_equal,
                           "PASS": not r.unexpected_keys and not bad_missing and vis_equal and not txt_missing
                           and not txt_unexpected and txt_equal}
    del vit, txt, ck

    # 3. 10 training steps, shapes, logged branches
    setup_determinism(916)
    cfg = base_config("baseline_accept", "train", ds, "B0", 916)
    cfg.update(train_episodes=10, val_every=10, log_every=5, num_workers=4)
    mt = load_manifest(paths.resolve(cfg["episodes"]["train"]))
    mv = load_manifest(paths.resolve(cfg["episodes"]["val"]))
    tr = EpisodeDataset(mt, paths.frames_root(ds), paths.resolve(mt["annotation"]), train_aug=True, count=10)
    va = EpisodeDataset(mv, paths.frames_root(ds), paths.resolve(mv["annotation"]), count=4)
    with tempfile.TemporaryDirectory() as tmp:
        t = Trainer(cfg, Path(tmp), dev, train_ds=tr, val_ds=va)
        names = set(t.model.trainable_names())
        b_tr = {n: p.detach().clone() for n, p in t.model.named_parameters() if n in names}
        b_fr = {n: p.detach().clone() for n, p in t.model.named_parameters() if n not in names}
        t.train()
        dnorm = sum(float((p.detach() - b_tr[n]).norm()) for n, p in t.model.named_parameters() if n in names)
        fr_same = all(torch.equal(p.detach(), b_fr[n]) for n, p in t.model.named_parameters() if n not in names)
        log = read_jsonl(Path(tmp) / "train_log.jsonl")
        branches = all(all(k in rec for k in ("acc_vis", "acc_sem", "acc_fused")) for rec in log) and bool(log)
        model = t.model.eval()
        batch = va[0]
        spec = method_spec(cfg)
        with torch.no_grad():
            o = episode_forward(model, batch, corpus, spec, dev)
            shapes = {k: list(o[k].shape) for k in ("vis", "sem", "logits")}
            # 4. query permutation
            perm = torch.randperm(batch["query"].shape[0])
            inv = torch.argsort(perm)
            bp = dict(batch, query=batch["query"][perm])
            op = episode_forward(model, bp, corpus, spec, dev)
            b0_diff = float((op["logits"][inv] - o["logits"]).abs().max())
            b0_same_pred = bool(torch.equal(op["logits"][inv].argmax(1), o["logits"].argmax(1)))
            spec_t = method_spec(dict(cfg, score_layout="legacy_transposed"))
            ot_ = episode_forward(model, batch, corpus, spec_t, dev)
            otp = episode_forward(model, bp, corpus, spec_t, dev)
            b0t_diff = float((otp["logits"][inv] - ot_["logits"]).abs().max())
        nq = batch["query"].shape[0]
        rep["training_10_steps"] = {"trainable_delta_norm": dnorm, "frozen_unchanged": fr_same,
                                    "branches_logged": branches, "PASS": dnorm > 0 and fr_same and branches}
        rep["shapes"] = {**shapes, "PASS": all(s == [nq, 5] for s in shapes.values())}
        rep["query_permutation"] = {"B0_max_logit_diff": b0_diff, "B0_same_predictions": b0_same_pred,
                                    "B0T_max_logit_diff": b0t_diff,
                                    "PASS": b0_same_pred and b0_diff < 1e-4 and b0t_diff > 1e-4}
        del t, model

    # 5. small-sample overfitting, independent instance (discarded afterwards)
    setup_determinism(916)
    m = build_model(cfg, dev)
    eps = [tr[i] for i in range(8)]
    opt = torch.optim.SGD([p for p in m.parameters() if p.requires_grad], lr=cfg["lr"])
    lf = torch.nn.CrossEntropyLoss()
    losses = []
    spec = method_spec(cfg)
    for step in range(args.overfit_steps):
        b = eps[step % 8]
        o = episode_forward(m, b, corpus, spec, dev)
        loss = lf(o["logits"], b["y"].to(dev))
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    first, last = float(np.mean(losses[:8])), float(np.mean(losses[-8:]))
    rep["overfit"] = {"loss_first8": first, "loss_last8": last, "PASS": last < 0.8 * first}
    del m
    rep["PASS"] = all(v.get("PASS", True) for v in rep.values() if isinstance(v, dict))
    out = paths.proj("reports", f"baseline_accept_{ds}.json")
    write_json(out, rep)
    for k, v in rep.items():
        print(k, v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items() if kk != "errors"})
    sys.exit(0 if rep["PASS"] else 1)


if __name__ == "__main__":
    main()
