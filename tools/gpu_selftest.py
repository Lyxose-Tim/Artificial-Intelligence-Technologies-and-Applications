"""Per-GPU self test on real data (env doc §3.4 step 2; plan §9.5 step ①).

    python tools/gpu_selftest.py --gpu 0 --dataset hmdb51
    python tools/gpu_selftest.py --gpu 1 --dataset ssv2_small

For B0 and C (C in *test mode*: full unroll from f = g = 0, max 1,000 iterations; ot_grad.yaml is not
read): 2 real training episodes -> forward -> backward -> SGD step (trainable parameters change, frozen
ones do not) -> save -> reload into a fresh instance gives identical outputs -> resume from the
resume state and train 1 more episode. Report: $PROJ/reports/gpu_selftest_gpu<N>_<ds>.json.
"""
from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--num-workers", type=int, default=2)
    args = ap.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    import torch

    from tapp import paths
    from tapp.classnames import canonical_dataset
    from tapp.config import base_config
    from tapp.data.episodes import load_manifest
    from tapp.data.loader import EpisodeDataset
    from tapp.engine import Trainer, build_model, episode_forward, setup_determinism
    from tapp.fileio import write_json

    ds = canonical_dataset(args.dataset)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    report = {"gpu": args.gpu, "dataset": ds, "device": str(dev),
              "device_name": torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu", "checks": {}}
    ok_all = True
    for method in ("B0", "C"):
        setup_determinism(916)
        cfg = base_config(f"selftest_{method}", "train", ds, "B0" if method == "B0" else "B2", 916)
        if method == "C":
            cfg["ot"].update({"lambda": 0.2, "tau": 1.0, "grad_iters": "full"})  # test mode
        cfg.update(train_episodes=2, val_every=2, log_every=1, num_workers=args.num_workers, prefetch_factor=2)
        mt = load_manifest(paths.resolve(cfg["episodes"]["train"]))
        mv = load_manifest(paths.resolve(cfg["episodes"]["val"]))
        tr = EpisodeDataset(mt, paths.frames_root(ds), paths.resolve(mt["annotation"]), train_aug=True, count=3)
        va = EpisodeDataset(mv, paths.frames_root(ds), paths.resolve(mv["annotation"]), count=1)
        with tempfile.TemporaryDirectory() as tmp:
            rd = Path(tmp)
            trainer = Trainer(cfg, rd, dev, train_ds=tr, val_ds=va)
            m = trainer.model
            train_names = set(m.trainable_names())
            before_tr = {n: p.detach().clone() for n, p in m.named_parameters() if n in train_names}
            frozen_sum = {n: float(p.detach().double().sum()) for n, p in m.named_parameters() if n not in train_names}
            res = trainer.train()
            changed = sum(int(not torch.equal(before_tr[n], p.detach())) for n, p in m.named_parameters() if n in train_names)
            frozen_ok = all(float(p.detach().double().sum()) == frozen_sum[n] for n, p in m.named_parameters()
                            if n not in train_names)
            finite = all(torch.isfinite(p).all() for p in m.parameters())
            # reload into a fresh instance
            m.eval()
            batch = va[0]
            with torch.no_grad():
                o1 = episode_forward(m, batch, trainer.corpus, trainer.spec, dev)
                m2 = build_model(cfg, dev)
                m2.load_trainable(torch.load(rd / "last_trainable.pt", map_location="cpu"))
                m2.eval()
                o2 = episode_forward(m2, batch, trainer.corpus, trainer.spec, dev)
            same = float((o1["logits"] - o2["logits"]).abs().max())
            # resume: 1 more episode
            cfg3 = dict(cfg, train_episodes=3)
            t3 = Trainer(cfg3, rd, dev, model=m2, train_ds=tr, val_ds=va, corpus=trainer.corpus)
            r3 = t3.train()
            chk = {"episodes_done_first": res["episodes_done"], "trainable_tensors_changed": changed,
                   "frozen_unchanged": frozen_ok, "params_finite": bool(finite), "reload_max_logit_diff": same,
                   "resumed": r3["resumed"], "episodes_done_after_resume": r3["episodes_done"],
                   "peak_memory_gb": torch.cuda.max_memory_allocated() / 2**30 if dev.type == "cuda" else 0.0}
            if method == "C":
                aux = o1["aux"].get("ot", [])
                chk["ot_test_mode_iters"] = [a["iters"] for a in aux]
                chk["ot_hit_max"] = any(a["hit_max"] for a in aux)
            passed = (res["episodes_done"] == 2 and changed > 0 and frozen_ok and finite and same <= 1e-5
                      and r3["resumed"] and r3["episodes_done"] == 3)
            chk["PASS"] = passed
            ok_all &= passed
            report["checks"][method] = chk
            print(method, chk)
    report["PASS"] = ok_all
    out = paths.proj("reports", f"gpu_selftest_gpu{args.gpu}_{ds}.json")
    write_json(out, report)
    print(("PASS" if ok_all else "FAIL"), "->", out)
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
