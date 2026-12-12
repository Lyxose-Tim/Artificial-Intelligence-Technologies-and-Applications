"""Step ⑤ timing calibration (plan §9.8) -> params/calib.json (input of tools/budget.py).

    python calibrate.py --gpu 0 [--datasets ssv2 hmdb51] [--n 200] [--skip-concurrency]

Every measurement uses an independent model instance (init file loaded, discarded afterwards); the
final OT settings (params/ot_grad.yaml, FP64) are used. Per training episode the clock runs from fetching
the batch to the completed optimizer step, with ``torch.cuda.synchronize()``; the first 10 episodes are
warm-up. OT / DTW time is measured separately (synchronised) to report its share.
Variants: B0, C (lambda 0.2, tau 1.0, S = 3), A-M, V1 with four stages (Tv S = 4 classes or temporary
four-sentence texts if Tv is not frozen; timing only), B3 (gamma 0.2).
Evaluation: B0 and C on 200 ``val`` episodes (never test), T = 8 and 16, R7-A format (10 queries),
with and without the text cache. Concurrency: total throughput of 1 vs 2 processes on one GPU.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def variants():
    return {
        "B0": ("B0", {}),
        "C": ("B2", {"lambda": 0.2, "tau": 1.0}),
        "A-M": ("A-M", {"lambda": 0.2, "tau": 1.0}),
        "V1": ("V1", {"lambda": 0.2, "tau": 1.0}),
        "B3": ("B3", None),
    }


def four_stage_corpus(ds):
    """Four-stage texts for timing V1 only (never training or evaluation).

    Tv classes with S = 4 keep their Tv text; every other class gets T0's three sentences plus a fourth.
    The signed Tv has no S = 4 class in the train split (only HMDB51 ``smoke``, test), so the timed train
    episodes use the temporary texts throughout: recorded exception, same as export_cost_matrices.py.
    """
    from tapp import paths
    from tapp.corpus import Corpus, load_corpus

    t0 = load_corpus(ds, "T0")
    tv = load_corpus(ds, "Tv") if paths.proj("corpus_v", "QC_PASS").exists() else None
    st = {}
    for k, lst in t0.stages.items():
        if tv is not None and len(tv.stages[k]) == 4:
            st[k] = tv.stages[k]
        else:
            st[k] = [lst[0], lst[1], lst[2], f"The action {k} is completed."]
    return Corpus(name="calib4", dataset=ds, stages=st, perturbation="timing-only")


def make_cfg(ds, key, k_grad):
    from tapp.config import base_config

    method, ot = variants()[key]
    cfg = base_config(f"calib_{key}_{ds}", "train", ds, method, 916)
    if cfg.get("ot"):
        cfg["ot"].update(ot)
        cfg["ot"]["grad_iters"] = k_grad
    if cfg.get("sdtw"):
        cfg["sdtw"]["gamma"] = 0.2
    if method == "V1":
        cfg["corpus"] = "T0"  # replaced by the four-stage corpus below
    return cfg


@contextlib.contextmanager
def timed_ot():
    """Temporarily wrap the OT / Soft-DTW solvers to accumulate synchronised *forward* solver time.

    The originals are restored on exit, so repeated measurements never stack wrappers. The backward pass
    through the unrolled iterations is not included (``ot_forward_share`` = solver forward / whole episode).
    """
    import torch

    import tapp.scoring.ot as ot_mod
    import tapp.scoring.sdtw as sd_mod

    acc = {"t": 0.0}
    orig = (ot_mod.solve, sd_mod.sdtw_score)

    def wrap(f):
        def g(*a, **k):
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.time()
            r = f(*a, **k)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            acc["t"] += time.time() - t0
            return r
        g.__wrapped__ = f
        return g

    ot_mod.solve, sd_mod.sdtw_score = wrap(orig[0]), wrap(orig[1])
    try:
        yield acc
    finally:
        ot_mod.solve, sd_mod.sdtw_score = orig


def measure_train(ds, key, n, k_grad, dev, num_workers):
    import numpy as np
    import torch

    from tapp import paths
    from tapp.config import method_spec
    from tapp.corpus import load_corpus
    from tapp.data.episodes import load_manifest
    from tapp.data.loader import EpisodeDataset, make_loader
    from tapp.engine import build_model, episode_forward, ot_diag, setup_determinism

    setup_determinism(916)
    cfg = make_cfg(ds, key, k_grad)
    corpus = four_stage_corpus(ds) if key == "V1" else load_corpus(ds, "T0")
    model = build_model(cfg, dev)
    spec = method_spec(cfg)
    opt = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=cfg["lr"])
    lf = torch.nn.CrossEntropyLoss()
    m = load_manifest(paths.resolve(cfg["episodes"]["train"]))
    dset = EpisodeDataset(m, paths.frames_root(ds), paths.resolve(m["annotation"]), train_aug=True, count=n)
    with timed_ot() as acc:
        times, ot_times, iters = [], [], []
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        it = iter(make_loader(dset, num_workers, 2, pin_memory=dev.type == "cuda"))
        for e in range(n):
            if dev.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.time()
            b = next(it)
            acc["t"] = 0.0
            o = episode_forward(model, b, corpus, spec, dev)
            loss = lf(o["logits"], b["y"].to(dev))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if dev.type == "cuda":
                torch.cuda.synchronize()
            if e >= 10:
                times.append(time.time() - t0)
                ot_times.append(acc["t"])
                d = ot_diag(o["aux"])
                if "ot_iters_max" in d:
                    iters.append(d["ot_iters_max"])
    del model
    return {"s_per_episode": float(np.mean(times)), "s_std": float(np.std(times)),
            "ot_forward_share": float(np.sum(ot_times) / np.sum(times)),
            "peak_memory_gb": torch.cuda.max_memory_allocated() / 2**30 if dev.type == "cuda" else 0.0,
            "ot_iters_mean": float(np.mean(iters)) if iters else None,
            "ot_iters_max": int(max(iters)) if iters else None, "n_timed": len(times)}


def measure_eval(ds, key, n, k_grad, dev, T, fmt, cache_on, num_workers):
    import numpy as np
    import torch

    from tapp import paths
    from tapp.config import method_spec
    from tapp.corpus import load_corpus
    from tapp.data.episodes import load_manifest
    from tapp.data.loader import EpisodeDataset, FrameProtocol, make_loader
    from tapp.engine import build_model, episode_forward, setup_determinism

    setup_determinism(916)
    cfg = make_cfg(ds, key, k_grad)
    model = build_model(cfg, dev).eval()
    spec = method_spec(cfg)
    corpus = load_corpus(ds, "T0")
    name = "r7a_val" if fmt == "r7a" else "val"
    m = load_manifest(paths.episodes_dir() / ds / f"{name}.json")
    dset = EpisodeDataset(m, paths.frames_root(ds), paths.resolve(m["annotation"]),
                          protocol=FrameProtocol("base", T=T), count=n)
    cache = {} if cache_on else None
    times = []
    it = iter(make_loader(dset, num_workers, 2, pin_memory=dev.type == "cuda"))
    with torch.no_grad():
        for e in range(n):
            if dev.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.time()
            b = next(it)
            episode_forward(model, b, corpus, spec, dev, text_cache=cache)
            if dev.type == "cuda":
                torch.cuda.synchronize()
            if e >= 10:
                times.append(time.time() - t0)
    del model
    return float(np.mean(times))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--datasets", nargs="+", default=["ssv2", "hmdb51"])
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--skip-concurrency", action="store_true")
    ap.add_argument("--throughput-only", default=None, help=argparse.SUPPRESS)
    args = ap.parse_args()
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(args.gpu))
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import torch

    from tapp import paths
    from tapp.fileio import read_yaml, write_json

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    k = read_yaml(paths.params_dir() / "ot_grad.yaml")["k_grad"]
    k_grad = k if k == "full" else int(k)

    if args.throughput_only:  # child process of the concurrency test
        ds = args.throughput_only
        t0 = time.time()
        r = measure_train(ds, "B0", args.n, k_grad, dev, args.num_workers)
        print(json.dumps({"wall": time.time() - t0, **r}))
        return

    out = {"train": {}, "eval": {}, "details": {}, "k_grad": k_grad,
           "device": torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu",
           "date": time.strftime("%Y-%m-%d %H:%M"),
           "notes": "s/episode incl. data loading, forward, backward, update; synchronized; 10 warm-up episodes"}
    for ds in args.datasets:
        out["train"][ds], out["eval"][ds], out["details"][ds] = {}, {}, {}
        for key in variants():
            r = measure_train(ds, key, args.n, k_grad, dev, args.num_workers)
            out["train"][ds][key] = r["s_per_episode"]
            out["details"][ds][f"train_{key}"] = r
            print(ds, key, r, flush=True)
        for fam in ("B0", "C"):
            for T in (8, 16):
                out["eval"][ds][f"{fam}_T{T}"] = measure_eval(ds, fam, args.n, k_grad, dev, T, "closed", True, args.num_workers)
            out["eval"][ds][f"{fam}_T8_nocache"] = measure_eval(ds, fam, args.n, k_grad, dev, 8, "closed", False, args.num_workers)
            out["eval"][ds][f"{fam}_r7a"] = measure_eval(ds, fam, args.n, k_grad, dev, 8, "r7a", True, args.num_workers)
        print(ds, out["eval"][ds], flush=True)
    if not args.skip_concurrency:
        ds = args.datasets[0]
        n = min(args.n, 100)
        cmd = [sys.executable, __file__, "--gpu", str(args.gpu), "--n", str(n), "--throughput-only", ds,
               "--num-workers", str(max(1, args.num_workers // 2))]

        def child_ok(rc, stdout, stderr):
            try:
                r = json.loads(stdout.strip().splitlines()[-1])
            except Exception:  # noqa: BLE001
                r = None
            if rc != 0 or r is None or r.get("n_timed", 0) < n - 10:
                tail = stderr.decode("utf-8", "replace")[-2000:] if isinstance(stderr, bytes) else str(stderr)[-2000:]
                raise RuntimeError(f"concurrency child failed (rc={rc}, result={r}):\n{tail}")
            return r

        one = None
        try:
            t0 = time.time()
            p1 = subprocess.run(cmd, capture_output=True, text=True)
            one = time.time() - t0
            child_ok(p1.returncode, p1.stdout, p1.stderr)
            t0 = time.time()
            ps = [subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) for _ in range(2)]
            outs = [p.communicate() for p in ps]
            two = time.time() - t0
            for p, (so, se) in zip(ps, outs):
                child_ok(p.returncode, so, se)
            ratio = (2 * n / two) / (n / one)
            out["concurrency"] = {"one_process_s": one, "two_processes_s": two, "throughput_ratio": ratio,
                                  "packing_allowed": ratio >= 1.3}
        except RuntimeError as e:  # a failed / OOM child means the test failed: never allow packing
            out["concurrency"] = {"one_process_s": one, "error": str(e)[:2000], "packing_allowed": False}
        print("concurrency", out["concurrency"])
        if "error" in out["concurrency"]:
            print("CONCURRENCY TEST FAILED: packing_allowed = false (one job per GPU); calib.json concurrency.error "
                  "has the child output. Report it; the timings above are still valid.")
    write_json(paths.params_dir() / "calib.json", out)
    print("->", paths.params_dir() / "calib.json")


if __name__ == "__main__":
    main()
