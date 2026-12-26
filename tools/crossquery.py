"""Cross-query dependence experiment (CROSSQUERY_PLAN.md). Validation split only; nothing under runs/ is written.

    python tools/crossquery.py plan                                  # episodes + companions, once
    python tools/crossquery.py eval  --run B0_ssv2_s916              # one frozen model, all conditions
    python tools/crossquery.py train --seed 916                      # stage 2: independent-query B0 (10k episodes)
    python tools/crossquery.py eval  --run B0-IQ_ssv2_s916
    python tools/crossquery.py analyze

Outputs under $PROJ/crossquery/: plan.json, runs/<id>/ (training), eval/<run>/{preds.npz,meta.json}, summary.json.
``eval`` first reproduces the logged validation accuracy of the checkpoint on episodes/ssv2/val.json and stops if it
differs. An existing result is never overwritten.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tapp import crossquery as X  # noqa: E402
from tapp import paths  # noqa: E402
from tapp.classnames import class_key  # noqa: E402
from tapp.config import method_spec  # noqa: E402
from tapp.corpus import load_corpus  # noqa: E402
from tapp.data.episodes import load_manifest, save_manifest  # noqa: E402
from tapp.data.loader import EpisodeDataset  # noqa: E402
from tapp.engine import Trainer, load_init_file, setup_determinism, validate  # noqa: E402
from tapp.fileio import read_json, read_yaml, sha256_file, write_json, write_yaml  # noqa: E402
from tapp.models import TaskAdapterModel  # noqa: E402

DS, SPLIT = "ssv2", "val"
MARGIN = 1.5            # percentage points, pre-registered
REPRO_TOL = 1e-5        # as tools/posthoc.py
IQ = "B0-IQ_ssv2_s{}"


def out(*p) -> Path:
    return paths.proj("crossquery", *p)


def fresh(p: Path) -> Path:
    if p.exists():
        sys.exit(f"{p} exists; results are never overwritten")
    return p


def commit() -> str:
    def git(*a):
        return subprocess.run(["git", *a], cwd=paths.CODE_ROOT, capture_output=True, text=True).stdout.strip()

    return git("rev-parse", "HEAD") + ("+dirty" if git("status", "--porcelain") else "")


def source_dir(run: str) -> Path:
    d = out("runs", run)
    return d if d.exists() else paths.run_dir(run)


def dataset(m: dict) -> EpisodeDataset:
    return EpisodeDataset(m, paths.frames_root(DS), paths.resolve(m["annotation"]))


def cmd_plan(a) -> None:
    ann = paths.annotation_file(DS, SPLIT)
    plan = X.make_plan(DS, SPLIT, ann, ann.relative_to(paths.proj_root()).as_posix(), a.episodes)
    p = fresh(out("plan.json"))
    print(p, save_manifest(plan, p), f"{len(X.plan_videos(plan))} videos")


def load(run: str, checkpoint: str, dev):
    d = source_dir(run)
    cfg = read_yaml(d / "config.resolved.yaml")
    cls = X.IndependentQueryModel if cfg.get("query_encoding") == "independent" else TaskAdapterModel
    model = cls.build(paths.clip_path(cfg.get("clip_path")), cfg["adapter_depth"], cfg["text_depth"])
    model.load_trainable(torch.load(d / f"{checkpoint}_trainable.pt", map_location="cpu"), strict=True)
    return model.to(dev).eval(), cfg, d


def reproduce(model, cfg, d: Path, checkpoint: str, corpus, spec, dev, workers: int) -> dict:
    """The formal validation pass must return the logged accuracy, otherwise nothing downstream is comparable."""
    from tapp.data.loader import make_loader

    h = read_json(d / "val_history.json")
    ref = h[-1] if checkpoint == "last" else max(h, key=lambda r: (r["acc_fused"], r["episode"]))
    m = load_manifest(paths.resolve(cfg["episodes"]["val"]))
    r = validate(model, make_loader(dataset(m), workers, 2, pin_memory=dev.type == "cuda"), corpus, spec, dev)
    model.eval()
    return {"logged": ref["acc_fused"], "recomputed": r["acc_fused"],
            "ok": abs(ref["acc_fused"] - r["acc_fused"]) < REPRO_TOL}


def cmd_eval(a) -> None:
    dev = torch.device(a.device)
    dest = fresh(out("eval", a.run))
    model, cfg, d = load(a.run, a.checkpoint, dev)
    if cfg["dataset"] != DS:
        sys.exit(f"{a.run} was trained on {cfg['dataset']}, not {DS}")
    setup_determinism(cfg["seed"])
    corpus, spec = load_corpus(DS, cfg["corpus"]), method_spec(cfg)
    gate = {"ok": None, "note": "skipped"} if a.skip_gate else reproduce(
        model, cfg, d, a.checkpoint, corpus, spec, dev, a.num_workers)
    print("reproduction", gate, flush=True)
    if gate["ok"] is False:
        sys.exit("the checkpoint does not reproduce its logged validation accuracy; stopped")
    plan = load_manifest(out("plan.json"))
    if a.limit:
        plan["episodes"] = plan["episodes"][:a.limit]
    # an independent-query model gives the same answer whatever the companions are
    conds = ("single",) if isinstance(model, X.IndependentQueryModel) else X.CONDITIONS
    videos = X.VideoStore(dataset(plan))
    videos.preload(X.plan_videos(plan), a.num_workers or 1)
    keep, cache, t0 = {f"{c}_{b}": [] for c in conds for b in X.BRANCHES}, {}, time.time()
    for n, ep in enumerate(plan["episodes"], 1):
        keys = [class_key(DS, c) for c in ep["classes"]]
        r = X.evaluate_episode(model, ep, keys, videos, corpus, spec, dev, cache, conds)
        for c in conds:
            for b in X.BRANCHES:
                keep[f"{c}_{b}"].append(r[c][b])
        if n % 50 == 0 or n == len(plan["episodes"]):
            print(f"{a.run} {n}/{len(plan['episodes'])} {(time.time() - t0) / n:.2f} s/episode", flush=True)
    arr = {k: np.stack(v) for k, v in keep.items()}
    if not all(np.isfinite(v).all() for v in arr.values()):
        sys.exit("non-finite scores")
    dest.mkdir(parents=True)
    np.savez_compressed(dest / "preds.npz", episode=[e["i"] for e in plan["episodes"]], **arr)
    write_json(dest / "meta.json", {
        "run": a.run, "checkpoint": a.checkpoint, "checkpoint_sha256": sha256_file(d / f"{a.checkpoint}_trainable.pt"),
        "plan_sha256": sha256_file(out("plan.json")), "limit": a.limit, "reproduction": gate, "commit": commit(),
        "torch": torch.__version__, "device": str(dev), "seconds": time.time() - t0})
    print("->", dest)


def cmd_train(a) -> None:
    """Stage 2. Same initialisation, episodes, optimiser and budget as the formal B0; only the query path differs."""
    rid = IQ.format(a.seed)
    d = out("runs", rid)
    cfg = dict(read_yaml(paths.run_dir(f"B0_ssv2_s{a.seed}") / "config.resolved.yaml"))
    cfg.update(run_id=rid, query_encoding="independent", tier="exploratory", await_budget=False,
               train_episodes=10000, train_episodes_max=10000)
    cpath = d / "config.resolved.yaml"
    if cpath.exists():
        if read_yaml(cpath) != cfg:
            sys.exit(f"{cpath} differs from the planned configuration")
    else:
        d.mkdir(parents=True, exist_ok=True)
        write_yaml(cpath, cfg)
    setup_determinism(cfg["seed"])
    dev = torch.device(a.device)
    model = X.IndependentQueryModel.build(paths.clip_path(cfg.get("clip_path")), cfg["adapter_depth"], cfg["text_depth"])
    load_init_file(model, paths.resolve(cfg["init"]))
    res = Trainer(cfg, d, dev, model=model.to(dev)).train()   # resumes from resume_state.pt after an interruption
    write_json(d / "train_result.json", {**res, "commit": commit()})
    print(rid, res)


def cmd_analyze(a) -> None:
    res, arrays, plans = {}, {}, set()
    for d in sorted(out("eval").iterdir()):
        meta = read_json(d / "meta.json")
        if meta["limit"] or not meta["reproduction"]["ok"]:
            print(f"skipped {d.name}: trial run or reproduction not checked")
            continue
        with np.load(d / "preds.npz") as z:
            arrays[d.name] = {k: z[k] for k in z.files}
        plans.add(meta["plan_sha256"])
        res[d.name] = X.summarize({k: v for k, v in arrays[d.name].items() if k != "episode"})
    if len(plans) > 1:
        sys.exit("results come from different plans")
    decision = {}
    for m in ("B0", "B2"):
        rs = [res[f"{m}_ssv2_s{s}"] for s in (916, 2026) if f"{m}_ssv2_s{s}" in res]
        decision[m] = {c: X.verdict([r["contrasts"][c]["fused"] for r in rs], MARGIN) for c in X.PRIMARY}
    y = np.arange(5)[None]
    stage2 = {}
    for s in (916, 2026):
        b0, iq = arrays.get(f"B0_ssv2_s{s}"), arrays.get(IQ.format(s))
        if b0 and iq:
            hit = lambda r, c: 100.0 * (r[f"{c}_fused"].argmax(-1) == y).mean(1)  # noqa: E731
            stage2[str(s)] = {"IQ - B0 joint": X.paired(hit(iq, "single") - hit(b0, "base")),
                              "IQ - B0 single": X.paired(hit(iq, "single") - hit(b0, "single"))}
    write_json(out("summary.json"), {"margin_pp": MARGIN, "decision": decision, "stage2": stage2, "runs": res})
    for run, r in res.items():
        print(f"\n{run}  fused %: " + "  ".join(f"{c} {v['fused']:.2f}" for c, v in r["accuracy"].items()))
        for n, c in r["contrasts"].items():
            f = c["fused"]
            print(f"  {'*' if c['primary'] else ' '} {n:19s} {f['mean']:+.2f} [{f['lo']:+.2f}, {f['hi']:+.2f}] pp, "
                  f"{100 * c['fused_prediction_changed']:.1f}% predictions changed")
    print("\ndecision (* contrasts, both seeds):", decision, "\nstage 2:", stage2, "\n->", out("summary.json"))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    p = sub.add_parser("plan")
    p.add_argument("--episodes", type=int, default=1000)
    p = sub.add_parser("eval")
    p.add_argument("--run", required=True)
    p.add_argument("--checkpoint", choices=("last", "best"), default="last")
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--limit", type=int, default=0, help="trial run; ignored by analyze")
    p.add_argument("--skip-gate", action="store_true", help="trial run; ignored by analyze")
    p.add_argument("--device", default=device)
    p = sub.add_parser("train")
    p.add_argument("--seed", type=int, choices=(916, 2026), required=True)
    p.add_argument("--device", default=device)
    sub.add_parser("analyze")
    a = ap.parse_args(argv)
    {"plan": cmd_plan, "eval": cmd_eval, "train": cmd_train, "analyze": cmd_analyze}[a.cmd](a)


if __name__ == "__main__":
    main()
