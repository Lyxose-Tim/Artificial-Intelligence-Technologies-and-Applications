"""Standard Adapter initialisation files (plan §6.4): inits/{ds}_s{seed}.pt.

    python tools/make_inits.py --dataset ssv2 --seeds 916 2026 3407
    python tools/make_inits.py --dataset hmdb51 --seeds 916 2026
    python tools/make_inits.py --verify                     # checks every file in inits/

``torch.manual_seed(seed)`` immediately followed by the official constructors (visual, then text, in
the order of the official ``TaskAdapter.__init__``) with the dataset's adapter depths; the official
per-module rules are kept (s/t/MLP and text adapter D_fc2 = 0; visual task_adapter D_fc2 random;
temporal_embedding = 0; other adapter layers PyTorch default). Only trainable parameters are stored.
Every method of the dataset/seed (tuning, B0-P, B0-T ... ) loads this file.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tapp import paths  # noqa: E402
from tapp.classnames import canonical_dataset  # noqa: E402
from tapp.config import DATASET_DEFAULTS  # noqa: E402
from tapp.fileio import sha256_file  # noqa: E402
from tapp.models import TaskAdapterModel  # noqa: E402


def construct(seed: int, ds: str, clip_path, load_clip: bool = True) -> TaskAdapterModel:
    torch.manual_seed(seed)
    d = DATASET_DEFAULTS[ds]
    return TaskAdapterModel.build(clip_path, d["adapter_depth"], d["text_depth"], load_clip=load_clip)


def zero_rule(name: str) -> bool:
    """Parameters that the official initialisation sets to zero."""
    if name.endswith("temporal_embedding"):
        return True
    if name.startswith("feature.") and "D_fc2" in name and any(k in name for k in ("s_adapter", "t_adapter", "MLP_adapter")):
        return True
    if name.startswith("text.") and "D_fc2" in name:
        return True
    return False


def verify_file(path: Path) -> list[str]:
    errs = []
    payload = torch.load(path, map_location="cpu")
    sd = payload["trainable"]
    for n, t in sd.items():
        if zero_rule(n) and t.abs().max() != 0:
            errs.append(f"{n} should be zero")
        if not zero_rule(n) and n.endswith("weight") and t.abs().max() == 0:
            errs.append(f"{n} unexpectedly all zero")
    return errs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset")
    ap.add_argument("--seeds", nargs="+", type=int, default=[916, 2026, 3407])
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    out_dir = paths.inits_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    clip_path = paths.clip_path()
    if args.dataset:
        ds = canonical_dataset(args.dataset)
        for seed in args.seeds:
            out = out_dir / f"{ds}_s{seed}.pt"
            if out.exists() and not args.force:
                print(f"exists, kept: {out}")
                continue
            m = construct(seed, ds, clip_path)
            sd = m.trainable_state_dict()
            # reproducibility: the same seed must give the same tensors
            sd2 = construct(seed, ds, clip_path).trainable_state_dict()
            assert all(torch.equal(sd[k], sd2[k]) for k in sd), "constructor not deterministic"
            meta = {"dataset": ds, "seed": seed, **DATASET_DEFAULTS[ds], "clip_sha256": sha256_file(clip_path),
                    "n_tensors": len(sd), "n_params": int(sum(v.numel() for v in sd.values()))}
            torch.save({"trainable": sd, "meta": meta}, out)
            print(f"{out}: {meta}")
    if args.verify:
        files = sorted(out_dir.glob("*.pt"))
        bad = 0
        for f in files:
            errs = verify_file(f)
            bad += bool(errs)
            print(f"{f.name}: {'OK' if not errs else errs[:5]}")
        # different seeds of one dataset: random parts differ, zero parts equal
        by_ds: dict = {}
        for f in files:
            by_ds.setdefault(f.name.split("_s")[0], []).append(f)
        for ds, fl in by_ds.items():
            sds = [torch.load(f, map_location="cpu")["trainable"] for f in fl]
            for a in range(len(sds)):
                for b in range(a + 1, len(sds)):
                    for n in sds[a]:
                        same = torch.equal(sds[a][n], sds[b][n])
                        if zero_rule(n) != same:
                            bad += 1
                            print(f"  {ds}: {fl[a].name} vs {fl[b].name}: {n} same={same}")
        sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
