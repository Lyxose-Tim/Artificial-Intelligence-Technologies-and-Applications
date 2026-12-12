"""Figures (plan §13).

    python tools/make_vis_list.py          # BEFORE any result is seen: freezes reports/vis_list.json
    python tools/plots.py --alignment      # Fig. 1: P heat maps (fixed windows, LGA, C) + column mass
    python tools/plots.py --r6             # Figs. 2-5: clean vs perturbed accuracy and drops; R6.4 latency
    python tools/plots.py --r7a            # R7-A ROC curves
    python tools/plots.py --curves         # training / validation curves of every run
Outputs go to $PROJ/reports/figures/.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tapp import paths  # noqa: E402
from tapp.fileio import read_json, read_jsonl  # noqa: E402


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def fig_dir() -> Path:
    d = paths.proj("reports", "figures")
    d.mkdir(parents=True, exist_ok=True)
    return d


def alignment(args):
    """P of each method for the frozen list of SSv2 test videos (query = the listed video)."""
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(args.gpu))
    import torch

    from tapp.config import method_spec
    from tapp.corpus import load_corpus
    from tapp.data.episodes import load_manifest
    from tapp.data.loader import EpisodeDataset
    from tapp.evaluation import load_trained
    from tapp.scoring.semantic import MethodSpec

    plt = _plt()
    vl = read_json(paths.proj("reports", "vis_list.json"))
    m = load_manifest(paths.episodes_dir() / "ssv2" / "test.json")
    ds = EpisodeDataset(m, paths.frames_root("ssv2"), paths.resolve(m["annotation"]))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    runs = {"fixed (B0)": "B0_ssv2_s916", "LGA (B1)": "B1_ssv2_s916", "C (B2)": "B2_ssv2_s916"}
    models = {k: load_trained(r, dev) for k, r in runs.items() if paths.run_dir(r).joinpath("best_trainable.pt").exists()}
    corpus = load_corpus("ssv2", "T0")
    for item in vl["items"]:
        b = ds[item["episode_pos"]]
        q = item["query_slot"]
        fig, axes = plt.subplots(1, len(models), figsize=(4 * len(models), 3.2), squeeze=False)
        for ax, (name, (model, scfg)) in zip(axes[0], models.items()):
            spec = method_spec(scfg)
            with torch.no_grad():
                o = model(b["support"].to(dev), b["query"].to(dev), b["class_keys"], corpus, spec)
            c = int(b["y"][q])
            P = o["P"][q, c, :, : int(o["n_stages"][c])].cpu().numpy()
            ax.imshow(P.T, aspect="auto", cmap="viridis")
            ax.set_title(f"{name}\ncol mass {np.round(P.sum(0), 2)}", fontsize=8)
            ax.set_xlabel("frame i")
            ax.set_ylabel("stage j")
        fig.suptitle(f"{item['video']} — {b['class_keys'][c]}", fontsize=8)
        fig.tight_layout()
        fig.savefig(fig_dir() / f"fig1_{item['video']}.png", dpi=150)
        plt.close(fig)


def r6(args):
    plt = _plt()
    runs = sorted(paths.proj("runs").glob("eval-r6_*"))
    for d in runs:
        p = d / "metrics_r6.json"
        if not p.exists():
            continue
        r = read_json(p)
        clean = r["clean"]["acc_fused"]["mean"]
        names = [k for k in r if k != "clean"]
        acc = [r[k]["acc_fused"]["mean"] for k in names]
        fig, ax = plt.subplots(figsize=(8, 3))
        ax.bar(range(len(names)), acc, color="#4C78A8")
        ax.axhline(clean, color="k", ls="--", lw=1, label=f"clean {clean:.1f}")
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names, rotation=45, ha="right", fontsize=7)
        ax.set_ylabel("fused accuracy (%)")
        ax.legend(fontsize=7)
        ax.set_title(d.name, fontsize=8)
        fig.tight_layout()
        fig.savefig(fig_dir() / f"{d.name}.png", dpi=150)
        plt.close(fig)


def r7a(args):
    """ROC per run and signal from the saved per-query signals (MSP for all; matching entropy for V1)."""
    from sklearn.metrics import roc_curve

    plt = _plt()
    from tapp.metrics import normalized_entropy, softmax

    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    style = {"MSP": "-", "match_entropy": "--", "pred_entropy": ":"}
    for d in sorted(paths.proj("runs").glob("eval-r7a_*")):
        p = d / "preds_r7a_r7a_test.npz"
        if not p.exists():
            continue
        z = np.load(p)
        unk = (z["y"] < 0).ravel()
        if "signal_msp" in z.files:
            sig = {"MSP": -z["signal_msp"], "pred_entropy": z["signal_pred_entropy"]}
            if "signal_match_entropy" in z.files:
                sig["match_entropy"] = z["signal_match_entropy"]
        else:  # files written before per-query signals were saved
            prob = softmax(z["fused"].astype(np.float64))
            sig = {"MSP": -prob.max(-1), "pred_entropy": normalized_entropy(prob, -1)}
        for name, score in sig.items():
            if name == "pred_entropy" and not args.supplementary:
                continue
            fpr, tpr, _ = roc_curve(unk, score.ravel())
            ax.plot(fpr, tpr, style[name], label=f"{d.name[9:]} {name}")
    ax.plot([0, 1], [0, 1], "k:", lw=0.8)
    ax.set_xlabel("FPR (known flagged unknown)")
    ax.set_ylabel("TPR (unknown detected)")
    ax.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(fig_dir() / "r7a_roc.png", dpi=150)
    plt.close(fig)


def curves(args):
    plt = _plt()
    for d in sorted(paths.proj("runs").iterdir()):
        log = read_jsonl(d / "train_log.jsonl")
        if not log:
            continue
        vh = read_json(d / "val_history.json") if (d / "val_history.json").exists() else []
        fig, ax = plt.subplots(1, 2, figsize=(8, 3))
        ax[0].plot([r["episode"] for r in log], [r["loss"] for r in log])
        ax[0].set_title("train loss", fontsize=8)
        for b in ("vis", "sem", "fused"):
            ax[1].plot([r["episode"] for r in vh], [r[f"acc_{b}"] for r in vh], marker="o", label=b)
        ax[1].set_title("validation accuracy", fontsize=8)
        ax[1].legend(fontsize=7)
        fig.suptitle(d.name, fontsize=8)
        fig.tight_layout()
        fig.savefig(fig_dir() / f"curve_{d.name}.png", dpi=120)
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alignment", action="store_true")
    ap.add_argument("--r6", action="store_true")
    ap.add_argument("--r7a", action="store_true")
    ap.add_argument("--supplementary", action="store_true", help="R7-A: also plot predictive entropy")
    ap.add_argument("--curves", action="store_true")
    ap.add_argument("--gpu", type=int, default=0)
    args = ap.parse_args()
    for flag, f in (("alignment", alignment), ("r6", r6), ("r7a", r7a), ("curves", curves)):
        if getattr(args, flag):
            f(args)


if __name__ == "__main__":
    main()
