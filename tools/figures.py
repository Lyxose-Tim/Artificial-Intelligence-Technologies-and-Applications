"""Publication figures from the formal runs (plan §13; styling: scientific-visualization skill).

    python tools/analysis.py     # first: reports/analysis/stats.json
    python tools/figures.py      # -> reports/analysis/figures/*.pdf|png, figures/MANIFEST.json, figures/CAPTIONS.md

Every number is read from reports/analysis/stats.json or runs/<id>/ files; nothing is simulated.
Palette: Okabe-Ito blue, bluish green, vermillion, reddish purple in this fixed order (validated: CVD
adjacent dE >= 11, contrast >= 3:1 on white); black only for reference lines and text. Every series also
has its own marker / line style, so identity never rests on color alone. Fig. 1 (P matrices) needs video
frames and the trained models; it was rendered on the server with figure1/export_cloud.py + figure1/render.py
(outputs in reports/analysis/figures/fig1/).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tapp import paths  # noqa: E402
from tapp.fileio import read_json  # noqa: E402

BLUE, GREEN, VERM, PURPLE, GRAY = "#0072B2", "#009E73", "#D55E00", "#CC79A7", "#7F7F7F"
SEED_STYLE = {"916": (BLUE, "o"), "2026": (VERM, "s")}
MM = 1 / 25.4
DS_LABEL = {"ssv2": "SSv2-Small", "hmdb51": "HMDB51"}
STYLE = {
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 7,
    "axes.linewidth": 0.6, "axes.labelsize": 7, "axes.titlesize": 7.5, "axes.spines.top": False,
    "axes.spines.right": False, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "xtick.major.width": 0.6,
    "ytick.major.width": 0.6, "legend.fontsize": 6.5, "legend.frameon": False, "lines.linewidth": 1.2,
    "lines.markersize": 4, "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    "savefig.facecolor": "white", "figure.facecolor": "white", "axes.grid": True, "grid.color": "#E6E6E6",
    "grid.linewidth": 0.5, "axes.axisbelow": True,
}
MANIFEST: list[dict] = []
CAPTIONS: list[str] = []


def plt_():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(STYLE)
    return plt


def out_dir() -> Path:
    d = paths.proj("reports", "analysis", "figures")
    d.mkdir(parents=True, exist_ok=True)
    return d


def save(fig, name: str, caption: str, alt: str, sources: list[str], uncertainty: str) -> None:
    for ext in ("pdf", "png"):
        fig.savefig(out_dir() / f"{name}.{ext}", dpi=300)
    w, h = fig.get_size_inches()
    MANIFEST.append({"figure": name, "size_mm": [round(w / MM, 1), round(h / MM, 1)], "formats": ["pdf", "png"],
                     "png_dpi": 300, "sources": sources, "uncertainty": uncertainty})
    CAPTIONS.append(f"## {name}\n\n**Caption.** {caption}\n\n**Alt text.** {alt}\n")
    fig.clf()


# ----------------------------------------------------------------------------- figures
def fig_main(st, plt):
    """Closed-set fused accuracy per run: each seed with its episode 95% CI."""
    groups = {"ssv2": ["B0", "B1", "B2", "V0", "V1", None, "B0-P", "B0-T", "A-O", "A-M", "B3"],
              "hmdb51": ["B0", "B1", "B2", "V0", "V1"]}
    fig, axes = plt.subplots(1, 2, figsize=(183 * MM, 68 * MM), layout="constrained",
                             gridspec_kw={"width_ratios": [11, 5.6]})
    for ax, (ds, methods) in zip(axes, groups.items()):
        for x, m in enumerate(methods):
            if m is None:
                ax.axvline(x, color=GRAY, lw=0.5, ls=":")
                continue
            r = st["main"].get(f"{ds}/{m}")
            if not r:
                continue
            seeds = list(r["per_seed"])
            for k, s in enumerate(seeds):
                c, mk = SEED_STYLE[s]
                dx = (k - (len(seeds) - 1) / 2) * 0.22
                v = r["per_seed"][s]["fused"]
                ax.errorbar(x + dx, v["mean"], yerr=v["ci95"], fmt=mk, color=c, mfc=c, mec="white", mew=0.6,
                            ms=5, elinewidth=1.0, capsize=0, zorder=3)
            if len(seeds) > 1:
                ax.hlines(r["fused_mean"], x - 0.25, x + 0.25, color="black", lw=0.9, zorder=2)
        ax.set_xticks([i for i, m in enumerate(methods) if m])
        ax.set_xticklabels([m for m in methods if m])
        ax.set_title(DS_LABEL[ds], loc="left", fontweight="bold")
        ax.set_ylabel("Fused accuracy (%)")
        ax.set_xlim(-0.6, len(methods) - 0.4)
    axes[0].text(7.5, axes[0].get_ylim()[1], "supplementary SSv2 runs (seed 916)", ha="center", va="top",
                 fontsize=6, color=GRAY)
    from matplotlib.lines import Line2D

    h = [Line2D([], [], color=c, marker=mk, ls="", mec="white", ms=5, label=f"seed {s}") for s, (c, mk) in
         SEED_STYLE.items()] + [Line2D([], [], color="black", lw=0.9, label="mean of 2 seeds")]
    fig.legend(handles=h, loc="outside lower center", ncol=3)
    save(fig, "figA_main_results",
         "Closed-set 5-way 1-shot accuracy (fused vision x semantics score) on 10,000 fixed test episodes. "
         "Markers: one trained model each (circle seed 916, square seed 2026); bars: 95% CI over episodes "
         "(evaluation sampling only); black line: mean of two seeds. The y-axes do not start at zero and differ "
         "between panels. Seed-to-seed differences (up to 3.8 pp for SSv2 B2) exceed the episode CIs (~0.4 pp).",
         "Two dot plots of accuracy by method. SSv2: B0 57.1/58.6, B1 56.6, B2 54.3/58.0, V0 56.0, V1 56.0/54.6; "
         "supplementary B0-P 57.2, B0-T 59.4, A-O 57.4, A-M 54.8, B3 51.8. HMDB51: B0 82.1/81.6, B1 81.8, "
         "B2 83.0, V0 81.5, V1 81.9/79.9.",
         ["runs/eval-closed_*/preds_closed.npz"], "95% normal CI of the per-episode mean (n = 10,000 episodes)")
    plt.close(fig)


def fig_forest(st, plt):
    rows = {ds: st["comparisons"][ds] for ds in ("ssv2", "hmdb51")}
    n = {ds: len(r) for ds, r in rows.items()}
    fig, axes = plt.subplots(2, 1, figsize=(120 * MM, 126 * MM), layout="constrained",
                             gridspec_kw={"height_ratios": [n["ssv2"], n["hmdb51"]]}, sharex=True)
    for ax, (ds, rs) in zip(axes, rows.items()):
        for i, r in enumerate(rs):
            y = len(rs) - 1 - i
            fu = r["fused"]
            c, mk = SEED_STYLE[str(r["seed"])]
            ax.hlines(y, fu["cluster"]["lo"], fu["cluster"]["hi"], color=c, lw=0.8, alpha=0.9)
            ax.hlines(y, fu["lo"], fu["hi"], color=c, lw=2.6)
            ax.plot(fu["diff"], y, mk, color=c, mec="white", mew=0.6, ms=5, zorder=3)
            ax.text(1.01, y, f"{fu['diff']:+.2f}", transform=ax.get_yaxis_transform(), va="center", fontsize=6)
        ax.axvline(0, color="black", lw=0.7)
        ax.set_yticks(range(len(rs)))
        ax.set_yticklabels([f"{r['A']} − {r['B']}  (s{r['seed']})" for r in rs][::-1])
        ax.set_title(DS_LABEL[ds], loc="left", fontweight="bold")
        ax.grid(axis="y", visible=False)
    axes[-1].set_xlabel("Paired difference in fused accuracy, A − B (percentage points)")
    from matplotlib.lines import Line2D

    h = [Line2D([], [], color="black", lw=2.6, label="95% CI, episode bootstrap"),
         Line2D([], [], color="black", lw=0.8, label="95% CI, query-video cluster bootstrap")] + \
        [Line2D([], [], color=c, marker=mk, ls="", mec="white", ms=5, label=f"seed {s}")
         for s, (c, mk) in SEED_STYLE.items()]
    fig.legend(handles=h, loc="outside lower center", ncol=2, fontsize=6)
    save(fig, "figB_paired_comparisons",
         "Planned comparisons of plan §3.4 on the same 10,000 test episodes (A − B, fused accuracy). Thick bars: "
         "10,000-replicate episode bootstrap (planned); thin bars: bootstrap over query videos (exploratory; "
         "episodes reuse test videos). Both describe evaluation sampling of one trained pair; they do not include "
         "training-seed variation, which for SSv2 B2 − B0 ranges from −2.83 (s916) to −0.54 (s2026) pp and for "
         "V1 − B2 flips sign.",
         "Forest plot of paired differences with zero line. SSv2 seed 916: B0−B0-T −2.27, B0−B0-P −0.09, "
         "B1−B0 −0.50, B2−B0 −2.83, B2−B1 −2.34, B2−A-O −3.14, B2−A-M −0.52, B2−B3 +2.52, V1−V0 +0.05, "
         "V1−B2 +1.77; seed 2026: B2−B0 −0.54, V1−B2 −3.38. HMDB51 seed 916: B1−B0 −0.30, B2−B0 +0.84, "
         "B2−B1 +1.14, V1−V0 +0.41, V1−B2 −1.10.",
         ["reports/analysis/stats.json (comparisons)"], "percentile 95% bootstrap intervals, seed 0")
    plt.close(fig)


R6_GROUPS = {
    "fig2_r6_1_speed": ("R6.1 local speed change", ["r6.1_p0.5", "r6.1_p0.75", "r6.1_p1.333", "r6.1_p2"],
                        ["p = 0.5", "0.75", "4/3", "2"]),
    "fig3_r6_2_truncation": ("R6.2 temporal truncation", ["r6.2_first75", "r6.2_first50", "r6.2_last75", "r6.2_last50"],
                             ["first 75%", "first 50%", "last 75%", "last 50%"]),
    "fig4_r6_3_text": ("R6.3 text perturbation", ["r6.3a_reverse", "r6.3b_permute", "r6.3c_paraphrase"],
                       ["(a) reverse", "(b) permute", "(c) paraphrase"]),
    "fig5_r6_4_frames": ("R6.4 T = 16 at test (trained with T = 8)", ["r6.4_T16"], ["T = 16"]),
}
R6_MODEL = {"B0": (BLUE, "o"), "B2": (GREEN, "D"), "V1": (VERM, "s")}


def fig_r6(st, plt):
    for name, (title, conds, labels) in R6_GROUPS.items():
        extra = name.startswith("fig5")
        ncol = 3 if extra else 2
        fig, axes = plt.subplots(1, ncol, figsize=((160 if extra else 183) * MM, 66 * MM), layout="constrained",
                                 gridspec_kw={"width_ratios": [1, 1, 1.1] if extra else [1, 1]})
        for ax, ds in zip(axes, ("ssv2", "hmdb51")):
            models = [m for m in R6_MODEL if f"{m}_{ds}_s916" in st["r6"]]
            for k, m in enumerate(models):
                rows = st["r6"][f"{m}_{ds}_s916"]
                c, mk = R6_MODEL[m]
                dx = (k - (len(models) - 1) / 2) * 0.22
                for x, cond in enumerate(conds):
                    d = rows[cond]["drop"]
                    ax.errorbar(x + dx, d["diff"], yerr=[[d["diff"] - d["lo"]], [d["hi"] - d["diff"]]], fmt=mk,
                                color=c, mec="white", mew=0.6, ms=5, elinewidth=1.0)
            ax.axhline(0, color="black", lw=0.7)
            ax.set_xticks(range(len(conds)))
            ax.set_xticklabels(labels)
            ax.set_xlim(-0.6, len(conds) - 0.4)
            clean = ", ".join(f"{m} {st['r6'][f'{m}_{ds}_s916']['clean']['acc']['mean']:.1f}" for m in models)
            ax.set_title(f"{DS_LABEL[ds]}", loc="left", fontweight="bold", pad=11)
            ax.text(0, 1.015, f"clean accuracy: {clean}%", transform=ax.transAxes, fontsize=6, va="bottom",
                    ha="left", color="#404040")
            ax.set_ylabel("Perturbed − clean (pp)")
        from matplotlib.lines import Line2D

        h = [Line2D([], [], color=c, marker=mk, ls="", mec="white", ms=5, label=m) for m, (c, mk) in R6_MODEL.items()]
        if extra:
            ax = axes[2]
            labels_l, clean_l, t16_l = [], [], []
            for ds in ("ssv2", "hmdb51"):
                for m in R6_MODEL:
                    rid = f"{m}_{ds}_s916"
                    if rid in st["r6"]:
                        labels_l.append(f"{m}\n{DS_LABEL[ds]}")
                        clean_l.append(1000 * st["latency_ot"][rid]["latency_s_mean"])  # 10,000-episode closed set
                        t16_l.append(1000 * st["r6"][rid]["r6.4_T16"]["latency"])
            x = np.arange(len(labels_l))
            ax.plot(x, clean_l, "^", color=PURPLE, mec="white", ms=5)
            ax.plot(x, t16_l, "v", color="black", mec="white", ms=5)
            ax.set_xticks(x)
            ax.set_xticklabels([lab.replace("\n", " ") for lab in labels_l], fontsize=5.5, rotation=35, ha="right")
            ax.set_ylim(0, max(t16_l) * 1.15)
            ax.set_ylabel("End-to-end latency (ms / episode)")
            ax.set_title("Latency", loc="left", fontweight="bold")
            h += [Line2D([], [], color=PURPLE, marker="^", ls="", mec="white", ms=5, label="latency T = 8 (closed set)"),
                  Line2D([], [], color="black", marker="v", ls="", mec="white", ms=5, label="latency T = 16 (R6.4)")]
        fig.legend(handles=h, loc="outside lower center", ncol=len(h))
        fig.suptitle(title, fontsize=7.5, x=0.01, ha="left")
        save(fig, name,
             f"{title}: paired change in fused accuracy (perturbed − clean) on the same 300 test episodes per model "
             "(seed 916); bars: 95% episode bootstrap CI. Support videos stay clean except for R6.4. "
             + ("Right: end-to-end latency per episode; T = 8 from the 10,000-episode closed-set evaluation, "
                "T = 16 from R6.4 (same GPU type). " if extra else "")
             + "Truncation removes information, so a drop there is not by itself evidence of failed alignment (§7).",
             f"Dot plot of accuracy changes for {', '.join(labels)} per model and dataset, with zero line.",
             ["reports/analysis/stats.json (r6, latency_ot)", "runs/eval-r6_*/preds_r6_*.npz"],
             "percentile 95% bootstrap over 300 episodes, seed 0")
        plt.close(fig)


def fig_r7a(st, plt):
    from sklearn.metrics import roc_curve

    styles = {("B0", "MSP"): (BLUE, "-"), ("V1", "MSP"): (GREEN, "-"), ("V1", "match_entropy"): (VERM, "--"),
              ("V1", "pred_entropy"): (PURPLE, ":")}
    fig, axes = plt.subplots(1, 2, figsize=(160 * MM, 96 * MM), layout="constrained")
    for ax, ds in zip(axes, ("ssv2", "hmdb51")):
        for (m, sig), (c, ls) in styles.items():
            rid = f"{m}_{ds}_s916"
            p = paths.run_dir(f"eval-r7a_{rid}") / "preds_r7a_r7a_test.npz"
            if not p.exists():
                continue
            z = np.load(p)
            unk = (z["y"] < 0).ravel()
            score = {"MSP": -z["signal_msp"], "pred_entropy": z["signal_pred_entropy"],
                     "match_entropy": z["signal_match_entropy"] if "signal_match_entropy" in z.files else None}[sig]
            fpr, tpr, _ = roc_curve(unk, score.ravel())
            r = st["r7a"][rid][sig]
            lab = {"MSP": "MSP", "match_entropy": "matching entropy", "pred_entropy": "predictive entropy (suppl.)"}[sig]
            ax.plot(fpr, tpr, ls=ls, color=c, lw=1.3,
                    label=f"{m} {lab}: AUROC {r['auroc']:.3f} [{r['lo']:.3f}, {r['hi']:.3f}]")
        ax.plot([0, 1], [0, 1], color=GRAY, lw=0.6, ls=(0, (1, 2)))
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_aspect("equal")
        ax.set_xlabel("False positive rate (known query flagged unknown)")
        ax.set_ylabel("True positive rate (unknown query flagged)")
        ax.set_title(DS_LABEL[ds], loc="left", fontweight="bold")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), fontsize=5.8)
    save(fig, "fig6_r7a_roc",
         "R7-A open-set rejection on r7a_test (1,000 episodes, 5 known + 5 unknown queries each; seed 916). "
         "Unknown is the positive class; score directions were fixed before evaluation (MSP: low = unknown; "
         "entropies: high = unknown). AUROC with 95% episode-bootstrap CI (2,000 replicates). Matching entropy "
         "is below chance on HMDB51 with the pre-fixed direction and is reported as is (§8.1).",
         "ROC curves, two panels. SSv2: B0 MSP 0.592, V1 MSP 0.586, V1 matching entropy 0.516, V1 predictive "
         "entropy 0.600. HMDB51: B0 MSP 0.748, V1 MSP 0.740, V1 matching entropy 0.446, V1 predictive entropy 0.759.",
         ["runs/eval-r7a_*/preds_r7a_r7a_test.npz", "reports/analysis/stats.json (r7a)"],
         "AUROC percentile 95% bootstrap over episodes, 2,000 replicates, seed 0")
    plt.close(fig)


def fig_r7b(st, plt):
    fig, axes = plt.subplots(1, 2, figsize=(120 * MM, 64 * MM), layout="constrained")
    for ax, (src, tgt) in zip(axes, (("ssv2", "hmdb51"), ("hmdb51", "ssv2"))):
        runs = [k for k, v in st["r7b"].items() if v["source"] == src]
        for x, rid in enumerate(runs):
            v = st["r7b"][rid]
            for dx, key, c, mk, lab in ((-0.12, "r7b", BLUE, "o", "all target test classes"),
                                         (0.12, "r7b_nooverlap", VERM, "s", "non-overlapping classes only")):
                a = v[key]["fused"]
                ax.errorbar(x + dx, a["mean"], yerr=a["ci95"], fmt=mk, color=c, mec="white", mew=0.6, ms=5,
                            elinewidth=1.0, label=lab if x == 0 else None)
        ax.set_xticks(range(len(runs)))
        ax.set_xticklabels([r.split("_")[0] for r in runs])
        ax.set_xlim(-0.6, len(runs) - 0.4)
        ax.set_title(f"{DS_LABEL[src]} → {DS_LABEL[tgt]}", loc="left", fontweight="bold")
        ax.set_ylabel("Fused accuracy on target (%)")
    hs, ls_ = axes[0].get_legend_handles_labels()
    fig.legend(hs, ls_, loc="outside lower center", ncol=2, fontsize=6)
    save(fig, "fig7_r7b_cross_dataset",
         "R7-B cross-dataset evaluation without gradient updates (source seed 916; 1,000 target episodes per "
         "version). Circles: all target test classes; squares: episodes regenerated from the non-overlapping "
         "class pool (overlap list frozen before evaluation). Bars: 95% episode CI. The two directions use "
         "different targets and are not compared with each other (§8.2).",
         "Dot plots. SSv2→HMDB51: B0 66.1/67.2, B2 62.8/66.5, V1 64.6/64.8. HMDB51→SSv2: B0 40.2/42.3, V1 38.0/39.0.",
         ["runs/eval-r7b_*/metrics_r7b.json"], "95% normal CI of the per-episode mean (n = 1,000)")
    plt.close(fig)


def fig_curves(st, plt):
    order = [("ssv2", m) for m in ("B0", "B1", "B2", "V0", "V1", "B0-P", "B0-T", "A-O", "A-M", "B3")] + \
            [("hmdb51", m) for m in ("B0", "B1", "B2", "V0", "V1")]
    fig, axes = plt.subplots(3, 5, figsize=(183 * MM, 110 * MM), layout="constrained", sharex=True)
    for ax, (ds, m) in zip(axes.ravel(), order):
        for s, (c, mk) in SEED_STYLE.items():
            rid = f"{m}_{ds}_s{s}"
            v = st["checkpoint_noise"].get(rid)
            if not v:
                continue
            e = np.array([h[0] for h in v["history"]]) / 1000
            a = np.array([h[1] for h in v["history"]])
            ci = v["val_ci95_approx"] or 0
            ax.fill_between(e, a - ci, a + ci, color=c, alpha=0.12, lw=0)
            ax.plot(e, a, "-", marker=mk, color=c, ms=3, mec="white", mew=0.4, label=f"seed {s}")
            b = v["best_episode"] / 1000
            ax.plot(b, v["best_val"], marker="*", color="black", ms=7, ls="", zorder=4)
        ax.set_title(f"{DS_LABEL[ds]} {m}", fontsize=6.5, loc="left")
        ax.set_xticks([2, 4, 6, 8, 10])
    for ax in axes[-1]:
        ax.set_xlabel("Training episodes (k)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Val. fused acc. (%)")
    from matplotlib.lines import Line2D

    h = [Line2D([], [], color=c, marker=mk, label=f"seed {s}", ms=3) for s, (c, mk) in SEED_STYLE.items()] + \
        [Line2D([], [], color="black", marker="*", ls="", ms=7, label="selected checkpoint (best val., ties → later)")]
    fig.legend(handles=h, loc="outside lower center", ncol=3, fontsize=6)
    save(fig, "figS1_validation_curves",
         "Validation accuracy (500 fixed validation episodes) every 2,000 training episodes; star: checkpoint "
         "selected by the pre-registered rule (highest validation accuracy, ties to the later one). Shaded band: "
         "approximate 95% CI of a 500-episode validation estimate (per-episode SD of the same run on the test "
         "manifest). Adjacent checkpoints usually differ by less than this band, so the selected checkpoint is "
         "partly determined by validation noise (exploratory).",
         "Small multiples of validation curves for 15 method/dataset cells; panels have their own y-axis range.",
         ["runs/*/val_history.json", "reports/analysis/stats.json (checkpoint_noise)"],
         "approximate normal 95% CI, n = 500 validation episodes")
    plt.close(fig)


def fig_query_order(st, plt):
    """All 120 query orders per checkpoint: one dot each (jittered), grouped by order type."""
    q = st["query_order"]
    fig, ax = plt.subplots(figsize=(110 * MM, 60 * MM), layout="constrained")
    labs = []
    rng = np.random.default_rng(0)
    for x, (rid, v) in enumerate(q.items()):
        per = v.get("per_order", [])
        for acc, invol in per:
            ax.plot(x + rng.uniform(-0.18, 0.18), acc, "o" if invol else "^", color=GREEN if invol else PURPLE,
                    ms=3, mec="none", alpha=0.8)
        ax.plot(x + 0.3, v["acc_identity_order"], "D", color=BLUE, mec="white", ms=6, zorder=4)
        labs.append(f"{rid.split('_')[0]}\n({v['layout'].replace('_', ' ')})")
    from matplotlib.lines import Line2D

    h = [Line2D([], [], color=BLUE, marker="D", ls="", mec="white", ms=6, label="test protocol (query order = class order)"),
         Line2D([], [], color=GREEN, marker="o", ls="", ms=4, label=r"other involutions ($\pi = \pi^{-1}$), 25 orders"),
         Line2D([], [], color=PURPLE, marker="^", ls="", ms=4, label="non-involutions, 94 orders")]
    ax.axhline(20, color=GRAY, lw=0.6, ls=":")
    ax.text(1.5, 20.8, "chance", fontsize=6, color=GRAY, ha="right")
    ax.set_xticks(range(len(labs)))
    ax.set_xticklabels(labs)
    ax.set_xlim(-0.5, len(labs) - 0.3)
    ax.set_ylim(0, 70)
    ax.set_ylabel("Fused accuracy (%)")
    fig.legend(handles=h, loc="outside right center", fontsize=6)
    t = q.get("B0-T_ssv2_s916", {})
    save(fig, "figS2_query_order",
         "Exploratory check of implementation difference X2 using saved test scores only (SSv2, seed 916, 10,000 "
         "episodes). In every test episode the query of class c sits in slot c. With the legacy transposed layout "
         "(B0-T) the semantic score of (query i, class j) is computed from query j. Permuting the queries permutes "
         "the rows of the visual and semantic score matrices (Task-MSA uses no position over the query axis), so "
         f"all 5! = 120 orders can be evaluated exactly: B0-T averages {t.get('acc_all_orders_mean', float('nan')):.1f}% "
         f"(range {t.get('acc_all_orders_min', float('nan')):.1f}–{t.get('acc_all_orders_max', float('nan')):.1f}%); "
         "all 26 involutions (the protocol order is one) give 59.4–61.0%, all 94 other orders 25.6–40.4%; "
         "B0 is identical for every "
         "order. The fused score of the original implementation is therefore sensitive to the query arrangement, "
         "and its advantage under the default arrangement does not support a stronger recognition ability.",
         "Strip plot of 120 accuracies per checkpoint: B0-T involutions near 60%, other orders 25–45%; B0 all 57.1%.",
         ["runs/eval-closed_B0-T_ssv2_s916/preds_closed.npz", "runs/eval-closed_B0_ssv2_s916/preds_closed.npz"],
         "exact enumeration of all 120 orders (no sampling)")
    plt.close(fig)


def main():
    st = read_json(paths.proj("reports", "analysis", "stats.json"))
    plt = plt_()
    for f in (fig_main, fig_forest, fig_r6, fig_r7a, fig_r7b, fig_curves, fig_query_order):
        f(st, plt)
    d = out_dir()
    (d / "MANIFEST.json").write_text(json.dumps({"generated_by": "tools/figures.py", "figures": MANIFEST},
                                                indent=1), encoding="utf-8")
    (d / "CAPTIONS.md").write_text("# Figure captions and alt text\n\nFig. 1 (P matrices for the frozen "
                                   "reports/vis_list.json, rendered on the server by figure1/export_cloud.py + "
                                   "figure1/render.py): see fig1/README.md and code/figure1/PROVENANCE.md.\n\n" + "\n".join(CAPTIONS), encoding="utf-8")
    print(f"-> {d} ({len(MANIFEST)} figures)")


if __name__ == "__main__":
    main()
