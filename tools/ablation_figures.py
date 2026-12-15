"""Figures for the E1-E4 supplementary ablations, drawn only from the archived summaries in this repository.

    python -I tools/ablation_figures.py --out <dir>

Reads ablation_f4622c1/ and ablation_e3_ccb081a/ (byte-for-byte copies of the full-archive summaries);
writes figE1..figE4 as PDF (vector) and 600-dpi PNG, plus the plotted numbers as CSV next to each figure.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import TwoSlopeNorm  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
E124, E3 = ROOT / "ablation_f4622c1", ROOT / "ablation_e3_ccb081a"
INK, MUTED, BLUE, TEAL, AMBER, LIGHT = "#162B3D", "#496174", "#256397", "#007F78", "#BD5417", "#D3DEE3"
MM = 1 / 25.4
SEEDS = (916, 2026)
SEED_STYLE = {916: (BLUE, "o"), 2026: (AMBER, "s")}
plt.rcParams.update({
    "font.family": ["Noto Sans SC", "Arial", "Microsoft YaHei", "DejaVu Sans"], "font.size": 8,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
    "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
    "svg.fonttype": "none", "axes.unicode_minus": True, "legend.frameon": False,
    "mathtext.fontset": "custom", "mathtext.rm": "Noto Sans SC", "mathtext.it": "Arial:italic", "mathtext.bf": "Noto Sans SC:bold",
})
TX = {"T0": "$T_0$", "Ta": "$T_a$", "Td": "$T_d$"}


def load(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def save(fig, out, name, rows):
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", dpi=600, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    with open(out / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def interval(ax, y, r, color, marker, size=3.6):
    ax.plot([r["lo"], r["hi"]], [y, y], color=color, lw=1.2, solid_capstyle="butt")
    ax.plot(r["mean"], y, marker, color=color, ms=size, mec="white", mew=0.4, zorder=3)


def legend_seeds(fig, y=-0.04):
    h = [plt.Line2D([], [], marker=SEED_STYLE[s][1], color=SEED_STYLE[s][0], ls="-", lw=1.2, ms=3.6,
                    label=f"种子 {s}") for s in SEEDS]
    fig.legend(handles=h, loc="lower center", ncol=2, bbox_to_anchor=(0.5, y), fontsize=7.5)


def fig_e1(out):
    effects = [("prior_relaxed", "B2 − A-O\n（半松弛下的先验）"), ("prior_strict", "A-M − A-OM\n（严格列下的先验）"),
               ("relax_prior", "B2 − A-M\n（有先验时放宽列）"), ("relax_no_prior", "A-O − A-OM\n（无先验时放宽列）"),
               ("interaction", "交互 I")]
    branches = [("vis", "视觉分支"), ("sem", "语义分支"), ("fused", "融合输出")]
    data = {s: load(E124 / f"E1/val_s{s}_summary.json")["paired"]["last"] for s in SEEDS}
    fig, axes = plt.subplots(1, 3, figsize=(175 * MM, 62 * MM), sharey=True, gridspec_kw={"wspace": 0.08})
    rows = []
    for ax, (b, title) in zip(axes, branches):
        for i, (e, _) in enumerate(effects):
            y = len(effects) - 1 - i
            for j, s in enumerate(SEEDS):
                r = data[s][f"{b}/{e}_pp"]
                interval(ax, y + (0.13 if j == 0 else -0.13), r, *SEED_STYLE[s])
                rows.append(dict(branch=b, effect=e, seed=s, **r))
        ax.axvline(0, color=INK, lw=0.7)
        ax.axhspan(-0.5, 0.5, color="#EBF7F4", zorder=0)
        ax.set_title(title, fontsize=8.5, fontweight="bold", loc="left", pad=3)
        ax.grid(axis="x", color=LIGHT, lw=0.5)
        ax.set_axisbelow(True)
        ax.set_xlabel("准确率差（百分点）")
    axes[0].set_yticks(range(len(effects)), [lab for _, lab in effects][::-1], fontsize=7.2)
    axes[0].tick_params(axis="y", length=0)
    axes[0].set_ylim(-0.6, len(effects) - 0.4)
    legend_seeds(fig, -0.17)
    save(fig, out, "figE1_factorial", rows)


def fig_e2(out):
    eps, alpha = (0.01, 0.025, 0.05, 0.1), (0.0, 0.5, 1.0, 2.0, 4.0)
    S = {s: load(E124 / f"E2/s{s}_summary.json")["paired"] for s in SEEDS}
    rows = []
    for s in SEEDS:
        for e in eps:
            for a in alpha:
                t = f"eps{e:g}_alpha{a:g}"
                rows.append(dict(seed=s, eps=e, alpha=a, d_fused=S[s][f"{t}/fused/vs_base_pp"]["mean"],
                                 d_fused_lo=S[s][f"{t}/fused/vs_base_pp"]["lo"],
                                 d_fused_hi=S[s][f"{t}/fused/vs_base_pp"]["hi"],
                                 d_sem=S[s][f"{t}/sem/vs_base_pp"]["mean"],
                                 d_fused_const=S[s][f"{t}/fused/vs_const_pp"]["mean"],
                                 d_fused_const_lo=S[s][f"{t}/fused/vs_const_pp"]["lo"],
                                 d_fused_const_hi=S[s][f"{t}/fused/vs_const_pp"]["hi"],
                                 tv_base=S[s][f"{t}/all_pairs/tv_base"]["mean"],
                                 tv_const=S[s][f"{t}/all_pairs/tv_const"]["mean"]))
    fig = plt.figure(figsize=(175 * MM, 60 * MM))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.15], wspace=0.42)
    norm = TwoSlopeNorm(vmin=-0.8, vcenter=0, vmax=0.8)
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("div", [AMBER, "#F7F7F7", TEAL])
    for k, s in enumerate(SEEDS):
        ax = fig.add_subplot(gs[k])
        m = np.array([[next(r["d_fused"] for r in rows if r["seed"] == s and r["eps"] == e and r["alpha"] == a)
                       for a in alpha] for e in eps])
        im = ax.imshow(m, cmap=cmap, norm=norm, aspect="auto")
        for i in range(len(eps)):
            for j in range(len(alpha)):
                r = next(r for r in rows if r["seed"] == s and r["eps"] == eps[i] and r["alpha"] == alpha[j])
                sig = r["d_fused_lo"] > 0 or r["d_fused_hi"] < 0
                ax.text(j, i, f"{m[i, j]:+.2f}".replace("-", "−") + ("*" if sig else ""), ha="center", va="center",
                        fontsize=6.6, color=INK, fontweight="bold" if sig else "normal")
        ax.set_xticks(range(len(alpha)), [f"{a:g}" for a in alpha])
        ax.set_yticks(range(len(eps)), [f"{e:g}" for e in eps])
        ax.set_xlabel("内容尺度 α")
        if k == 0:
            ax.set_ylabel("熵正则 ε")
        ax.set_title(f"种子 {s}：Δ融合（相对原始 B2）", fontsize=8, fontweight="bold", loc="left", pad=3)
        ax.add_patch(plt.Rectangle((alpha.index(1.0) - 0.5, eps.index(0.05) - 0.5), 1, 1, fill=False, ec=INK, lw=1.0))
        for sp in ax.spines.values():
            sp.set_visible(False)
    cb = fig.colorbar(im, ax=fig.axes[:2], orientation="horizontal", fraction=0.06, pad=0.22, shrink=0.6, aspect=30)
    cb.set_label("Δ融合（百分点；* 表示配对区间不含 0）", fontsize=7)
    cb.outline.set_visible(False)
    ax = fig.add_subplot(gs[2])
    eps_col = dict(zip(eps, ["#073550", "#238E8B", "#6BC5B6", "#B9D9D3"]))
    for r in rows:
        if r["alpha"] == 0:
            continue  # alpha = 0 is the same-epsilon reference itself
        c, mk = eps_col[r["eps"]], SEED_STYLE[r["seed"]][1]
        ax.plot(r["tv_const"], r["d_fused_const"], mk, color=c, ms=3.6, mec="white", mew=0.4)
    for r in rows:
        if (r["eps"], r["alpha"]) in ((0.05, 1.0), (0.01, 4.0)):
            ax.plot(r["tv_const"], r["d_fused_const"], "o", ms=8, mfc="none", mec=INK,
                    mew=0.9 if r["alpha"] == 1.0 else 0.6, ls="")
            if r["alpha"] == 4.0:
                ax.plot(r["tv_const"], r["d_fused_const"], "o", ms=11, mfc="none", mec=INK, mew=0.6, ls="")
    ax.axhline(0, color=INK, lw=0.7)
    ax.set_xlabel("TV（相对同 ε 的无内容参考 α = 0）")
    ax.set_ylabel("Δ融合（百分点，相对同 ε 参考）")
    ax.grid(color=LIGHT, lw=0.5)
    ax.set_axisbelow(True)
    h = [plt.Line2D([], [], marker="o", ls="", color=eps_col[e], ms=3.6, label=f"ε = {e:g}") for e in eps]
    h += [plt.Line2D([], [], marker=SEED_STYLE[s][1], ls="", color=MUTED, ms=3.6, label=f"种子 {s}") for s in SEEDS]
    h += [plt.Line2D([], [], marker="o", ls="", mfc="none", mec=INK, ms=8, label="原始 B2"),
          plt.Line2D([], [], marker="o", ls="", mfc="none", mec=INK, ms=11, label="ε = 0.01, α = 4")]
    ax.legend(handles=h, fontsize=6.4, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=4, handletextpad=0.2,
              columnspacing=0.5)
    ax.set_title("对齐变化与融合准确率（32 格，区间均含 0）", fontsize=7.6, fontweight="bold", loc="left", pad=3)
    save(fig, out, "figE2_entropy_scale", rows)


def fig_e3(out):
    texts = ("T0", "Ta", "Td")
    st = {s: load(E3 / f"statistics/s{s}_summary.json")["paired"] for s in SEEDS}
    rows = []
    fig, axes = plt.subplots(2, 2, figsize=(120 * MM, 92 * MM), gridspec_kw={"wspace": 0.35, "hspace": 0.55})
    for i, s in enumerate(SEEDS):
        for j, (b, name) in enumerate((("own_sem_pct", "语义（原始 OT）"), ("own_fused_pct", "融合（原始 OT）"))):
            m = np.array([[st[s][f"last/{tr}/{inf}/{b}"]["mean"] for inf in texts] for tr in texts])
            for a, tr in enumerate(texts):
                for c, inf in enumerate(texts):
                    rows.append(dict(seed=s, branch=b, train=tr, infer=inf, acc=m[a, c]))
            ax = axes[i, j]
            ax.imshow(m - m.mean(), cmap=matplotlib.colors.LinearSegmentedColormap.from_list(
                "d", [AMBER, "#F7F7F7", TEAL]), vmin=-2.2, vmax=2.2)
            for a in range(3):
                for c in range(3):
                    ax.text(c, a, f"{m[a, c]:.2f}", ha="center", va="center", fontsize=7,
                            fontweight="bold" if a == c else "normal")
            ax.set_xticks(range(3), [TX[t] for t in texts])
            ax.set_yticks(range(3), [TX[t] for t in texts])
            ax.set_xlabel("推理文本")
            ax.set_ylabel("训练文本")
            ax.set_title(f"种子 {s} · {name}", fontsize=8, fontweight="bold", loc="left", pad=3)
            for sp in ax.spines.values():
                sp.set_visible(False)
    save(fig, out, "figE3a_cross", rows)

    text = load(E3 / "text_metrics/text.json")["results"]
    fig, axes = plt.subplots(1, 4, figsize=(175 * MM, 62 * MM),
                             gridspec_kw={"wspace": 0.70, "width_ratios": [1.15, 0.9, 0.9, 1.0]})
    rows = []
    ax = axes[0]
    encs = [("CLIP", "CLIP"), ("B2_ssv2_s916", "B2 适配器 916"), ("B2_ssv2_s2026", "B2 适配器 2026")]
    for k, (enc, lab) in enumerate(encs):
        for d, (split, col) in enumerate((("train", MUTED), ("val", TEAL))):
            r = text[enc][split]["paired"]["Td-Ta/D_text"]
            interval(ax, len(encs) - 1 - k + (0.14 if d == 0 else -0.14), r, col, "o")
            rows.append(dict(panel="D_text", group=enc, split=split, **r))
    ax.set_yticks(range(len(encs)), [lab for _, lab in encs][::-1], fontsize=7)
    ax.set_title("(a) 文本阶段距离 $D_{\\mathrm{text}}$", fontsize=7.8, fontweight="bold", loc="left", pad=3)
    ax.set_xlabel("$T_d - T_a$（按类别）")
    fixed = [(tr, s) for tr in texts for s in SEEDS]
    ylab = [f"{TX[tr]} · {s}" for tr, s in fixed]
    for col, (ax, metric, scale, title, xl) in enumerate((
            (axes[1], "all/D_C", 1000, "(b1) 阶段响应 $D_C$", "×10$^{-3}$"),
            (axes[2], "own_sem_pp", 1, "(b2) 语义准确率", "百分点"))):
        for k, (tr, s) in enumerate(fixed):
            r = st[s][f"last/train_{tr}/infer_Td-Ta/{metric}"]
            interval(ax, len(fixed) - 1 - k, {q: scale * v for q, v in r.items()}, *SEED_STYLE[s])
            rows.append(dict(panel=metric, group=f"train_{tr}", split=f"s{s}", **r))
        ax.set_yticks(range(len(fixed)), ylab[::-1] if col == 0 else [""] * len(fixed), fontsize=6.8)
        ax.set_title(title, fontsize=7.8, fontweight="bold", loc="left", pad=3)
        ax.set_xlabel(xl)
    ax = axes[3]
    for k, v in enumerate(("own", "constref", "fixed", "uniform")):
        for j, s in enumerate(SEEDS):
            r = st[s][f"last/diagonal/Td-Ta/{v}_sem_pp"]
            interval(ax, 3 - k + (0.14 if j == 0 else -0.14), r, *SEED_STYLE[s])
            rows.append(dict(panel="semantic_matched", group=v, split=f"s{s}", **r))
    ax.set_yticks(range(4), ["原始 OT", "恒定参考", "固定窗口", "均匀分配"][::-1], fontsize=7)
    ax.set_title("(c) 语义准确率", fontsize=7.8, fontweight="bold", loc="left", pad=3)
    ax.set_xlabel("$T_d{\\to}T_d - T_a{\\to}T_a$\n（百分点）")
    b1, b2, c = axes[1].get_position(), axes[2].get_position(), axes[3].get_position()
    fig.text((b1.x0 + b2.x1) / 2, b1.y1 + 0.13, "固定 10k 模型，只把推理文本从 $T_a$ 换成 $T_d$",
             fontsize=7.4, color=INK, ha="center")
    fig.text((c.x0 + c.x1) / 2, c.y1 + 0.13, "训练与推理文本同时改变", fontsize=7.4, color=INK, ha="center")
    for ax in axes:
        ax.axvline(0, color=INK, lw=0.7)
        ax.grid(axis="x", color=LIGHT, lw=0.5)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
    h = [plt.Line2D([], [], marker="o", color=MUTED, ms=3.6, lw=1.2, label="(a) 训练 64 类"),
         plt.Line2D([], [], marker="o", color=TEAL, ms=3.6, lw=1.2, label="(a) 验证 12 类")]
    h += [plt.Line2D([], [], marker=SEED_STYLE[s][1], color=SEED_STYLE[s][0], ms=3.6, lw=1.2, label=f"(b)(c) 种子 {s}")
          for s in SEEDS]
    fig.legend(handles=h, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.25), fontsize=7.2)
    save(fig, out, "figE3b_layers", rows)


def fig_e4(out):
    betas = (0.0, 0.10, 0.25, 0.50, 0.75, 0.90, 1.0)
    runs = [("B2_ssv2_s916", "B2 916", BLUE, "o"), ("B2_ssv2_s2026", "B2 2026", AMBER, "s"),
            ("A-O_ssv2_s916", "A-O 916", TEAL, "D")]
    P = {rid: load(E124 / f"E4/{rid}.json")["paired"] for rid, *_ in runs}
    rows = []
    fig, axes = plt.subplots(1, 3, figsize=(175 * MM, 78 * MM), gridspec_kw={"wspace": 0.62, "width_ratios": [1, 1, 1.15]})
    for ax, rule, name in ((axes[0], "add", "原始分数加权"), (axes[1], "norm", "逐查询标准化加权")):
        for rid, lab, col, mk in runs:
            y = [P[rid][f"{rule}_{b:.2f}/own/accuracy_pct"]["mean"] for b in betas]
            ax.plot(betas, y, "-", marker=mk, color=col, ms=3, lw=1.0, mec="white", mew=0.4, label=lab)
            ax.axhline(P[rid]["mul/own/accuracy_pct"]["mean"], color=col, lw=0.7, ls=":")
            rows += [dict(rule=rule, beta=b, run=rid, own_pct=v) for b, v in zip(betas, y)]
        ax.set_xlabel("语义权重 β")
        ax.set_title(name, fontsize=8, fontweight="bold", loc="left", pad=3)
        ax.grid(color=LIGHT, lw=0.5)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("融合准确率（%，原始 OT）")
    axes[0].legend(fontsize=6.8, loc="lower center")
    ax = axes[2]
    reps = [("add_0.50", "等权原始加法"), ("norm_0.50", "等权标准化加法"), ("add_1.00", "仅语义（β = 1）")]
    for k, (tag, lab) in enumerate(reps):
        for j, (rid, rl, col, mk) in enumerate(runs):
            r = P[rid][f"{tag}/own_minus_constref_did_pp"]
            interval(ax, len(reps) - 1 - k + (1 - j) * 0.22, r, col, mk, 3.2)
            rows.append(dict(rule=tag, beta=None, run=rid, own_pct=None, did=r["mean"], lo=r["lo"], hi=r["hi"]))
    for tag in [f"{r}_{b:.2f}" for r in ("add", "norm") for b in betas]:
        for rid, *_ in runs:
            r = P[rid][f"{tag}/own_minus_constref_did_pp"]
            rows.append(dict(rule=tag, beta=None, run=rid, own_pct=None, did=r["mean"], lo=r["lo"], hi=r["hi"]))
    ax.axvline(0, color=INK, lw=0.7)
    ax.set_yticks(range(len(reps)), [lab for _, lab in reps][::-1], fontsize=7)
    ax.set_ylim(-0.6, len(reps) - 0.4)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("own − constref 差中之差（相对乘法，百分点）")
    ax.set_title("代表条件（解释用，不择优；完整结果见分析报告附录 E.4）", fontsize=7.2, fontweight="bold", loc="left", pad=3)
    ax.grid(axis="x", color=LIGHT, lw=0.5)
    ax.set_axisbelow(True)
    rows = [{k: r.get(k) for k in ("rule", "beta", "run", "own_pct", "did", "lo", "hi")} for r in rows]
    save(fig, out, "figE4_fusion", rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    out = ap.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    fig_e1(out)
    fig_e2(out)
    fig_e3(out)
    fig_e4(out)
    print("written", sorted(p.name for p in out.glob("fig*.pdf")))


if __name__ == "__main__":
    main()
