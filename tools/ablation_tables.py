"""Render the complete E1-E4 appendix tables (Markdown) directly from the archived summaries.

    python -I tools/ablation_tables.py --out <file.md>

Every number comes from ablation_f4622c1/ and ablation_e3_ccb081a/ (byte-for-byte copies of the full-archive
summaries, re-verified by tools/ablation_verify.py). Nothing is typed by hand.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
E124, E3 = ROOT / "ablation_f4622c1", ROOT / "ablation_e3_ccb081a"
SEEDS = (916, 2026)
EPS, ALPHA = (0.01, 0.025, 0.05, 0.1), (0.0, 0.5, 1.0, 2.0, 4.0)
BETAS = (0.0, 0.10, 0.25, 0.50, 0.75, 0.90, 1.0)
VARIANTS = ("own", "constref", "fixed", "uniform")
TEXTS = ("T0", "Ta", "Td")
PAIRS = (("Ta", "T0"), ("Td", "Ta"), ("Td", "T0"))
M = "−"


def load(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def num(x, d=2, sign=True):
    s = f"{x:+.{d}f}" if sign else f"{x:.{d}f}"
    return s.replace("-", M)


def ci(r, d=2, sign=True):
    return f"{num(r['mean'], d, sign)} [{num(r['lo'], d, sign)}, {num(r['hi'], d, sign)}]"


def table(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out) + "\n"


def flip(t):
    return f"{t['changed_fraction'] * 2500:.0f} / {t['right_to_wrong']} / {t['wrong_to_right']}"


def e1(md):
    md.append("### E.1 E1　时序先验 × 列边际（2×2）\n")
    md.append("每格为准确率（%）或配对差（百分点）及 95% 区间。last = 统一 10k（主分析）；best = D7 选模（同一验证集选出，受选择偏差影响）。"
              "交互 I = (B2 − A-O) − (A-M − A-OM)。\n")
    for s in SEEDS:
        sm = load(E124 / f"E1/val_s{s}_summary.json")
        for pol in ("last", "best"):
            p = sm["paired"][pol]
            md.append(f"**种子 {s} · {pol}**（步数："
                      + "，".join(f"{m} {sm['inputs'][f'{m}_ssv2_s{s}_{pol}']['episode']}" for m in ("B2", "A-O", "A-M", "A-OM"))
                      + "）\n")
            rows = [[m] + [ci(p[f"{b}/{m}_pct"], 2, False) for b in ("vis", "sem", "fused")] for m in ("B2", "A-O", "A-M", "A-OM")]
            names = dict(prior_relaxed="B2 − A-O", prior_strict="A-M − A-OM", relax_prior="B2 − A-M",
                         relax_no_prior="A-O − A-OM", interaction="交互 I")
            rows += [[n] + [ci(p[f"{b}/{e}_pp"]) for b in ("vis", "sem", "fused")] for e, n in names.items()]
            md.append(table(["方法 / 效应", "视觉", "语义", "融合"], rows))


def e2(md):
    md.append("### E.2 E2　熵正则 ε × 内容尺度 α（两个冻结 B2 best，40 格）\n")
    md.append("α 只缩放求解对齐时使用的相似度，最终评分始终用未缩放的真实 C；τ = 1，ρ = τ/(τ+ε) 随 ε 变化。"
              "“相对 B2”= 相对原始 B2（ε = 0.05，α = 1）；“相对参考”= 相对同 ε 的 α = 0（无内容参考）。"
              "翻转列为融合预测相对原始 B2 的“改变 / 对→错 / 错→对”条数（2,500 条查询）。\n")
    for s in SEEDS:
        sm = load(E124 / f"E2/s{s}_summary.json")
        p, cells = sm["paired"], sm["cells"]
        rows, rows2 = [], []
        for e in EPS:
            for a in ALPHA:
                t = f"eps{e:g}_alpha{a:g}"
                c = cells[t]
                rows.append([f"{e:g}", f"{a:g}", f"{c['rho']:.3f}",
                             num(p[f"{t}/vis/accuracy_pct"]["mean"], 2, False), num(p[f"{t}/sem/accuracy_pct"]["mean"], 2, False),
                             num(p[f"{t}/fused/accuracy_pct"]["mean"], 2, False),
                             ci(p[f"{t}/sem/vs_base_pp"]), ci(p[f"{t}/fused/vs_base_pp"]),
                             ci(p[f"{t}/sem/vs_const_pp"]), ci(p[f"{t}/fused/vs_const_pp"]), flip(c["fused"]["base"])])
                cv = c["convergence"]
                rows2.append([f"{e:g}", f"{a:g}", num(p[f"{t}/all_pairs/tv_const"]["mean"], 6, False),
                              num(p[f"{t}/true_pairs/tv_const"]["mean"], 6, False), num(p[f"{t}/all_pairs/tv_base"]["mean"], 6, False),
                              num(p[f"{t}/all_pairs/entropy"]["mean"], 6, False), num(p[f"{t}/true_pairs/entropy"]["mean"], 6, False),
                              " / ".join(f"{x:.4f}" for x in c["alignment"]["all_pairs"]["stage_mean"]),
                              num(p[f"{t}/sem/margin"]["mean"], 5, False), num(p[f"{t}/fused/margin"]["mean"], 4, False),
                              " / ".join(f"{x:g}" for x in cv["iters"]), f"{cv['col_deviation']:.4f}", cv["hit_max"],
                              "有效" if cv["valid"] else "无效"])
        md.append(f"**种子 {s} · 准确率与配对差**\n")
        md.append(table(["ε", "α", "ρ", "视觉", "语义", "融合", "Δ语义 相对B2", "Δ融合 相对B2", "Δ语义 相对参考",
                         "Δ融合 相对参考", "融合翻转"], rows))
        md.append(f"**种子 {s} · 对齐形态与求解诊断**（TV 参考 = 相对同 ε 的 α = 0；TV B2 = 相对原始 B2；"
                  "H = 归一化条件匹配熵；迭代为分位数 0/50/100%）\n")
        md.append(table(["ε", "α", "TV 参考 全部", "TV 参考 真类", "TV B2 全部", "H 全部", "H 真类", "列质量 1/2/3",
                         "语义 margin", "融合 margin", "迭代", "列偏差", "触顶", "状态"], rows2))
        rep = load(E124 / f"E2/s{s}_replication.json")
        md.append(f"复现核对：own 与 constref 的融合分数最大绝对差 {rep['own']['max_abs_fused']:g} / "
                  f"{rep['constref']['max_abs_fused']:g}，视觉分数改变 {rep['own']['vis_changed']} / {rep['constref']['vis_changed']}。\n")


def e3(md):
    md.append("### E.3 E3　阶段文本与模型适应\n")
    md.append("**文本指标（服务器 FP16 编码，按类别配对）。** D_text = 1 − 三个阶段两两余弦的均值；adjacent = 相邻阶段；"
              "minimum = 最近一对阶段的距离；between_centres = 类中心到其他类的平均距离。\n")
    text = load(E3 / "text_metrics/text.json")["results"]
    rows = []
    for enc in ("CLIP", "B2_ssv2_s916", "B2_ssv2_s2026"):
        for split in ("train", "val"):
            r = text[enc][split]
            for m in ("D_text", "adjacent", "minimum", "cos12", "cos13", "cos23", "between_centres"):
                inc = sum(1 for v in r["by_class"][f"Td-Ta/{m}"] if v > 0)
                rows.append([enc, f"{split}（{r['n']}）", m] + [num(r["paired"][f"{t}/{m}"]["mean"], 6, False) for t in TEXTS]
                            + [ci(r["paired"][f"Td-Ta/{m}"], 6), f"{inc}/{r['n']}"])
    md.append(table(["编码器", "划分", "指标", "T0", "Ta", "Td", "Td − Ta [95% CI]", "增加类数"], rows))
    for s in SEEDS:
        sm = load(E3 / f"statistics/s{s}_summary.json")
        p, ch = sm["paired"], sm["changes"]
        keys = [("best", "T0", t) for t in TEXTS] + [("best", "Ta", "Ta"), ("best", "Td", "Td")] + \
               [("last", a, b) for a in TEXTS for b in TEXTS]
        rows, rows2 = [], []
        for k in keys:
            g = "/".join(k)
            rows.append([k[0], f"{k[1]}→{k[2]}", num(p[f"{g}/vis_pct"]["mean"], 2, False)]
                        + [num(p[f"{g}/{v}_{b}_pct"]["mean"], 2, False) for v in VARIANTS for b in ("sem", "fused")]
                        + [num(p[f"{g}/G_sem_pp"]["mean"]), num(p[f"{g}/G_fused_pp"]["mean"])])
            rows2.append([k[0], f"{k[1]}→{k[2]}"] + [num(p[f"{g}/{sc}/D_C"]["mean"], 6, False) for sc in ("all", "true", "wrong")]
                         + [num(p[f"{g}/all/time_rms"]["mean"], 6, False), num(p[f"{g}/all/tv"]["mean"], 6, False),
                            num(p[f"{g}/true/tv"]["mean"], 6, False), num(p[f"{g}/all/entropy"]["mean"], 6, False),
                            " / ".join(f"{p[f'{g}/all/mass{i}']['mean']:.4f}" for i in range(3)), sm["cells"][g]["hits"]])
        md.append(f"**种子 {s} · 全部单元格的准确率（%）**（G = own − constref，百分点）\n")
        md.append(table(["检查点", "训练→推理", "视觉"] + [f"{v} {'语义' if b == 'sem' else '融合'}" for v in VARIANTS
                                                       for b in ("sem", "fused")] + ["G 语义", "G 融合"], rows))
        md.append(f"**种子 {s} · 对齐诊断**（D_C：同一时间位置上阶段相似度逐行中心化后的 RMS；time_rms：沿时间轴的起伏；"
                  "TV 相对 constref；列质量为全部配对的均值）\n")
        md.append(table(["检查点", "训练→推理", "D_C 全部", "D_C 真类", "D_C 错类", "time_rms", "TV 全部", "TV 真类", "条件熵",
                         "列质量 1/2/3", "OT 触顶"], rows2))
        rows = []
        for pol in ("last", "best"):
            for a, b in PAIRS:
                tag = f"{pol}/diagonal/{a}-{b}"
                for v in ["vis"] + [f"{x}_{y}" for x in VARIANTS for y in ("sem", "fused")]:
                    rows.append([pol, f"{a}→{a} − {b}→{b}", v, ci(p[f"{tag}/{v}_pp"]), flip(ch[tag][v])])
        md.append(f"**种子 {s} · 对角线直接差值**（翻转方向为 B→A：改变 / 对→错 / 错→对）\n")
        md.append(table(["检查点", "对比", "分支", "差值 [95% CI]", "翻转"], rows))
        rows = []
        for pol, tr in [("best", "T0")] + [("last", t) for t in TEXTS]:
            tag = f"{pol}/train_{tr}/infer_Td-Ta"
            rows.append([pol, tr] + [ci(p[f"{tag}/{sc}/D_C"], 6) for sc in ("all", "true", "wrong")]
                        + [ci(p[f"{tag}/all/time_rms"], 6), ci(p[f"{tag}/all/tv"], 6), ci(p[f"{tag}/own_sem_pp"]),
                           ci(p[f"{tag}/own_fused_pp"])])
        md.append(f"**种子 {s} · 固定训练文本，推理 Td − Ta**\n")
        md.append(table(["检查点", "训练文本", "D_C 全部", "D_C 真类", "D_C 错类", "time_rms", "TV", "语义 own", "融合 own"], rows))
        rows = []
        for inf in TEXTS:
            for a, b in PAIRS:
                tag = f"last/infer_{inf}/train_{a}-{b}"
                rows.append([inf, f"{a} − {b}", ci(p[f"{tag}/vis_pp"]), ci(p[f"{tag}/own_sem_pp"]), ci(p[f"{tag}/own_fused_pp"]),
                             ci(p[f"{tag}/all/D_C"], 6)])
        md.append(f"**种子 {s} · 固定推理文本，比较训练文本（last）**\n")
        md.append(table(["推理文本", "训练文本差", "视觉", "语义 own", "融合 own", "D_C 全部"], rows))
        rows = []
        for pol, tr in [("best", "T0")] + [("last", t) for t in TEXTS]:
            rows.append([pol, tr, "I_text"] + [ci(p[f"{pol}/train_{tr}/I_text_{b}_pp"]) for b in ("sem", "fused")])
        for v in VARIANTS:
            rows.append(["last", "—", f"I_adapt · {v}"] + [ci(p[f"last/I_adapt_{v}_{b}_pp"]) for b in ("sem", "fused")])
        md.append(f"**种子 {s} · I_text = G(Td) − G(Ta)；I_adapt = (Td→Td − Td→Ta) − (Ta→Td − Ta→Ta)**\n")
        md.append(table(["检查点", "训练", "指标", "语义", "融合"], rows))


def e4(md):
    md.append("### E.4 E4　融合规则（3 个检查点 × 4 种对齐 × 15 种规则 = 180 格）\n")
    md.append("add = 原始分数加权 64·[(1−β)·v + β·s]；norm = 每条查询五个候选分别标准化后加权；β 为语义权重，β = 0 / 1 即仅视觉 / 仅语义。"
              "DID = (own − X)[规则] − (own − X)[乘法]。一致率为 own 与 constref 预测相同的比例；分歧 = 视觉与语义分支 Top-1 不同的查询数，"
              "跟随比例为这些查询中融合预测与视觉 / 语义 / 两者都不同的比例。\n")
    for rid in ("B2_ssv2_s916", "B2_ssv2_s2026", "A-O_ssv2_s916"):
        d = load(E124 / f"E4/{rid}.json")
        p, cells = d["paired"], d["cells"]
        tags = ["mul"] + [f"{r}_{b:.2f}" for r in ("add", "norm") for b in BETAS]
        rows, rows2 = [], []
        for t in tags:
            rows.append([t] + [num(p[f"{t}/{v}/accuracy_pct"]["mean"], 2, False) for v in VARIANTS]
                        + [ci(p[f"{t}/own/vs_mul_pp"])] + [ci(p[f"{t}/own_minus_{x}_pp"]) for x in VARIANTS[1:]]
                        + [ci(p[f"{t}/own_minus_constref_did_pp"])])
            c = cells[f"{t}/own"]
            rows2.append([t, f"{1 - c['vs_constref']['changed_fraction']:.4f}", c["disagreements"],
                          f"{c['follow_vis']:.3f} / {c['follow_sem']:.3f} / {c['neither']:.3f}",
                          ci(p[f"{t}/own_minus_fixed_did_pp"]), ci(p[f"{t}/own_minus_uniform_did_pp"]),
                          f"{c['vis']['mean_sd']:.4f} / {c['sem']['mean_sd']:.4f} / {c['fused']['mean_sd']:.4f}",
                          c["vis"]["zero"] + c["sem"]["zero"] + c["fused"]["zero"] + c["vis"]["near_zero"]
                          + c["sem"]["near_zero"] + c["fused"]["near_zero"]])
        md.append(f"**{rid} · 准确率（%）与 own 的配对差**\n")
        md.append(table(["规则", "own", "constref", "fixed", "uniform", "own 相对乘法", "own − constref", "own − fixed",
                         "own − uniform", "DID constref"], rows))
        md.append(f"**{rid} · 一致性、分支分歧、其余 DID 与分数尺度（own）**\n")
        md.append(table(["规则", "own/constref 一致率", "分支分歧", "跟随 视觉/语义/都不", "DID fixed", "DID uniform",
                         "逐查询 SD 视觉/语义/融合", "零或近零 SD"], rows2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    md = ["## 附录 E　补充消融 E1–E4 完整结果（自动生成）\n",
          "由 `code/tools/ablation_tables.py` 从仓库 `ablation_f4622c1/`、`ablation_e3_ccb081a/` 中的归档摘要直接生成；"
          "这些摘要已由 `code/tools/ablation_verify.py` 从完整归档的逐查询数组独立复算（4,681 个配对统计量，最大差 ≤ 1.9e−15）。"
          "全部为事后探索性验证集分析；区间为 500 个验证 episode（文本指标为类别）上的配对 bootstrap"
          "（default_rng(0)，10,000 次，95% 分位区间），不覆盖训练种子方差、选模偏差及跨 episode 视频复用，未校正多重比较。\n"]
    e1(md)
    e2(md)
    e3(md)
    e4(md)
    args = ap.parse_args()
    args.out.write_text("\n".join(md), encoding="utf-8", newline="\n")
    print("wrote", args.out, sum(ln.startswith("|---") for ln in "\n".join(md).splitlines()), "tables")


if __name__ == "__main__":
    main()
