# 结果索引

云端实验已全部完成。下表列出每一批次的准确执行版本与结果位置。方案文件（`ABLATION_PLAN.md`、
`ABLATION_E3_PLAN.md` 及仓库外的正式方案 v5）是执行前冻结的历史记录，不随结果修改。

| 批次 | 性质 | 执行提交 | 完整归档（本地，SHA-256） | 仓库内轻量记录 |
|---|---|---|---|---|
| 正式实验（65 个任务） | 预登记 | `53df1b725925b86fa957b4b753921c8f312522f54b7e35f3d2f869a41241bc6d` | `tapp_20261214_53df1b7.zip` `7267c7af…75ec`（29,954 个文件） | 统计与图：`tools/analysis.py`、`tools/figures.py`；图 1：`figure1/` |
| P0 训练后数值复查、P1 验证集事后分析 | P0 预登记；P1 探索性 | `8921e9632242597a281f620c58671ad6628477c53a94c7732ce57d215f9630cf` | `ph8921_u1UMNOXK_results.zip` `f66cbb12…6ede8` | `posthoc_8921e96/` |
| E1 / E2 / E4 补充消融 | 探索性（验证集） | `f4622c1e87ba9049019a018886b49e7753eb431d5aebc3354b70bd0303e60efd` | `dual_f462_01_full.zip` `6ce1d671…7ef5`（249 项） | `ablation_f4622c1/` |
| E3 阶段文本消融 | 探索性（训练/验证集） | `ccb081a4c473979f92f5585af9569afd5501c293333c75301cd57b80bc04ef9c`（语料冻结于 `5188f381…7ee7d`） | `e3_ccb081a4c473_dual01_full.zip` `e23561cd…4df2`（240 项） | `ablation_e3_ccb081a/` |

- E3 实际使用的语料是 `corpus_e3_v2/`。`corpus_e3/`（先导版 Td）和 `e3_diagnostics/`（先导版本机文本诊断）只用于历史追溯，
  没有任何运行读取它们；`e3_diagnostics_v2/` 是开跑前的本机文本诊断记录，服务器上重新计算的 FP16 文本指标见
  `ablation_e3_ccb081a/text_metrics/text.json`，二者不混用。
- 补充消融的预测级复算入口：`tools/ablation_verify.py`（只依赖 NumPy，不导入 `tapp`，可在任意提交下运行，
  不调用执行提交中与 Git 提交绑定的 verify 脚本）。复算结果与表格在两个轻量目录的 `verification.json`、`tables/`。
- 补充消融共用约 12.495 GPU·h（6.282 + 6.213），两个调度器墙钟合计约 6.799 h（3.195 + 3.604）；计时范围见各目录的 `PROVENANCE.md`。
- 所有补充实验都在看到正式结果之后进行，只用于解释机制，不用于选择模型、参数、阈值、融合规则或训练预算。
- 完整模型权重、逐查询分数与对齐矩阵、数据集和服务器日志不在仓库中。
