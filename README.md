# Task-Adapter++ 弹性分段实验代码（正式方案 v5）

本仓库实现《正式实验方案（Claude Code 实施版）v5》的全部代码：数据与语料工具、统一评分接口下的各方法、训练/评测、
数值验收、校准与排程、任务队列、汇总与绘图。环境与本机准备见《云服务器环境与本机准备清单 v5》。

代码起点：`Jaulin-Bage/Task-Adapter-pp` commit `3a29783`，原样保存在 `third_party/task_adapter_pp_official/`
（仅供一致性测试与 HMDB51 划分，不参与运行）。本仓库**不含任何实验结果**；所有数字只来自 `$PROJ/runs/<run_id>/`。

**实验状态（2026-12-14）：**正式实验、P0/P1 和 E1–E4 补充消融均已在云端完成。各批次的准确执行提交、完整归档校验值与仓库内的轻量结果目录见 [RESULTS.md](RESULTS.md)；上句“不含实验结果”指原始逐条预测与模型权重，仓库只保存摘要与复算记录。

## 目录

```
tapp/                 库代码
  models/             vit_adapter.py / text_adapter.py（官方模块的改造版）、task_adapter.py（统一模型）
  scoring/            windows.py §4.2 · lga.py §4.3 · ot.py §4.4 · sdtw.py §4.5 · semantic.py §4.1
  data/               sampling.py（官方采帧 / R6）· episodes.py §5.4 · loader.py
  engine.py           训练/验证/续跑      evaluation.py   closed / diag4 / r6 / r7a / r7b
  config.py registry.py jobqueue.py schedule.py selection.py runio.py metrics.py numerics.py corpus*.py
train.py evaluate.py calibrate.py         入口
tools/                prepare_data · select_ssv2_subset · gen_corpus · import_web_corpus · check_corpus ·
                      make_episodes · make_inits · make_overlap · gpu_selftest · baseline_accept · env_check ·
                      export_cost_matrices · numerics · budget · summarize · plots · make_vis_list
queue/                worker.py · submit.py · status.py（无 __init__.py，不会遮蔽标准库 queue）
tests/                pytest（CPU 可运行；需要 CLIP 权重的测试在缺权重时自动跳过）
corpus/               T₀（官方语料原文件）
```

服务器上的 `$PROJ` 布局与方案 §9.1 相同：`code/`（本仓库）、`data/`、`corpus_v/`、`corpus_alt/`、`episodes/`、
`inits/`、`params/`、`configs/runs/`、`queue/`、`runs/`、`reports/`、`weights/`。所有路径都相对 `$PROJ`
（环境变量 `PROJ` 或 `TAPP_PROJ`），CLIP 路径取 `CLIP_VIT_B16_PATH`。

## 方法与配置对应（§3.2）

| 方法 | alignment | score_mode | score_layout | corpus | 说明 |
|---|---|---|---|---|---|
| B0 | fixed | frame_cos | fixed | T0 | 主基线 |
| B0-P | fixed | pooled_cos | fixed | T0 | 论文版评分 |
| B0-T | fixed | frame_cos | legacy_transposed | T0 | 旧矩阵方向（仅闭集） |
| B1 | lga | frame_cos | fixed | T0 | LGA 相邻聚类 |
| B2 / A-O / A-M | ot | frame_cos | fixed | T0 | A-O：λ=0；A-M：ρ=1 严格列边际 |
| B3 | sdtw | — | fixed | T0 | Soft-DTW 路径评分 |
| V0 / V1 | fixed / ot | frame_cos | fixed | Tv | 可变阶段数 |
| G0 | bag | — | fixed | T0 | 逐句单独编码，无序汇聚 |

## 本机步骤（Windows + Anaconda，环境文档 §4）

```bat
conda activate tapp-local
set PROJ=E:\...\Artificial Intelligence Technologies and Applications
python tools\select_ssv2_subset.py --parts <SSv2 分卷目录> --cmn <CMN>\smsm-100 --out ssv2_cmn_10k
python tools\gen_corpus.py --dataset hmdb51 --step tv --dump-prompts prompts\      # 网页路径：生成分批 prompt
python tools\import_web_corpus.py --dataset hmdb51 --step tv --llm llm1 --raw raw\ --prompts prompts\ ^
       --product "<产品>" --model-name "<界面显示的模型>" --date 2026-12-12
python tools\gen_corpus.py --dataset hmdb51 --llm llm2 --step alt-t0 --dump-prompts prompts_llm2\  # LLM-2 改写 prompt
python tools\import_web_corpus.py --dataset hmdb51 --step alt-t0 --llm llm2 --raw replies\ --prompts prompts_llm2\ ^
       --path agent --product "Claude Code sub-agent" --model-name "Claude Opus 5.5" --effort medium --date 2026-12-12
python tools\check_corpus.py --dataset all          # 硬性检查 + corpus_v\QC_review.md 复核清单
python tools\check_corpus.py --sign --reviewer <姓名> # 全部复核项打勾后冻结，写 corpus_v\QC_PASS
python -m pytest                                     # 单元测试（CPU）
```

## 服务器步骤（GPT 运维，§9.9；按 ①→⑥ 顺序）

部署到 G0 的完整步骤（环境变量、代码检出、语料 `raw/`、CMN 清单、只读预检 `tools/server_preflight.py`、
抽帧到 G0）见 **`DEPLOY_SERVER.md`**；下面是总览。

```bash
cd $PROJ/code
python tools/server_preflight.py --expect-commit <commit>   # 必须 0 FAIL
# 数据（§5.1-5.2）；HMDB51 视频已解压时跳过 --unpack
python tools/prepare_data.py --dataset hmdb51 --check-list
python tools/prepare_data.py --dataset ssv2   --check-list
python tools/prepare_data.py --dataset hmdb51 --extract --jobs 18
python tools/prepare_data.py --dataset ssv2   --extract --jobs 18
for d in hmdb51 ssv2; do python tools/prepare_data.py --dataset $d --annotate --audit --jobs 18; done
for d in hmdb51 ssv2; do python tools/make_episodes.py --dataset $d --all; done
python tools/make_overlap.py --propose      # 用户确认后保存为 params/overlap.yaml（confirmed: true）
python tools/make_episodes.py --r7b
python tools/make_vis_list.py               # 在看到任何结果之前冻结图 1 的视频清单
# ① G0
python tools/env_check.py
python tools/make_inits.py --dataset ssv2 --seeds 916 2026 3407
python tools/make_inits.py --dataset hmdb51 --seeds 916 2026 && python tools/make_inits.py --verify
python tools/gpu_selftest.py --gpu 0 --dataset hmdb51 && python tools/gpu_selftest.py --gpu 1 --dataset ssv2_small
python -m pytest
python tools/baseline_accept.py --dataset ssv2 && python tools/baseline_accept.py --dataset hmdb51
# ② ~ ⑥ G1
python tools/export_cost_matrices.py --dataset ssv2 && python tools/export_cost_matrices.py --dataset hmdb51
python tools/numerics.py --select-kgrad      # -> params/ot_grad.yaml
python tools/numerics.py --accept            # -> params/numerics_report.json，必须 PASS
python calibrate.py --gpu 0                  # -> params/calib.json
# 时间必须带 UTC 偏移（如 2026-12-20T23:59+08:00）；H0 = G1 通过时刻（报告时用预计确认时刻，确认后用实际时刻重跑这两条）
python tools/budget.py --compare-first-batch --h0 <H0> --submit <截止>   # 先比较首批 A/B
python tools/budget.py --simulate --h0 <H0> --submit <截止>              # 自动沿用比较选定的首批；10k 不可行时退出码 3
# 启动
tmux new -d -s w0 'python queue/worker.py --gpu 0'; tmux new -d -s w1 'python queue/worker.py --gpu 1'
python queue/submit.py --tiers standard   # 首批取 params/schedule_meta.yaml
python queue/status.py --brief               # 每 30–60 分钟巡检
# 结束
python tools/summarize.py && python tools/plots.py --alignment --r6 --r7a --curves
```

门报告：`python tools/gate_report.py --g0`（第 ① 步证据汇总）、`--g1`（第 ②–⑥ 步误差表、校准与排程）。

> 注意：GitHub 远端仓库使用 SHA-256 对象格式，服务器 clone 需要 git ≥ 2.29（`git --version` 确认）。
> 本仓库以 LF 换行存储（`.gitattributes`）。

## 关键工程约定

* **run 快照**：worker 首次启动任务时把 `$PROJ/code` 的 HEAD（加未提交 diff）导出到 `runs/<id>/code`，
  并以该目录为工作目录执行；续跑与延长沿用同一快照（§9.6）。
* **配置解析**：`configs/runs/<id>.yaml` 中的 `from_budget_lock` / `from_params` / `from_ot_grad` 在 worker
  领取任务时解析，写入 `runs/<id>/config.resolved.yaml`。SSv2 B0（916）为 `gated`：无预算锁时训练到 10k，
  写 `AWAIT_BUDGET`，worker 运行 `tools/budget.py --decide`，锁定 20k 则以优先级 0 续跑，锁定 10k 则直接 `DONE`。
* **run_kind 隔离**：`tune`/`train` 打开 test 或任何 R6/R7 清单直接抛错（`tapp.config.check_manifest_access`）。
* **确定性**：episode 组成、采帧偏移、随机裁剪只由 `(seed, episode_idx)` 派生，与方法、进程、worker 数无关。
* **初始化**：`inits/{ds}_s{seed}.pt` 只含可训练参数，所有方法加载同一份；checkpoint 只存可训练参数。
* **故障分类**（§9.5）：退出码 3 OOM、4 数值错误、5 数据加载 → FAILED；其他异常/被杀/重启 → 自动续跑 1 次；
  `HIT_MAX_ITER`、`NEEDS_REVIEW` 写入独立的 `FLAGS`，不影响下游放行。
* **OT**：FP64 求解，停止判据为 max|ΔP| 与行（A-M 加列）残差；两段式迭代，K_grad 由 `params/ot_grad.yaml`
  决定；G0 自检使用全程展开的测试模式（`grad_iters: full`）。

## 与方案的实现说明

* OSCR 的接受分数：MSP 取最大概率，熵类信号取负熵；AUROC 以未知为正类（−MSP 或熵）。匹配熵只对 V1 计算
  （方案 §8.1；B0 的共享窗口边界使行质量不等于 1/M，W=MP 不是条件分布），表 5 也只为 V1 列出。
  R7-A 的每查询 MSP、预测熵、（V1）匹配熵与补零后的 P 都存入 `preds_r7a_*.npz`；95% 已知接收率的工作点
  对每个信号分别用 `r7a_val` 拟合阈值（`metrics_r7a.json: operating_points`）。
* V1 各 episode 的最大阶段数不同（2/3/4），保存的 P 在求解与评分**之后**按最后一维补零再拼接；补零列不进入
  求解器、评分或熵归一化，熵按预测类别的实际 S 切片。
* 梯度相对误差定义为逐矩阵 ‖g−g_ref‖_F/‖g_ref‖_F（展平后二范数），FP64 中心差分步长 1e-5；每格取最坏样本。
* 数值验收（第 ③④ 步）：参照失败比例按整数比较（20·n_fail ≤ n_total，恰好 5% 通过）；两套真实矩阵文件
  必须都在、6 个形状分组非空，混合后每组可无放回抽足 `--n` 个，否则立即停止；报告写入
  `n_distinct_cells / expected_cells (96) / n_matrices (1,920)` 与 `real_sources`。
* `check_corpus.py`：CLIP 加载失败直接停止（不再跳过余弦复核）；`--no-clip`、单文件检查的报告不可签字。
  报告记录检查时全部输入（六份 YAML、raw、T₀）的 sha256；`--sign` 要求六份齐全、无硬错误、CLIP 复核已跑、
  输入哈希未变、`QC_review.md` 条目与报告一致且全部打勾。CLIP 余弦复核用原始 CLIP、逐句（不加 prompt 前缀），
  77 token 硬检查仍对加前缀的完整输入执行。Tᵥ′ 另与直接来源 Tᵥ 比较否定/方向/状态/顺序（`vs Tv:` 条目），
  并提示方向词顺序互换（如 right→left 改成 left→right）。
* LLM-2（2026-12-12 用户决定）：本机 Qwen2.5-7B 的改写降为预实验并归档；正式 T₀′/Tᵥ′ 由 Claude Opus 5.5
  子代理（medium，每批一个全新上下文）生成，与 LLM-1（GPT）属不同模型家族。正式改写为 `prompt_v2_alt_t0`
  （不设 5–18 词，接近原句长度）与 `prompt_v2_alt_tv`（5–18 词为建议范围，接近 Tᵥ 原句长度）的产物：v3（相同概括程度
  规则，过度约束）与 v4（用户措辞）被用户否决后恢复 v2，提示词保留为 `LLM2_PROMPTS_V3` / `LLM2_PROMPTS_V4`。
  复核点名的阶段用逐句修复：`gen_corpus.py --repair-file fix.json --batch-id 91 --dump-prompts` 按
  `{类名: [阶段号]}` 导出修复提示（`repair_v1_*`，展示原句与当前改写，只重写所列阶段、其余逐字照抄）与 `.fix.json`；
  `import_web_corpus.py --repair-reason` 导入，`merge_raw` 与 `v5_check.py` 核对修复前状态一致且只有所列阶段改变。
  LLM-1 仍为 `prompt_v1`。
  导入时校验提示文件与当前代码重建的提示逐字一致。个别类别可用 `gen_corpus.py --keys-file --batch-id` 导出重做批、
  `import_web_corpus.py --redo-batches --redo-reason` 导入；被取代的来源记录在 YAML `_meta.superseded`。
* 回复解析：重复 JSON 键、空句、非字符串、多余类别键都算错误。`gen_corpus.py` 先带 `seed=0` 请求，仅当服务因
  `seed` 参数拒绝时才不带 seed 重发，每次尝试记录 `seed_sent` / 回退原因 / 网络错误。
* 校准：计时包装在每次测量后恢复（不会层层叠加）；`ot_forward_share` 只含求解器前向。并发测试检查两个子进程
  都成功并完成指定 episode 数，否则记为失败、不放行打包。Soft-DTW（B3）的评测速度按 C 族代估，只用于排程；
  B3 训练速度单独实测，表 3 用 B3 实际评测延迟。
