# Task-Adapter++ 弹性分段实验代码（正式方案 v5）

本仓库实现《正式实验方案（Claude Code 实施版）v5》的全部代码：数据与语料工具、统一评分接口下的各方法、训练/评测、
数值验收、校准与排程、任务队列、汇总与绘图。环境与本机准备见《云服务器环境与本机准备清单 v5》。

代码起点：`Jaulin-Bage/Task-Adapter-pp` commit `3a29783`，原样保存在 `third_party/task_adapter_pp_official/`
（仅供一致性测试与 HMDB51 划分，不参与运行）。本仓库**不含任何实验结果**；所有数字只来自 `$PROJ/runs/<run_id>/`。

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
python tools\gen_corpus.py --dataset hmdb51 --llm llm2 --step alt-t0               # API 路径（LLM_BASE_URL 等）
python tools\check_corpus.py --dataset all          # 硬性检查 + corpus_v\QC_review.md 复核清单
python tools\check_corpus.py --sign --reviewer <姓名> # 全部复核项打勾后冻结，写 corpus_v\QC_PASS
python -m pytest                                     # 单元测试（CPU）
```

## 服务器步骤（GPT 运维，§9.9；按 ①→⑥ 顺序）

```bash
cd $PROJ/code
# 数据（§5.1-5.2）
python tools/prepare_data.py --dataset hmdb51 --unpack --outer $PROJ/data/hmdb51/raw/hmdb51_org.rar
python tools/prepare_data.py --dataset hmdb51 --check-list
python tools/prepare_data.py --dataset hmdb51 --extract --jobs $(nproc)
python tools/prepare_data.py --dataset ssv2   --extract --videos $PROJ/data/ssv2_small/raw/ssv2_cmn_10k
for d in hmdb51 ssv2; do python tools/prepare_data.py --dataset $d --annotate --audit; done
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
python tools/budget.py --simulate --h0 <G1 时刻> --submit <提交时刻>
python tools/budget.py --compare-first-batch --h0 ... --submit ...
# 启动
tmux new -d -s w0 'python queue/worker.py --gpu 0'; tmux new -d -s w1 'python queue/worker.py --gpu 1'
python queue/submit.py --tiers standard [--first-batch B]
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

* OSCR 的接受分数：MSP 取最大概率，熵类信号取负熵；匹配熵对所有基于 P 的方法都会计算，主表只报告方案规定的 V1。
* 梯度相对误差定义为逐矩阵 ‖g−g_ref‖₂/‖g_ref‖₂，有限差分步长 1e-5。
* `check_corpus.py` 的 CLIP 余弦复核使用原始 CLIP 文本编码器、逐句（不加 prompt 前缀）计算。
* 校准中 Soft-DTW 的评测速度按 C 族计（只在排程模拟中使用）。
