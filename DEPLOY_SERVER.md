# 服务器部署与 G0（2×RTX 4090 云服务器）

本文对应 `/root/rivermind-data` 这台服务器的实际布局，覆盖从材料就位到 G0 门（方案 §9.5 第 ① 步）的全部命令。
G1（第 ②–⑥ 步）与提交队列见 `README.md` 的服务器步骤。**GPT 只执行、不改代码与实验设置**；遇到 FAIL 或需要决定的
地方（数据审计异常、重合类别清单）停下来报告用户。

| 项目 | 位置 |
|---|---|
| 数据盘 `$DATA` | `/root/rivermind-data`（99 GB） |
| 项目根 `$PROJ` | `/root/rivermind-data/tapp` |
| Python 环境 | `/root/rivermind-data/envs/tapp`（Python 3.10，55 个锁定包 + CLIP `d05afc4`） |
| 代码 | `$PROJ/code`（必须是 git 检出，见 §1.2） |
| 权重 | `$PROJ/weights/ViT-B-16.pt` |
| 语料 | `$PROJ/corpus_v`、`$PROJ/corpus_alt`、`$PROJ/raw`（`raw` 见 §1.3） |
| 视频 | `$PROJ/data/hmdb51/raw/videos/`、`$PROJ/data/ssv2_small/raw/ssv2_cmn_10k/` |
| CMN 划分清单 | `$PROJ/repos/CMN/smsm-100/{train,val,test}.list`（见 §1.4） |

磁盘估算：抽帧约 30 GB（HMDB51 约 63 万帧 × 28 KB ≈ 18 GB；SSv2 约 48 万帧 × 24 KB ≈ 12 GB，按本机试抽实测的
单帧大小估算），约 112 万个小文件；训练与评测产物约 15 GB。当前剩余 84 GB，足够。

---

## 1 一次性准备

### 1.1 环境变量（写入 `~/.bashrc`，之后每次登录都先 `source ~/.bashrc`）

```bash
export DATA=/root/rivermind-data
export PROJ=$DATA/tapp
export CONDA_PKGS_DIRS=$DATA/cache/conda_pkgs
export PIP_CACHE_DIR=$DATA/cache/pip
export TORCH_HOME=$DATA/cache/torch
export XDG_CACHE_HOME=$DATA/cache/xdg
export TMPDIR=$DATA/tmp
export CLIP_VIT_B16_PATH=$PROJ/weights/ViT-B-16.pt
mkdir -p $CONDA_PKGS_DIRS $PIP_CACHE_DIR $TORCH_HOME $XDG_CACHE_HOME $TMPDIR $PROJ/{reports,params,logs}
```

不要设置 `TAPP_PROJ` 与 `CUDA_VISIBLE_DEVICES`（worker 自己按 `--gpu` 设置）。每个新终端：

```bash
source ~/.bashrc && conda activate /root/rivermind-data/envs/tapp && cd $PROJ/code
ulimit -n 65536
```

### 1.2 代码必须是 git 检出，并更新到最新提交

worker 用 `git archive` 给每个 run 做代码快照（§9.6），所以 `$PROJ/code` 必须是 git 仓库；仓库是 SHA-256 对象
格式，需要 git ≥ 2.29（Ubuntu 22.04 自带 2.34）。

```bash
git --version
git -C $PROJ/code rev-parse HEAD          # 报错 = 不是 git 检出（例如只拷贝了文件）
git -C $PROJ/code status --short         # 必须为空
```

- 已是 git 检出且服务器能访问 GitHub：`git -C $PROJ/code pull --ff-only`
- 不是 git 检出，或访问 GitHub 不稳定：在本机打包成单个 bundle 文件上传后克隆（不需要联网）：

```bash
# 本机（Git Bash / PowerShell 均可）
git -C <本机 code 目录> bundle create tapp.bundle main
# 上传 tapp.bundle 到 $DATA/tmp/ 后，服务器：
mv $PROJ/code $PROJ/code.copy_$(date +%m%d)          # 旧拷贝先留着，确认无误后再删
git clone -b main $DATA/tmp/tapp.bundle $PROJ/code
git -C $PROJ/code log --oneline -1                   # 与本机 git log -1 一致
```

若 git 报 `dubious ownership`：`git config --global --add safe.directory $PROJ/code`。

### 1.3 语料：补齐 `raw/`

`corpus_v/QC_PASS` 记录了 55 个文件的 sha256，其中 47 个是 `raw/` 下的导入记录。仓库里有逐字节相同的签字快照，
直接复制（`-n` 不覆盖已有文件）：

```bash
mkdir -p $PROJ/raw
cp -n $PROJ/code/corpus_snapshot/2026-12-12_signed/raw/*.json $PROJ/raw/
```

### 1.4 CMN 划分清单（SSv2 抽帧、标注、审计都要用）

把本机 `repos/CMN/smsm-100/` 下的 `train.list`、`val.list`、`test.list` 三个文件上传到
`$PROJ/repos/CMN/smsm-100/`（共约 0.5 MB）。预检会核对 sha256。

### 1.5 部署预检（只读，必须 0 FAIL）

```bash
python tools/server_preflight.py --expect-commit <本机 git rev-parse HEAD 的前 12 位>
```

逐项检查：环境变量；Python 与 55 个锁定包、CLIP 提交、`pip check`；两张卡的算力 (8, 9) 与 FP32/FP64 运算；
CLIP 权重 sha256；ffmpeg/ffprobe/tmux/git；代码检出干净且 `git archive` 快照可用；QC_PASS 的 55 个文件逐一核对
（并与仓库快照对照）；CMN 清单；两个数据集的视频与官方清单逐一对照（6,766 / 10,000）；磁盘、inode、`/dev/shm`、
打开文件数上限。报告写入 `$PROJ/reports/preflight.json`。每个 FAIL 都附了修复命令；处理后重跑，直到 0 FAIL。

---

## 2 数据：抽帧、标注、审计（CPU，建议在 tmux 中跑）

参数与本机试抽相同：OpenCV 逐帧解码、全帧率、不缩放、`img_00001.jpg`。中断后重跑同一命令会跳过已完成的视频
（逐视频写入 `.partial` 再原子改名）。

```bash
tmux new -s prep
python tools/prepare_data.py --dataset hmdb51 --check-list
python tools/prepare_data.py --dataset ssv2   --check-list
python tools/prepare_data.py --dataset hmdb51 --extract --jobs 18 2>&1 | tee $PROJ/logs/extract_hmdb51.log
python tools/prepare_data.py --dataset ssv2   --extract --jobs 18 2>&1 | tee $PROJ/logs/extract_ssv2.log
for d in hmdb51 ssv2; do python tools/prepare_data.py --dataset $d --annotate --audit --jobs 18; done
```

核对：

- 抽帧日志里没有 `FAIL` 行；`annotations/{train,val,test}.txt` 的行数：HMDB51 为官方清单数，SSv2 为 6400 / 1200 / 2400，
  `without frames` 都是 0。
- `data/<ds>/audit/data_audit.json` 的 `n_anomalies` 与 `anomalies_by_kind`。审计逐视频比较三种帧数：实际 jpg 数
  （训练使用）、官方清单（仅 HMDB51）、ffprobe 解码帧数（`-count_frames`；早期版本误用包数，AVI 比帧数多 1 个包）。
  **有异常时不要自行处理**：把异常列表发给用户。用户同意后：

  ```bash
  python tools/prepare_data.py --dataset hmdb51 --draft-decisions   # -> audit/decisions.proposed.yaml（全部 keep）
  # 用户审阅；填 decided_by / date 后另存为 audit/decisions.yaml
  ```

  `make_episodes.py` 要求 `decisions.yaml` 覆盖审计中的每一条异常（目前只支持 `keep`），否则拒绝运行。
  官方清单永不改写。

## 3 episode 清单与初始化文件

```bash
for d in hmdb51 ssv2; do python tools/make_episodes.py --dataset $d --all; done
python tools/make_inits.py --dataset ssv2   --seeds 916 2026 3407
python tools/make_inits.py --dataset hmdb51 --seeds 916 2026
python tools/make_inits.py --verify
```

清单写入 `$PROJ/episodes/<ds>/*.json` 并带 `.sha256`；已存在的清单不会被覆盖（冻结后不要加 `--force`）。

## 4 G0（方案 §9.5 第 ①步，环境文档 §3.4）

```bash
python tools/env_check.py 2>&1 | tee $PROJ/reports/env_check.txt
python tools/gpu_selftest.py --gpu 0 --dataset hmdb51
python tools/gpu_selftest.py --gpu 1 --dataset ssv2_small
python -m pytest -q 2>&1 | tail -5
python tools/baseline_accept.py --dataset ssv2   --gpu 0
python tools/baseline_accept.py --dataset hmdb51 --gpu 1
python tools/gate_report.py --g0                      # -> $PROJ/reports/G0_report.md
```

两张卡的自检都必须 PASS，`pytest` 全部通过（含用真实 CLIP 权重与官方实现的一致性测试；全部跳过项都应只因缺少
可选依赖），两个数据集的基线验收 PASS。
把 `reports/preflight.json`、`reports/env_check.txt`、`reports/G0_report.md` 发给用户，**由用户确认 G0 后**再进入
G1（`README.md` 服务器步骤 ②–⑥）。

## 5 G0 之后、提交队列之前（需要用户参与）

```bash
python tools/make_overlap.py --propose     # -> params/overlap.proposed.yaml，发给用户
# 用户审阅、设 confirmed: true 并另存为 params/overlap.yaml 之后：
python tools/make_overlap.py --check
python tools/make_episodes.py --r7b
python tools/make_vis_list.py              # 必须在看到任何结果之前冻结图 1 的视频清单
```

## 6 常见问题

| 现象 | 处理 |
|---|---|
| 预检 `code is a git checkout` FAIL | 按 §1.2 用 bundle 克隆 |
| 预检 `corpus files vs QC_PASS` 缺 `raw/` | §1.3 |
| 预检 `corpus files vs QC_PASS` 有 changed | 重新上传签字语料；冻结文件不得修改 |
| `CMN smsm-100 lists` FAIL | §1.4 |
| 抽帧中断 | 重跑同一命令，自动续做 |
| `Bus error` / DataLoader worker 被杀 | 方案 §9.5：标 FAILED，报告用户，由用户确认后降低 `num_workers` |
| GPU 有残留进程（预检 `GPU idle` WARN） | `nvidia-smi` 查看后结束自己启动的进程 |
