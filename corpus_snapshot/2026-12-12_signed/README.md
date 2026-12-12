# 已签字语料快照（2026-12-12）

`check_corpus.py --sign` 签字后的冻结副本，供存档与核对。**工具不读这里**：训练与评测仍从 `$PROJ/corpus_v/`、
`$PROJ/corpus_alt/` 读取（README 的 `$PROJ` 布局）。部署到服务器时，把本目录的 `corpus_v/`、`corpus_alt/`、`raw/`
复制到 `$PROJ` 下同名位置即可。

| 路径 | 内容 |
|---|---|
| `corpus_v/QC_PASS` | 签字（reviewer、时间）与下列 55 个文件的 sha256 |
| `corpus_v/classes_{hmdb51,ssv2}.yml` | Tᵥ（LLM-1：GPT，prompt_v1） |
| `corpus_alt/T0_{ds}.yml`、`Tv_{ds}.yml` | T₀′、Tᵥ′（LLM-2：Claude Opus 5.5，prompt_v2 + 逐句修复批 91、92） |
| `corpus_v/QC_report.json`、`QC_review.md` | 统一质检报告与复核清单（1,068 项，全部勾选） |
| `raw/` | 47 条导入记录（14 条 GPT、33 条 LLM-2，含原始回复全文与提示词） |

生成过程、提示词沿革与逐句修复记录见工作包 `TaskAdapterPP_v5_语料工作包/corpus_work/LLM2_Opus_改写记录.md`
与 `GPT_Tv_执行记录.md`（不在本仓库）。

`.gitattributes` 设为 `* -text`，保证文件逐字节保存（`QC_review.md` 为 CRLF）。在本目录下核对：

```
python -c "import re,hashlib;[print('OK' if hashlib.sha256(open(p,'rb').read()).hexdigest()==h else 'CHANGED',p) for h,p in re.findall(r'^  ([0-9a-f]{64})  (\S+)$',open('corpus_v/QC_PASS',encoding='utf-8').read(),re.M)]"
```
