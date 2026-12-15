# E3 stage-text ablation (batch `e3_ccb081a4c473_dual01`) — provenance

Exploratory post-hoc study on SSv2-Small training / validation data only (no test data), run after the formal
results were seen. Formal results, P0/P1, D7 and K_grad = 50 are unchanged.

| item | value |
|---|---|
| execution commit | `ccb081a4c473979f92f5585af9569afd5501c293333c75301cd57b80bc04ef9c` (branch `ablation/e3-text`) |
| plan (frozen) | `ABLATION_E3_PLAN.md` at that commit |
| corpus used | `corpus_e3_v2/Td_ssv2.yml`, frozen at `5188f3810ae8348e9a80b81a6f1d09af5abea8f7601f5e29bfe3215f5fa7ee7d`; the archive copy `corpus/Td_ssv2.yml` is byte-identical |
| historical only | `corpus_e3/` (pilot Td) and `e3_diagnostics/` (pilot Windows text diagnostics) — not used by any run |
| run window | 2026-12-14 16:33:36 – 20:09:49 (UTC−05:00); scheduler wall clock 3.604 h |
| GPU time | 6.213 GPU·h (single-GPU tasks, child start to receipt; excludes preflight, CPU, transfer and local recomputation) |
| full archive | `e3_ccb081a4c473_dual01_full.zip`, SHA-256 `e23561cdc3096b90f5985aee178b4b1fc6507371e8d08076876a4bca39d84df2`, 240 manifest entries (`full_SHA256SUMS.txt`) |
| review package | `e3_ccb081a4c473_dual01_review.zip`, SHA-256 `f6fca249dd0a210c680c9596bb28d4da22e58229a4f7104749ffcc0d11a8db06`, 203 entries |

Texts: T0 = official three-stage corpus; Ta = signed Claude Opus 5.5 (Medium) paraphrase (`corpus_snapshot/2026-12-12_signed/corpus_alt/T0_ssv2.yml`);
Td = GPT-6.3-Astra (Medium) rewrite from T0 aiming at stronger stage differences, three isolated generations with
independent sentence reviews (`corpus_e3_v2/`). Ta and Td differ in model family and wording as well as in stage
emphasis; these factors are confounded.

New trainings (10k each, no auto-resume): E3-Ta s916 / s2026, E3-Td s916 / s2026. D7 best: Ta 10k / 10k,
Td s916 10k, Td s2026 8k (62.52 %, last 60.56 %). The 10k last checkpoint is the primary analysis.

Files copied byte-for-byte from the full archive (`.gitattributes`: `-text`):

* `statistics/s{916,2026}_summary.json` — every cell (train text × inference text × alignment), paired
  contrasts, I_text, I_adapt and transitions (1,373 paired statistics per seed);
* `text_metrics/text.json` — server FP16 text metrics by class (64 train, 12 val classes; CLIP and the two
  B2 text adapters). The Windows diagnostics in `e3_diagnostics_v2/` are a pre-run record and are not mixed
  with these values;
* `provenance/` (frozen and crossed evaluation provenance, P1 replication), `configs/` (`design.json`,
  `diff.json`, 4 run configs), `corpus/` (`freeze.json`, `qc.json`), `runs/<id>/`, `summaries/seed_means.json`,
  `checksums/` (task receipts).

Not uploaded: model weights, per-query NPZ scores, plans and cosine tensors, text embeddings, logs, preflight
records, generation prompts (already in `corpus_e3_v2/`).

Computed here: `tables/*.csv`, `verification.json` from `tools/ablation_verify.py`. All 2,746 episode-level
statistics (D_C, time_rms, TV, entropy, column mass, branch accuracies, margins, G, diagonals, fixed-text
contrasts, I_text, I_adapt) and 252 class-level text statistics are rebuilt from the raw C, P, score and
embedding arrays and match the archive to ≤ 8.9e-16; all transition counts match; T0 cells reproduce P1 bit for bit;
no OT solve hit its cap.

Statistics: videos paired by episode (500 × 5 queries), texts paired by class; `default_rng(0)`, 10,000
replicates, 95 % percentile CI; contrasts built per unit before resampling; no multiple-comparison correction.
D_C is the RMS of the row-centred stage similarities (across stages at one time position); time_rms measures
variation along time. They are different quantities.
