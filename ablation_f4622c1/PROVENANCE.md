# E1 / E2 / E4 supplementary ablations (batch `dual_f462_01`) — provenance

Exploratory post-hoc study on the 500 SSv2-Small validation episodes, run after the formal results were seen.
It selects no model, parameter, threshold or fusion rule; formal results, P0/P1, D7 and K_grad = 50 are unchanged.

| item | value |
|---|---|
| execution commit | `f4622c1e87ba9049019a018886b49e7753eb431d5aebc3354b70bd0303e60efd` (branch `ablation/e1-e2-e4`) |
| plan (frozen) | `ABLATION_PLAN.md` at that commit |
| run window | 2026-12-14 11:45:27 – 14:57:10 (UTC−05:00); scheduler wall clock 3.195 h |
| GPU time | 6.282 GPU·h (exclusive single-GPU child processes, start to receipt; excludes shared preflight and CPU jobs) |
| hardware | 2 × RTX 4090, one task per GPU |
| full archive | `dual_f462_01_full.zip`, SHA-256 `6ce1d67111f1268ba0429213c72bb51991f3acd71e645142824b8fc6350c7ef5`, 249 manifest entries (`full_SHA256SUMS.txt`) |
| review package | `dual_f462_01_review.zip`, SHA-256 `1f638e5bdce859494ba87b9a211dd56561e687ef187e367988c66e0549f5eb5f`, 178 entries |

New trainings (10k episodes each, five validations, no auto-resume, D7 best = 10k for all four):
A-OM s916, A-OM s2026, A-M s2026, A-O s2026 (`runs/`). The remaining E1 cells reuse the formal checkpoints
and the P1 records (`E1/*_summary.json` → `inputs`, with checkpoint and source SHA-256).

Files copied byte-for-byte from the full archive (`.gitattributes`: `-text`):

* `E1/val_s{916,2026}_summary.json` — 2×2 design, last (primary) and D7 best (selection-biased supplement);
* `E2/s{916,2026}_summary.json`, `E2/s*_replication.json`, `E2/cache_B2_s*_replication.json` — 40-cell ε × α scan
  and the bit-exact own / constref replication of P1;
* `E4/{B2_ssv2_s916,B2_ssv2_s2026,A-O_ssv2_s916}.json`, `E4/B2_descriptive.json` — 180 cells (3 checkpoints ×
  4 alignments × 15 fusion rules);
* `numerics_acceptance_A-OM.json` — CUDA acceptance of A-OM (ρ = 1, λ = 0): 12/12 cells, 240 checks, PASS,
  worst gradient relative error 0.7212 %; S = 4 uses the registered temporary-text exception;
* `configs/` (4 run configs and `diff.json` against the formal configs), `runs/<id>/` (val history, result,
  timing, resolved config), `summaries/` (cross-seed descriptive means), `checksums/` (task receipts).

Not uploaded: model weights, per-query NPZ scores and plans, feature caches, training logs, preflight records
(GPU identities), server logs. They stay in the full archive.

Computed here (not part of the archive):

* `tables/*.csv` and `verification.json` — written by `tools/ablation_verify.py` (NumPy only, imports nothing
  from `tapp`) from the raw arrays of the full archive and the ph8921 P1 records. All 1,683 paired statistics of
  this batch (E1 108, E2 720, E4 855) are re-derived from per-query scores / plans and match the archived
  summaries to ≤ 1.9e-15; P1 reproduction, product / endpoint identities and the 40 E2 convergence records pass.
  The joint file also covers the E3 batch.

Statistics: paired over the 500 validation episodes, `default_rng(0)`, 10,000 replicates, 95 % percentile CI;
interactions and differences-in-differences are built per episode before resampling. Intervals ignore training-
seed variance, selection bias and video reuse across episodes; no multiple-comparison correction.
